"""Dataset and collation for image<->report alignment."""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# The encoder package of this repository (encoder/model.py, encoder/preprocess.py).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "encoder"))
from preprocess import apply_window  # noqa: E402

SECTION_RE = re.compile(r"^\[(.+?)\]\s*$", re.M)
PAD_ID = -1
GLOBAL_SLOT = 0             # every case puts its whole-report text in slot 0

# Section headers of refined_findings; a text under header k is scored against latent k.
# The order is part of the checkpoint.
REGIONS = ("Lungs", "Airways & Trachea", "Pleura", "Mediastinum & Hila",
           "Cardiovascular", "Chest Wall", "Bones / Spine", "Upper abdomen",
           "Lower neck", "Others")
REGION_TO_ID = {r: i for i, r in enumerate(REGIONS)}
# One extra latent for the whole report, used for image-text retrieval.
GLOBAL_ID = len(REGIONS)
N_LATENTS = len(REGIONS) + 1
UNBOUND_ID = -1             # scored by max over latents; also the padding value


def region_id(header: str) -> int:
    """Header -> latent index."""
    return REGION_TO_ID.get(header.strip(), REGION_TO_ID["Others"])


def split_sections(text: str) -> List[Tuple[str, str]]:
    """Split a section-structured report into (header, body) pairs."""
    parts = SECTION_RE.split(text)
    out = []
    for i in range(1, len(parts), 2):
        body = parts[i + 1].strip()
        if body:
            out.append((parts[i].strip(), body))
    return out


def case_texts(row_text: str, sectioned: bool) -> List[Tuple[str, int]]:
    """The (text, latent id) pairs one case's *section* source contributes."""
    if not sectioned:
        return [(row_text.strip(), GLOBAL_ID)]
    return [(f"[{name}]\n{body}", region_id(name)) for name, body in split_sections(row_text)]


def norm_text(t: str) -> str:
    """Duplicate identity for the loss: whitespace-collapsed, lower-cased, nothing else."""
    return " ".join(str(t).split()).lower()


def build_frame(cfg, rank_zero_log=print) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Read the manifest, keep studies whose npz exists, take the official splits -> (train, val, vocab)."""
    df = pd.read_csv(cfg.manifest_csv, low_memory=False)
    need = {"object_id", "rid", "split", "npz_root", cfg.text_col}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{cfg.manifest_csv} lacks columns {sorted(missing)}")
    n0 = len(df)
    txt = df[cfg.text_col].fillna("").astype(str).str.strip()
    df = df[txt.ne("")].copy()
    n1 = len(df)

    # npz_root is per row, so volumes may live in several directories.
    df["npz_path"] = df.npz_root.astype(str).str.rstrip("/") + os.sep + df.object_id.astype(str) + ".npz"
    df = df[df.npz_path.map(os.path.exists)].copy()
    rank_zero_log(f"[data] {n0} rows -> {n1} with {cfg.text_col} -> {len(df)} with an npz on disk")

    df["global_text"] = df[cfg.text_col].map(lambda t: str(t).strip())
    df["global_key"] = df.global_text.map(norm_text)
    if cfg.use_sections:
        if cfg.text_source not in df.columns:
            raise ValueError(f"use_sections needs a {cfg.text_source!r} column in the manifest")
        df["texts"] = df[cfg.text_source].map(
            lambda t: case_texts(t, cfg.sectioned) if isinstance(t, str) else [])
    else:
        df["texts"] = [[] for _ in range(len(df))]
    n_sec = int(df.texts.map(len).sum())
    if cfg.use_sections:
        rank_zero_log(f"[data] {(df.texts.map(len) > 0).sum()} cases have sections "
                      f"({n_sec} section texts, {df.texts.map(len).mean():.2f}/case)")

    # Text -> id, sorted so every rank agrees. Whole-report texts are keyed by their normalised
    # form, so identical reports share an id; section texts keep their exact string.
    all_strings = {t for ts in df.texts for t, _ in ts} | set(df.global_key)
    vocab = {s: i for i, s in enumerate(sorted(all_strings))}
    total = n_sec + len(df)
    rank_zero_log(f"[data] {total} texts ({n_sec} section + {len(df)} global), "
                  f"{len(vocab)} unique ({total / max(len(vocab), 1):.2f}x duplication)")

    train = df[df.split == "train"]
    val = df[df.split == cfg.val_split]
    if len(val) == 0:
        raise ValueError(f"no rows with split == {cfg.val_split!r}")
    if cfg.max_train_cases:
        train = train.head(cfg.max_train_cases)
    leak = set(train.rid) & set(val.rid)
    assert not leak, f"patient leak between train and val: {len(leak)} rids"
    rank_zero_log(f"[data] train {len(train)} cases / {train.rid.nunique()} patients | "
                  f"val {len(val)} / {val.rid.nunique()}")
    return train.reset_index(drop=True), val.reset_index(drop=True), vocab


class AlignDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, vocab: Dict[str, int], cfg, train: bool,
                 label_bank=None):
        self.df = frame
        self.vocab = vocab
        self.cfg = cfg
        self.train = train
        self.label_bank = label_bank
        self.n_section = cfg.sections_per_case
        self.n_text = cfg.texts_per_case

    def __len__(self):
        return len(self.df)

    def _crop(self, vol: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """(1, 256, 256, 256) raw HU -> (crop, crop, crop)."""
        c = self.cfg.crop_size
        src = vol.shape[-3:]
        if self.train and self.cfg.random_crop:
            off = [int(rng.integers(0, s - c + 1)) for s in src]
        else:
            off = [(s - c) // 2 for s in src]
        return vol[..., off[0]:off[0] + c, off[1]:off[1] + c, off[2]:off[2] + c]

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        # Train: a per-worker generator seeded from torch, so crops follow cfg.seed and change
        # every epoch. Eval: deterministic per index.
        if self.train:
            seed = torch.initial_seed()
            if getattr(self, "_rng_seed", None) != seed:
                self._rng, self._rng_seed = np.random.default_rng(seed % (2 ** 63)), seed
            rng = self._rng
        else:
            rng = np.random.default_rng(i)

        try:
            with np.load(row.npz_path) as d:
                vol = d[self.cfg.npz_key]
        except Exception as e:                      # zipfile.BadZipFile / OSError / KeyError
            # Train: replace an unreadable volume with another study (bounded, logged once). Eval: raise.
            if not self.train:
                raise
            bad = getattr(self, "_bad_paths", set())
            if row.npz_path not in bad:
                bad.add(row.npz_path); self._bad_paths = bad
                print(f"[data] unreadable volume, substituting: {row.npz_path} ({type(e).__name__})", flush=True)
            if getattr(self, "_retry_depth", 0) >= 5:
                raise
            self._retry_depth = getattr(self, "_retry_depth", 0) + 1
            try:
                return self[int(rng.integers(0, len(self.df)))]
            finally:
                self._retry_depth -= 1
        if vol.ndim == 4:
            vol = vol[0]
        # int16 raw HU; windowing happens on the GPU (towers.window_hu).
        x = torch.from_numpy(np.ascontiguousarray(self._crop(vol, rng))).unsqueeze(0)

        # Slot 0 is the whole report (GLOBAL_ID); slots 1.. are sections.
        pairs: List[Tuple[str, int]] = []
        if self.cfg.use_global:
            pairs.append((row.global_text, GLOBAL_ID))
        sections = list(row.texts)
        if len(sections) > self.n_section:      # sample when a report has more sections
            keep = sorted(rng.choice(len(sections), self.n_section, replace=False))
            sections = [sections[k] for k in keep]
        pairs += sections

        texts = [t for t, _ in pairs]
        regions = [r for _, r in pairs]
        # slot 0 (global) is keyed by its normalised form; sections by exact string
        ids = [self.vocab[row.global_key if (self.cfg.use_global and k == 0) else t]
               for k, t in enumerate(texts)]
        pad = self.n_text - len(pairs)
        labels = ({} if self.label_bank is None
                  else self.label_bank.row(row.object_id))
        return {
            **labels,                                           # y/m_leaf, y/m_sec
            "volume": x,                                        # [1, c, c, c] float32
            "texts": texts + [""] * pad,                        # padded to n_text
            "text_ids": torch.tensor(ids + [PAD_ID] * pad, dtype=torch.long),
            "region_ids": torch.tensor(regions + [PAD_ID] * pad, dtype=torch.long),
            "object_id": row.object_id,
        }


def collate(batch: List[dict]) -> dict:
    """Fixed shapes throughout: [B, 1, c, c, c] volumes and [B, S] text ids."""
    volumes = torch.stack([b["volume"] for b in batch])
    text_ids = torch.stack([b["text_ids"] for b in batch])              # [B, S]
    region_ids = torch.stack([b["region_ids"] for b in batch])          # [B, S]
    label_keys = [k for k in ("y_leaf", "m_leaf", "y_up", "m_up",
                              "y_sec", "m_sec", "m_glob") if k in batch[0]]
    return {
        **{k: torch.stack([b[k] for b in batch]) for k in label_keys},
        "volumes": volumes,
        "texts": [t for b in batch for t in b["texts"]],                # B*S strings, "" = pad
        "text_ids": text_ids,
        "text_ids_flat": text_ids.reshape(-1),                          # [B*S]
        "region_ids_flat": region_ids.reshape(-1),                      # [B*S], -1 = no region
        "text_valid": (text_ids.reshape(-1) != PAD_ID),                 # [B*S] bool
        "object_ids": [b["object_id"] for b in batch],
    }


def positive_mask(image_text_ids: torch.Tensor, text_ids_flat: torch.Tensor,
                  text_valid: torch.Tensor) -> torch.Tensor:
    """P[i, j] = 1 iff text j's exact string appears in image i's report."""
    eq = image_text_ids.unsqueeze(2) == text_ids_flat.unsqueeze(0).unsqueeze(0)  # [N, S, M]
    return eq.any(dim=1) & text_valid.unsqueeze(0)                                # [N, M]
