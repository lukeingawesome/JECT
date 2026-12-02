"""Image and text towers."""

from __future__ import annotations

import contextlib
import os
import sys
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# The encoder package of this repository (encoder/model.py, encoder/preprocess.py).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "encoder"))
from model import WINDOW_PARAMS, load_pretrained  # noqa: E402

from pooling import LatentAttentionPooling  # noqa: E402


def window_hu(volume: torch.Tensor, window_id: int) -> torch.Tensor:
    """Raw-HU tensor -> [0, 1], the GPU twin of ``ject.preprocess.apply_window``."""
    p = WINDOW_PARAMS[window_id]
    low = p["center"] - p["width"] / 2.0
    high = p["center"] + p["width"] / 2.0
    return ((volume.float() - low) / (high - low)).clamp_(0.0, 1.0)


class ImageTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        encoder, enc_cfg, info = load_pretrained(cfg.ject_checkpoint, stream="target")
        self.encoder = encoder
        self.enc_cfg = enc_cfg
        self.info = info

        self.train_trunk_on = bool(getattr(cfg, "train_trunk", False))
        for p in self.encoder.parameters():
            p.requires_grad_(self.train_trunk_on)
        for p in self.encoder.stage4.parameters():   # cfg.train_stage4 False keeps stage 4 frozen
            p.requires_grad_(bool(getattr(cfg, "train_stage4", True)) or self.train_trunk_on)
        if cfg.train_pos_embed_s4 or self.train_trunk_on:
            self.encoder.pos_embed_s4.requires_grad_(True)
        if self.train_trunk_on and hasattr(self.encoder, "mask_token"):
            # The tower never masks (mask_s1=None), so mask_token gets no gradient; under DDP with
            # find_unused_parameters=False that single unused parameter aborts the step.
            self.encoder.mask_token.requires_grad_(False)

        self.pool = LatentAttentionPooling(enc_cfg.dims[3], cfg.pool_latents, cfg.pool_heads)
        self.proj = nn.Linear(enc_cfg.dims[3], cfg.embed_dim)
        self.window_id = cfg.window_id

    def trainable_parameters(self):
        """The head-lr group: stage4 (+pos_embed_s4) + pooler + projection."""
        s4 = {id(p) for p in self.encoder.stage4.parameters()}
        s4.add(id(self.encoder.pos_embed_s4))
        yield from (p for p in self.encoder.parameters()
                    if p.requires_grad and id(p) in s4)
        yield from self.pool.parameters()
        yield from self.proj.parameters()

    def trunk_parameters(self):
        """Everything below stage4 — empty unless ``train_trunk``."""
        if not self.train_trunk_on:
            return
        s4 = {id(p) for p in self.encoder.stage4.parameters()}
        s4.add(id(self.encoder.pos_embed_s4))
        yield from (p for p in self.encoder.parameters() if id(p) not in s4 and p.requires_grad)   # skips mask_token

    def _trunk(self, volume, window_id):
        """patch_embed -> stage3 -> merge3."""
        # The encoder's own trunk, so the bottom-up skips of skip_fine checkpoints are included.
        x, _, _, _ = self.encoder.trunk(volume, window_id)
        return x

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """``volume`` is raw HU (int16 from the loader); windowing happens here."""
        e = self.encoder
        expected = tuple(self.enc_cfg.input_size)
        if tuple(volume.shape[-3:]) != expected:
            raise ValueError(f"expected {expected}, got {tuple(volume.shape[-3:])}")
        volume = window_hu(volume, self.window_id)
        wid = torch.full((volume.shape[0],), int(self.window_id),
                         dtype=torch.long, device=volume.device)
        # Frozen trunk runs under no_grad so no activations are kept; with train_trunk
        # the gradient must flow (gradcache keeps the memory bounded per sub-batch).
        ctx = contextlib.nullcontext() if self.train_trunk_on else torch.no_grad()
        with ctx:
            x = self._trunk(volume, wid)
        x = x + e.pos_embed_s4                      # trainable when cfg.train_pos_embed_s4
        for blk in e.stage4:
            x = blk(x, e.grid_s4)
        # [B, K, D], each latent L2-normed independently — the loss maxes over K
        return F.normalize(self.proj(self.pool(x)).float(), dim=-1)


class TextTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel, AutoTokenizer

        # The wrapper does not declare sdpa support; "eager" passes that check and the inner
        # Qwen3 model still uses sdpa.
        base = AutoModel.from_pretrained(cfg.chest2vec, trust_remote_code=True,
                                         attn_implementation="eager")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.chest2vec, padding_side="left",
                                                       trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        for p in base.parameters():
            p.requires_grad_(False)
        self.model = get_peft_model(base, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_targets), bias="none",
            task_type="FEATURE_EXTRACTION"))
        self.proj = nn.Linear(cfg.embed_dim, cfg.embed_dim)
        nn.init.eye_(self.proj.weight)              # start in chest2vec's own space
        nn.init.zeros_(self.proj.bias)
        self.max_len = cfg.max_text_len
        self.chunk = cfg.text_chunk
        self.pad_id = (self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                       else self.tokenizer.eos_token_id)

    def trainable_parameters(self):
        yield from (p for p in self.model.parameters() if p.requires_grad)
        yield from self.proj.parameters()

    def token_ids(self, texts: List[str]) -> List[List[int]]:
        """Reproduces chest2vec's ``_encode_ids`` token stream (no padding yet)."""
        tok = self.tokenizer
        eod_id = tok.convert_tokens_to_ids("<|endoftext|>")
        if eod_id is None or eod_id < 0:
            eod_id = self.pad_id
        enc = tok([str(t) for t in texts], add_special_tokens=False, truncation=True,
                  max_length=self.max_len - 1, padding=False, return_attention_mask=False)
        return [x + [eod_id] for x in enc["input_ids"]]

    def pad_batch(self, ids: List[List[int]]):
        """Left-pad to the widest sequence — last-token pooling depends on left padding."""
        width = max((len(x) for x in ids), default=1)
        input_ids = [[self.pad_id] * (width - len(x)) + x for x in ids]
        attn = [[0] * (width - len(x)) + [1] * len(x) for x in ids]
        return (torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(attn, dtype=torch.long))

    def tokenize(self, texts: List[str]):
        """One padded batch."""
        return self.pad_batch(self.token_ids(texts))

    def encode_texts(self, texts: List[str], device) -> torch.Tensor:
        """[V] strings -> [V, D], encoded in length-sorted chunks."""
        ids = self.token_ids(texts)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out: List[Optional[torch.Tensor]] = [None] * len(texts)
        for start in range(0, len(order), self.chunk):
            idx = order[start:start + self.chunk]
            input_ids, attn = self.pad_batch([ids[i] for i in idx])
            emb = self(input_ids.to(device), attn.to(device))
            for j, i in enumerate(idx):
                out[i] = emb[j]
        return torch.stack(out)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.model.base_model.model.encode(input_ids, attention_mask, normalize=False)
        return F.normalize(self.proj(out.pooler_output.float()), dim=-1)


class AlignmentModel(nn.Module):
    """Both towers."""

    def __init__(self, cfg):
        super().__init__()
        self.image = ImageTower(cfg)
        self.text = TextTower(cfg)

    def forward(self, volumes, texts: List[str],
                valid_idx: torch.Tensor, n_slots: int):
        """-> (image_emb [B, K, D], text_emb [n_slots, D] with zeros in pad slots)."""
        img = self.image(volumes)
        txt = self.text.encode_texts(texts, volumes.device)
        buf = torch.zeros(n_slots, txt.shape[1], device=txt.device, dtype=txt.dtype)
        buf = buf.index_copy(0, valid_idx, txt)
        return img, buf
