"""Configuration for JECT <-> chest2vec contrastive alignment."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Config:
    # --- data ---------------------------------------------------------------
    # One row per CT study: object_id, rid (patient), split, npz_root and the report
    # text (see README.md). npz_root is per row, so volumes may live in several directories.
    manifest_csv: str = ""
    text_col: str = "text"
    val_split: str = "val"                  # patient-disjoint split
    max_train_cases: int = 0                # 0 = all
    # Section-level texts are supported but off: one whole-report text per study is used.
    # use_sections=True needs [Section] headers matching data.REGIONS.
    text_source: str = "refined_findings"
    global_text_source: str = "findings"
    use_sections: bool = False
    use_global: bool = True
    max_sections: int = 10
    max_text_len: Optional[int] = None      # None -> 1024
    text_chunk: int = 16                    # texts per text-tower forward, length-sorted
    crop_size: int = 224
    random_crop: bool = True                # train only; eval always centre-crops
    npz_key: str = "ct"
    window_id: int = 2                      # "general" window, the pretraining default

    # Exact-duplicate report handling in the contrastive loss:
    #   ignore   -> only a study's own report is positive; another study's identical
    #               report is dropped from the loss (neither positive nor negative)
    #   positive -> multi-positive (m^2 positive terms per group of m identical reports)
    dup_mode: str = "ignore"

    # --- model --------------------------------------------------------------
    ject_checkpoint: str = ""                # pretraining checkpoint (checkpoint_final.pt)
    chest2vec: str = "chest2vec/chest2vec_0.6B"
    embed_dim: int = 1024                   # JECT s4 width == chest2vec embed dim
    pool_latents: int = 11                  # 10 anatomy regions + 1 global — see data.REGIONS
    pool_heads: int = 8
    train_pos_embed_s4: bool = True
    # False also freezes stage 4, so only the pooler, the projection and the text LoRA train.
    # Pair with train_pos_embed_s4 False for a fully frozen image tower.
    train_stage4: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj",
                           "gate_proj", "up_proj", "down_proj")
    # Unfreeze the whole encoder (patch, window and ct-type embeddings, stages 1-3, merges,
    # pos_embed) alongside stage 4. Needs gradcache at 224^3.
    train_trunk: bool = False
    trunk_lr: float = 1e-4                  # learning rate of the encoder below stage 4

    # --- loss ---------------------------------------------------------------
    logit_scale_init: float = 10.0          # SigLIP paper init: t' = log(10), b = -10
    logit_bias_init: float = -10.0

    # --- optimisation -------------------------------------------------------
    batch_size: int = 96                    # per GPU
    grad_accum: int = 1
    # Gradient caching: the towers run in sub-batches of gc_sub_batch images (gradcache.py).
    gradcache: bool = False
    gc_sub_batch: int = 4
    # Evaluation encodes each val batch in sub-batches of this many images (0 = the whole batch);
    # needed at crop 320.
    eval_sub_batch: int = 0
    epochs: int = 10
    lr: float = 1e-4                        # image side (stage4, pooler, projections)
    text_lr: float = 5e-5                   # LoRA on chest2vec
    logit_lr: float = 1e-2                  # SigLIP scale and bias
    weight_decay: float = 0.05
    warmup_steps: int = 300
    max_grad_norm: float = 1.0
    num_workers: int = 8
    seed: int = 0
    amp_dtype: str = "bfloat16"
    out_dir: str = "runs/align"
    log_every: int = 20
    eval_every: int = 1                     # epochs
    # Mid-epoch eval and checkpoint every this many optimizer steps (0 disables).
    eval_every_steps: int = 500
    # Batches used by mid-epoch evals (0 = the whole val split); epoch-end evals use the whole split.
    max_eval_batches: int = 25

    def __post_init__(self):
        if self.text_source not in ("refined_findings", "findings"):
            raise ValueError(f"text_source must be refined_findings|findings, got {self.text_source!r}")
        if self.dup_mode not in ("ignore", "positive"):
            raise ValueError(f"dup_mode must be ignore|positive, got {self.dup_mode!r}")
        if self.global_text_source not in ("refined_findings", "findings"):
            raise ValueError(f"bad global_text_source: {self.global_text_source!r}")
        if not (self.use_sections or self.use_global):
            raise ValueError("at least one of use_sections / use_global must be on")
        if self.max_text_len is None:
            self.max_text_len = 1024
        from data import N_LATENTS
        if self.pool_latents < N_LATENTS:
            raise ValueError(f"pool_latents must be >= {N_LATENTS} (one per anatomy region "
                             f"plus the global latent), got {self.pool_latents}")

    @property
    def sectioned(self) -> bool:
        """refined_findings splits into sections; findings is one whole paragraph."""
        return self.text_source == "refined_findings"

    @property
    def sections_per_case(self) -> int:
        if not self.use_sections:
            return 0
        return self.max_sections if self.sectioned else 1

    @property
    def texts_per_case(self) -> int:
        return self.sections_per_case + (1 if self.use_global else 0)

    def to_dict(self) -> dict:
        return asdict(self)
