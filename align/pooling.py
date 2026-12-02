"""Latent attention pooling over the s4 token grid."""

from __future__ import annotations

import torch
import torch.nn as nn


class LatentAttentionPooling(nn.Module):
    def __init__(self, dim: int, num_latents: int = 8, num_heads: int = 8,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, dim) * 0.02)
        self.norm_latents = nn.LayerNorm(dim)
        self.norm_tokens = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B, N, D] s4 tokens -> [B, K, D], one vector per latent query."""
        b = tokens.shape[0]
        q = self.norm_latents(self.latents).expand(b, -1, -1)
        kv = self.norm_tokens(tokens)
        attended, _ = self.attn(q, kv, kv, need_weights=False)
        # Residual from the latents (Perceiver), so the K outputs differ at initialisation.
        attended = attended + q
        return attended + self.mlp(self.norm_mlp(attended))
