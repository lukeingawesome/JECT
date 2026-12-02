"""Multi-positive SigLIP loss and the gradient-preserving all-gather it needs."""

from __future__ import annotations

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F


class AllGatherGrad(torch.autograd.Function):
    """all_gather that carries gradient back to the local shard."""

    @staticmethod
    def forward(ctx, x):
        ctx.rank = dist.get_rank()
        ctx.world = dist.get_world_size()
        out = [torch.zeros_like(x) for _ in range(ctx.world)]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out, dim=0)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        n = grad.shape[0] // ctx.world
        return grad[ctx.rank * n:(ctx.rank + 1) * n]


def gather(x: torch.Tensor) -> torch.Tensor:
    """No-op outside DDP; gradient-preserving all-gather inside it."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return AllGatherGrad.apply(x)
    return x


def late_interaction(image_emb: torch.Tensor, text_emb: torch.Tensor,
                     region_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
    """[N, K, D] image latents x [M, D] texts -> [N, M] similarity."""
    all_sim = torch.einsum("nkd,md->nkm", image_emb, text_emb)          # [N, K, M]
    if region_ids is None:
        return all_sim.amax(dim=1)
    idx = region_ids.clamp_min(0).view(1, 1, -1).expand(all_sim.shape[0], 1, -1)
    bound = all_sim.gather(1, idx).squeeze(1)                           # [N, M]
    return torch.where(region_ids.unsqueeze(0) >= 0, bound, all_sim.amax(dim=1))


def siglip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor,
                pos_mask: torch.Tensor, text_valid: torch.Tensor,
                logit_scale: torch.Tensor, logit_bias: torch.Tensor,
                region_ids: Optional[torch.Tensor] = None,
                self_mask: Optional[torch.Tensor] = None,
                dup_mode: str = "positive"):
    """image_emb [N, K, D] L2-normed latents, text_emb [M, D] L2-normed, pos_mask [N, M]."""
    sim = late_interaction(image_emb, text_emb, region_ids)
    logits = logit_scale.exp() * sim + logit_bias
    valid = text_valid.unsqueeze(0).expand(pos_mask.shape[0], -1)
    if dup_mode == "ignore":
        if self_mask is None:
            raise ValueError("dup_mode='ignore' needs self_mask (each image's own text slots)")
        positives = self_mask & valid
        dup = pos_mask & ~self_mask & valid          # someone else's identical report
        keep_b = valid & ~dup
    elif dup_mode == "positive":
        positives = pos_mask & valid
        dup = torch.zeros_like(pos_mask)
        keep_b = valid
    else:
        raise ValueError(f"dup_mode must be ignore|positive, got {dup_mode!r}")
    signs = torch.where(positives, 1.0, -1.0).to(logits.dtype)
    per_cell = -F.logsigmoid(signs * logits)
    keep = keep_b.to(logits.dtype)
    loss = (per_cell * keep).sum() / keep.sum().clamp_min(1.0)

    with torch.no_grad():
        pos = positives
        neg = (~positives) & keep_b
        # cosine of positives and negatives and their gap
        stats = {
            "loss": loss.detach(),
            "pos_per_image": pos.sum(1).float().mean(),
            "cos_pos": (sim * pos).sum() / pos.sum().clamp_min(1),
            "cos_neg": (sim * neg).sum() / neg.sum().clamp_min(1),
            "logit_scale": logit_scale.exp().detach(),
            "logit_bias": logit_bias.detach(),
            # cells dropped as another study's identical report (0 in "positive" mode)
            "dup_ignored": dup.sum().float(),
            # how spread the latents are; -> 1.0 means they collapsed onto each other
            "latent_sim": _mean_offdiag_cos(image_emb),
        }
        stats["cos_gap"] = stats["cos_pos"] - stats["cos_neg"]
    return loss, stats


def _mean_offdiag_cos(latents: torch.Tensor) -> torch.Tensor:
    """Mean pairwise cosine between an image's own latents, averaged over images."""
    k = latents.shape[1]
    if k < 2:
        return torch.zeros((), device=latents.device)
    c = torch.einsum("nkd,njd->nkj", latents, latents)
    off = ~torch.eye(k, dtype=torch.bool, device=latents.device)
    return c[:, off].mean()


@torch.no_grad()
def retrieval_metrics(image_emb: torch.Tensor, text_emb: torch.Tensor,
                      pos_mask: torch.Tensor, text_valid: torch.Tensor,
                      region_ids: Optional[torch.Tensor] = None):
    """Image -> text retrieval over every text column (sections included)."""
    sim = late_interaction(image_emb, text_emb, region_ids)
    sim = sim.masked_fill(~text_valid.unsqueeze(0), float("-inf"))
    out = {}
    for k in (1, 5, 10):
        topk = sim.topk(min(k, sim.shape[1]), dim=1).indices
        hit = pos_mask.gather(1, topk).any(dim=1).float().mean()
        out[f"R@{k}"] = hit
    return out


@torch.no_grad()
def global_retrieval(image_global: torch.Tensor, text_global: torch.Tensor,
                     pos_mask: torch.Tensor):
    """Bidirectional retrieval on the global latent vs the whole-report embedding."""
    sim = image_global @ text_global.t()
    out = {}
    for name, s, m in (("i2t", sim, pos_mask), ("t2i", sim.t(), pos_mask.t())):
        for k in (1, 5, 10):
            topk = s.topk(min(k, s.shape[1]), dim=1).indices
            out[f"{name}_R@{k}"] = m.gather(1, topk).any(dim=1).float().mean()
    return out
