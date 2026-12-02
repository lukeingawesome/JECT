"""Gradient caching: contrastive batch size decoupled from activation memory."""

from __future__ import annotations

import contextlib
from typing import Callable, List, Sequence

import torch


def _rng_state(device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device)


def _set_rng_state(state, device):
    cpu, cuda = state
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda, device)


def gradcache_step(forward_fn: Callable[[int], Sequence[torch.Tensor]],
                   n_sub: int,
                   loss_fn: Callable[[List[torch.Tensor]], tuple],
                   device,
                   sync_ctx: Callable[[bool], contextlib.AbstractContextManager] = None):
    """Run one optimiser step's worth of forward/backward with gradient caching."""
    if sync_ctx is None:
        sync_ctx = lambda is_last: contextlib.nullcontext()   # noqa: E731

    # --- pass 1: embeddings only, no graph -----------------------------------
    states, parts = [], []
    with torch.no_grad():
        for i in range(n_sub):
            states.append(_rng_state(device))
            parts.append(tuple(t.detach() for t in forward_fn(i)))

    n_out = len(parts[0])
    sizes = [[p[k].shape[0] for p in parts] for k in range(n_out)]
    cached = [torch.cat([p[k] for p in parts]).detach().requires_grad_(True)
              for k in range(n_out)]

    # --- loss on the cached embeddings ---------------------------------------
    loss, stats = loss_fn(cached)
    loss.backward()
    grads = [c.grad for c in cached]

    # --- pass 2: recompute with grad, seeded by the cached gradient -----------
    offsets = [0] * n_out
    for i in range(n_sub):
        _set_rng_state(states[i], device)
        with sync_ctx(i == n_sub - 1):
            out = forward_fn(i)
            seeds = []
            for k in range(n_out):
                n = sizes[k][i]
                seeds.append(grads[k][offsets[k]:offsets[k] + n])
            torch.autograd.backward(list(out), seeds)
        for k in range(n_out):
            offsets[k] += sizes[k][i]

    return loss.detach(), stats


def split_batch(batch: dict, n_sub: int, texts_per_case: int) -> List[dict]:
    """Slice a collated batch into n_sub pieces, keeping text slots aligned to images."""
    b = batch["volumes"].shape[0]
    step = (b + n_sub - 1) // n_sub
    out = []
    for start in range(0, b, step):
        stop = min(start + step, b)
        ts, te = start * texts_per_case, stop * texts_per_case
        out.append({
            "volumes": batch["volumes"][start:stop],
            "texts": batch["texts"][ts:te],
            "text_ids": batch["text_ids"][start:stop],
            "text_ids_flat": batch["text_ids_flat"][ts:te],
            "region_ids_flat": batch["region_ids_flat"][ts:te],
            "text_valid": batch["text_valid"][ts:te],
            "object_ids": batch["object_ids"][start:stop],
        })
    return out
