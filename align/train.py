"""DDP training of the CT <-> report SigLIP alignment (JECT image tower, chest2vec text tower)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from dataclasses import fields

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Config                                    # noqa: E402
from data import (GLOBAL_ID, GLOBAL_SLOT, PAD_ID, AlignDataset,  # noqa: E402
                  build_frame, collate, positive_mask)
from loss import (gather, global_retrieval, retrieval_metrics,  # noqa: E402
                  siglip_loss)
from gradcache import gradcache_step, split_batch             # noqa: E402
from towers import AlignmentModel                            # noqa: E402

def setup():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, local


def gather_nograd(x: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        out = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out, dim=0)
    return x


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


def encode_batch(model, batch, device, n_slots):
    """Run both towers on one batch -> (image_emb, text_emb buffer)."""
    valid_idx = batch["text_valid"].nonzero(as_tuple=True)[0].to(device)
    texts = [t for t, v in zip(batch["texts"], batch["text_valid"].tolist()) if v]
    return model(batch["volumes"].to(device, non_blocking=True), texts, valid_idx, n_slots)


def build_global(batch, img, txt, device, rank, texts_per_case):
    """Gather both towers' output and build the global positive + self masks."""
    g_img = gather(img)
    g_txt = gather(txt)
    g_ids = gather_nograd(batch["text_ids"].to(device))            # [N, S]
    g_flat = gather_nograd(batch["text_ids_flat"].to(device))      # [M]
    g_region = gather_nograd(batch["region_ids_flat"].to(device))  # [M], -1 = unbound
    g_valid = g_flat != PAD_ID
    # Which image owns each text slot. Local slot j belongs to local image j // S; the
    # all-gather concatenates ranks in order, so the global owner is offset by rank * B.
    b = batch["text_ids"].shape[0]
    owner = torch.arange(b, device=device).repeat_interleave(texts_per_case) + rank * b
    g_owner = gather_nograd(owner)                                  # [M]
    self_mask = g_owner.unsqueeze(0) == torch.arange(g_img.shape[0], device=device).unsqueeze(1)
    return g_img, g_txt, positive_mask(g_ids, g_flat, g_valid), g_valid, g_region, self_mask


@torch.no_grad()
def evaluate(model, loader, device, n_slots, amp, use_global=True, max_batches=0, eval_sub_batch=0):
    """Runs on rank 0 only, so it must be given the *unwrapped* module — a DDP forward broadcasts buffers and would hang the other ranks."""
    assert not isinstance(model, DDP), "pass the unwrapped module to evaluate()"
    model.eval()
    imgs, txts, ids, flats, regions = [], [], [], [], []
    S = n_slots // loader.batch_size
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        # Size the text buffer from the batch actually delivered: the val loader keeps its last
        # partial batch, so the gallery is every study.
        with torch.autocast("cuda", dtype=amp):
            if eval_sub_batch and batch["volumes"].shape[0] > eval_sub_batch:   # chunked no-grad encoding (crop 320)
                parts = [encode_batch(model, sb, device, sb["volumes"].shape[0] * S)
                         for sb in split_batch(batch, math.ceil(batch["volumes"].shape[0] / eval_sub_batch), S)]
                img = torch.cat([p[0] for p in parts]); txt = torch.cat([p[1] for p in parts])
            else:
                img, txt = encode_batch(model, batch, device, batch["volumes"].shape[0] * S)
        imgs.append(img.float())
        txts.append(txt.float().view(-1, S, img.shape[-1]))   # [B, S, D], slot 0 = global
        ids.append(batch["text_ids"].to(device))
        flats.append(batch["text_ids_flat"].to(device))
        regions.append(batch["region_ids_flat"].to(device))
    img = torch.cat(imgs)                                     # [N, K, D]
    txt = torch.cat(txts)                                     # [N, S, D]
    flat = torch.cat(flats)
    valid = flat != PAD_ID
    ids_cat = torch.cat(ids)
    mask = positive_mask(ids_cat, flat, valid)
    metrics = retrieval_metrics(img, txt.reshape(-1, img.shape[-1]), mask, valid,
                                torch.cat(regions))

    if use_global:
        # slot 0 of every case is the whole-report text; latent GLOBAL_ID answers for it
        g_txt = txt[:, GLOBAL_SLOT]                           # [N, D]
        g_ids = ids_cat[:, GLOBAL_SLOT]                       # [N]
        g_mask = g_ids.unsqueeze(1) == g_ids.unsqueeze(0)     # identical reports are ties
        metrics.update(global_retrieval(img[:, GLOBAL_ID], g_txt, g_mask))
    model.train()
    return metrics, img.shape[0], int(valid.sum())


# Checkpoints, at most four files per run:
#   align_last.pt      the newest state (rewritten at every epoch end and mid-epoch eval)
#   align_best_r1.pt   } best epoch-end val i2t R@1 / R@5 / R@10 on the whole validation split
#   align_best_r5.pt   }
#   align_best_r10.pt  }
# TRAINING_DONE marks a finished run.
BEST_KEYS = {"r1": "i2t_R@1", "r5": "i2t_R@5", "r10": "i2t_R@10"}


def save_ckpt(core, logit_scale, logit_bias, cfg, tag, epoch, step, metrics):
    """Save only what trains."""
    trainable = {k: v.detach().cpu() for k, v in core.named_parameters() if v.requires_grad}
    path = os.path.join(cfg.out_dir, f"align_{tag}.pt")
    torch.save({"trainable": trainable,
                "logit_scale": logit_scale.detach().cpu(),
                "logit_bias": logit_bias.detach().cpu(),
                "config": cfg.to_dict(), "epoch": epoch, "step": step,
                "eval": {k: float(v) for k, v in metrics.items()}}, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def main():
    ap = argparse.ArgumentParser()
    for f in fields(Config):
        if f.type in (bool,) or isinstance(getattr(Config(), f.name), bool):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() == "true", default=None)
        elif f.name == "lora_targets":
            continue
        else:
            ap.add_argument(f"--{f.name}", type=type(getattr(Config(), f.name))
                            if getattr(Config(), f.name) is not None else str, default=None)
    args = ap.parse_args()
    cfg = Config(**{k: v for k, v in vars(args).items() if v is not None})

    rank, world, local = setup()
    device = torch.device("cuda", local)
    torch.manual_seed(cfg.seed + rank)
    log = print if rank == 0 else (lambda *a, **k: None)
    amp = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.amp_dtype]

    log(json.dumps(cfg.to_dict(), indent=2, default=str))
    train_df, val_df, vocab = build_frame(cfg, log)
    n_slots = cfg.batch_size * cfg.texts_per_case

    train_ds = AlignDataset(train_df, vocab, cfg, train=True)
    val_ds = AlignDataset(val_df, vocab, cfg, train=False)
    # prefetch 1 bounds the loaders' shared memory
    train_extra = {"prefetch_factor": 1} if cfg.num_workers > 0 else {}
    sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True) if world > 1 else None
    train_ld = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler,
                          shuffle=(sampler is None), num_workers=cfg.num_workers,
                          collate_fn=collate, pin_memory=True, drop_last=True,
                          persistent_workers=cfg.num_workers > 0, **train_extra)
    # eval on rank 0 only: retrieval needs one global similarity matrix
    # The eval loader is capped at 6 workers with prefetch 1 to bound host memory.
    val_workers = min(cfg.num_workers, 6)
    val_ld = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=val_workers,
                        collate_fn=collate, drop_last=False,
                        **({"prefetch_factor": 1} if val_workers > 0 else {}))

    model = AlignmentModel(cfg).to(device)
    logit_scale = torch.nn.Parameter(torch.tensor(math.log(cfg.logit_scale_init), device=device))
    logit_bias = torch.nn.Parameter(torch.tensor(float(cfg.logit_bias_init), device=device))

    core = model
    n_img = sum(p.numel() for p in core.image.trainable_parameters())
    n_trunk = sum(p.numel() for p in core.image.trunk_parameters())
    n_txt = sum(p.numel() for p in core.text.trainable_parameters())
    log(f"[model] trainable image {n_img/1e6:.2f}M | "
        + (f"trunk {n_trunk/1e6:.2f}M (train_trunk, lr {cfg.trunk_lr:g}) | "
           if n_trunk else "")
        + f"text {n_txt/1e6:.2f}M | "
        f"frozen {sum(p.numel() for p in model.parameters() if not p.requires_grad)/1e6:.1f}M")

    if world > 1:
        model = DDP(model, device_ids=[local], find_unused_parameters=False)

    opt = torch.optim.AdamW([
        {"params": list(core.image.trainable_parameters()), "lr": cfg.lr},
        # empty unless cfg.train_trunk
        {"params": list(core.image.trunk_parameters()), "lr": cfg.trunk_lr},
        {"params": list(core.text.trainable_parameters()), "lr": cfg.text_lr},
        {"params": [logit_scale, logit_bias], "lr": cfg.logit_lr, "weight_decay": 0.0},
    ], weight_decay=cfg.weight_decay, betas=(0.9, 0.98), eps=1e-6)
    bases = [cfg.lr, cfg.trunk_lr, cfg.text_lr, cfg.logit_lr]

    steps_per_epoch = len(train_ld) // cfg.grad_accum
    total_steps = steps_per_epoch * cfg.epochs
    log(f"[train] {steps_per_epoch} steps/epoch x {cfg.epochs} epochs = {total_steps} | "
        f"global batch {cfg.batch_size * world} images, {n_slots * world} text slots"
        + (f" | gradcache sub-batch {cfg.gc_sub_batch}" if cfg.gradcache else ""))

    os.makedirs(cfg.out_dir, exist_ok=True)
    if rank == 0:
        with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
            json.dump(cfg.to_dict(), f, indent=2, default=str)
    step = 0
    best = {k: float("-inf") for k in BEST_KEYS}
    for epoch in range(cfg.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0 = time.time()
        for it, batch in enumerate(train_ld):
            for gi, g in enumerate(opt.param_groups):
                g["lr"] = lr_at(step, total_steps, cfg.warmup_steps, bases[gi])

            if cfg.gradcache:
                subs = split_batch(batch, math.ceil(cfg.batch_size / cfg.gc_sub_batch),
                                   cfg.texts_per_case)

                def fwd(i, _subs=subs):
                    with torch.autocast("cuda", dtype=amp):
                        return encode_batch(model, _subs[i], device,
                                            _subs[i]["volumes"].shape[0] * cfg.texts_per_case)

                def lfn(cached, _batch=batch):
                    g_img, g_txt, mask, valid, region, self_mask = build_global(
                        _batch, cached[0], cached[1], device, rank, cfg.texts_per_case)
                    return siglip_loss(g_img.float(), g_txt.float(), mask, valid,
                                       logit_scale, logit_bias, region_ids=region,
                                       self_mask=self_mask, dup_mode=cfg.dup_mode)

                def sync_ctx(is_last):
                    return contextlib.nullcontext() if (is_last or world == 1) \
                        else model.no_sync()

                loss, stats = gradcache_step(fwd, len(subs), lfn, device, sync_ctx)
            else:
                with torch.autocast("cuda", dtype=amp):
                    img, txt = encode_batch(model, batch, device, n_slots)
                g_img, g_txt, mask, valid, region, self_mask = build_global(
                    batch, img, txt, device, rank, cfg.texts_per_case)
                loss, stats = siglip_loss(g_img.float(), g_txt.float(), mask, valid,
                                          logit_scale, logit_bias, region_ids=region,
                                          self_mask=self_mask, dup_mode=cfg.dup_mode)
                (loss / cfg.grad_accum).backward()

            if (it + 1) % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():           # SigLIP scale clamped to [1, 100]
                    logit_scale.clamp_(math.log(1.0), math.log(100.0))
                step += 1

            if (rank == 0 and cfg.eval_every_steps and step > 0
                    and step % cfg.eval_every_steps == 0 and (it + 1) % cfg.grad_accum == 0):
                m, ni, nt = evaluate(core, val_ld, device, n_slots, amp, cfg.use_global,
                                     cfg.max_eval_batches, cfg.eval_sub_batch)
                log(f"[eval] step {step} on {ni} images / {nt} texts: "
                    + " ".join(f"{k} {v:.4f}" for k, v in m.items()))
                save_ckpt(core, logit_scale, logit_bias, cfg, "last", epoch, step, m)
            if (world > 1 and cfg.eval_every_steps and step > 0
                    and step % cfg.eval_every_steps == 0 and (it + 1) % cfg.grad_accum == 0):
                dist.barrier()

            if rank == 0 and it % cfg.log_every == 0:
                r = (it + 1) * cfg.batch_size * world / (time.time() - t0)
                log(f"e{epoch} it{it}/{len(train_ld)} step{step} "
                    f"loss {stats['loss']:.4f} pos/img {stats['pos_per_image']:.1f} "
                    f"cos+ {stats['cos_pos']:.3f} cos- {stats['cos_neg']:.3f} "
                    f"gap {stats['cos_gap']:.3f} lat {stats['latent_sim']:.3f} "
                    f"dup {int(stats['dup_ignored'])} "
                    f"t {stats['logit_scale']:.2f} b {stats['logit_bias']:.2f} "
                    f"lr {opt.param_groups[0]['lr']:.2e} {r:.1f} img/s")

        if rank == 0 and (epoch + 1) % cfg.eval_every == 0:
            m, n_img_val, n_txt_val = evaluate(core, val_ld, device, n_slots, amp,
                                               cfg.use_global, eval_sub_batch=cfg.eval_sub_batch)
            log(f"[eval] epoch {epoch} on {n_img_val} images / {n_txt_val} texts: "
                + " ".join(f"{k} {v:.4f}" for k, v in m.items()))
            save_ckpt(core, logit_scale, logit_bias, cfg, "last", epoch, step, m)
            for k, key in BEST_KEYS.items():
                if float(m[key]) > best[k]:
                    best[k] = float(m[key])
                    save_ckpt(core, logit_scale, logit_bias, cfg, f"best_{k}", epoch, step, m)
                    log(f"[ckpt] new best {key} {best[k]:.4f} at epoch {epoch} -> align_best_{k}.pt")
        if world > 1:
            dist.barrier()

    if rank == 0:
        with open(os.path.join(cfg.out_dir, "TRAINING_DONE"), "w") as f:
            json.dump({"epochs": cfg.epochs, "steps": step, "best": best}, f, indent=2)
        log(f"[done] {cfg.epochs} epochs, {step} steps; best " +
            " ".join(f"{BEST_KEYS[k]} {v:.4f}" for k, v in best.items()))

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
