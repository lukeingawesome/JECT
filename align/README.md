# Alignment

Trains a report-aligned readout on a pretrained JECT encoder: a latent-attention pooler and a projection on the frozen
encoder, and a chest2vec text tower with low-rank adapters, under a sigmoid (SigLIP) loss.

## Run

```bash
MANIFEST=align_manifest.csv CHECKPOINT=runs/pretrain/checkpoint_final.pt OUT=runs/align GPUS=0,1 bash align/train.sh
python align/check_config.py runs/align/config.json      # the run's settings equal the released ones
```

`train.sh` sets every option explicitly; extra arguments override them (for example `--train_stage4 True` also trains
stage 4, `--train_trunk True` the whole encoder). `CHECKPOINT` is the full pretraining checkpoint (`checkpoint_final.pt`).

## Settings

| | |
|---|---|
| trained | pooler (11 latents, 8 heads) and projection; LoRA on chest2vec (rank 16, alpha 32, dropout 0.05) and its projection; SigLIP scale and bias |
| frozen | the whole JECT encoder (`--train_stage4 False --train_pos_embed_s4 False`), run under `no_grad` |
| batch | 96 volumes per GPU on 2 GPUs (global batch 192), gradient caching in sub-batches of 4 |
| schedule | 15 epochs; AdamW, betas (0.9, 0.98), eps 1e-6, weight decay 0.05; 300 linear warm-up steps, then cosine decay to 0 |
| learning rates | image side 1e-4, text LoRA 5e-5, SigLIP scale and bias 1e-2 |
| SigLIP | scale initialised to 10 (stored as log 10, clamped to [1, 100]), bias to -10; an identical report of another study is left out of the loss |
| input | 224^3 crop of the 256^3 cube at a random position (centre crop for validation), general HU window |
| checkpoints | `align_last.pt` and the best epochs by validation image-to-text R@1, R@5, R@10; only trainable tensors are saved |

## Manifest

One row per CT study:

| column | meaning |
|---|---|
| `object_id` | cube file name under `npz_root`, without `.npz` |
| `rid` | patient id; train and validation must be patient-disjoint (checked) |
| `split` | `train` or `val` |
| `npz_root` | directory of the cube |
| `text` | the report text, here the section-structured findings described in `text/README.md` |
