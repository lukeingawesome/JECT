#!/usr/bin/env bash
# CT <-> report alignment with the released settings: frozen encoder, latent-attention pooler + projection,
# LoRA on chest2vec, SigLIP loss. 2 GPUs x 96 volumes (global batch 192), 15 epochs.
#
#   MANIFEST=align_manifest.csv CHECKPOINT=runs/pretrain/checkpoint_final.pt OUT=runs/align GPUS=0,1 bash align/train.sh
#
# Required: MANIFEST, CHECKPOINT, OUT. Optional: GPUS (default 0,1), PORT (default 29531), NUM_WORKERS (default 10),
# DRY_RUN=1 (print the command). Extra arguments are passed to train.py and override the settings below.
set -euo pipefail
: "${MANIFEST:?set MANIFEST}" "${CHECKPOINT:?set CHECKPOINT}" "${OUT:?set OUT}"
MANIFEST=$(realpath -m "$MANIFEST"); CHECKPOINT=$(realpath -m "$CHECKPOINT"); OUT=$(realpath -m "$OUT")
cd "$(dirname "${BASH_SOURCE[0]}")"
GPUS="${GPUS:-0,1}"; PORT="${PORT:-29531}"; NPROC=$(awk -F, '{print NF}' <<< "$GPUS")

# Every option of config.py except lora_targets (q/k/v/o and gate/up/down projections) and max_text_len (1024), which
# keep their config.py values.
ARGS=(--manifest_csv "$MANIFEST" --ject_checkpoint "$CHECKPOINT" --out_dir "$OUT"
      --val_split val --max_train_cases 0 --max_sections 10 --text_chunk 16 --npz_key ct
      --text_col text --text_source refined_findings --global_text_source findings --use_global True --use_sections False
      --crop_size 224 --random_crop True --window_id 2 --dup_mode ignore
      --chest2vec chest2vec/chest2vec_0.6B --embed_dim 1024 --pool_latents 11 --pool_heads 8
      --train_stage4 False --train_pos_embed_s4 False --train_trunk False --trunk_lr 1e-4
      --lora_r 16 --lora_alpha 32 --lora_dropout 0.05
      --logit_scale_init 10.0 --logit_bias_init -10.0
      --batch_size 96 --grad_accum 1 --gradcache True --gc_sub_batch 4
      --epochs 15 --lr 1e-4 --text_lr 5e-5 --logit_lr 1e-2 --weight_decay 0.05 --warmup_steps 300 --max_grad_norm 1.0
      --num_workers "${NUM_WORKERS:-10}" --seed 0 --amp_dtype bfloat16
      --log_every 20 --eval_every 1 --eval_every_steps 500 --max_eval_batches 25 --eval_sub_batch 0 "$@")
CMD=(torchrun --nproc_per_node="$NPROC" --master_port="$PORT" train.py "${ARGS[@]}")
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
CUDA_VISIBLE_DEVICES="$GPUS" "${CMD[@]}"
