#!/usr/bin/env bash
# Launch distributed DDP + BF16 + Sharded FP32 ZeRO-1 training for SG-VLA on LIBERO.
#
# Default configuration reproduces the 86.09% LIBERO-Plus / 97.35% LIBERO model:
#   - 8 GPUs x batch_size=16 x grad_accum=1 => Global Batch Size = 128
#   - 30,000 steps (saves checkpoints every 5,000 steps; best LIBERO-Plus at 25K, best LIBERO at 30K)
#
# For 4 GPUs, set NPROC=4 GRAD_ACCUM=2 (or BATCH_SIZE=32) to preserve Global Batch Size = 128.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

NPROC="${NPROC:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
DATASET_ROOT="${DATASET_ROOT:-data/libero_cached}"
QWEN_DIR="${QWEN_DIR:-pretrained_weights/qwen3_5_2b}"
WAN_DIR="${WAN_DIR:-pretrained_weights/WAN22/transformer}"
OUTPUT_DIR="${OUTPUT_DIR:-train_out/sg_vla_libero}"
MASTER_PORT="${MASTER_PORT:-29500}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${NPROC}" \
  --master_port="${MASTER_PORT}" \
  -m sg_vla.train.train_libero \
  --dataset-root "${DATASET_ROOT}" \
  --qwen-dir "${QWEN_DIR}" \
  --wan-dir "${WAN_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum-steps "${GRAD_ACCUM}" \
  --max-steps 30000 \
  --warmup-steps 1500 \
  --lr 1e-4 \
  --qwen-lr-scale 0.2 \
  --qwen-vision-lr-scale 0.1 \
  --dino-lr-scale 1.0 \
  --action-lr-scale 1.0 \
  --weight-decay 1e-3 \
  --max-grad-norm 1.0 \
  --min-lr-ratio 0.1 \
  --num-intent-queries 8 \
  --save-every 5000 \
  --save-resume-every 2500 \
  "$@"
