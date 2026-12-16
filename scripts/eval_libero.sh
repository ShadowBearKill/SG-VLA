#!/usr/bin/env bash
# Multi-GPU dynamic micro-batching evaluation for SG-VLA on LIBERO and LIBERO-Plus.
#
# Usage:
#   bash scripts/eval_libero.sh libero-plus path/to/policy_step_025000.pt outputs/eval_plus
#   bash scripts/eval_libero.sh libero      path/to/policy_step_030000.pt outputs/eval_libero
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <libero|libero-plus> <checkpoint_path> <output_dir> [extra args...]" >&2
  exit 1
fi

BACKEND="$1"
CKPT="$2"
OUT_DIR="$3"
shift 3

GPU_IDS="${GPU_IDS:-0,1,2,3}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-12}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
BATCH_WAIT_MS="${BATCH_WAIT_MS:-5.0}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export TOKENIZERS_PARALLELISM=false

python -m sg_vla.eval.evaluate \
  --backend "${BACKEND}" \
  --ckpt "${CKPT}" \
  --out-dir "${OUT_DIR}" \
  --gpu-ids "${GPU_IDS}" \
  --max-tasks-per-gpu "${MAX_TASKS_PER_GPU}" \
  --max-batch-size "${MAX_BATCH_SIZE}" \
  --batch-wait-ms "${BATCH_WAIT_MS}" \
  --schedule-order lpt \
  --save-video-mode none \
  "$@"
