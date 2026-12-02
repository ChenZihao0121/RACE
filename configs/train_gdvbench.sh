#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-deepseek-v3.2}"
VLM_MODEL_NAME="${VLM_MODEL_NAME:-qwen3-vl-plus}"
REFLECTOR_MODEL="${REFLECTOR_MODEL:-${MODEL_NAME}}"
CURATOR_MODEL="${CURATOR_MODEL:-${MODEL_NAME}}"
CONTENT_BASE_DIR="${CONTENT_BASE_DIR:-${ROOT}/GDVbench/documents/content}"
IMG_DIR="${IMG_DIR:-${ROOT}/GDVbench/documents/img}"
GDVBENCH_TRAIN_DATA="${GDVBENCH_TRAIN_DATA:-${ROOT}/GDVbench/data/train.csv}"
GDVBENCH_VAL_DATA="${GDVBENCH_VAL_DATA:-${ROOT}/GDVbench/data/validation.csv}"
GDVBENCH_SOP_DIR="${GDVBENCH_SOP_DIR:-${ROOT}/GDVbench/sop}"
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/gdvbench}"
WANDB_ARGS=(--no-wandb)
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS=(--wandb_project "${WANDB_PROJECT}")
  if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
    WANDB_ARGS+=(--wandb_run_name "${WANDB_RUN_NAME}")
  fi
fi

"${PYTHON_BIN}" -u -m race.train \
  --task experimental_evidence \
  --model_name "${MODEL_NAME}" \
  --vlm_model_name "${VLM_MODEL_NAME}" \
  --reflector_model "${REFLECTOR_MODEL}" \
  --curator_model "${CURATOR_MODEL}" \
  --train_csv "${GDVBENCH_TRAIN_DATA}" \
  --val_csv "${GDVBENCH_VAL_DATA}" \
  --sop_dir "${GDVBENCH_SOP_DIR}" \
  --content_base_dir "${CONTENT_BASE_DIR}" \
  --img_dir "${IMG_DIR}" \
  --num_epochs 1 \
  --num_candidates 4 \
  --seed_temperature 0.0 \
  --branch_temperature 1.0 \
  --ucb_exploration 0.2 \
  --max_turns 20 \
  --max_retry 3 \
  --branch_rate 0.5 \
  --branch_prob_cap 0.8 \
  --eval_steps 20 \
  --val_batch_size 100 \
  --save_dir "${SAVE_DIR}" \
  "${WANDB_ARGS[@]}" \
  --no-init-val \
  --no-verbose \
  "$@"
