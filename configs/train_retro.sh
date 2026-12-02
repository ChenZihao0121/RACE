#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

: "${RETRO_R1_ROOT:?Set RETRO_R1_ROOT to the prepared Retro-R1 repository.}"
: "${RETRO_R1_DATA_ROOT:?Set RETRO_R1_DATA_ROOT to the Retro-R1 data/model assets.}"
export RETRO_R1_ROOT RETRO_R1_DATA_ROOT

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-deepseek-v3.2}"
REFLECTOR_MODEL="${REFLECTOR_MODEL:-${MODEL_NAME}}"
CURATOR_MODEL="${CURATOR_MODEL:-${MODEL_NAME}}"
RETRO_TRAIN_DATA="${RETRO_TRAIN_DATA:-${ROOT}/data/retro/train.jsonl}"
RETRO_VAL_DATA="${RETRO_VAL_DATA:-${ROOT}/data/retro/validation.jsonl}"
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/retro}"
WANDB_ARGS=(--no-wandb)
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS=(--wandb_project "${WANDB_PROJECT}")
  if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
    WANDB_ARGS+=(--wandb_run_name "${WANDB_RUN_NAME}")
  fi
fi

"${PYTHON_BIN}" -u -m race.train \
  --task retro \
  --model_name "${MODEL_NAME}" \
  --vlm_model_name none \
  --reflector_model "${REFLECTOR_MODEL}" \
  --curator_model "${CURATOR_MODEL}" \
  --train_csv "${RETRO_TRAIN_DATA}" \
  --val_csv "${RETRO_VAL_DATA}" \
  --num_epochs 1 \
  --num_candidates 4 \
  --seed_temperature 0.0 \
  --branch_temperature 1.0 \
  --ucb_exploration 0.2 \
  --max_turns 30 \
  --max_retry 3 \
  --branch_rate 0.5 \
  --branch_prob_cap 0.8 \
  --eval_steps 10 \
  --val_batch_size 5 \
  --save_dir "${SAVE_DIR}" \
  "${WANDB_ARGS[@]}" \
  --no-init-val \
  --no-verbose \
  "$@"
