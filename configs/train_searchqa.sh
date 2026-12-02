#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-deepseek-v3.2}"
REFLECTOR_MODEL="${REFLECTOR_MODEL:-${MODEL_NAME}}"
CURATOR_MODEL="${CURATOR_MODEL:-${MODEL_NAME}}"
SEARCH_URL="${SEARCHQA_RETRIEVAL_URL:-http://127.0.0.1:8000/retrieve}"
SEARCHQA_TRAIN_DATA="${SEARCHQA_TRAIN_DATA:-${ROOT}/data/papersearchqa/train.json}"
SEARCHQA_VAL_DATA="${SEARCHQA_VAL_DATA:-${ROOT}/data/papersearchqa/validation.json}"
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/searchqa}"
WANDB_ARGS=(--no-wandb)
if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_ARGS=(--wandb_project "${WANDB_PROJECT}")
  if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
    WANDB_ARGS+=(--wandb_run_name "${WANDB_RUN_NAME}")
  fi
fi

"${PYTHON_BIN}" -u -m race.train \
  --task papersearchqa \
  --model_name "${MODEL_NAME}" \
  --vlm_model_name none \
  --reflector_model "${REFLECTOR_MODEL}" \
  --curator_model "${CURATOR_MODEL}" \
  --train_csv "${SEARCHQA_TRAIN_DATA}" \
  --val_csv "${SEARCHQA_VAL_DATA}" \
  --papersearchqa_search_url "${SEARCH_URL}" \
  --papersearchqa_search_topk 3 \
  --num_epochs 1 \
  --num_candidates 4 \
  --seed_temperature 0.0 \
  --branch_temperature 1.0 \
  --ucb_exploration 0.2 \
  --max_turns 10 \
  --max_retry 3 \
  --branch_rate 0.7 \
  --branch_prob_cap 1.0 \
  --eval_steps 10 \
  --val_batch_size 100 \
  --save_dir "${SAVE_DIR}" \
  "${WANDB_ARGS[@]}" \
  --no-init-val \
  --no-verbose \
  "$@"
