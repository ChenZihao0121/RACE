#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-deepseek-v3.2}"
SEARCH_URL="${SEARCHQA_RETRIEVAL_URL:-http://127.0.0.1:8000/retrieve}"
SEARCHQA_TEST_DATA="${SEARCHQA_TEST_DATA:-${ROOT}/data/papersearchqa/test.json}"
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/searchqa_test}"

command=(
  "${PYTHON_BIN}" -u -m race.test
  --task papersearchqa
  --test_data "${SEARCHQA_TEST_DATA}"
  --model_name "${MODEL_NAME}"
  --vlm_model_name none
  --papersearchqa_search_url "${SEARCH_URL}"
  --papersearchqa_search_topk 3
  --max_turns 10
  --batch_size "${BATCH_SIZE:-20}"
  --sample_seed 42
  --save_dir "${SAVE_DIR}"
  --no-verbose
)

if [[ -n "${PLAYBOOK_PATH:-}" ]]; then
  command+=(--playbook_path "${PLAYBOOK_PATH}")
fi

"${command[@]}" "$@"
