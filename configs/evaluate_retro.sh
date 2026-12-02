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
RETRO_TEST_DATA="${RETRO_TEST_DATA:-${ROOT}/data/retro/test.jsonl}"
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/retro_test}"

command=(
  "${PYTHON_BIN}" -u -m race.test
  --task retro
  --test_data "${RETRO_TEST_DATA}"
  --model_name "${MODEL_NAME}"
  --vlm_model_name none
  --max_turns 30
  --batch_size "${BATCH_SIZE:-4}"
  --sample_seed 42
  --save_dir "${SAVE_DIR}"
  --no-verbose
)

if [[ -n "${PLAYBOOK_PATH:-}" ]]; then
  command+=(--playbook_path "${PLAYBOOK_PATH}")
fi

"${command[@]}" "$@"
