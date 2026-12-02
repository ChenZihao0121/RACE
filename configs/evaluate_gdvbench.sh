#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_NAME="${MODEL_NAME:-deepseek-v3.2}"
VLM_MODEL_NAME="${VLM_MODEL_NAME:-qwen3-vl-plus}"
CONTENT_BASE_DIR="${CONTENT_BASE_DIR:-${ROOT}/GDVbench/documents/content}"
IMG_DIR="${IMG_DIR:-${ROOT}/GDVbench/documents/img}"
OUTPUT="${OUTPUT:-${ROOT}/results/gdvbench_test.json}"

command=(
  "${PYTHON_BIN}" -u -m race.benchmark
  --dataset test
  --task experimental_evidence
  --mode agent
  --model_type api
  --model_name "${MODEL_NAME}"
  --vlm_model "${VLM_MODEL_NAME}"
  --max_turns 20
  --batch_size "${BATCH_SIZE:-20}"
  --no_llm_judge
  --content_base_dir "${CONTENT_BASE_DIR}"
  --img_dir "${IMG_DIR}"
  --output "${OUTPUT}"
)

if [[ -n "${PLAYBOOK_PATH:-}" ]]; then
  command+=(--playbook "${PLAYBOOK_PATH}")
fi

"${command[@]}" "$@"
