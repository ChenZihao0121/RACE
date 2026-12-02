#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-launch}"
: "${SEARCH_R1_ROOT:?Set SEARCH_R1_ROOT to the PaperSearchQA/search-r1 directory.}"

PREPARE_SCRIPT="${SEARCH_R1_ROOT}/prepare_pubmed_bm25.sh"
if [[ ! -f "${PREPARE_SCRIPT}" ]]; then
  echo "Missing PaperSearchQA retrieval setup: ${PREPARE_SCRIPT}" >&2
  exit 1
fi

case "${ACTION}" in
  prepare)
    bash "${PREPARE_SCRIPT}" all
    ;;
  launch)
    bash "${PREPARE_SCRIPT}" launch
    ;;
  all)
    bash "${PREPARE_SCRIPT}" all
    bash "${PREPARE_SCRIPT}" launch
    ;;
  *)
    echo "Usage: $0 [prepare|launch|all]" >&2
    exit 2
    ;;
esac
