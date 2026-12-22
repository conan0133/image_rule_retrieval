#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?Specify internal or external}"; shift
if [[ "$MODE" == internal ]]; then
 exec "${PYTHON_BIN:-/data/zhaoly/anaconda3/envs/biomedclip/bin/python}" -m evaluation.evaluate_retrieval "$@"
elif [[ "$MODE" == external ]]; then
 exec "${PYTHON_BIN:-/data/zhaoly/anaconda3/envs/biomedclip/bin/python}" -m evaluation.evaluate_external "$@"
else
 echo 'Expected internal or external' >&2; exit 2
fi
