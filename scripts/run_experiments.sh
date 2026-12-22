#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-/data/zhaoly/anaconda3/envs/biomedclip/bin/python}"
# No long-training default. Full training requires an explicit --full argument.
MODE="${1:---smoke}"
if [[ "$MODE" != --smoke && "$MODE" != --full ]]; then echo 'Use --smoke or --full' >&2; exit 2; fi
for model in eyeclip biomedclip; do
 for experiment in E1 E2; do
  if [[ "$MODE" == --smoke ]]; then
   "$PYTHON_BIN" -m training.train --model "$model" --experiment "$experiment" --smoke --steps 8
  else
   "$PYTHON_BIN" -m training.train --model "$model" --experiment "$experiment"
  fi
 done
done
"$PYTHON_BIN" -m scripts.summarize
