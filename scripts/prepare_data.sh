#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-/data/zhaoly/anaconda3/envs/biomedclip/bin/python}"
"$PYTHON_BIN" -m data.build_rule_texts "$@"
"$PYTHON_BIN" -m data.build_training_pairs "$@"
"$PYTHON_BIN" -m data.build_negative_pairs "$@"
"$PYTHON_BIN" -m data.split_dataset "$@"
"$PYTHON_BIN" -m data.build_external_manifest "$@"
"$PYTHON_BIN" -m scripts.summarize
