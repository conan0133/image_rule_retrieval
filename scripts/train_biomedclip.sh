#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON_BIN:-/data/zhaoly/anaconda3/envs/biomedclip/bin/python}" -m training.train --model biomedclip "$@"
