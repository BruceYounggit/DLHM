#!/bin/bash
# Evaluation script
# Usage: bash scripts/eval.sh --ckpt <checkpoint_path>

set -e
cd "$(dirname "$0")/.."

export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

python -m src.giga.engine.eval \
    --config configs/d_lhm_debug.yaml \
    "$@"
