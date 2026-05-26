#!/bin/bash
# Single-sequence overfit debug training (uses diffuman4d conda env)
# Usage: bash scripts/train_debug.sh [--ckpt <ckpt_path>]

set -e
cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"
export PYTHONPATH="${REPO_ROOT}/src:/mnt/d/yunfei/LHM:${PYTHONPATH}"

conda run -n diffuman4d python -m src.giga.engine.train \
    --config configs/d_lhm_debug.yaml \
    "$@"
