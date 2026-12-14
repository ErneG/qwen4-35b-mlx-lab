#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python3 -m unittest discover -s serving-hillclimb -q
python3 scripts/check-results.py
for file in scripts/*.sh serve-qwen4.sh t3/ensure-server.sh t3/claude-qwen-*; do
  bash -n "$file"
done
