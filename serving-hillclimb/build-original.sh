#!/bin/bash
# Prepare a temporary BF16 text checkpoint for llama.cpp. Keep the official files intact.
set -eu
cd "$(dirname "$0")"
models="$HOME/models"
out="$models/Qwen4-35B-A3B-BF16-local"
mkdir "$out"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
../bin/gpu-lock --try python3 "$models/rt/llama-src/convert_hf_to_gguf.py" \
    "$models/Qwen4-35B-A3B" --outtype bf16 --no-mtp --outfile "$out/build.gguf"
mv "$out/build.gguf" "$out/Qwen4-35B-A3B-BF16.gguf"
