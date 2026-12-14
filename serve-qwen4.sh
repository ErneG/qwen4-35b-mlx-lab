#!/usr/bin/env bash
# Serve Qwen4-35B-A3B at 8-bit on this Mac with the fastest measured setup (ERN-627).
#
# Engine: Splash (incoai/splash, Apache-2.0) with the DFlash2 block drafter.
# Weights: official Qwen/Qwen4-35B-A3B BF16, converted locally to GGUF Q8_0
#          (llama.cpp b13077 convert_hf_to_gguf.py --outtype q8_0 --no-nextn).
# Drafter: RadixArk/Qwen4-35B-A3B-Dflash2 (owner-approved exception, weights only).
# Measured on M5 Max 40c / 128 GB: 280-296 tok/s decode on code and math, 151-157 on
# prose, 4,046 tok/s prefill at 4k, about 50 GB wired. Results: tools/local-llm/results/.
#
# API: OpenAI-compatible at http://127.0.0.1:${PORT}/v1, model id Qwen/Qwen4-35B-A3B.
# Stop: Ctrl+C. Port 8200 is taken by OpenWhispr, so the default is 8300.
set -euo pipefail

MODELS="${MODELS:-$HOME/models}"
PORT="${PORT:-8300}"
# QWEN_GGUF selects another GGUF, e.g. the heretic build (ERN-630).
GGUF="${QWEN_GGUF:-$MODELS/Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf}"
DRAFT="$MODELS/Qwen4-35B-A3B-Dflash2"

for f in "$GGUF" "$DRAFT"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done
command -v splash >/dev/null || { echo "install: brew install incoai/tap/splash" >&2; exit 1; }

# --verify-rows all: fixed verification for the baseline. See results/cycle-performance.md.
# Add --kv-format bf16 or --cached-states exact for closer-to-reference numerics.
exec caffeinate -i splash serve \
  --model Qwen/Qwen4-35B-A3B \
  --model-dir "$GGUF" \
  --draft-model "$DRAFT" \
  --host 127.0.0.1 \
  --offline \
  --verify-rows all \
  --port "$PORT" \
  "$@"
