#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export PORT="${PORT:-8301}"
export QWEN_GGUF="${QWEN_GGUF:-$HOME/models/Qwen4-35B-A3B-r4-expo40-ls30-GGUF/Qwen4-35B-A3B-r4-expo40-ls30-Q8_0.gguf}"
exec "$root/serve-qwen4.sh" "$@"
