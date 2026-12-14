#!/bin/bash
# Convert one tensor at a time. Never overwrite an earlier checkpoint.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
base="${BASE:-$HOME/models/Qwen4-35B-A3B}"
src="${LLAMA_SRC:-$HOME/models/rt/llama-src}"
dest="${OUT_DIR:-$HOME/models/Qwen4-35B-A3B-r4-expo40-ls30-GGUF}"
name=Qwen4-35B-A3B-r4-expo40-ls30-Q8_0.gguf
py="$(command -v python3)"
converter="$root/heretic/r6/convert_inline.py"
[[ $# -le 1 ]] || { echo "Usage: $0 [--check-adapter]" >&2; exit 2; }
case "$*" in
  "") ;;
  --check-adapter) converter="$root/scripts/check-conversion.py" ;;
  *) echo "Usage: $0 [--check-adapter]" >&2; exit 2 ;;
esac
[[ "$src" == /* && "$base" == /* && "$dest" == /* ]] || { echo "Use absolute paths" >&2; exit 1; }
[[ "$(git -C "$src" rev-parse HEAD)" == 9b2d8001a3c9a1451e5de7cc480833801b8f4b82 ]] || { echo "Wrong llama.cpp revision" >&2; exit 1; }
[[ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ]] || { echo "Use an unmodified converter" >&2; exit 1; }
[[ "$converter" == "$root/scripts/check-conversion.py" || ! -e "$dest/$name" ]] || { echo "Output exists" >&2; exit 1; }
"$py" "$root/scripts/verify_model.py" --base "$base"
mkdir -p "$dest" "$HOME/models/rt"
tmp="$(mktemp -d "$dest/.build.XXXXXX")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 HF_HUB_OFFLINE=1
unset PYTHONOPTIMIZE NO_LOCAL_GGUF
cd "$src"
"$root/bin/gpu-lock" --try "$py" "$converter" "$root/adapter" "$base" --outtype q8_0 --metadata "$root/adapter/gguf-metadata.json" --outfile "$tmp/$name"
test -s "$tmp/$name"
if [[ "$converter" == "$root/scripts/check-conversion.py" ]]; then
  unlink "$tmp/$name"
  rmdir "$tmp"
  exit 0
fi
ln "$tmp/$name" "$dest/$name"
unlink "$tmp/$name"
rmdir "$tmp"
printf '%s  %s\n' 3d93b0fd7feba27c543064a0a880e0409b8aff480983646a83d0496408563a16 "$dest/$name" | shasum -a 256 -c -
