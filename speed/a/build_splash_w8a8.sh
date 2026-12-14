#!/bin/bash
# Build the two changed upstream objects and link them with the matching stock objects.
set -euo pipefail

usage() {
    echo "Usage: $0 PATCHED_SPLASH STOCK_BUILD OUTPUT_DIR" >&2
    exit 2
}
[ "$#" -eq 3 ] || usage
src=$(cd "$1" && pwd)
stock=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)
cd "$src"

xcrun metal -std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4 \
    -c runtime/metal/kernels/shared/moe_int8.metal -o "$out/moe_int8.air"
python3 - "$stock" "$out" <<'PY'
import subprocess
import sys
from pathlib import Path
stock, out = map(Path, sys.argv[1:])
airs = sorted((stock / 'metal').glob('*/*.air'))
old = stock / 'metal/shared/moe_int8.air'
if old not in airs:
    raise SystemExit('Missing stock MoE object')
airs[airs.index(old)] = out / 'moe_int8.air'
subprocess.run(['xcrun', 'metallib', *airs, '-o', out / 'splash.metallib'], check=True)
PY
common=(-std=c++20 -O3 -Wall -Wextra -Werror -Iruntime -mmacosx-version-min=26.4)
xcrun clang++ "${common[@]}" -c runtime/ops/KernelSelection.cpp -o "$out/KernelSelection.o"
cp "$stock/engine/libsplash.a" "$out/libsplash.a"
xcrun ar -r "$out/libsplash.a" "$out/KernelSelection.o"
xcrun ranlib "$out/libsplash.a"
frameworks=(-framework Foundation -framework Metal -framework IOKit -framework IOSurface)
xcrun clang++ "${common[@]}" -I. -fobjc-arc dev/benchmarks/gguf_moe_benchmark.mm \
    "$out/libsplash.a" "${frameworks[@]}" -o "$out/gguf-moe-benchmark"
for mode in stock w8a8; do
    library="$stock/engine/libsplash.a"
    [ "$mode" = stock ] || library="$out/libsplash.a"
    xcrun clang++ "${common[@]}" -O2 -Idev -fobjc-arc dev/benchmarks/decode_profile.mm \
        "$stock/engine/metal/MetalBackendInstrumented.o" "$stock/engine/model/RuntimeInstrumented.o" \
        "$library" "${frameworks[@]}" -o "$out/prefill-$mode"
done
