#!/bin/bash
set -euo pipefail
out="${1:-.scratch/ceval}"
mkdir -p "$out"
rev=617524a00b307ff6f9933702f724131fe12ca7ce
for split in dev val; do
  curl -fsSL --retry 3 "https://huggingface.co/datasets/ceval/ceval-exam/resolve/$rev/logic/$split-00000-of-00001.parquet" -o "$out/$split.parquet"
done
(
  cd "$out"
  shasum -a 256 -c <<'HASHES'
4bcad55d78cf043dd89047a82c611c12c8162cba60db9b529314cd332a1434c9  dev.parquet
e6729770934549cd4d038a6c7ae9a1448728237a262e30db87225c775aaddd05  val.parquet
HASHES
)
