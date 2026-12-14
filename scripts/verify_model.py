"""Verify the released adapter and optionally match all pairs to the original BF16 tensors."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        verify(0 < n <= 32 * 1024**2, "Unexpected header length")
        return json.loads(f.read(n))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(adapter, base=None):
    for line in (ROOT / "adapter/SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        verify(digest(adapter / name) == expected, f"Wrong checksum for {name}")
    tensors = header(adapter / "adapter_model.safetensors")
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    pairs = {}
    for key in tensors:
        if key.endswith(".lora_A.weight"):
            prefix = key.removesuffix(".lora_A.weight")
            target = prefix.removeprefix("base_model.model.") + ".weight"
            a, b = tensors[key]["shape"], tensors[prefix + ".lora_B.weight"]["shape"]
            verify(len(a)==len(b)==2 and b[1]==a[0]==cfg["r"]==32, target)
            pairs[target] = [b[0], a[1]]
    verify(len(pairs)==170 and len(tensors)==340, "Expected 170 projection pairs")
    if base:
        index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
        headers = {}
        for target, shape in pairs.items():
            shard = index[target]
            if shard not in headers:
                headers[shard] = header(base / shard)
            tensor = headers[shard][target]
            verify(tensor["dtype"]=="BF16" and tensor["shape"]==shape, target)
        verify((base / "tokenizer-compat/merges.txt").is_file(), "Missing tokenizer merges")
        print("All 170 projection names and shapes match the base checkpoint.")
    print("Both checksums and all 340 adapter tensors passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter",type=Path,default=ROOT / "adapter")
    parser.add_argument("--base",type=Path)
    args = parser.parse_args()
    validate(args.adapter,args.base)
