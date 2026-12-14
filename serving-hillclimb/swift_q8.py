"""Re-encode only the Swift attention matrices in a private APFS copy of stock Q8."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

from swift_weights import require, REV
from reasoning_weights import MIXES, REASONING, reasoning_adapter

models = Path.home() / "models"
sys.path.insert(0, str(models / "rt/llama-src/gguf-py"))
import gguf

base = models / "Qwen4-35B-A3B"
swift = models / "Swift-Qwen4-35B-A3B-verified"
stock = models / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"
swift_file = models / "Swift-Qwen4-35B-A3B-GGUF-local/Swift-Qwen4-35B-A3B-Q8_0.gguf"
index = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
manifest = json.loads((swift / "swift-verified.json").read_text())
require(manifest["revision"] == REV, "Unexpected Swift revision")
changed = set(manifest["changed"])
require(len(changed) == 130, "Incomplete Swift manifest")
seen = set()
perm = np.arange(4096).reshape(16, 2, 128).transpose(1, 0, 2).reshape(-1)


def tensor(folder, layer, suffix):
    key = f"model.language_model.layers.{layer}.{suffix}.weight"
    require(key in changed, key)
    seen.add(key)
    with (folder / index[key]).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        record = json.loads(f.read(n))[key]
        require(record["dtype"] == "BF16", key)
        a, b = record["data_offsets"]
        f.seek(n + 8 + a)
        x = np.frombuffer(f.read(b - a), dtype="<u2").reshape(record["shape"])
        return (x.astype("<u4") << 16).view("<f4")


def matrices(folder, i, adapter=None, strength=1.0):
    def get(key):
        w = tensor(folder, i, key)
        if adapter is None:
            return w
        a, b = adapter[f"model.language_model.layers.{i}.{key}.weight"]
        require(a.shape[1] == w.shape[1] and b.shape == (w.shape[0], a.shape[0]), key)
        # The saved B matrix includes the scale. Round once to BF16, ties to even.
        w += strength * (b @ a)
        require(np.isfinite(w).all(), key)
        u = w.view("<u4")
        u += 0x7fff + ((u >> 16) & 1)
        u &= 0xffff0000
        return w
    if i % 4 == 3:
        for proj in ("k", "q", "v", "o"):
            name = "output" if proj == "o" else proj
            yield f"attn_{name}", get(f"self_attn.{proj}_proj")
    else:
        qkv = get("linear_attn.in_proj_qkv")
        z = get("linear_attn.in_proj_z")
        yield "attn_qkv_gate", np.concatenate([qkv[:4096], qkv[4096:][perm], z[perm]])
        yield "ssm_out", get("linear_attn.out_proj")[:, perm]


def output(name, strength=1.0):
    if not name:
        return swift_file
    if strength == 0.5:
        name += "-half"
    return models / "swift-runs" / name / f"Swift-{name}-Q8_0.gguf"


def main(name=None, strength=1.0):
    target = output(name, strength)
    adapter = reasoning_adapter(name, changed) if name else None
    source = swift_file if name else stock
    reference = swift if name else base
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(".partial")
    require(not any(p.exists() or p.is_symlink() for p in (target, tmp, target.with_suffix(".json"))),
            "Swift output already exists")
    subprocess.run(["cp", "-c", source, tmp], check=True)
    refs = {t.name: t for t in gguf.GGUFReader(source).tensors}
    hashes = {}
    with tmp.open("r+b") as out:
        for layer in range(40):
            for (part, old), (other, new) in zip(matrices(reference, layer), matrices(swift, layer, adapter, strength), strict=True):
                key = f"blk.{layer}.{part}.weight"
                t = refs[key]
                require(part == other and t.tensor_type == gguf.GGMLQuantizationType.Q8_0, key)
                require(tuple(t.shape[::-1]) == old.shape == new.shape, key)
                check = gguf.quantize(old, t.tensor_type).tobytes()
                require(check == t.data.tobytes(), key)
                data = gguf.quantize(new, t.tensor_type).tobytes()
                require(len(data) == t.n_bytes and data != check, key)
                out.seek(int(t.data_offset))
                out.write(data)
                hashes[key] = hashlib.sha256(data).hexdigest()
            print("verified layer", layer, flush=True)
    require(seen == changed and len(hashes) == 100, "Incomplete conversion")
    with tmp.open("rb") as f:
        for k, expected in hashes.items():
            f.seek(int(refs[k].data_offset))
            require(hashlib.sha256(f.read(int(refs[k].n_bytes))).hexdigest() == expected, k)
    tmp.rename(target)
    target.with_suffix(".json").write_text(json.dumps(hashes, indent=2))


def verify(name=None, strength=1.0):
    target = output(name, strength)
    hashes = json.loads(target.with_suffix(".json").read_text())
    reader = gguf.GGUFReader(target)
    matched = {t.name for t in reader.tensors if t.name in hashes
               and hashlib.sha256(t.data.tobytes()).hexdigest() == hashes[t.name]}
    require(matched == hashes.keys() and len(matched) == 100, "Swift Q8 matrix mismatch")
    print("Verified 100 changed matrices against local conversion hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reasoning", choices=(*REASONING, *MIXES))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--strength", type=float, choices=(0.5, 1.0), default=1.0)
    args = parser.parse_args()
    if args.strength != 1 and not args.reasoning:
        parser.error("--strength requires an adapter")
    if args.verify:
        verify(args.reasoning, args.strength)
    else:
        main(args.reasoning, args.strength)
