"""Merge a heretic LoRA adapter into the BF16 Qwen4 safetensors, one shard at a time.

Usage: python -I merge_lora.py <adapter_dir> <base_model_dir> <out_dir>
Writes merged shards plus copies of every non-shard file. Peak memory is one shard.
The result is a normal HF folder that convert_hf_to_gguf.py can read.
Formula (PEFT, alpha == r so scale 1): W' = W + B @ A, computed in float32, stored as BF16.
The archived build changed 170 tensors. Use a fresh output directory.
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

adapter_dir, base_dir, out_dir = (Path(p) for p in sys.argv[1:4])
out_dir.mkdir(parents=True, exist_ok=False)

cfg = json.load(open(adapter_dir / "adapter_config.json"))
scale = cfg["lora_alpha"] / cfg["r"]
assert not cfg.get("use_rslora") and not cfg.get("use_dora"), "unsupported adapter type"
lora = load_file(adapter_dir / "adapter_model.safetensors")

deltas = {}
for k in lora:
    if ".lora_A." in k:
        mod = k.split(".lora_A.")[0].removeprefix("base_model.model.")
        deltas[mod + ".weight"] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])
print(f"{len(deltas)} modules to merge, scale {scale}")

index = json.load(open(base_dir / "model.safetensors.index.json"))
done = set()
for shard in sorted(set(index["weight_map"].values())):
    tensors = {}
    with safe_open(base_dir / shard, framework="pt", device="cpu") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in deltas:
                A, B = deltas[k]
                t = (t.float() + scale * (B.float() @ A.float())).to(t.dtype)
                done.add(k)
            tensors[k] = t
    save_file(tensors, out_dir / shard, metadata=meta or {"format": "pt"})
    print("wrote", shard, flush=True)
assert done == set(deltas), f"adapter modules not found in base: {set(deltas) - done}"

for p in base_dir.iterdir():
    if p.suffix != ".safetensors" and p.is_file():
        shutil.copy2(p, out_dir / p.name)
    elif p.is_dir() and p.name == "tokenizer-compat":
        shutil.copytree(p, out_dir / p.name, dirs_exist_ok=True)
print("merged:", len(done), "tensors changed")
