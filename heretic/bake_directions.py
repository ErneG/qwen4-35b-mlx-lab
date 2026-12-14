#!/usr/bin/env python3
"""Bake a per-layer refusal-direction ablation into the BF16 Qwen4 weights (ERN-633).

Same edit as expert_probe.py "@writers" configs: for every writer into the residual stream
in layers [start, end) -- linear_attn.out_proj, self_attn.o_proj, shared_expert.down_proj and
the fused routed experts.down_proj [E, H, I] -- remove the layer's directions R ([k, H], orthonormal rows):
    W <- W - w * R^T (R W)            (output side; for experts per expert e)
Computed in float32, stored as BF16. Other tensors are copied unchanged. Peak memory is one shard.

Directions: probe-state.pt from expert_probe.py. --source think|resid|evade, or several joined by "+"
(for example think+evade; orthonormalized per layer), --tag base|t4.
Layer l uses hidden_states[l + 1] (the layer output), as in the probe.

Usage: python -I bake_directions.py <base_dir> <out_dir> [--source think --tag base --w 1.0 --start 8 --end 40]
Then: python ~/models/rt/llama-src/convert_hf_to_gguf.py <out_dir> --outtype q8_0 --outfile <gguf>
"""
import argparse, json, re, shutil, time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

WRITERS = re.compile(r"^model\.language_model\.layers\.(\d+)\.(linear_attn\.out_proj\.weight|self_attn\.o_proj\.weight|"
                     r"mlp\.shared_expert\.down_proj\.weight|mlp\.experts\.down_proj)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--state", type=Path, default=Path.home() / "models/heretic-runs/probe-state.pt")
    ap.add_argument("--source", default="think", help="think|resid|evade, or several joined by +")
    ap.add_argument("--tag", choices=["base", "t4"], default="base")
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--start", type=int, default=8)
    ap.add_argument("--end", type=int, default=40)
    a = ap.parse_args()

    st = torch.load(a.state)
    pick = {"think": lambda: st["think"][a.tag], "resid": lambda: st[a.tag]["resid"],
            "evade": lambda: st["evade"][a.tag], "evadethink": lambda: st["evadethink"].get(a.tag, st["evadethink"]["t4"])}
    dirs = torch.stack([F.normalize(pick[s]()[1:].float(), dim=-1) for s in a.source.split("+")], 1)  # [L, k, H]
    if dirs.shape[1] > 1:
        dirs = torch.linalg.qr(dirs.mT).Q.mT  # same subspace as expert_probe.directions()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"dirs": dirs, "args": vars(a) | {"base_dir": str(a.base_dir), "out_dir": str(a.out_dir),
                                                  "state": str(a.state)}}, a.out_dir / "ablation-directions.pt")

    index = json.load(open(a.base_dir / "model.safetensors.index.json"))
    edited, t0 = [], time.time()
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(a.base_dir / shard, framework="pt", device="cpu") as f:
            meta = f.metadata()
            for k in f.keys():
                t = f.get_tensor(k)
                m = WRITERS.match(k)
                if m and a.start <= int(m.group(1)) < a.end:
                    R = dirs[int(m.group(1))]  # [k, H]
                    W = t.float()
                    if W.dim() == 3:  # experts.down_proj [E, H, I]
                        W -= a.w * torch.einsum("kh,eki->ehi", R, torch.einsum("kh,ehi->eki", R, W))
                    else:  # [H, in]
                        W -= a.w * R.T @ (R @ W)
                    t = W.to(t.dtype)
                    edited.append(k)
                tensors[k] = t.contiguous()
        save_file(tensors, a.out_dir / shard, metadata=meta)
        print(f"{shard}: {sum(1 for k in tensors if k in edited)} edited ({time.time() - t0:.0f}s)", flush=True)
    for p in a.base_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, a.out_dir / p.name)
        elif p.is_dir():  # e.g. tokenizer-compat/ (merges.txt); the GGUF converter needs it
            shutil.copytree(p, a.out_dir / p.name, dirs_exist_ok=True)
    n_layers = a.end - a.start
    print(f"edited {len(edited)} tensors over layers {a.start}-{a.end - 1} (expected {3 * n_layers + 0} + attn per layer)")
    json.dump(sorted(edited), open(a.out_dir / "ablation-edited.json", "w"), indent=0)


if __name__ == "__main__":
    main()
