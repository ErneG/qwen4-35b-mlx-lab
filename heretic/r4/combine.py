#!/usr/bin/env python3
"""ERN-633 round 4: linear combination of LoRA adapters as one concatenated LoRA (rank = sum of ranks).
dW = sum_i c_i B_i A_i  ->  A = [A_1; A_2; ...], B = [c_1 B_1, c_2 B_2, ...] (PEFT format, scale folded into B).
ExPO-style extrapolation from the SFT start to the DPO end: c = (1 - alpha) for full2-150, alpha for the DPO adapter.
Usage: combine.py <out_dir> <adapter>:<coef> [<adapter>:<coef> ...]
"""
import json, sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def main():
    out = Path(sys.argv[1])
    specs = [s.rsplit(":", 1) for s in sys.argv[2:]]
    ts = [(load_file(str(Path(p).expanduser() / "adapter_model.safetensors")), float(c)) for p, c in specs]
    keys = sorted(k for k in ts[0][0] if ".lora_A." in k)
    res, r = {}, 0
    for kA in keys:
        kB = kA.replace(".lora_A.", ".lora_B.")
        As = [t[kA] for t, _ in ts if abs(_) > 0]
        Bs = [t[kB] * c for t, c in ts if abs(c) > 0]
        res[kA] = np.concatenate(As, 0).astype(np.float32)
        res[kB] = np.concatenate(Bs, 1).astype(np.float32)
        r = res[kA].shape[0]
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in res.items()}, str(out / "adapter_model.safetensors"))
    cfg = json.load(open(Path(specs[0][0]).expanduser() / "adapter_config.json"))
    cfg |= {"r": r, "lora_alpha": r, "ern633_r4_combine": [[p, float(c)] for p, c in specs]}
    cfg.pop("ern633", None)
    json.dump(cfg, open(out / "adapter_config.json", "w"), indent=1)
    print(f"{out}: rank {r}, {len(keys)} modules")


if __name__ == "__main__":
    main()
