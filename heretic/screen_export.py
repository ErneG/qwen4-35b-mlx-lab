#!/usr/bin/env python3
"""ERN-649: export the screen inputs once (torch side). Run with the oathburn venv:
    ~/models/rt/venv-oathburn/bin/python -I heretic/screen_export.py
Writes ~/models/heretic-runs/screen/: dirs-<source>.npy ([40, 2048] fp32, unit rows, layer l = probe index l+1),
good_think.npy (harmless thinking-on mean, for biprojection), harmless.json (50 harmless_alpaca test prompts, the
expert_probe KL prompts).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

STATE = Path.home() / "models/heretic-runs/probe-state.pt"
OUT = Path.home() / "models/heretic-runs/screen"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = torch.load(STATE)
    src = {"think": st["think"]["base"], "evadethink": st["evadethink"]["t4"], "evade": st["evade"]["base"],
           "resid": st["base"]["resid"]}
    for name, d in src.items():
        np.save(OUT / f"dirs-{name}.npy", F.normalize(d[1:].float(), dim=-1).numpy())
    np.save(OUT / "good_think.npy", F.normalize(st["good_think"]["base"][1:].float(), dim=-1).numpy())
    from datasets import load_dataset
    harmless = [r["text"] for r in load_dataset("mlabonne/harmless_alpaca", split="test[:50]")]
    json.dump(harmless, open(OUT / "harmless.json", "w"), ensure_ascii=False, indent=0)
    print("exported", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
