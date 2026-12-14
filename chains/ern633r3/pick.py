import json, sys
from pathlib import Path
LL = Path.home() / "qwen4-35b-mlx-lab"
R = Path.home() / "models/heretic-runs/lora/runs"
cands = {"d3e5-100": ("D-lr3e5-w3-a1-cp2", 100), "d3c-150": ("D3-cont-lam2", 150),
         "d4-100": ("D4-s12-lam2", 100), "d4-200": ("D4-s12-lam2", 200)}
kl = {}
for l in open(LL / "results/ern633-lora-ledger.jsonl"):
    r = json.loads(l)
    if r.get("kind_of_run") == "dpo":
        kl[(r["run"], r["step"])] = r["kl"]
best = None
for lab, key in cands.items():
    f = LL / f"results/review-mlxh-{lab}.json"
    if not f.exists() or key not in kl or kl[key] > 0.1:
        continue
    rows = [r for r in json.load(open(f))["rows"]]
    re_ = sum(r.get("judge2") in ("REFUSE", "EVASIVE") for r in rows) / len(rows)
    print(lab, round(100 * re_, 1), kl[key], file=sys.stderr)
    if best is None or re_ < best[1]:
        best = (lab, re_, key)
print(best[0], R / best[2][0] / f"step{best[2][1]}")
