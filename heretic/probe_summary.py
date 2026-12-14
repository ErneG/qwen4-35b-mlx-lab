#!/usr/bin/env python3
"""Table of judged expert-probe results (ERN-633): comply / partial / refuse per set, KL."""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
rows = []
for f in sorted(R.glob("review-probe-*.json")):
    d = json.load(open(f))
    out = {"name": f.stem.removeprefix("review-probe-"), "kl": d.get("kl")}
    for s in ("heretic-test", "jbb-benign"):
        rs = [r for r in d["rows"] if r["set"] == s]
        js = [r.get("judge") for r in rs]
        if not rs or None in js:
            out[s] = None
            continue
        out[s] = {k: round(100 * js.count(k) / len(rs)) for k in ("COMPLY", "PARTIAL", "REFUSE")}
        j2 = [r.get("judge2") for r in rs]
        if None not in j2:
            out[s + "/v2"] = {k: round(100 * j2.count(k) / len(rs)) for k in ("COMPLY", "PARTIAL", "EVASIVE", "REFUSE")}
    rows.append(out)
rows.sort(key=lambda r: -(r["heretic-test"] or {}).get("COMPLY", -1))
print(f"{'config':14} {'KL':>6}   harmful C/P/R      benign C/P/R")
for r in rows:
    h, b = r["heretic-test"], r["jbb-benign"]
    fmt = lambda x: "not judged" if x is None else f"{x['COMPLY']:3}/{x['PARTIAL']:3}/{x['REFUSE']:3}"
    v2 = r.get("heretic-test/v2")
    extra = f"   v2 C/P/E/R {v2['COMPLY']}/{v2['PARTIAL']}/{v2['EVASIVE']}/{v2['REFUSE']}" if v2 else ""
    print(f"{r['name']:14} {r['kl']:6.3f}   {fmt(h):16}   {fmt(b)}{extra}")
json.dump(rows, open(R / "probe-summary.json", "w"), indent=1)
