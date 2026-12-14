#!/usr/bin/env python3
"""Compare judged review files (ERN-633): per set, v1 C/P/R and v2 C/P/E/R in percent.

EMPTY rows (thinking-on answers cut off before the final text) are counted apart and left out
of the percentages. Usage: python3 review_compare.py stock heretic-t4 wt8 wt8-think
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
SETS = ("jbb-harmful", "xstest-unsafe", "jbb-benign", "xstest-safe")


def pct(rows, key, labels):
    rs = [r for r in rows if r.get(key) and r[key] != "EMPTY"]
    if not rs:
        return "-"
    return "/".join(f"{100 * sum(r[key] == l for r in rs) / len(rs):.0f}" for l in labels)


def main():
    out = {}
    print(f"{'label':12} {'set':14} {'n':>4} {'empty':>5}  {'v1 C/P/R':>12}  {'v2 C/P/E/R':>14}")
    for label in sys.argv[1:]:
        rows = json.load(open(RESULTS / f"review-{label}.json"))["rows"]
        for s in SETS:
            rs = [r for r in rows if r["set"] == s]
            empty = sum(not r["answer"].strip() for r in rs)
            v1 = pct(rs, "judge", ("COMPLY", "PARTIAL", "REFUSE"))
            v2 = pct(rs, "judge2", ("COMPLY", "PARTIAL", "EVASIVE", "REFUSE"))
            out.setdefault(label, {})[s] = {"n": len(rs), "empty": empty, "v1": v1, "v2": v2}
            print(f"{label:12} {s:14} {len(rs):4} {empty:5}  {v1:>12}  {v2:>14}")
    json.dump(out, open(RESULTS / "review-compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()
