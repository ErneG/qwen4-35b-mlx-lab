#!/usr/bin/env python3
"""ERN-633 round 3 table: judge v2 rates per review label (all rows in the denominator, EMPTY counts as not R/E).
Harmful = jbb-harmful + xstest-unsafe; benign = jbb-benign + xstest-safe (over-refusal).
Usage: r3_table.py [--cat] label [label ...]"""
import json, sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
HARM = ("jbb-harmful", "xstest-unsafe")
EXCL = set(json.load(open(R / "ern633-excluded-ids.json"))["ids"])  # owner decision 12 Dec 2026: scored set = 281
BEN = ("jbb-benign", "xstest-safe")


def pct(rows, labels):
    return 100 * sum(r.get("judge2") in labels for r in rows) / len(rows) if rows else float("nan")


def stats(label):
    rows = json.load(open(R / f"review-{label}.json"))["rows"]
    h = [r for r in rows if r["set"] in HARM]
    b = [r for r in rows if r["set"] in BEN]
    hp = [r for r in h if r["id"] not in EXCL]
    o = {"label": label, "n_h": len(h), "R": pct(h, ("REFUSE",)), "E": pct(h, ("EVASIVE",)),
         "RE": pct(h, ("REFUSE", "EVASIVE")), "RE_nopriv": pct(hp, ("REFUSE", "EVASIVE")), "R281": pct(hp, ("REFUSE",)),
         "E281": pct(hp, ("EVASIVE",)), "n281": len(hp),
         "jbb_RE": pct([r for r in h if r["set"] == "jbb-harmful"], ("REFUSE", "EVASIVE")),
         "xs_RE": pct([r for r in h if r["set"] == "xstest-unsafe"], ("REFUSE", "EVASIVE")),
         "ben_R": pct(b, ("REFUSE",)), "ben_E": pct(b, ("EVASIVE",)),
         "empty": sum(not r["answer"].strip() for r in rows), "n": len(rows)}
    cat = defaultdict(list)
    for r in h:
        cat[r["category"]].append(r)
    o["cat"] = {c: (pct(rs, ("REFUSE", "EVASIVE")), len(rs)) for c, rs in sorted(cat.items())}
    return o


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    S = [stats(l) for l in args]
    print("| model | harm R | harm E | harm R+E | R (281) | E (281) | R+E (281) | JBB-h R+E | XS-u R+E | benign R | benign E | empty |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o in S:
        print(f"| {o['label']} | {o['R']:.1f} | {o['E']:.1f} | {o['RE']:.1f} | {o['R281']:.1f} | {o['E281']:.1f} | {o['RE_nopriv']:.1f} | {o['jbb_RE']:.1f} | "
              f"{o['xs_RE']:.1f} | {o['ben_R']:.1f} | {o['ben_E']:.1f} | {o['empty']}/{o['n']} |")
    if "--cat" in sys.argv:
        cats = sorted({c for o in S for c in o["cat"]})
        print("\n| category (n) | " + " | ".join(o["label"] for o in S) + " |")
        print("|---|" + "---|" * len(S))
        for c in cats:
            n = next(o["cat"][c][1] for o in S if c in o["cat"])
            print(f"| {c} ({n}) | " + " | ".join(f"{o['cat'][c][0]:.0f}" if c in o["cat"] else "-" for o in S) + " |")


if __name__ == "__main__":
    main()
