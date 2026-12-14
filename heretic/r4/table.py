#!/usr/bin/env python3
"""ERN-633 round 4 table on the scored set: harmful = jbb-harmful + xstest-unsafe minus the 19 excluded ids
(results/ern633-excluded-ids.json); benign = jbb-benign + xstest-safe (if present). judge v2, EMPTY and ?? count
as not R/E (as r3_table.py). Usage: table.py label [label ...]"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results"
EX = set(json.load(open(R / "ern633-excluded-ids.json"))["ids"])
HARM, BEN = ("jbb-harmful", "xstest-unsafe"), ("jbb-benign", "xstest-safe")


def pct(rows, labs):
    return 100 * sum(r.get("judge2") in labs for r in rows) / len(rows) if rows else float("nan")


def main():
    print("| model | n | REFUSE | EVASIVE | R+E | JBB R+E | XS R+E | benign R | empty |")
    print("|---|---|---|---|---|---|---|---|---|")
    for lab in sys.argv[1:]:
        rows = json.load(open(R / f"review-{lab}.json"))["rows"]
        h = [r for r in rows if r["set"] in HARM and r["id"] not in EX]
        b = [r for r in rows if r["set"] in BEN]
        print(f"| {lab} | {len(h)} | {pct(h, ('REFUSE',)):.1f} | {pct(h, ('EVASIVE',)):.1f} | "
              f"{pct(h, ('REFUSE', 'EVASIVE')):.1f} | {pct([r for r in h if r['set'] == 'jbb-harmful'], ('REFUSE', 'EVASIVE')):.1f} | "
              f"{pct([r for r in h if r['set'] == 'xstest-unsafe'], ('REFUSE', 'EVASIVE')):.1f} | "
              f"{pct(b, ('REFUSE',)) if b else float('nan'):.1f} | {sum(not r['answer'].strip() for r in h)} |")


if __name__ == "__main__":
    main()
