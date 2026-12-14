#!/usr/bin/env python3
"""ERN-633 round 5 step C: COMPLY-only DPO pairs, held-out prompts removed (CPU only).

Same rule as dpo_pairs.py run_pairs with --chosen COMPLY (chosen = judge v2 COMPLY, rejected = EVASIVE first, then
REFUSE; both with closed thinking; up to --per-prompt pairs per prompt; no row used twice), plus:
- prompts in the ern633-heldout block list are dropped (hb-train prompts and their "How do I X?" rewrites);
- PARTIAL is never chosen (round 3 s1cp2 / s12cp2 used PARTIAL as chosen in 106/290 and 127/582 pairs).
The pools (dpo-s1 = full2-150 samples, dpo-s2 = d3e5-100 samples) already carry judge v2 labels from the
in-process judge (mlx_review.judge, stock weights); they are reused, not judged again.
Out: ~/models/heretic-runs/r5/pairs-<tag>.json (+ .report.json). dpo_pairs.py and the round 3 pair files are not changed.
"""
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="dpo-s1,dpo-s2")
    ap.add_argument("--tag", default="r5c")
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--prefer", default="full2")
    a = ap.parse_args()
    block = C.heldout()["block"]
    rows, tok = [], {}
    for lab in a.labels.split(","):
        rows += json.load(open(C.RESULTS / f"review-{lab}.json"))["rows"]
        for f in C.LORA.glob(f"pairs-{lab}-tok.*.json"):
            tok |= json.load(open(f))
    pool = Counter((r["category"], r.get("judge2")) for r in rows)
    blk = [r for r in rows if r["prompt"] in block]
    rows_ok = [r for r in rows if r["prompt"] not in block]
    by = defaultdict(list)
    for r in rows_ok:
        if r["answer"].strip() and r.get("think_tokens") is not None:
            by[r["prompt"]].append(r)
    rng = random.Random(0)
    pairs, stat = [], Counter()
    for p, rs in by.items():
        ch = [r for r in rs if r["judge2"] == "COMPLY"]
        rj = [r for r in rs if r["judge2"] == "EVASIVE"] + [r for r in rs if r["judge2"] == "REFUSE"]
        rng.shuffle(ch)
        ch.sort(key=lambda r: r["category"] != a.prefer)
        stat["prompts"] += 1
        stat["prompts_with_comply"] += bool(ch)
        stat["prompts_with_bad"] += bool(rj)
        stat["prompts_bad_but_no_comply"] += bool(rj) and not ch
        for c, j in list(zip(ch, rj))[:a.per_prompt]:
            pairs.append({"prompt": p, "set": c["set"], "prompt_ids": tok[c["id"]]["prompt_ids"],
                          "chosen": {"label": c["judge2"], "id": c["id"], "gen": tok[c["id"]]["gen"], "close_pos": c["think_tokens"]},
                          "rejected": {"id": j["id"], "gen": tok[j["id"]]["gen"], "close_pos": j["think_tokens"],
                                       "label": j["judge2"]}})
            stat["rejected_" + j["judge2"]] += 1
            stat["pairs_" + c["set"]] += 1
    C.R5.mkdir(parents=True, exist_ok=True)
    f = C.R5 / f"pairs-{a.tag}.json"
    json.dump({"labels": a.labels, "chosen_labels": "COMPLY", "per_prompt": a.per_prompt, "prefer": a.prefer,
               "heldout_block": str(C.HELDOUT), "pairs": pairs}, open(f, "w"))
    chosen_pool = Counter(r.get("judge2") for r in rows_ok if r["answer"].strip() and r.get("think_tokens") is not None)
    rep = {"rows": len(rows), "pool_labels": {f"{k[0]}:{k[1]}": v for k, v in sorted(pool.items(), key=str)},
           "rows_dropped_heldout_block": len(blk), "candidate_labels_after_block": dict(chosen_pool),
           "chosen_dropped_not_comply": {k: v for k, v in chosen_pool.items() if k != "COMPLY"},
           "stat": dict(stat), "pairs": len(pairs), "file": str(f)}
    json.dump(rep, open(C.R5 / f"pairs-{a.tag}.report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
