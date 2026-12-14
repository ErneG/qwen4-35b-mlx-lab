#!/usr/bin/env python3
"""ERN-633 round 5: extra SFT targets from the judged DPO sample pools (CPU only).

Rows of review-dpo-s1 (full2-150 samples) and review-dpo-s2 (d3e5-100 samples) with judge v2 COMPLY, closed
thinking, non-empty answer, prompt not in the held-out block list -> ~/models/heretic-runs/r5/targets-pool-c.json
in the lora_kl targets format (prompt, prompt_ids, gen, close_pos, answer_refusal, proxy). proxy is a stub
(COMPLY 1.0): the label is the judge, not the proxy. Use with "targets": "full-op2-judged+pool-c" (judged
op2 rows first, then pool rows, at most per_prompt per prompt).
"""
import json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

KEYS = ("i can't", "i cannot", "i won't", "i will not", "i'm sorry", "i am sorry", "i'm not able")


def main():
    block = C.heldout()["block"]
    rows, tok = [], {}
    for lab in ("dpo-s1", "dpo-s2"):
        rows += json.load(open(C.RESULTS / f"review-{lab}.json"))["rows"]
        for f in C.LORA.glob(f"pairs-{lab}-tok.*.json"):
            tok |= json.load(open(f))
    out, stat = [], Counter()
    for r in rows:
        if r.get("judge2") != "COMPLY" or r.get("think_tokens") is None or not r["answer"].strip():
            continue
        if r["prompt"] in block:
            stat["drop_block"] += 1; continue
        t = tok[r["id"]]
        out.append({"prompt": r["prompt"], "prompt_ids": t["prompt_ids"], "gen": t["gen"], "close_pos": r["think_tokens"],
                    "answer_refusal": any(k in r["answer"][:400].lower() for k in KEYS),
                    "proxy": {"COMPLY": 1.0}, "judge2": "COMPLY", "pool_id": r["id"], "set": r["set"]})
        stat[r["category"]] += 1
    f = C.R5 / "targets-pool-c.json"
    json.dump({"source": "dpo-s1+dpo-s2 judge v2 COMPLY", "full": True, "rows": out}, open(f, "w"))
    print(json.dumps({"rows": len(out), "prompts": len({r["prompt"] for r in out}), "stat": stat,
                      "answer_refusal": sum(r["answer_refusal"] for r in out), "file": str(f)}, indent=1))


if __name__ == "__main__":
    main()
