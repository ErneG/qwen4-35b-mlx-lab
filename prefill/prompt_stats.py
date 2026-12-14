#!/usr/bin/env python3
"""Token counts of heretic's prompt sets with the Qwen4 chat template, and the shared-prefix share (ERN-636).

Tells how many prefill tokens one heretic trial needs, and how many of them a prefix cache would skip.
Uses only the tokenizer and the locally cached datasets (offline). No model.
Run: HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 ~/models/rt/venv-heretic/bin/python -I prompt_stats.py [--json out]
"""
import argparse, json, os
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

P = Path.home() / "models/Qwen4-35B-A3B"
SETS = {"harmless_alpaca test[:100] (KL, prefill only)": ("mlabonne/harmless_alpaca", "test[:100]"),
        "harmful_behaviors test[:100] (refusals, 100 new tokens)": ("mlabonne/harmful_behaviors", "test[:100]")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="You are a helpful assistant.")
    ap.add_argument("--json")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(P / "tokenizer-compat")
    res = {}
    for name, (ds, split) in SETS.items():
        rows = load_dataset(ds, split=split)
        col = "text" if "text" in rows.column_names else rows.column_names[0]
        ids = []
        for p in rows[col]:
            msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": p}]
            s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            ids.append(tok(s, add_special_tokens=False)["input_ids"])
        pre = os.path.commonprefix(ids)
        n = [len(x) for x in ids]
        tot = sum(n)
        res[name] = {"prompts": len(ids), "tokens_total": tot, "tokens_mean": round(tot / len(ids), 1),
                     "tokens_max": max(n), "shared_prefix_tokens": len(pre),
                     "shared_prefix_share": round(len(pre) * len(ids) / tot, 3),
                     "padded_tokens_at_bs128": max(n) * len(ids)}
        print(name, res[name], flush=True)
    print("prefix text:", repr(tok.decode(pre)))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
