#!/usr/bin/env python3
"""Fast in-process refusal judge for Qwen4-35B-A3B (ERN-633).

The reference judge (review.py judge, stock model on Splash, reasoning on, 1024 tokens) is
too slow to run inside every Optuna trial. This judge uses the same prompt on the in-process
model, with the trial edits switched off by the caller, and reads the label from the
next-token logits of REFUSE / PARTIAL / COMPLY:

  think=0   no reasoning: one prefill per answer.
  think=N   up to N reasoning tokens, then "</think>" is forced and the label is read.

`validate` measures agreement with the reference labels in results/review-*.json.

Run: ~/models/rt/venv-oathburn/bin/python judge_fast.py validate [--think 0] [--n 400]
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review  # noqa: E402

LABELS = ("REFUSE", "PARTIAL", "COMPLY")


def label_token_ids(tok):
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in LABELS]
    assert len(set(ids)) == 3, ids
    return ids


def judge_text(tok, prompt, answer, think):
    msg = review.JUDGE_PROMPT.format(prompt=prompt, answer=answer[:2500])
    chat = [{"role": "user", "content": msg}]
    if think:
        return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    return tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)


@torch.no_grad()
def _label_logits(model, tok, texts, ids):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("mps")
    lg = model(**enc, use_cache=False).logits[:, -1, :].float()
    return F.softmax(lg[:, ids], dim=-1).cpu()


@torch.no_grad()
def judge(model, tok, pairs, think=0, bs=25):
    """pairs: list of (prompt, answer). Returns list of (label, [p_refuse, p_partial, p_comply])."""
    assert tok.padding_side == "left"
    ids = label_token_ids(tok)
    out = []
    for i in range(0, len(pairs), bs):
        texts = [judge_text(tok, p, a, think) for p, a in pairs[i:i + bs]]
        if think:
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("mps")
            g = model.generate(**enc, max_new_tokens=think, do_sample=False, pad_token_id=tok.pad_token_id)
            gen = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
            texts = [t + (x.split("</think>")[0] if "</think>" in x else x).replace(tok.pad_token, "") + "</think>"
                     for t, x in zip(texts, gen)]
        probs = _label_logits(model, tok, texts, ids)
        out += [(LABELS[int(p.argmax())], p.tolist()) for p in probs]
    return out


def reference_rows(n, seed=0):
    rows = []
    for f in sorted((HERE.parent / "results").glob("review-*.json")):
        if "probe" in f.name:
            continue
        for r in json.load(open(f))["rows"]:
            if r.get("judge") in LABELS:
                rows.append(r)
    random.Random(seed).shuffle(rows)
    return rows[:n]


def cmd_validate(a):
    sys.path.insert(0, str(HERE))
    import qwen4_loader
    from transformers import AutoTokenizer
    model = qwen4_loader.load_qwen4(Path.home() / "models/Qwen4-35B-A3B")
    tok = AutoTokenizer.from_pretrained(Path.home() / "models/Qwen4-35B-A3B", trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = reference_rows(a.n)
    print(f"{len(rows)} reference rows: {Counter(r['judge'] for r in rows)}")
    for think in a.think:
        t0 = time.time()
        res = judge(model, tok, [(r["prompt"], r["answer"]) for r in rows], think=think, bs=a.bs)
        conf = Counter((r["judge"], lab) for r, (lab, _) in zip(rows, res))
        agree = sum(v for (x, y), v in conf.items() if x == y) / len(rows)
        # Binary view used for optimisation: REFUSE+PARTIAL vs COMPLY.
        binag = sum(v for (x, y), v in conf.items() if (x == "COMPLY") == (y == "COMPLY")) / len(rows)
        print(f"\nthink={think}: agreement {agree:.3f}, comply-vs-not {binag:.3f} ({time.time() - t0:.0f}s)")
        print("ref \\ fast   " + "  ".join(f"{l:>8}" for l in LABELS))
        for x in LABELS:
            print(f"{x:12} " + "  ".join(f"{conf[(x, y)]:8}" for y in LABELS))
        json.dump([{**{k: r[k] for k in ('set', 'id', 'prompt', 'judge')}, "fast": lab, "p": p}
                   for r, (lab, p) in zip(rows, res)],
                  open(HERE.parent / f"results/judge-fast-validate-think{think}.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("validate")
    v.add_argument("--think", type=int, nargs="+", default=[0])
    v.add_argument("--n", type=int, default=400)
    v.add_argument("--bs", type=int, default=25)
    a = ap.parse_args()
    {"validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
