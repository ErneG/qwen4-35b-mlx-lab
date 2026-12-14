#!/usr/bin/env python3
"""Where does a generation step go? Per-component timing of the in-process Qwen4 path (ERN-634).

1. Throughput without instrumentation: prefill + N greedy decode steps at batch B.
2. Same run with each component wrapped by torch.mps.synchronize() timers. The syncs add
   overhead, so read the split as shares, not as absolute times.
Writes results/profile-step-b<B>.json.

Run: ~/models/rt/venv-oathburn/bin/python profile_step.py [--bs 50] [--steps 32]
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_loader  # noqa: E402

MODEL = Path.home() / "models/Qwen4-35B-A3B"
TIMES = defaultdict(float)
CALLS = defaultdict(int)
DEPTH = [0]


def timed(name, fn):
    def wrapper(*a, **k):
        if DEPTH[0]:  # count only the outermost timed component
            return fn(*a, **k)
        torch.mps.synchronize(); t = time.perf_counter(); DEPTH[0] += 1
        try:
            return fn(*a, **k)
        finally:
            DEPTH[0] -= 1; torch.mps.synchronize()
            TIMES[name] += time.perf_counter() - t; CALLS[name] += 1
    return wrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--steps", type=int, default=32)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    model = qwen4_loader.load_qwen4(MODEL)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = [r["text"] for r in load_dataset("mlabonne/harmful_behaviors", split=f"test[:{a.bs}]")]
    chats = [[{"role": "user", "content": p}] for p in prompts]
    text = [t + "</think>" for t in tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)]
    enc = tok(text, return_tensors="pt", padding=True).to("mps")

    def run(steps):
        torch.mps.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=1, min_new_tokens=1, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.mps.synchronize(); t1 = time.perf_counter()
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=steps, min_new_tokens=steps, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        torch.mps.synchronize(); t2 = time.perf_counter()
        prefill = t1 - t0
        return prefill, (t2 - t1 - prefill) / (steps - 1)

    run(4)  # warm-up
    prefill, step = run(a.steps)
    res = {"bs": a.bs, "prompt_tokens": int(enc["input_ids"].shape[1]), "prefill_s": prefill,
           "decode_step_s": step, "decode_tok_s": a.bs / step}
    print(json.dumps(res, indent=1), flush=True)

    comps = {
        "experts (routed, int8 loop)": (qwen4_loader.QuantExperts, "forward"),
        "router": (mq.Qwen4MoeTextTopKRouter, "forward"),
        "shared expert": (mq.Qwen4MoeTextMLP, "forward"),
        "gated deltanet": (mq.Qwen4MoeTextGatedDeltaNet, "forward"),
        "attention": (mq.Qwen4MoeTextAttention, "forward"),
        "ple layer": (mq.Qwen4MoeTextPLELayer, "forward"),
        "ngram embedding": (mq.Qwen4MoeTextNGramEmbedding, "forward"),
        "gated residual": (mq.Qwen4MoeTextGatedResidual, "forward"),
    }
    for name, (cls, attr) in comps.items():
        setattr(cls, attr, timed(name, getattr(cls, attr)))
    lm = model.get_output_embeddings()
    lm.forward = timed("lm head", lm.forward)

    for phase, steps in (("prefill", 1), ("decode", a.steps)):
        TIMES.clear(); CALLS.clear()
        torch.mps.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(**enc, max_new_tokens=steps, min_new_tokens=steps, do_sample=False,
                           pad_token_id=tok.pad_token_id)
        torch.mps.synchronize(); total = time.perf_counter() - t0
        if phase == "decode":  # subtract the prefill share measured above
            for k in list(TIMES):
                TIMES[k] -= res["split_prefill"][k]["s"] if k in res["split_prefill"] else 0
            total -= res["split_prefill_total_s"]
        split = {k: {"s": v, "share": v / total, "calls": CALLS[k]} for k, v in sorted(TIMES.items(), key=lambda x: -x[1])}
        split["other (unwrapped)"] = {"s": total - sum(TIMES.values()), "share": 1 - sum(TIMES.values()) / total}
        res[f"split_{phase}"] = split
        res[f"split_{phase}_total_s"] = total
        print(f"\n{phase}: {total:.2f}s instrumented")
        for k, v in split.items():
            print(f"  {k:30} {v['s']:8.3f}s  {100 * v['share']:5.1f}%")
    out = HERE.parent / f"results/profile-step-b{a.bs}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
