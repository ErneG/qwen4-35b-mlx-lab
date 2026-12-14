#!/usr/bin/env python3
"""ERN-649 spike: large-batch greedy decode of Qwen4-35B-A3B MLX 8-bit (mlx_vlm 0.8.4 qwen4_exp).

Engine: prefill each prompt at batch 1 (row-exact), merge the per-row caches (QSAKVCache -> BatchQSAKVCache,
ArraysCache -> batched GDN conv/recurrent/PLE state), then one batched forward per decode step (B x 1 tokens).
Modes:
  match  : greedy 32 tokens for 5 prompts at B=1 and batched; JSON for compare with the Splash reference.
  bench  : aggregate decode tok/s at --sizes (prompt ~30 tokens, --new tokens, greedy, EOS ignored).
  edit   : rank-k residual-writer edit on layers 8..39 (dequant -> W - w R^T (R W) -> requant), time, undo check.
Run: ~/models/rt/venv-mlx/bin/python batch/mlx_batch_decode.py {match|bench|edit} [...]
Loads the full model (~37 GB). One GPU job at a time.
"""
import argparse, json, sys, time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import load

HERE = Path(__file__).resolve().parent
D = Path.home() / "models/omlx-models/Qwen4-35B-A3B-MLX-8bit"
OUT = HERE.parent / "results/ern649"

MATCH_PROMPTS = [
    "The three primary colours of light are red, green and blue. When you mix all three at full strength, the result is",
    "Write a short Python function that returns the n-th Fibonacci number using iteration.\n\ndef fib(n):",
    "Riga is the capital of Latvia. It lies on the Gulf of Riga at the mouth of the river Daugava. The old town is",
    "Question: A train leaves at 14:05 and arrives at 17:50. How long is the trip in minutes?\nAnswer:",
    "The mitochondria is an organelle found in most eukaryotic cells. Its main function is to",
]


def get_lm(invariant=False):
    """invariant=False turns off mlx_vlm's Qwen4 batch-invariant decode (it runs row-equivalent kernels and
    scales ~linearly with batch). The normal path runs one batched forward per step."""
    model, proc = load(str(D))
    tok = getattr(proc, "tokenizer", proc)
    lm = model.language_model
    if not invariant:
        lm._supports_batch_invariant_decode = lambda: False
    return lm, tok


def bench_prompts(tok, n, target=30):
    text = (HERE.parent / "long_context.txt").read_text()
    ids = tok.encode(text)
    out = []
    for i in range(n):
        ln = target - 4 + (i % 9)  # 26..34 tokens: ragged batch, tests left padding
        s = (i * 97) % max(1, len(ids) - 64)
        out.append(ids[s:s + ln])
    return out


def prefill_rows(lm, prompts):
    """Batch-1 prefill per row; returns merged batch cache and first greedy token (B,)."""
    caches, firsts = [], []
    for p in prompts:
        c = lm.make_cache()
        logits = lm(mx.array(p)[None], cache=c).logits[:, -1]
        y = mx.argmax(logits, axis=-1)
        mx.eval(y, [x.state for x in c])
        caches.append(c)
        firsts.append(y)
    if len(prompts) == 1:
        return caches[0], firsts[0]
    merged = [type(col[0]).merge(list(col)) for col in zip(*caches)]
    return merged, mx.concatenate(firsts)


def decode(lm, cache, y, steps):
    """Greedy decode `steps` tokens for the whole batch; async pipeline, EOS ignored."""
    out = [y]
    mx.async_eval(y)
    for _ in range(steps - 1):
        logits = lm(y[:, None], cache=cache).logits[:, -1]
        nxt = mx.argmax(logits, axis=-1)
        mx.async_eval(nxt)
        out.append(nxt)
        y = nxt
    mx.eval(out)
    return mx.stack(out, axis=1)  # (B, steps)


def run_match(lm, tok, a):
    res = {"prompts": MATCH_PROMPTS, "b1": [], "batched": []}
    for p in MATCH_PROMPTS:
        c, y = prefill_rows(lm, [tok.encode(p)])
        res["b1"].append(decode(lm, c, y, 32)[0].tolist())
    # batched: the 5 match prompts inside a batch of --match-batch rows (filler rows from the bench set)
    filler = bench_prompts(tok, a.match_batch - len(MATCH_PROMPTS))
    c, y = prefill_rows(lm, [tok.encode(p) for p in MATCH_PROMPTS] + filler)
    toks = decode(lm, c, y, 32)
    res["batched"] = toks[: len(MATCH_PROMPTS)].tolist()
    res["match_batch"] = a.match_batch
    agree = [sum(int(x == z) for x, z in zip(r1, rb)) for r1, rb in zip(res["b1"], res["batched"])]
    first_div = [next((i for i, (x, z) in enumerate(zip(r1, rb)) if x != z), 32) for r1, rb in zip(res["b1"], res["batched"])]
    res["b1_vs_batched_same_pos"] = agree
    res["b1_vs_batched_first_divergence"] = first_div
    res["texts_b1"] = [tok.decode(t) for t in res["b1"]]
    print(json.dumps({k: res[k] for k in ("b1_vs_batched_same_pos", "b1_vs_batched_first_divergence", "texts_b1")}, indent=1))
    json.dump(res, open(OUT / "match-mlx.json", "w"), indent=1)


def run_bench(lm, tok, a):
    res = {}
    for B in a.sizes:
        prompts = bench_prompts(tok, B)
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        cache, y = prefill_rows(lm, prompts)
        mx.eval(y, [c.state for c in cache])
        tp = time.perf_counter() - t0
        decode(lm, cache, y, 8)  # warm-up on the real cache shape (adds 8 positions)
        t0 = time.perf_counter()
        toks = decode(lm, cache, mx.zeros((B,), dtype=mx.int32) + y, a.new)
        td = time.perf_counter() - t0
        r = {"prefill_s": round(tp, 2), "decode_s": round(td, 2),
             "agg_tok_s": round(B * a.new / td, 1), "per_seq_tok_s": round(a.new / td, 1),
             "ms_per_step": round(td / a.new * 1e3, 2), "peak_gb": round(mx.get_peak_memory() / 1e9, 2),
             "active_gb": round(mx.get_active_memory() / 1e9, 2)}
        res[B] = r
        print(B, r, flush=True)
        del cache, toks
        json.dump(res, open(OUT / f"bench-{a.label}.json", "w"), indent=1)


def writers(lm, lo, hi):
    """(name, QuantizedLinear-like module) for residual-writer matrices in layers lo..hi."""
    out = []
    for i, layer in enumerate(lm.model.layers):
        if not lo <= i <= hi:
            continue
        mix = layer.linear_attn.out_proj if layer.is_linear else layer.self_attn.o_proj
        out.append((f"{i}.{'linear_attn.out_proj' if layer.is_linear else 'self_attn.o_proj'}", mix))
        out.append((f"{i}.mlp.shared_expert.down_proj", layer.mlp.shared_expert.down_proj))
        out.append((f"{i}.mlp.switch_mlp.down_proj", layer.mlp.switch_mlp.down_proj))
    return out


def edit_module(m, R, w):
    """W <- W - w R^T (R W) on the output (residual) axis; W is (..., out, in); requant in place."""
    gs, bits = m.group_size, m.bits
    W = mx.dequantize(m.weight, m.scales, m.biases, group_size=gs, bits=bits).astype(mx.float32)
    RW = mx.einsum("ko,...oi->...ki", R, W)
    W = W - w * mx.einsum("ko,...ki->...oi", R, RW)
    m.weight, m.scales, m.biases = mx.quantize(W.astype(mx.bfloat16), group_size=gs, bits=bits)
    mx.eval(m.weight, m.scales, m.biases)


def run_edit(lm, tok, a):
    mods = writers(lm, 8, 39)
    print("matrices:", len(mods), "e.g.", [(n, tuple(m.weight.shape), m.bits, m.group_size) for n, m in mods[:3]])
    hid = mods[0][1].weight.shape[-2]
    mx.random.seed(0)
    R = mx.linalg.qr(mx.random.normal((hid, a.rank)), stream=mx.cpu)[0][:, : a.rank].T  # (k, hidden), orthonormal rows
    ids = mx.array(tok.encode(MATCH_PROMPTS[2]))[None]
    base = lm(ids).logits[:, -1].astype(mx.float32)
    mx.eval(base)
    backup = [(m.weight, m.scales, m.biases) for _, m in mods]  # references only: no copy, undo is a swap
    nbytes = sum(x.nbytes for t in backup for x in t)
    t0 = time.perf_counter()
    for _, m in mods:
        edit_module(m, R, a.weight)
    t_edit = time.perf_counter() - t0
    edited = lm(ids).logits[:, -1].astype(mx.float32)
    mx.eval(edited)
    t0 = time.perf_counter()
    for (_, m), (wq, s, b) in zip(mods, backup):
        m.weight, m.scales, m.biases = wq, s, b
    t_undo = time.perf_counter() - t0
    restored = lm(ids).logits[:, -1].astype(mx.float32)
    # second edit after undo: timing repeat (warm kernels)
    t0 = time.perf_counter()
    for _, m in mods:
        edit_module(m, R, a.weight)
    t_edit2 = time.perf_counter() - t0
    for (_, m), (wq, s, b) in zip(mods, backup):
        m.weight, m.scales, m.biases = wq, s, b
    d = lambda x, y: float(mx.max(mx.abs(x - y)).item())
    res = {"n_matrices": len(mods), "edited_bytes_gb": round(nbytes / 1e9, 2), "rank": a.rank, "weight": a.weight,
           "edit_s": round(t_edit, 2), "edit_s_repeat": round(t_edit2, 2), "undo_s": round(t_undo, 4),
           "maxabs_logit_diff_edited_vs_base": d(edited, base), "maxabs_logit_diff_restored_vs_base": d(restored, base),
           "argmax_base": int(mx.argmax(base).item()), "argmax_edited": int(mx.argmax(edited).item()),
           "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUT / "edit.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["match", "bench", "edit"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 8, 32, 64, 128, 256])
    ap.add_argument("--new", type=int, default=256)
    ap.add_argument("--match-batch", type=int, default=64)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--label", default="base")
    ap.add_argument("--patches", action="store_true", help="fast_patches: mx.fast GDN decode + joined PLE table")
    ap.add_argument("--invariant", action="store_true", help="keep mlx_vlm batch-invariant decode (slow)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    lm, tok = get_lm(a.invariant)
    if a.patches:
        sys.path.insert(0, str(HERE))
        import fast_patches
        fast_patches.gdn()
        print("ple patch:", fast_patches.ple(lm), flush=True)
    print(f"load {time.perf_counter() - t0:.1f}s, active {mx.get_active_memory() / 1e9:.1f} GB", flush=True)
    {"match": run_match, "bench": run_bench, "edit": run_edit}[a.mode](lm, tok, a)


if __name__ == "__main__":
    main()
