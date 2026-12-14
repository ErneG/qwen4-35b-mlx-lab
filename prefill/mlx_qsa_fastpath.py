#!/usr/bin/env python3
"""QSA dense fast path for mlx_vlm qwen4_exp attention (ERN-636).

When every query can see at most indexer_budget (2048) keys, the QSA top-k keeps all key blocks, so sparse
attention equals plain causal attention. mlx_vlm still runs its sparse dispatch then (measured ~18 ms of
~21 ms per layer at 2048 tokens). The fast path keeps indexer.select (it updates the indexer cache) and then
runs the parent Qwen3.5 dense attention with a causal mask.
install() patches the class at runtime; nothing on disk changes.
Bench + parity: ~/models/rt/venv-mlx/bin/python mlx_qsa_fastpath.py [--T 512 2048]
"""
import argparse, json, sys, time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_layer_bench import D, LG, TextConfig, load_layer  # noqa: E402

_orig = LG.Qwen4ExpAttention.__call__


def fast_call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
    off = 0 if cache is None else int(getattr(cache, "offset", 0) or 0)
    dense_ok = (mask is None or (isinstance(mask, str) and mask == "causal")) and off + x.shape[1] <= self.indexer.token_budget
    if not dense_ok:
        return _orig(self, x, mask=mask, cache=cache, position_ids=position_ids, position_embeddings=position_embeddings)
    self.indexer.select(x, cache, position_ids)  # keep the indexer cache in step
    return LG.Qwen3_5Attention.__call__(self, x, mask="causal" if x.shape[1] > 1 else None, cache=cache,
                                        position_ids=position_ids, position_embeddings=position_embeddings)


def install():
    LG.Qwen4ExpAttention.__call__ = fast_call


def uninstall():
    LG.Qwen4ExpAttention.__call__ = _orig


def tm(fn, it=8):
    mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    return (time.perf_counter() - t0) / it * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--json")
    a = ap.parse_args()
    full = json.load(open(D / "config.json"))
    tc = full["text_config"]
    cfg = TextConfig.from_dict(tc) if hasattr(TextConfig, "from_dict") else TextConfig(**tc)
    layer = load_layer(cfg, 3, full["quantization"])
    res = {}
    for T in a.T:
        x = (mx.random.normal((1, T, cfg.hc_count * cfg.hidden_size)) * 0.5).astype(mx.bfloat16)
        run = lambda: layer(x, None, "causal", LG.QSAKVCache(), None)
        uninstall(); y0 = run(); t0 = tm(run)
        install(); y1 = run(); t1 = tm(run); uninstall()
        rel = (mx.linalg.norm((y1 - y0).astype(mx.float32)) / mx.linalg.norm(y0.astype(mx.float32))).item()
        res[str(T)] = {"attn_layer_ms_stock": round(t0, 3), "attn_layer_ms_fast": round(t1, 3),
                       "speedup": round(t0 / t1, 2), "rel_l2": rel}
        print(T, res[str(T)], flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
