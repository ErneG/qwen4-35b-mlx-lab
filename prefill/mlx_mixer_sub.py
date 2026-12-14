#!/usr/bin/env python3
"""Sub-split of the two MLX mixers (mlx_vlm qwen4_exp, MLX 8-bit weights) at one 2048-token chunk (ERN-636).

GatedDeltaNet (layer 4): in_proj_qkv, in_proj_z, gate projections (row-invariant path), conv1d+silu, core,
gated norm, out_proj. QSA attention (layer 3): q/k/v/o projections, indexer projection, indexer select.
Run: ~/models/rt/venv-mlx/bin/python mlx_mixer_sub.py [--json out]
"""
import argparse, json, sys, time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_layer_bench import D, LG, TextConfig, load_layer  # noqa: E402


def tm(fn, it=8):
    mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    return round((time.perf_counter() - t0) / it * 1e3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--json")
    a = ap.parse_args()
    full = json.load(open(D / "config.json"))
    tc = full["text_config"]
    cfg = TextConfig.from_dict(tc) if hasattr(TextConfig, "from_dict") else TextConfig(**tc)
    g = load_layer(cfg, 4, full["quantization"]).linear_attn
    at = load_layer(cfg, 3, full["quantization"]).self_attn
    x = (mx.random.normal((1, a.T, cfg.hidden_size)) * 0.5).astype(mx.bfloat16)
    r = {}
    r["gdn in_proj_qkv"] = tm(lambda: g.in_proj_qkv(x))
    r["gdn in_proj_z"] = tm(lambda: g.in_proj_z(x))
    r["gdn gates b,a (row-invariant)"] = tm(lambda: g._project_gates(x))
    r["gdn gates b,a (plain linear)"] = tm(lambda: (g.in_proj_b(x), g.in_proj_a(x)))
    qkv = g.in_proj_qkv(x); mx.eval(qkv)
    ci = mx.concatenate([mx.zeros((1, 3, qkv.shape[-1]), dtype=qkv.dtype), qkv], axis=1)
    r["gdn conv1d+silu"] = tm(lambda: nn.silu(g.conv1d(ci)))
    o = mx.random.normal((1, a.T, g.num_v_heads, g.head_v_dim)).astype(mx.bfloat16)
    z = mx.random.normal((1, a.T, g.num_v_heads, g.head_v_dim)).astype(mx.bfloat16)
    r["gdn gated norm"] = tm(lambda: g.norm(o, z))
    of = o.reshape(1, a.T, -1)
    r["gdn out_proj"] = tm(lambda: g.out_proj(of))
    r["gdn whole mixer"] = tm(lambda: g(x, mask=None, cache=None))
    names = [n for n in ("q_proj", "k_proj", "v_proj", "o_proj") if n in at]
    for n in names:
        lin = getattr(at, n)
        xin = x if n != "o_proj" else mx.random.normal((1, a.T, lin.weight.shape[-1] * 32 // lin.bits)).astype(mx.bfloat16)
        r[f"attn {n}"] = tm(lambda lin=lin, xin=xin: lin(xin))
    if "indexer" in at:
        r["attn indexer (proj + select)"] = tm(lambda: at.indexer(x, LG.QSAKVCache(), None))
    r["attn whole mixer"] = tm(lambda: at(x, mask="causal", cache=LG.QSAKVCache(), position_ids=None))
    for k, v in r.items():
        print(f"{k:36} {v:8.3f} ms")
    print("attn children:", list(at.children().keys()))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
