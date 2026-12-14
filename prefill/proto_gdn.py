#!/usr/bin/env python3
"""A/B: GatedDeltaNet of ONE layer (real layer-4 weights), transformers reference vs MLX NAX kernel (ERN-636).

A = transformers torch_chunk_gated_delta_rule (the path the in-process model runs on MPS today)
B = mx.fast.gated_delta_update (MLX 0.32.5 chunked kernel; NAX on M5), with the same l2norm and q scale
Both run inside the real Qwen4MoeTextGatedDeltaNet.forward (projections, conv, gated norm, out_proj in torch);
only the core rule is swapped. Reports layer time, core time and parity (rel L2 of the layer output).
Run: ~/models/rt/venv-mlx/bin/python proto_gdn.py [--shapes 50x64 1x4096 1x16384]
"""
import argparse, json, time
from pathlib import Path

import mlx.core as mx
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_interop import to_mx, to_torch  # noqa: E402

P = Path.home() / "models/Qwen4-35B-A3B"
LAYER = 4
REF = mq.torch_chunk_gated_delta_rule
CORE_T = [0.0]


def mlx_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                               output_final_state=False, use_qk_l2norm_in_kernel=False, **kw):
    torch.mps.synchronize(); t0 = time.perf_counter()
    q, k, v, gm, b = (to_mx(t) for t in (query, key, value, g, beta))
    q, k = q.astype(mx.float32), k.astype(mx.float32)
    if use_qk_l2norm_in_kernel:
        q = q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    q = q * (q.shape[-1] ** -0.5)
    st = None if initial_state is None else to_mx(initial_state.float()).swapaxes(-1, -2)
    dt = mx.bfloat16
    out, state = mx.fast.gated_delta_update(q.astype(dt), k.astype(dt), v.astype(dt), mx.exp(gm.astype(mx.float32)),
                                            b.astype(dt), initial_state=st)
    mx.eval(out, state)
    o = to_torch(out).to(query.dtype)
    s = to_torch(state.swapaxes(-1, -2)) if output_final_state else None
    torch.mps.synchronize(); CORE_T[0] += time.perf_counter() - t0
    return o, s


def ref_timed(*a, **k):
    torch.mps.synchronize(); t0 = time.perf_counter()
    r = REF(*a, **k)
    torch.mps.synchronize(); CORE_T[0] += time.perf_counter() - t0
    return r


def mlx_core_only(B, T, cfg, iters=5):
    """Kernel time without transfer: random inputs already in MLX."""
    hk, hv, d = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim
    q = mx.random.normal((B, T, hk, d)).astype(mx.bfloat16) * 0.08
    k = mx.random.normal((B, T, hk, d)).astype(mx.bfloat16) * 0.08
    v = mx.random.normal((B, T, hv, d)).astype(mx.bfloat16)
    gm = mx.exp(-mx.random.uniform(shape=(B, T, hv)) * 0.5)
    b = mx.sigmoid(mx.random.normal((B, T, hv))).astype(mx.bfloat16)
    mx.eval(*mx.fast.gated_delta_update(q, k, v, gm, b))
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(*mx.fast.gated_delta_update(q, k, v, gm, b))
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["50x64", "1x4096", "1x16384"])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args()
    cfg = AutoConfig.from_pretrained(P, trust_remote_code=True).text_config
    wm = json.load(open(P / "model.safetensors.index.json"))["weight_map"]
    mod = mq.Qwen4MoeTextGatedDeltaNet(cfg, LAYER).to(dtype=torch.bfloat16)
    pre = f"model.language_model.layers.{LAYER}.linear_attn."
    sd = {}
    for name in mod.state_dict():
        with safe_open(str(P / wm[pre + name]), "pt") as f:
            sd[name] = f.get_tensor(pre + name)
    mod.load_state_dict(sd)
    mod = mod.to("mps").eval()
    g = torch.Generator(device="mps").manual_seed(0)
    res = {}
    for shp in a.shapes:
        B, T = map(int, shp.split("x"))
        x = torch.randn(B, T, cfg.hidden_size, device="mps", dtype=torch.bfloat16, generator=g)
        out = {}
        for name, core in (("torch_ref", ref_timed), ("mlx_nax", mlx_chunk_gated_delta_rule)):
            mq.torch_chunk_gated_delta_rule = core
            with torch.no_grad():
                y = mod(x); torch.mps.synchronize()
                CORE_T[0] = 0.0; t0 = time.perf_counter()
                for _ in range(a.iters):
                    y = mod(x)
                torch.mps.synchronize()
            out[name] = (y, (time.perf_counter() - t0) / a.iters, CORE_T[0] / a.iters)
        mq.torch_chunk_gated_delta_rule = REF
        (ya, la, ca), (yb, lb, cb) = out["torch_ref"], out["mlx_nax"]
        kern = mlx_core_only(B, T, cfg)
        r = {"layer_ms_torch": la * 1e3, "layer_ms_mlx": lb * 1e3, "core_ms_torch": ca * 1e3,
             "core_ms_mlx_with_transfer": cb * 1e3, "core_ms_mlx_kernel_only": kern * 1e3,
             "core_share_torch": ca / la, "layer_speedup": la / lb, "core_speedup_kernel_only": ca / kern,
             "rel_l2": ((yb.float() - ya.float()).norm() / ya.float().norm()).item()}
        res[shp] = r
        print(f"B{B} T{T}: layer torch {la * 1e3:8.1f} ms (core {ca * 1e3:7.1f} = {100 * ca / la:4.1f}%) | "
              f"layer mlx {lb * 1e3:7.1f} ms (core {cb * 1e3:6.1f} incl transfer, kernel {kern * 1e3:6.2f}) | "
              f"layer x{la / lb:.1f}, core x{ca / kern:.0f} | relL2 {r['rel_l2']:.2e}", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
