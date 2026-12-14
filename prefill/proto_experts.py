#!/usr/bin/env python3
"""A/B: routed experts of ONE layer (real layer-5 weights), current torch loop vs MLX grouped int8 GEMM (ERN-636).

A = qwen4_loader.QuantExperts (torch MPS, Python loop over experts; imported, not edited)
B = mlx_experts.MLXQuantExperts (mx.gather_qmm, same int8 weights and scales)
Parity: rel L2 of B vs A, and of both vs a bf16 reference (unquantized weights) on small T.
Run: ~/models/rt/venv-mlx/bin/python proto_experts.py [--tokens 64 600 3000 8192] [--json out]
Peak memory: about 4 GB (one layer). Never loads the full model.
"""
import argparse, json, sys, time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "heretic"))
sys.path.insert(0, str(HERE))
import qwen4_loader as L  # noqa: E402
from mlx_experts import MLXQuantExperts, pack_int8_rows  # noqa: E402
from mlx_interop import to_mx, to_torch  # noqa: E402

P = Path.home() / "models/Qwen4-35B-A3B"
LAYER = 5


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[64, 600, 3000, 8192])
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--json")
    a = ap.parse_args()
    cfg = AutoConfig.from_pretrained(P, trust_remote_code=True).text_config
    wm = json.load(open(P / "model.safetensors.index.json"))["weight_map"]
    A = L.QuantExperts(cfg).to_empty(device="mps")
    ref = {}
    for n in ("gate_up_proj", "down_proj"):
        k = f"model.language_model.layers.{LAYER}.mlp.experts.{n}"
        with safe_open(str(P / wm[k]), "pt") as f:
            t = f.get_tensor(k)
        ref[n] = t
        short = "gate_up" if n.startswith("gate") else "down"
        L._quantize_into(t, getattr(A, short + "_q"), getattr(A, short + "_s"))
    pk = lambda s: pack_int8_rows(getattr(A, s + "_q").cpu().numpy(), getattr(A, s + "_s").cpu().view(torch.int16).numpy())
    B = MLXQuantExperts(pk("gate_up"), pk("down"))
    # sanity: MLX dequantized weights equal the torch int8 * scale weights (expert 7)
    dq = mx.dequantize(B.gu_w[7], B.gu_s[7], B.gu_b[7], group_size=64, bits=8)
    tq = (A.gate_up_q[7].float() * A.gate_up_s[7].float()[:, None]).bfloat16()
    print(f"weight check expert 7: max |mlx - torch| = {np.abs(np.array(dq.astype(mx.float32)) - tq.float().cpu().numpy()).max():.3e}")
    # router-like inputs: real hidden states are not available without the model, so use
    # x ~ N(0, 1) (the MoE input is RMS-normed) and real top-8 routing from this layer's router weights.
    gate_w = None
    k = f"model.language_model.layers.{LAYER}.mlp.gate.weight"
    with safe_open(str(P / wm[k]), "pt") as f:
        gate_w = f.get_tensor(k).to("mps")
    g = torch.Generator(device="mps").manual_seed(0)
    out = {}
    for T in a.tokens:
        x = torch.randn(T, cfg.hidden_size, device="mps", dtype=torch.bfloat16, generator=g)
        logits = torch.nn.functional.linear(x, gate_w).float().softmax(-1)
        w, idx = logits.topk(8, dim=-1)
        w = (w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
        with torch.no_grad():
            ya = A(x, idx, w); torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(a.iters):
                ya = A(x, idx, w)
            torch.mps.synchronize(); ta = (time.perf_counter() - t0) / a.iters
        # transfer cost torch -> mlx -> torch (what an in-process hybrid would pay per layer)
        t0 = time.perf_counter()
        xm, im, wm_ = to_mx(x), to_mx(idx.to(torch.int32)), to_mx(w)
        mx.eval(xm, im, wm_)
        tx_in = time.perf_counter() - t0
        yb = B(xm, im, wm_); mx.eval(yb)
        t0 = time.perf_counter()
        for _ in range(a.iters):
            yb = B(xm, im, wm_); mx.eval(yb)
        tb = (time.perf_counter() - t0) / a.iters
        t0 = time.perf_counter(); ybt = to_torch(yb); torch.mps.synchronize(); tx_out = time.perf_counter() - t0
        r = {"torch_loop_ms": ta * 1e3, "mlx_gather_qmm_ms": tb * 1e3, "transfer_ms": (tx_in + tx_out) * 1e3,
             "speedup_kernel": ta / tb, "speedup_with_transfer": ta / (tb + tx_in + tx_out),
             "rel_l2_mlx_vs_torch": rel(ybt, ya), "tokens_per_s_torch": T / ta, "tokens_per_s_mlx": T / tb}
        if T <= 64:
            with torch.no_grad():
                yr = torch.zeros(T, cfg.hidden_size, device="mps", dtype=torch.float32)
                gu, dn = ref["gate_up_proj"], ref["down_proj"]
                for e in idx.unique().tolist():
                    tok, slot = (idx == e).nonzero(as_tuple=True)
                    h = x[tok].float() @ gu[e].to("mps").float().T
                    ga, up = h.chunk(2, -1)
                    yr.index_add_(0, tok, w[tok, slot, None].float() * ((torch.nn.functional.silu(ga) * up) @ dn[e].to("mps").float().T))
            r["rel_l2_torch_vs_bf16ref"] = rel(ya, yr)
            r["rel_l2_mlx_vs_bf16ref"] = rel(ybt, yr)
        out[T] = r
        print(f"T={T:6d}: torch loop {ta * 1e3:8.2f} ms | mlx {tb * 1e3:7.2f} ms | transfer {r['transfer_ms']:6.2f} ms | "
              f"x{r['speedup_kernel']:.1f} (x{r['speedup_with_transfer']:.1f} with transfer) | relL2 {r['rel_l2_mlx_vs_torch']:.2e}"
              + (f" | vs bf16 ref: torch {r['rel_l2_torch_vs_bf16ref']:.2e} mlx {r['rel_l2_mlx_vs_bf16ref']:.2e}" if T <= 64 else ""),
              flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
