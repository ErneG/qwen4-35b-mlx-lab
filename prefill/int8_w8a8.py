#!/usr/bin/env python3
"""W8A8 check: torch MPS int8 x int8 GEMM (_int_mm) at Qwen4 prefill shapes, with activation quantization cost (ERN-636).

MLX 0.32.5 has no int8 x int8 matmul (it dequantizes weights to bf16), so the bf16 tensor-core peak (~50 TFLOPS)
caps prefill. This measures what an int8 path would give: GEMM alone, plus per-token dynamic activation
quantization (absmax -> scale -> round), plus the int32 -> bf16 rescale. Also the error vs bf16.
Run: ~/models/rt/venv-mlx/bin/python int8_w8a8.py [--json out]   (under 1 GB, a few seconds)
"""
import argparse, json, time

import torch

dev = torch.device("mps")


def tm(fn, it=20):
    fn(); torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        fn()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) / it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    for m, k, n in ((2048, 2048, 12288), (2048, 2048, 1024), (2048, 4096, 2048), (8192, 2048, 12288)):
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
        ws = w.abs().amax(1, keepdim=True).float() / 127
        wq = (w.float() / ws).round().clamp(-127, 127).to(torch.int8)
        wqt = wq.t().contiguous()
        f = 2 * m * k * n

        def quant_act():
            s = x.abs().amax(1, keepdim=True).float() / 127
            return (x.float() / s).round().clamp(-127, 127).to(torch.int8), s

        xq, xs = quant_act()
        t_bf = tm(lambda: x @ w.t())
        t_mm = tm(lambda: torch._int_mm(xq, wqt))
        t_q = tm(quant_act)
        t_full = tm(lambda: (torch._int_mm(quant_act()[0], wqt).float() * xs * ws.t()).to(torch.bfloat16))
        ref = (x.float() @ w.float().t())
        y8 = torch._int_mm(xq, wqt).float() * xs * ws.t()
        err = ((y8 - ref).norm() / ref.norm()).item()
        key = f"m{m} k{k} n{n}"
        res[key] = {"bf16_tflops": round(f / t_bf / 1e12, 1), "int8_mm_tops": round(f / t_mm / 1e12, 1),
                    "act_quant_ms": round(t_q * 1e3, 3), "w8a8_end_to_end_tops": round(f / t_full / 1e12, 1),
                    "rel_l2_vs_fp32": round(err, 4)}
        print(key, res[key], flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
