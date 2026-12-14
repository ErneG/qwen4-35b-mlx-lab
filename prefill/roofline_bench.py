#!/usr/bin/env python3
"""Short, bounded GPU microbenchmarks for the prefill roofline (ERN-636).

Each test runs a few iterations only (well under 60 s in total). No saturation loops.
Run: ~/models/rt/venv-mlx/bin/python roofline_bench.py [--only torch|mlx] [--json out.json]
Check first that no other GPU job runs:
  pgrep -f 'expert_probe|run_heretic|test_batch_invariance|profile_step'
"""
import argparse, json, time

RES = {}


def rec(name, value, unit):
    RES[name] = {"value": round(value, 2), "unit": unit}
    print(f"{name:52} {value:10.2f} {unit}", flush=True)


def bench_torch():
    import torch
    dev = torch.device("mps")

    def t(fn, it):
        fn(); torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(it):
            fn()
        torch.mps.synchronize()
        return (time.perf_counter() - t0) / it

    for dt, nm in ((torch.bfloat16, "bf16"), (torch.float16, "fp16"), (torch.float32, "fp32")):
        n = 8192 if dt != torch.float32 else 4096
        a = torch.randn(n, n, device=dev, dtype=dt); b = torch.randn(n, n, device=dev, dtype=dt)
        s = t(lambda: a @ b, 6)
        rec(f"torch mps matmul {nm} {n}^3", 2 * n**3 / s / 1e12, "TFLOPS")
    # MoE-like shapes (tokens x hidden) @ (hidden x 2*inter)
    for m, k, n in ((4096, 2048, 1024), (512, 2048, 1024), (64, 2048, 1024), (4096, 2048, 8192)):
        a = torch.randn(m, k, device=dev, dtype=torch.bfloat16); w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        s = t(lambda: torch.nn.functional.linear(a, w), 20)
        rec(f"torch mps linear bf16 m{m} k{k} n{n}", 2 * m * k * n / s / 1e12, "TFLOPS")
    # int8 weight x bf16 activation (the decode kernel used by QuantExperts)
    for m in (8, 64, 512, 4096):
        a = torch.randn(m, 2048, device=dev, dtype=torch.bfloat16)
        q = torch.randint(-127, 127, (1024, 2048), device=dev, dtype=torch.int8)
        sc = torch.rand(1024, device=dev, dtype=torch.bfloat16)
        s = t(lambda: torch._weight_int8pack_mm(a, q, sc), 20)
        rec(f"torch mps _weight_int8pack_mm m{m} k2048 n1024", 2 * m * 2048 * 1024 / s / 1e12, "TFLOPS")
    try:
        a = torch.randint(-127, 127, (4096, 4096), device=dev, dtype=torch.int8)
        s = t(lambda: torch._int_mm(a, a), 6)
        rec("torch mps _int_mm int8 4096^3", 2 * 4096**3 / s / 1e12, "TOPS")
    except Exception as e:
        print("torch mps _int_mm int8: not supported:", str(e).splitlines()[0][:100])
    x = torch.empty(2 * 1024**3 // 2, device=dev, dtype=torch.bfloat16).normal_()
    y = torch.empty_like(x)
    s = t(lambda: y.copy_(x), 10)
    rec("torch mps copy 2 GiB (read+write)", 2 * x.numel() * 2 / s / 1e9, "GB/s")
    s = t(lambda: x.sum(), 10)
    rec("torch mps sum 2 GiB (read)", x.numel() * 2 / s / 1e9, "GB/s")


def bench_mlx():
    import mlx.core as mx

    def t(fn, it):
        mx.eval(fn())
        t0 = time.perf_counter()
        for _ in range(it):
            mx.eval(fn())
        return (time.perf_counter() - t0) / it

    for dt, nm in ((mx.bfloat16, "bf16"), (mx.float16, "fp16"), (mx.float32, "fp32")):
        n = 8192 if dt != mx.float32 else 4096
        a = mx.random.normal((n, n)).astype(dt); b = mx.random.normal((n, n)).astype(dt)
        s = t(lambda: a @ b, 6)
        rec(f"mlx matmul {nm} {n}^3", 2 * n**3 / s / 1e12, "TFLOPS")
    for m, k, n in ((4096, 2048, 1024), (512, 2048, 1024), (64, 2048, 1024), (4096, 2048, 8192)):
        a = mx.random.normal((m, k)).astype(mx.bfloat16); w = mx.random.normal((n, k)).astype(mx.bfloat16)
        s = t(lambda: a @ w.T, 20)
        rec(f"mlx linear bf16 m{m} k{k} n{n}", 2 * m * k * n / s / 1e12, "TFLOPS")
        wq, sc, bi = mx.quantize(w, group_size=64, bits=8)
        s = t(lambda: mx.quantized_matmul(a, wq, sc, bi, transpose=True, group_size=64, bits=8), 20)
        rec(f"mlx quantized_matmul q8 g64 m{m} k{k} n{n}", 2 * m * k * n / s / 1e12, "TFLOPS")
    for nm, dt in (("int8", mx.int8),):
        try:
            a = mx.random.randint(-127, 127, (4096, 4096)).astype(dt)
            s = t(lambda: a @ a, 6)
            rec(f"mlx matmul {nm} 4096^3", 2 * 4096**3 / s / 1e12, "TOPS")
        except Exception as e:
            print(f"mlx matmul {nm}: not supported:", str(e).splitlines()[0][:100])
    # Grouped MoE GEMM: 256 experts, top-8, T tokens, sorted by expert (prefill layout)
    E, H, I = 256, 2048, 512
    wgu = mx.random.normal((E, 2 * I, H)).astype(mx.bfloat16) * 0.02
    qgu, sgu, bgu = mx.quantize(wgu, group_size=64, bits=8)
    for T in (512, 4096, 16384):
        x = mx.random.normal((T, H)).astype(mx.bfloat16)
        idx = mx.argsort(mx.random.uniform(shape=(T, E)), axis=-1)[:, :8]
        flat = idx.reshape(-1); order = mx.argsort(flat); rhs = flat[order]; lhs = order // 8
        xs = x[lhs][:, None, :]
        s = t(lambda: mx.gather_qmm(xs, qgu, sgu, bgu, rhs_indices=rhs, transpose=True, group_size=64, bits=8,
                                    sorted_indices=True), 10)
        rec(f"mlx gather_qmm q8 gate_up T{T} top8/256", 2 * T * 8 * H * 2 * I / s / 1e12, "TFLOPS")
        s = t(lambda: mx.gather_mm(xs, wgu.swapaxes(-1, -2), rhs_indices=rhs, sorted_indices=True), 10)
        rec(f"mlx gather_mm bf16 gate_up T{T} top8/256", 2 * T * 8 * H * 2 * I / s / 1e12, "TFLOPS")
    x = mx.random.normal((1024**3,)).astype(mx.bfloat16)
    s = t(lambda: x + 1, 10)
    rec("mlx x+1 2 GiB (read+write)", 2 * x.size * 2 / s / 1e9, "GB/s")
    s = t(lambda: x.sum(), 10)
    rec("mlx sum 2 GiB (read)", x.size * 2 / s / 1e9, "GB/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["torch", "mlx"])
    ap.add_argument("--json")
    a = ap.parse_args()
    t0 = time.time()
    if a.only in (None, "torch"):
        bench_torch()
    if a.only in (None, "mlx"):
        bench_mlx()
    print(f"total {time.time() - t0:.1f}s")
    if a.json:
        json.dump(RES, open(a.json, "w"), indent=1)
