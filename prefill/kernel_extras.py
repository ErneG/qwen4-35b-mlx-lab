#!/usr/bin/env python3
"""Kernel throughput at the real prefill shapes of ONE 2048-token chunk (ERN-636).

Answers: which number format gives the most FLOPs on M5 Max at the Qwen4 shapes, and how long each
component kernel takes per chunk. Short and bounded: a few iterations each, under 3 GB of memory.
Run: ~/models/rt/venv-mlx/bin/python kernel_extras.py [--json ../results/prefill/kernel-extras.json]
"""
import argparse, json, subprocess, time

import mlx.core as mx

RES = {}
T = 2048          # prefill chunk
H, I, E, K = 2048, 512, 256, 8


def busy():
    return bool(subprocess.run(["pgrep", "-f", "review.py"], capture_output=True).stdout.strip())


def rec(name, sec, flops=None):
    r = {"ms": round(sec * 1e3, 3)}
    if flops:
        r["tflops"] = round(flops / sec / 1e12, 2)
    RES[name] = r
    print(f"{name:60} {r['ms']:9.3f} ms" + (f" {r['tflops']:7.2f} TFLOPS" if flops else ""), flush=True)


def tm(fn, it=10):
    mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    return (time.perf_counter() - t0) / it


def formats():
    """Dense GEMM per weight format: the GDN in_proj shape (2048 -> 12288) and an expert-sized one."""
    for m, k, n in ((T, H, 12288), (T, H, 1024), (T, 4096, H)):
        a = (mx.random.normal((m, k)) * 0.1).astype(mx.bfloat16)
        w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
        f = 2 * m * k * n
        rec(f"dense bf16 m{m} k{k} n{n}", tm(lambda: a @ w.T), f)
        for mode, bits, gs in (("affine", 8, 64), ("affine", 4, 64), ("mxfp8", 8, 32), ("mxfp4", 4, 32), ("nvfp4", 4, 16)):
            try:
                q = mx.quantize(w, group_size=gs, bits=bits, mode=mode)
                q = list(q); wq, sc, bi = q[0], q[1], (q[2] if len(q) > 2 else None)
                fn = lambda: mx.quantized_matmul(a, wq, sc, bi, transpose=True, group_size=gs, bits=bits, mode=mode)
                rec(f"qmm {mode}{bits} g{gs} m{m} k{k} n{n}", tm(fn), f)
            except Exception as e:
                print(f"qmm {mode}{bits}: unsupported: {str(e).splitlines()[0][:90]}")
    try:
        a8 = mx.random.randint(-100, 100, (T, H)).astype(mx.int8)
        w8 = mx.random.randint(-100, 100, (12288, H)).astype(mx.int8)
        rec(f"int8 x int8 matmul m{T} k{H} n12288", tm(lambda: a8 @ w8.T), 2 * T * H * 12288)
    except Exception as e:
        print("mlx int8 matmul: unsupported:", str(e).splitlines()[0][:90])


def experts():
    """Routed experts of one layer for one chunk: gather_qmm gate_up + down, sorted (prefill layout)."""
    x = (mx.random.normal((T, H)) * 0.1).astype(mx.bfloat16)
    idx = mx.argsort(mx.random.uniform(shape=(T, E)), axis=-1)[:, :K]
    flat = idx.reshape(-1); order = mx.argsort(flat); rhs = flat[order]; lhs = order // K
    xs = x[lhs][:, None, :]
    f = 2 * T * K * H * 3 * I
    for mode, bits, gs in (("affine", 8, 64), ("affine", 4, 64), ("mxfp8", 8, 32), ("mxfp4", 4, 32)):
        try:
            wgu = (mx.random.normal((E, 2 * I, H)) * 0.02).astype(mx.bfloat16)
            wdn = (mx.random.normal((E, H, I)) * 0.02).astype(mx.bfloat16)
            qg = mx.quantize(wgu, group_size=gs, bits=bits, mode=mode); qd = mx.quantize(wdn, group_size=gs, bits=bits, mode=mode)
            qg = qg if len(qg) == 3 else (*qg, None); qd = qd if len(qd) == 3 else (*qd, None)
            del wgu, wdn
            kw = dict(transpose=True, group_size=gs, bits=bits, mode=mode, sorted_indices=True)

            def fn():
                gu = mx.gather_qmm(xs, *qg, rhs_indices=rhs, **kw)
                g, u = mx.split(gu, 2, axis=-1)
                return mx.gather_qmm(g * mx.sigmoid(g) * u, *qd, rhs_indices=rhs, **kw)
            rec(f"routed experts {mode}{bits} T{T} (gate_up+down)", tm(fn), f)
            del qg, qd
        except Exception as e:
            print(f"experts {mode}{bits}: unsupported: {str(e).splitlines()[0][:90]}")


def mixers():
    hk, hv, d = 16, 32, 128
    for B, TT in ((1, T), (32, 64)):
        q = (mx.random.normal((B, TT, hk, d)) * 0.08).astype(mx.bfloat16)
        k = (mx.random.normal((B, TT, hk, d)) * 0.08).astype(mx.bfloat16)
        v = mx.random.normal((B, TT, hv, d)).astype(mx.bfloat16)
        g = mx.exp(-mx.random.uniform(shape=(B, TT, hv)) * 0.5)
        b = mx.sigmoid(mx.random.normal((B, TT, hv))).astype(mx.bfloat16)
        rec(f"gated_delta_update core B{B} T{TT}", tm(lambda: mx.fast.gated_delta_update(q, k, v, g, b)))
    # QSA attention core: queries attend to at most 2048 keys; dense SDPA over a 2048-key window is the bound
    for ctx in (T, 2 * T):
        qa = (mx.random.normal((1, 16, T, 256)) * 0.1).astype(mx.bfloat16)
        ka = (mx.random.normal((1, 2, ctx, 256)) * 0.1).astype(mx.bfloat16)
        va = mx.random.normal((1, 2, ctx, 256)).astype(mx.bfloat16)
        msk = "causal" if ctx == T else None
        f = 4 * 16 * 256 * T * ctx / (2 if msk else 1)
        rec(f"sdpa 16q/2kv hd256 q{T} k{ctx} {'causal' if msk else 'full'}",
            tm(lambda: mx.fast.scaled_dot_product_attention(qa, ka, va, scale=256 ** -0.5, mask=msk)), f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    b0 = busy(); t0 = time.time()
    formats(); experts(); mixers()
    RES["_meta"] = {"noisy_review_running": b0 or busy(), "mlx": mx.__version__, "wall_s": round(time.time() - t0, 1)}
    print(RES["_meta"])
    if a.json:
        json.dump(RES, open(a.json, "w"), indent=1)
