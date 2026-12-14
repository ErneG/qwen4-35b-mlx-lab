"""ERN-649: GatedDeltaNet decode step (T=1) at large batch: mlx_vlm per-token kernel vs mx.fast.gated_delta_update.
Shapes of Qwen4-35B-A3B: Hk=16, Hv=32, Dk=Dv=128, fp32 state [B, Hv, Dv, Dk]. Reports ms per layer-step and GB/s
of state traffic (read + write = 2 x 4 B x B x Hv x Dv x Dk)."""
import sys, time
import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta as GD

Hk, Hv, D = 16, 32, 128


def tm(fn, it=20):
    mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    return (time.perf_counter() - t0) / it * 1e3


for B in [int(x) for x in sys.argv[1:]] or [32, 128, 256]:
    q = mx.random.normal((B, 1, Hk, D)).astype(mx.bfloat16) * 0.1
    k = mx.random.normal((B, 1, Hk, D)).astype(mx.bfloat16) * 0.1
    v = mx.random.normal((B, 1, Hv, D)).astype(mx.bfloat16)
    g = mx.random.uniform(0.9, 1.0, (B, 1, Hv))
    beta = mx.random.uniform(0, 1, (B, 1, Hv)).astype(mx.bfloat16)
    st = mx.random.normal((B, Hv, D, D)) * 0.01
    mx.eval(q, k, v, g, beta, st)
    a = tm(lambda: GD.gated_delta_kernel(q, k, v, g, beta, st, None))
    b = tm(lambda: mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=st))
    o1, s1 = GD.gated_delta_kernel(q, k, v, g, beta, st, None)
    o2, s2 = mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=st)
    err = float(mx.max(mx.abs(s1 - s2)).item())
    gb = 2 * 4 * B * Hv * D * D / 1e9
    print(f"B={B}: vlm kernel {a:.3f} ms ({gb / a * 1e3:.0f} GB/s)  mx.fast {b:.3f} ms ({gb / b * 1e3:.0f} GB/s)  "
          f"max|dstate| {err:.2e}  x30 layers: {a * 30:.1f} vs {b * 30:.1f} ms", flush=True)
