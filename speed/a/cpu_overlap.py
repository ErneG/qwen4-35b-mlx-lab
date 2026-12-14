"""Check whether a single CPU BLAS thread can overlap a shared expert with GPU work."""

import os
import time

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import mlx.core as mx

from measure import record, system_state


def time_case(call):
    call()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000)
    return samples


def main():
    state = system_state()
    if "AC Power" not in state["power"]:
        raise RuntimeError("Run on AC power")
    mx.random.seed(655)
    m, k, n, shared = 2048, 2048, 12288, 512
    x = mx.random.normal((m, k)).astype(mx.float32)
    w = mx.random.normal((shared, k)).astype(mx.float32)
    main_w = mx.random.normal((n, k)).astype(mx.bfloat16)
    main_x = x.astype(mx.bfloat16)
    shared_w = w.astype(mx.bfloat16)
    mx.eval(x, w, main_w, main_x, shared_w)

    def cpu():
        return mx.matmul(x, w.T, stream=mx.cpu)

    def gpu_shared():
        return mx.matmul(main_x, shared_w.T, stream=mx.gpu)

    def gpu():
        return mx.matmul(main_x, main_w.T, stream=mx.gpu)

    def both_gpu():
        mx.eval(gpu(), gpu_shared())

    def overlap():
        a, b = gpu(), cpu()
        mx.async_eval(a, b)
        mx.eval(a, b)

    notes = {"before": state, "shape_gpu": [m, k, n], "shape_shared": [m, k, shared],
             "cpu_dtype": "fp32", "gpu_dtype": "bf16", "cpu_blas_thread_limit": os.environ["VECLIB_MAXIMUM_THREADS"]}
    for name, run in (("GPU only", both_gpu), ("CPU and GPU overlap", overlap), ("GPU only", both_gpu),
                      ("CPU shared projection", lambda: mx.eval(cpu())), ("GPU shared projection", lambda: mx.eval(gpu_shared()))):
        samples = time_case(run)
        reference = cpu()
        candidate = gpu_shared().astype(mx.float32)
        rel = (mx.linalg.norm(reference - candidate) / mx.linalg.norm(reference)).item()
        record(name, "matrix time", samples, "ms", control="GPU only" if name == "CPU and GPU overlap" else None,
               parity={"CPU_FP32_GPU_BF16_relative_l2": rel}, notes={**notes, "after": system_state()})


if __name__ == "__main__":
    main()
