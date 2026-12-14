"""Measure dense matmul with its output evaluated on every timed call."""

import argparse
import json
from pathlib import Path
import subprocess
import time

import mlx.core as mx
import torch

from measure import record, system_state


def measure(call, sync, operations):
    sync(call())
    rates = []
    for _ in range(5):
        start = time.perf_counter()
        sync(call())
        rates.append(operations / (time.perf_counter() - start))
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--shape", type=int, nargs=3, default=(2048, 2048, 12288), metavar=("M", "K", "N"))
    parser.add_argument("--formats", nargs="+", choices=("fp16", "bf16", "int8", "fp8"),
                        default=("fp16", "bf16", "int8", "fp8"))
    args = parser.parse_args()
    m, k, n = args.shape
    operations = 2 * m * k * n / 1e12
    host = system_state()
    if "AC Power" not in host["power"]:
        raise RuntimeError("Run on AC power")
    torch.set_num_threads(1)
    mx.random.seed(655)
    torch.manual_seed(655)
    for mode in args.formats:
        a, b = None, None
        if mode in ("fp16", "bf16", "fp8"):
            dtype = mx.float16 if mode == "fp16" else mx.bfloat16
            a = mx.random.normal((m, k)).astype(dtype)
            b = mx.random.normal((n, k)).astype(dtype)
            mx.eval(a, b)
            control = lambda: measure(lambda: a @ b.T, mx.eval, operations)
            control_name = f"MLX stock {'bf16' if mode == 'fp8' else mode}"
        else:
            a = torch.randint(-31, 32, (m, k), device="mps", dtype=torch.int8)
            b = torch.randint(-31, 32, (k, n), device="mps", dtype=torch.int8)
            torch.mps.synchronize()
            control = lambda: measure(lambda: torch._int_mm(a, b), lambda _: torch.mps.synchronize(), operations)
            control_name = "Torch MPS INT8"
        unit = "TOPS" if mode == "int8" else "TFLOPS"
        info = {"shape_mkn": [m, k, n], "before": host, "clock": "wall", "series": mode}
        record(control_name, "matmul", control(), unit, notes=info)
        invocation = [str(args.binary), str(args.library), mode, str(m), str(k), str(n)]
        try:
            result = subprocess.run(invocation, check=True, text=True, capture_output=True, timeout=30)
            data = json.loads(result.stdout)
            parity = {"max_abs_reference_error": data["max_abs_reference_error"], "output_cells_checked": 25}
            after = system_state()
            record(f"Metal register {mode}", "matmul", data["wall_samples"], unit,
                   control=control_name, parity=parity, notes={**info, "after": after})
            record(f"Metal register {mode}", "GPU matmul", data["samples"], unit,
                   parity=parity, notes={**info, "after": after, "clock": "GPU"})
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            reason = error.stderr or str(error)
            if isinstance(reason, bytes):
                reason = reason.decode(errors="replace")
            record(f"Metal register {mode}", "failed runs", [1], "count", control=control_name,
                   notes={**info, "after": system_state(), "error": reason})
        record(control_name, "matmul", control(), unit, notes={**info, "after": system_state()})
        del a, b
        mx.clear_cache()
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
