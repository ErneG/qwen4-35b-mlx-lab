"""Use the shared Metal kernels to check the padded expert tile cost."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess

from bench import guard, host_state, record, stable_host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before = host_state()
    guard()
    for k, n in ((2048, 1024), (512, 2048)):
        for mode in ("bf16", "int8", "bf16"):
            start = host_state()
            kernel = subprocess.run(
                [str(args.binary), str(args.library), mode, "64", str(k), str(n)],
                check=True, text=True, capture_output=True, timeout=30,
            )
            after = host_state()
            value = json.loads(kernel.stdout)
            samples = value["samples"]
            record(
                args.output, f"{mode}-64x{k}x{n}/tensor-rate", statistics.median(samples),
                "TOPS" if mode == "int8" else "TFLOPS", samples,
                "Shared register tensor kernel. GPU time. A 24-row mean expert group fills 24 of 64 rows.",
                control=f"bf16-64x{k}x{n}", host_before=start, host_after=after,
                valid=stable_host(before, after), samples=samples,
                expected_useful_rate=statistics.median(samples) * 24 / 64,
                parity={"max_abs_error_25_output_cells": value["max_abs_reference_error"]},
            )


if __name__ == "__main__":
    main()
