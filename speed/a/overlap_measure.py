"""Record native GPU, ANE and SME projection timings."""

import argparse
from pathlib import Path
import subprocess

from measure import record, system_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("metallib", type=Path)
    parser.add_argument("modes", nargs="+", choices=("sme", "ane"))
    args = parser.parse_args()
    for mode in args.modes:
        before = system_state()
        if "AC Power" not in before["power"] or int(before["memory"].split()[-1].rstrip("%")) < 20:
            raise RuntimeError(f"Need AC power and room for the overlap probe. {before}")
        notes = {"before": before, "wide_mkn": [2048, 2048, 12288], "narrow_mkn": [2048, 2048, 512],
                 "input_layout": "prepacked before timing"}
        try:
            completed = subprocess.run(
                [str(args.binary), mode, str(args.metallib)],
                text=True, capture_output=True, timeout=100, check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            record(f"native {mode.upper()} setup", "failed runs", [1], "count",
                   notes={**notes, "error": str(error.stderr or error), "after": system_state()})
            continue
        samples = []
        block = 0
        for line in completed.stdout.splitlines():
            path, raw = line.split()
            if path != "max_error":
                samples.append(float(raw))
                continue
            actual = ("gpu", mode, "gpu")[block]
            if len(samples) != 5:
                raise RuntimeError("The projection probe did not return five samples")
            name = "GPU and GPU" if actual == "gpu" else f"GPU and {actual.upper()}"
            record(f"native {name}", "projection wall time", samples, "ms",
                   control="native GPU and GPU" if actual != "gpu" else None,
                   parity={"max_abs_error": float(raw), "checked_cells": 50},
                   notes={**notes, "series": mode, "after": system_state()})
            samples = []
            block += 1
        if block != 3:
            raise RuntimeError("The projection probe did not return three timed blocks")


if __name__ == "__main__":
    main()
