"""Profile the largest safe control sizes, then compare decode changes."""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from bench import engine, load
from levers import CONFIGS, measure
from step_split import profile

ORDER = ["control", "packed-fp32", "control", "packed-bf16", "control",
         "packed-fp16", "control", "glue", "control", "fp16-glue", "control"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--profile-sizes", type=int, nargs="+")
    parser.add_argument("--order", choices=CONFIGS, nargs="+", default=ORDER)
    args = parser.parse_args()
    measured = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    sizes = {row["batch"] for row in measured if row["valid"] and row["batch"] >= 32}
    if not sizes:
        raise ValueError("The baseline has no valid batch at or above 32.")
    batch = args.batch or max(size for size in sizes if size <= 256)
    if batch not in sizes:
        raise ValueError(f"No valid control at batch {batch}.")
    lm, tok = load()
    profile_sizes = args.profile_sizes or sorted({min(batch, 128), batch} & sizes)
    for size in profile_sizes:
        if size not in sizes:
            raise ValueError(f"No valid profile control at batch {size}.")
        profile(lm, tok, size, args.profile)
        mx.clear_cache()
    prompts = engine.bench_prompts(tok, batch)
    for index, name in enumerate(args.order):
        measure(lm, prompts, name, 6, args.output, index)


if __name__ == "__main__":
    main()
