"""Summarize paired live replay and the separate full-length estimate."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(replay):
    groups = defaultdict(list)
    for row in rows(replay):
        groups[row["sample"]].append(row)
    samples = []
    for _, group in sorted(groups.items()):
        group.sort(key=lambda row: row["leg"])
        if len(group) != 3 or not all(row["valid"] for row in group):
            continue
        first, candidate, last = group
        if len({row["useful_tokens"] for row in group}) != 1:
            raise ValueError("The paired runs must process the same useful tokens.")
        if "historical-refill" not in candidate["name"] or any("fixed" not in r["name"] for r in (first, last)):
            raise ValueError("Expected fixed, historical refill, fixed.")
        control = statistics.mean([first["elapsed_s"], last["elapsed_s"]])
        samples.append({
            "control_s": control, "refill_s": candidate["elapsed_s"],
            "speedup": control / candidate["elapsed_s"],
            "fixed_computed_tokens": first["computed_tokens"],
            "refill_computed_tokens": candidate["computed_tokens"],
            "useful_tokens": candidate["useful_tokens"], "cache_copy_s": candidate["cache_copy_s"],
            "prefill_s": candidate["prefill_s"], "prompts": candidate["prompts"],
        })
    if not samples:
        raise ValueError("No complete stable pairs.")
    total = {key: sum(row[key] for row in samples) for key in samples[0] if key != "speedup"}
    return {**total, "n": len(samples), "median_speedup": statistics.median(r["speedup"] for r in samples),
            "median_cut": statistics.median(1 - r["refill_s"] / r["control_s"] for r in samples),
            "samples": samples}


def context_tax(path):
    cases = defaultdict(list)
    for row in rows(path):
        if row.get("valid"):
            cases[row["batch"], row["context"]].append(row)
    costs = []
    for (batch, context), candidates in cases.items():
        if context <= 32 or len(cases[batch, 32]) < 2:
            continue
        short = statistics.mean(batch / r["value"] for r in cases[batch, 32])
        long = statistics.mean(batch / r["value"] for r in candidates)
        costs.append({"batch": batch, "context": context, "short_ms": short * 1000, "long_ms": long * 1000,
                      "seconds_per_padded_position": max(0, long - short) / (batch * (context - 32))})
    return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--context", type=Path)
    args = parser.parse_args()
    observed = paired(args.replay)
    projected = next(row for row in rows(args.projection)
                     if row["mode"] == "previous-long-first" and row["width"] == 256)
    costs = context_tax(args.context) if args.context else []
    result = {"observed_scaled": observed, "projected_unscaled": projected, "measured_context_pairs": costs}
    if costs:
        padded_steps = projected["padded_position_steps"] - 34 * projected["computed_tokens"]
        penalties = [padded_steps * row["seconds_per_padded_position"] for row in costs]
        result["linear_context_sensitivity_s"] = [
            projected["seconds"] + penalty + observed["prefill_s"] for penalty in (min(penalties), max(penalties))
        ]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
