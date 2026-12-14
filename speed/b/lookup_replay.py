#!/usr/bin/env python3
"""Replay prompt lookup on saved greedy output IDs without a model load."""

import json
import statistics
import struct

from bench_splash import HERE, append_measurement

RUNS = HERE / "runs"


def matches(tokens):
    """Find the most recent occurrence of the longest suffix at each anchor."""
    recent = {}
    for anchor in range(len(tokens)):
        match = None
        for length in range(3, min(64, anchor + 1) + 1):
            key = tuple(tokens[anchor - length + 1:anchor + 1])
            previous = recent.get(key)
            if previous is not None:
                match = previous
            recent[key] = anchor
        yield match


def replay(prompt, output, steps=7):
    tokens = prompt + output
    prior = list(matches(tokens))
    cycles = accepted = hits = 0
    anchor = len(prompt)
    while anchor < len(tokens):
        cycle_accepts = 0
        end = prior[anchor]
        if end is not None:
            hits += 1
            available = min(steps, len(tokens) - anchor - 1, anchor - end)
            for i in range(1, available + 1):
                if tokens[end + i] != tokens[anchor + i]:
                    break
                cycle_accepts += 1
        cycles += 1
        accepted += cycle_accepts
        anchor += cycle_accepts + 1
    return {"cycles": cycles, "hits": hits, "accepted": accepted,
            "tokens_per_cycle": len(output) / cycles}


if __name__ == "__main__":
    results = []
    for i, prompt_file in enumerate(sorted((RUNS / "prompts").glob("alpaca-*.txt"))):
        prompt = [int(token) for token in prompt_file.read_text().split()]
        output = [token for token, in struct.iter_unpack(
            "<I", (RUNS / "parity-all" / f"{i}.tokens").read_bytes()
        )]
        if len(output) != 128:
            raise RuntimeError(f"Incomplete output for prompt {i}")
        results.append(replay(prompt, output))
    rates = [row["tokens_per_cycle"] for row in results]
    append_measurement("lookup replay", "tokens per cycle", rates, "tok/cycle",
                       "parity-all token IDs", None,
                       "Offline replay. Longest suffix 3 to 64, at most seven proposals.")
    (RUNS / "lookup.json").write_text(json.dumps(results, indent=2) + "\n")
    print(len(results), "prompts. Median", statistics.median(rates), "tok/cycle.")
