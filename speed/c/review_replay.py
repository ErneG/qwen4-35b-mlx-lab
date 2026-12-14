"""Replay observed answer lengths with measured short-context decode rates."""

import argparse
from bisect import bisect_right
from collections import deque
import json
from pathlib import Path


def trace_rows(path):
    rows = json.loads(path.read_bytes())["rows"]
    keys = [(row["set"], row["id"]) for row in rows]
    if len(set(keys)) != 650 or len(keys) != 650:
        raise ValueError(f"{path} must have 650 distinct review requests.")
    if any(type(row["out_tokens"]) is not int or not 1 <= row["out_tokens"] <= 16384 for row in rows):
        raise ValueError(f"{path} has an invalid output length.")
    return rows


def historical_order(rows, prior):
    earlier = {(row["set"], row["id"]): row["out_tokens"] for row in trace_rows(prior)}
    now = {(row["set"], row["id"]) for row in rows}
    if earlier.keys() != now:
        raise ValueError("The previous review must contain the same requests.")
    return sorted(rows, key=lambda row: earlier[(row["set"], row["id"])], reverse=True)


def seconds_per_step(rates, batch):
    sizes = sorted(rates)
    i = bisect_right(sizes, batch)
    lo, hi = sizes[max(0, i - 1)], sizes[min(i, len(sizes) - 1)]
    if lo == hi:
        return lo / rates[lo]
    return (lo / rates[lo] * (hi - batch) + hi / rates[hi] * (batch - lo)) / (hi - lo)


def replay(lengths, rates, width, mode, quantum):
    waiting = deque((length, 0) for length in lengths)
    live = []
    steps = 0
    seconds = 0.0
    charged = 0
    useful = 0
    peak_padded_positions = 0
    padded_position_steps = 0
    # Ten QSA layers. BF16 K/V have two heads of width 256. The index has width 128.
    bytes_per_qsa_position = 10 * (2 * 2 * 256 + 128) * 2
    while waiting or live:
        if not live or mode == "refill":
            while waiting and len(live) < width:
                live.append(waiting.popleft())
        batch = len(live)
        remaining = [length for length, _ in live]
        interval = max(remaining) if mode == "fixed" else min(remaining)
        tick = (interval + quantum - 1) // quantum * quantum if mode != "fixed" else interval
        max_context = 34 + max(age for _, age in live)
        peak_padded_positions = max(peak_padded_positions, batch * (max_context + tick))
        padded_position_steps += batch * (tick * max_context + tick * (tick - 1) // 2)
        if mode == "fixed":
            useful += sum(remaining)
            live = []
        else:
            useful += sum(min(n, tick) for n in remaining)
            live = [(n - tick, age + tick) for n, age in live if n > tick]
        charged += batch * tick
        steps += tick
        seconds += tick * seconds_per_step(rates, batch)
    assert useful == sum(lengths)
    return {
        "mode": mode, "width": width, "quantum": quantum,
        "useful_tokens": useful, "computed_tokens": charged, "steps": steps,
        "seconds": seconds, "effective_tok_s": useful / seconds,
        "peak_padded_qsa_gib": peak_padded_positions * bytes_per_qsa_position / 1024**3,
        "padded_position_steps": padded_position_steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--rates", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    parser.add_argument("--quantum", type=int, default=32)
    parser.add_argument("--prior", type=Path)
    options = parser.parse_args()
    rows = trace_rows(options.review)
    lengths = [row["out_tokens"] for row in rows]
    rate_rows = [json.loads(line) for line in options.rates.read_text().splitlines()]
    rates = {row["batch"]: row["median"] for row in rate_rows if row.get("valid") and row["metric"] == "decode"}
    if max(options.widths) > max(rates):
        raise ValueError("Replay width exceeds the largest valid measured batch.")
    for width in options.widths:
        for mode in ("fixed", "compact", "refill"):
            print(json.dumps(replay(lengths, rates, width, mode, options.quantum)))
        if options.prior:
            ordered = historical_order(rows, options.prior)
            for label, sequence in (
                ("previous-long-first", ordered),
                ("oracle-long-first", sorted(rows, key=lambda row: row["out_tokens"], reverse=True)),
            ):
                result = replay([row["out_tokens"] for row in sequence], rates, width, "refill", options.quantum)
                print(json.dumps({**result, "mode": label}))


if __name__ == "__main__":
    main()
