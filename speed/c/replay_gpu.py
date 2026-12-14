"""Measure cache refill with greedy forwards and the supplied answer lengths."""

import argparse
from collections import deque
from pathlib import Path
import time

import mlx.core as mx

from bench import advance, engine, guard, host_state, load, prefill, record, stable_host
from levers import CONFIGS, install
from review_replay import historical_order, trace_rows


def replay(lm, prompts, lengths, width, quantum, mode, config):
    waiting = deque(enumerate(lengths))
    live = []
    cache = y = None
    useful = computed = steps = refills = 0
    prefill_s = decode_s = copy_s = 0.0
    checksum = 0
    with install(config):
        while waiting or live:
            guard()
            if not live or mode == "refill":
                new = [waiting.popleft() for _ in range(min(len(waiting), width - len(live)))]
                if new:
                    start = time.perf_counter()
                    incoming, first = prefill(lm, [prompts[index] for index, _ in new], force_batch=True)
                    mx.eval(first, [state.state for state in incoming])
                    prefill_s += time.perf_counter() - start
                    if not live:
                        cache, y = incoming, first
                    else:
                        start = time.perf_counter()
                        for current, other in zip(cache, incoming):
                            current.extend(other)
                            mx.eval(current.state)
                        y = mx.concatenate([y, first])
                        mx.eval(y)
                        copy_s += time.perf_counter() - start
                        refills += len(new)
                    live.extend(n for _, n in new)
                    del incoming, first

            next_stop = max(live) if mode == "fixed" else min(live)
            tick = min(32, next_stop if mode == "fixed" else (next_stop + quantum - 1) // quantum * quantum)
            start = time.perf_counter()
            y = advance(lm, cache, y, tick)
            decode_s += time.perf_counter() - start
            steps += tick
            computed += tick * len(live)
            useful += sum(max(0, min(n, tick)) for n in live)
            remaining = [n - tick for n in live]
            if mode == "fixed" and any(n > 0 for n in remaining):
                live = remaining
                continue
            keep = [i for i, n in enumerate(remaining) if n > 0]
            if len(keep) < len(live):
                # Include one real model output from each group in the result.
                checksum += int(y[0].item())
                if keep:
                    start = time.perf_counter()
                    keep_array = mx.array(keep)
                    for current in cache:
                        current.filter(keep_array)
                        mx.eval(current.state)
                    y = y[keep_array]
                    mx.eval(y)
                    copy_s += time.perf_counter() - start
                else:
                    cache = y = None
            live = [remaining[i] for i in keep]
    if useful != sum(lengths):
        raise RuntimeError(f"Expected {sum(lengths)} output tokens. Counted {useful}.")
    return dict(useful_tokens=useful, computed_tokens=computed, steps=steps,
                refills=refills, prefill_s=prefill_s, decode_s=decode_s,
                cache_copy_s=copy_s, checksum=checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--length-divisor", type=int, default=1)
    parser.add_argument("--quantum", type=int, default=32)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=["control"])
    parser.add_argument("--modes", nargs="+", choices=("fixed", "compact", "refill"), required=True)
    parser.add_argument("--prior", type=Path, help="Admit longer requests first using the preceding review")
    parser.add_argument("--blocks", type=int, default=1, help="Divide the trace into this many paired samples")
    options = parser.parse_args()
    rows = trace_rows(options.review)
    divisor = options.length_divisor
    if options.width < 1 or divisor < 1 or not 1 <= options.quantum <= 32 or not 1 <= options.blocks <= 650:
        parser.error("Use positive width and divisor, and quantum between 1 and 32.")
    lm, tok = load()
    prompts = engine.bench_prompts(tok, len(rows))
    by_id = {(row["set"], row["id"]): prompt for row, prompt in zip(rows, prompts)}
    for config in options.configs:
        history = historical_order(rows, options.prior) if options.prior else []
        for sample in range(options.blocks):
            block = rows[sample::options.blocks]
            keyset = {(row["set"], row["id"]) for row in block}
            ordered = [row for row in history if (row["set"], row["id"]) in keyset]
            for leg, mode in enumerate(options.modes):
                group = ordered if mode == "refill" and ordered else block
                group_prompts = [by_id[(row["set"], row["id"])] for row in group]
                lengths = [(row["out_tokens"] + divisor - 1) // divisor for row in group]
                before = host_state()
                mx.clear_cache()
                start = time.perf_counter()
                result = replay(lm, group_prompts, lengths, options.width, options.quantum, mode, config)
                elapsed = time.perf_counter() - start
                after = host_state()
                label = "historical-refill" if group is ordered else mode
                rate = result["useful_tokens"] / elapsed
                record(options.output, f"{config}-b{options.width}-{label}/effective-decode",
                       rate, "tok/s", [rate],
                       "Real greedy model forwards on short prompts. Scaled stop lengths come from the review trace.",
                       control=f"{config}-b{options.width}-fixed", divisor=divisor, quantum=options.quantum,
                       elapsed_s=elapsed, sample=sample, leg=leg, prompts=len(group),
                       host_before=before, host_after=after, valid=stable_host(before, after), **result)


if __name__ == "__main__":
    main()
