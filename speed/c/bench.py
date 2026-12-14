"""Measure live greedy decode with the ERN-649 prompts and patches."""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "batch"))
import fast_patches
import mlx_batch_decode as engine

GIB = 1024**3
MEMORY_CEILING = 106 * GIB


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def host_state():
    thermal = command("pmset", "-g", "therm")
    return {
        "thermal": thermal,
        "pressure": int(command("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
        "power": command("pmset", "-g", "batt").splitlines()[0],
        "swap": command("sysctl", "-n", "vm.swapusage"),
        "memory_pressure": command("memory_pressure", "-Q").splitlines()[-1],
        "load": command("uptime"),
    }


def guard():
    pressure = int(command("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
    active = mx.get_active_memory()
    if pressure != 1 or active > MEMORY_CEILING:
        raise MemoryError(f"pressure={pressure}, MLX active={active / GIB:.1f} GiB")


def stable_host(before, after):
    def swap_used(state):
        return float(re.search(r"used = (\d+\.\d+)M", state["swap"])[1])

    return (
        before["thermal"] == after["thermal"]
        and before["power"] == after["power"]
        and before["pressure"] == after["pressure"] == 1
        and swap_used(after) <= swap_used(before) + 512
    )


def load(ple_mode=None):
    state = host_state()
    print(json.dumps({"host_before": state}), flush=True)
    if "AC Power" not in state["power"] or "No thermal warning" not in state["thermal"]:
        raise RuntimeError("Run on AC power with normal thermal status.")
    mx.set_cache_limit(2 * GIB)
    mx.set_memory_limit(MEMORY_CEILING)
    guard()
    model, processor = engine.load(str(engine.D), lazy=True)
    lm = model.language_model
    tok = getattr(processor, "tokenizer", processor)
    lm._supports_batch_invariant_decode = lambda: False
    fast_patches.gdn()
    if ple_mode is None:
        ple_mode = "mapped" if os.environ.get("LANE_C_MAPPED_PLE") == "1" else "joined"
    if ple_mode == "mapped":
        sys.path.insert(0, str(ROOT / "speed/a"))
        from mapped_ple import install

        install(lm, engine.D)
        print("Mapped PLE passed the checkpoint boundary row check.", flush=True)
    elif ple_mode == "joined":
        join_ple(lm)
    elif ple_mode != "checkpoint":
        raise ValueError(f"Unknown PLE mode: {ple_mode}.")
    guard()
    return lm, tok


def join_ple(lm):
    result = fast_patches.ple(lm)
    if not result.startswith("ok:"):
        raise RuntimeError(f"Joined PLE setup failed: {result}")
    print(f"PLE {result}", flush=True)


def prefill(lm, prompts, *, last_logits=False, force_batch=False, prepare_cache=None):
    caches, first = [], []
    for index, prompt in enumerate(prompts):
        if index % 16 == 0:
            guard()
        if last_logits:
            cache = lm.make_cache()
            y = lm(mx.array([prompt]), cache=cache).logits[:, -1] + 0
            mx.eval(y, [c.state for c in cache])
        else:
            cache, y = engine.prefill_rows(lm, [prompt])
        if prepare_cache is not None:
            prepare_cache(cache)
        caches.append(cache)
        first.append(y)
    if len(caches) == 1 and not force_batch:
        return caches[0], first[0]

    return merge_rows(caches), mx.concatenate(first)


def merge_rows(caches):
    merged = []
    for layer in range(len(caches[0])):
        column = [row[layer] for row in caches]
        cache = type(column[0]).merge(column)
        mx.eval(cache.state)
        for row in caches:
            row[layer] = None
        del column
        merged.append(cache)
        guard()
    return merged


def advance(lm, cache, y, steps):
    for _ in range(steps):
        logits = lm(y[:, None], cache=cache).logits[:, -1]
        y = mx.argmax(logits, axis=-1)
        mx.async_eval(y)
    mx.eval(y, [c.state for c in cache])
    return y


def record(output, name, value, unit, values, notes, **extra):
    row = {
        "lane": "c", "name": name, "metric": name.split("/")[-1],
        "value": value, "unit": unit, "n": len(values),
        "median": statistics.median(values) if values else None,
        "control": extra.pop("control", None), "parity": extra.pop("parity", None),
        "notes": notes, "time": datetime.now().astimezone().isoformat(),
        **extra,
    }
    encoded = json.dumps(row) + "\n"
    with output.open("a") as f:
        f.write(encoded)
    with (ROOT / "results/speed-ledger.jsonl").open("a") as f:
        f.write(encoded)
    print(encoded, end="", flush=True)


def baseline(lm, tok, args):
    mapped = os.environ.get("LANE_C_MAPPED_PLE") == "1"
    label = "mapped-ple" if mapped else "baseline"
    for batch in args.sizes:
        before = host_state()
        mx.clear_cache()
        mx.reset_peak_memory()
        started = time.perf_counter()
        try:
            cache, y = prefill(lm, engine.bench_prompts(tok, batch))
            mx.eval(y)
            prefill_seconds = time.perf_counter() - started
            y = advance(lm, cache, y, 8)
            samples = []
            for index in range(args.samples):
                guard()
                steps = (args.steps + index) // args.samples
                started = time.perf_counter()
                y = advance(lm, cache, y, steps)
                samples.append(batch * steps / (time.perf_counter() - started))
            guard()
            token_min, token_max = mx.min(y).item(), mx.max(y).item()
            if token_min < 0 or token_max >= len(tok):
                raise ValueError(f"invalid output IDs {token_min} to {token_max}")
            after = host_state()
            valid = stable_host(before, after)
            record(
                args.output, f"{label}-b{batch}/decode", statistics.median(samples), "tok/s", samples,
                "Contiguous windows after eight warm steps. One new token per row per forward.",
                batch=batch, steps=args.steps, samples=samples, valid=valid, host_before=before, host_after=after,
                prefill_s=prefill_seconds, peak_gib=mx.get_peak_memory() / GIB, token_range=[token_min, token_max],
                ple="mapped" if mapped else "joined",
            )
            del cache, y
            if not valid:
                break
        except MemoryError as error:
            record(args.output, f"{label}-b{batch}/memory-stop", None, None, [], str(error), batch=batch, valid=False)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples <= args.steps or min(args.sizes) < 1:
        parser.error("Use positive batch sizes and one or more steps per sample.")
    try:
        lm, tok = load()
    except MemoryError as error:
        record(args.output, "baseline/load-memory-stop", None, None, [], str(error),
               host_after=host_state(), valid=False)
        raise
    baseline(lm, tok, args)


if __name__ == "__main__":
    main()
