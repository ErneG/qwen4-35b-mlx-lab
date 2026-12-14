"""Time either key-window decode or an allocator change from one shared prefill."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import wide_greedy as wide
from wide_greedy import batch, available, fingerprint, require, MODES, STEPS, WINDOW
from batch_gate import summarize
from fused_timing import restore

PAIRS = 5
CACHE_MIB = (128, 512, 1024, 2048)
WORKLOAD = ("identity", "batch", "steps", "inputs", "names", "lengths", "unique")


def baseline(width):
    require(width in wide.WIDTHS, "Unsupported width")
    path = wide.RESULTS / f"expo-wide-{width}.json"
    saved = json.loads(path.read_text())
    wide.audit(saved)
    require(saved["batch"] == width and saved["identity"]["adapter"] == batch.ADAPTER.name
            and saved["runs"][0]["mode"] == "greedy", "Expected an independent custom control")
    return saved


def capture(lm, cache, token, hidden):
    """Retain the evaluated arrays. Discard mutable cache containers."""
    states = []
    width = len(token)
    recurrent = 0
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if layer.is_linear:
            require(entry.left_padding is None and entry.lengths is None and not entry.history_capacity
                    and entry[1].shape == (width, 32, 128, 128), "Unexpected recurrent metadata")
            recurrent += 1
        else:
            require(entry._idx == entry.index_offset and not hasattr(entry, "trim_right"),
                    "Expected a new batch attention cache")
        states.append(tuple(entry.state))
    require(width in wide.WIDTHS and len(states) == 40 and recurrent == 30, "Unexpected snapshot size")
    return states, token, hidden, lm._position_ids, lm._rope_deltas


def signature(mx, snapshot, digest):
    """Sample edges without copying full states. The output checks cover all rows and state bytes."""
    def sample(value):
        if isinstance(value, (tuple, list)):
            return tuple(map(sample, value))
        if not isinstance(value, mx.array) or not value.size:
            return value
        # Slice before flattening. A strided view must never pack the entire batch.
        first = tuple(slice(0, 1) for _ in value.shape[:-1]) + (slice(0, 64),)
        last = tuple(slice(-1, None) for _ in value.shape[:-1]) + (slice(-64, None),)
        return (value.shape, value[first], value[last]) if value.ndim else value
    return digest(sample(snapshot))


def labels(data):
    if data.get("allocator_only", False):
        require(data["allocator_only"] is True and data["cache_mib"] > 128, "Need a higher cache limit")
        return ("greedy", "larger_cache")
    return MODES


def schedule(data):
    base, candidate = labels(data)
    for group, mode in wide.schedule(PAIRS):
        yield group, base if mode == "greedy" else candidate


def cache_limit(data, mode):
    if data.get("allocator_only") and mode == "greedy":
        return 128
    return data["cache_mib"]


def check_run(data, run, ref):
    require(run["initial"] == data["initial"] and "prefill_s" not in run
            and all(run[k] == ref[k] for k in ("state", "attention", "output")),
            "Changed snapshot, output or cache against independent control")
    # The standard leg clocks the pipeline call separately. Here that call only restores the cache.
    if data.get("allocator_only"):
        require(run["cache_mib"] == cache_limit(data, run["mode"]), "Wrong allocator setting")
    mode = "greedy" if run["mode"] == "larger_cache" else run["mode"]
    wide.check_run(data, dict(run, mode=mode, prefill_s=run["restore_s"]))


def audit(data):
    require("invalid" not in data and data["deploy"] is False and data["paced"] is False
            and type(data["paced_prefill"]) is bool and data["prefills"] == 1
            and data["pairs"] == PAIRS and data["window"] == WINDOW and data["steps"] == STEPS
            and data["cache_mib"] in CACHE_MIB and math.isfinite(data["prefill_s"])
            and data["prefill_s"] > 0 and data["initial"] == data["final"]
            and re.fullmatch("[0-9a-f]{64}", data["initial"]), "Interrupted or unsupported timing run")
    saved = baseline(data["batch"])
    require(all(data[k] == saved[k] for k in WORKLOAD), "Different control workload")
    trials = [(group, r) for group in ("warmup", "runs") for r in data[group]]
    require([(group, r["mode"]) for group, r in trials] == list(schedule(data)),
            "Missing or out-of-order decode")
    host = data["host"]
    minimum = data["batch"]//4 * (1 + data["paced_prefill"])
    minimum += len(trials) * (wide.ATTENTION + 5 + STEPS//4)
    require(type(host.get("checks")) is int and host["checks"] >= minimum
            and 45 <= host.get("start_free_pct", -1) <= 100
            and 12 <= host.get("min_free_pct", -1) <= host["start_free_pct"]
            and 0 <= host.get("max_swap_growth_mib", -1) <= 512,
            "Incomplete checks or memory pressure")
    for _, run in trials:
        check_run(data, run, saved["runs"][0])
    modes = labels(data)
    candidate = modes[1]
    times = {mode: [r["seconds"] for r in data["runs"] if r["mode"] == mode] for mode in modes}
    rates = {mode: summarize([data["batch"]*STEPS/t for t in values]) for mode, values in times.items()}
    return dict(exact=True, tps=rates, seconds={m: summarize(v) for m,v in times.items()},
                wins=sum(k < g for k, g in zip(times[candidate], times["greedy"], strict=True)),
                separated=max(times[candidate]) < min(times["greedy"]),
                peak_gib=max(r["peak_gib"] for _,r in trials), deploy=False,
                scope="Decode only. Excludes load, prefill, restoration, host checks, hashes, warmups and continuation.")


def trial(mx, lm, ids, host, data, mode, snapshot, types, digest):
    """Replace only the singleton prefill call in the private greedy measurement."""
    restored = []
    def reset(model, prompts, before, overlap):
        require(not restored and model is lm and prompts is ids and before == host and not overlap,
                "Unexpected prefill call")
        values = restore(mx, lm, types, snapshot)
        actual = signature(mx, capture(lm, *values), digest)
        require(actual == data["initial"], "Changed snapshot before generation")
        restored.append(actual)
        return values
    with patch.object(batch, "pipeline", reset):
        run = wide.measure(lm, ids, host, mode, data)
    require(restored == [data["initial"]], "Missing snapshot restoration")
    run.update(initial=restored[0], restore_s=run.pop("prefill_s"))
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--batch", type=int, choices=wide.WIDTHS, default=384)
    parser.add_argument("--cache-mib", type=int, choices=CACHE_MIB, default=128)
    parser.add_argument("--allocator-only", action="store_true", help="Compare greedy at 128 MiB with greedy at --cache-mib")
    parser.add_argument("--paced-prefill", action="store_true")
    parser.add_argument("--rest", type=int, choices=range(61), default=0, metavar="SECONDS")
    args = parser.parse_args()
    require(bool(args.out) != bool(args.audit), "Choose new result or saved run")
    if args.audit:
        print(json.dumps(audit(json.loads(args.audit.read_text())), indent=2))
        return
    saved = baseline(args.batch)
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    guard = batch.guard
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    import native_mtp
    from prefill_grouped import digest

    free = available(True)
    stats = dict(start_free_pct=free, min_free_pct=free, max_swap_growth_mib=0, checks=0)
    data = dict(deploy=False, batch=args.batch, steps=STEPS, pairs=PAIRS, window=WINDOW, paced=False,
                paced_prefill=args.paced_prefill, rest_s=args.rest, cache_mib=args.cache_mib,
                host=stats, warmup=[], runs=[], allocator_only=args.allocator_only)
    labels(data)
    def checked(before):
        reading = guard(before)
        memory_check()
        stats["checks"] += 1
        stats["min_free_pct"] = min(stats["min_free_pct"], available())
        stats["max_swap_growth_mib"] = max(stats["max_swap_growth_mib"], reading[1] - host[1])
        return reading
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = batch.load_model(False)
            mx.set_cache_limit(args.cache_mib * 1024**2)
            mx.clear_cache()
            checked(host)
            names, ids = batch.prompts(tok, args.batch)
            data.update(inputs=fingerprint(ids), names=names, lengths=list(map(len, ids)),
                        unique=len(set(map(tuple, ids))))
            require(all(data[k] == saved[k] for k in WORKLOAD), "Mismatched control")
            start = time.perf_counter()
            with patch.object(batch, "guard", checked):
                cache, token, hidden = batch.pipeline(lm, ids, host, False, rest=.6 if args.paced_prefill else 0)
            mx.eval(token, hidden, [c.state for c in cache])
            data.update(prefills=1, prefill_s=time.perf_counter()-start)
            snapshot = capture(lm, cache, token, hidden)
            types = list(map(type, cache))
            del cache, token, hidden
            data["initial"] = signature(mx, snapshot, digest)
            checked(host)
            print("prefilled", data["prefill_s"], stats, flush=True)
            for group, mode in schedule(data):
                if args.rest and (data["warmup"] or data["runs"]):
                    time.sleep(args.rest)
                checked(host)
                limit = cache_limit(data, mode)
                mx.set_cache_limit(limit * 1024**2)
                path = "greedy" if args.allocator_only else mode
                run = trial(mx, lm, ids, host, data, path, snapshot, types, digest)
                run.update(mode=mode, cache_mib=limit)
                data[group].append(run)
                check_run(data, run, saved["runs"][0])
                print(group, mode, round(run["tps"], 2), round(run["peak_gib"], 2), stats, flush=True)
            data["final"] = signature(mx, snapshot, digest)
            checked(host)
            data["report"] = audit(data)
            print(json.dumps(data["report"], indent=2))
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
