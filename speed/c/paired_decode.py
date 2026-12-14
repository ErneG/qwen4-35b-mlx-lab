"""Measure throughput and greedy agreement on the same batched MLX prompts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import mlx.core as mx

from bench import ROOT, engine, load, prefill, guard, host_state, stable_host, GIB
from levers import install, CONFIGS

sys.path.insert(0, str(ROOT / "serving-hillclimb"))
from paired import MODELS, available


def ready(before):
    guard()
    available()
    if not stable_host(before, host_state()):
        raise RuntimeError("Pressure, swap, thermal or power change")


def leg(lm, prompts, mode, steps, before):
    ready(before)
    mx.clear_cache()
    mx.reset_peak_memory()
    started = time.monotonic()
    def prepare(cache):
        if prepare.n % 32 == 0:
            ready(before)
        prepare.n += 1
    prepare.n = 0
    cache, y = prefill(lm, prompts, prepare_cache=prepare)
    mx.eval(y, [c.state for c in cache])
    prefill_s = time.monotonic() - started
    print(mode, "prefill", round(prefill_s, 3), flush=True)
    windows, tokens = [], []
    with install(mode):
        for index in range(7):
            ready(before)
            count = steps if index else 8
            start = time.perf_counter()
            for _ in range(count):
                y = mx.argmax(lm(y[:, None], cache=cache).logits[:, -1], axis=-1)
                mx.async_eval(y)
                tokens.append(y)
            mx.eval(tokens, [c.state for c in cache])
            if index:
                windows.append(len(prompts)*count/(time.perf_counter()-start))
                print(mode, index, round(windows[-1], 1), flush=True)
    ready(before)
    seq = mx.stack(tokens, axis=1).tolist()
    report = dict(mode=mode, windows=windows, median=statistics.median(windows),
                  peak_gib=mx.get_peak_memory()/GIB, prefill_s=prefill_s,
                  digest=hashlib.sha256(json.dumps(seq).encode()).hexdigest())
    return report, seq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--candidate", choices=CONFIGS, default="fp16-glue")
    parser.add_argument("--ple", choices=("joined", "mapped"), default="joined")
    parser.add_argument("--prime", action="store_true", help="Discard one complete control before comparison")
    args = parser.parse_args()
    if not 2 <= args.batch <= 384 or not 1 <= args.steps <= 48:
        parser.error("Use 2 to 384 rows and 1 to 48 steps per window")
    if not (MODELS / "rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use the GPU lock")
    available(start=True)
    before = host_state()
    data = dict(model=engine.D.name, batch=args.batch, warmup=8, window_steps=args.steps, runs=[], ple=args.ple)
    with args.out.open("x") as out:
        try:
            lm, tok = load(args.ple)
            prompts = engine.bench_prompts(tok, args.batch)
            data["unique_prompts"] = len(set(map(tuple, prompts)))
            data["prompts_sha256"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
            if args.prime:
                data["prime"], _ = leg(lm, prompts, "control", args.steps, before)
                print("Prime complete. Discard its state and timings.", flush=True)
            for i, mode in enumerate(("control", args.candidate, "control")):
                run, tokens = leg(lm, prompts, mode, args.steps, before)
                if i == 0:
                    ref = tokens
                run["identical"] = sum(x == y for x,y in zip(ref, tokens, strict=True))
                run["tokens_checked_per_row"] = len(tokens[0])
                data["runs"].append(run)
                print(run, flush=True)
            a, b, c = data["runs"]
            data["control_ratio"] = max(a["median"], c["median"]) / min(a["median"], c["median"])
            data["passed"] = (data.get("prime", a)["digest"] == a["digest"] and
                              data["unique_prompts"] == args.batch and data["control_ratio"] <= 1.03 and
                              a["digest"] == b["digest"] == c["digest"] and
                              b["median"] > 1.03*max(a["median"], c["median"]))
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2),file=out)
    if not data["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
