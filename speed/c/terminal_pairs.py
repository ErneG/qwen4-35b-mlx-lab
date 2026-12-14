"""Pair a private terminal experiment with the saved exact-stop control."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

from batch_verify import guard, load_model, require
import nax_tasks
import terminal_finish


def reference(stock):
    data = nax_tasks.read("expo-terminal-finish-stock" if stock else "expo-terminal-finish")
    require(data["stock"] is stock, "Wrong saved model")
    terminal_finish.audit(data)
    return data


def schedule(modes, pairs):
    if pairs == 5:
        for mode in modes:
            yield "warmup",mode
    for i in range(pairs):
        for mode in modes[::(-1 if i%2 else 1)]:
            yield "runs",mode


def paired_timing(data, modes):
    if data["pairs"] == 5:
        times = {}
        timing = {}
        for mode in modes:
            runs = [t["result"] for t in data["runs"] if t["mode"] == mode]
            times[mode] = seconds = [r["seconds"] for r in runs]
            first = [max(row["first_action_s"] for row in r["rows"]) for r in runs]
            timing[mode] = dict(median_s=statistics.median(seconds), min_s=min(seconds), max_s=max(seconds),
                                median_all_first_actions_s=statistics.median(first))
        ratios = [a/b for a,b in zip(times["finish"],times[modes[1]],strict=True)]
        timing.update(pair_speedups=ratios, wins=sum(x>1 for x in ratios),
                      median_speedup=statistics.median(ratios),
                      verdict="faster" if min(times["finish"])>max(times[modes[1]]) else
                              "slower" if max(times["finish"])<min(times[modes[1]]) else "overlap")
        return timing


def run(description, modes, audit, measure, check_run, *, prefix=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("out",type=Path,nargs="?")
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--pairs",type=int,choices=(1,5),default=1)
    if prefix:
        parser.add_argument("--minimum",type=int,choices=(256,512),default=512)
    parser.add_argument("--stock",action="store_true")
    parser.add_argument("--rest",type=int,choices=range(61),default=12,metavar="SECONDS")
    args = parser.parse_args()
    require(bool(args.out)!=bool(args.audit), "Choose a fresh output or --audit")
    if args.audit:
        print(json.dumps(audit(json.loads(args.audit.read_text())),indent=2))
        return
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    saved = reference(args.stock)
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    import native_mtp  # Load the batch parity module before the mapped embedding changes sys.path.
    data = dict(pairs=args.pairs, stock=args.stock, rest_s=args.rest,
                deploy=False, warmup=[], runs=[])
    if prefix:
        data["minimum"] = args.minimum
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            require(data["identity"]==saved["identity"], "Wrong model")
            for group,mode in schedule(modes,args.pairs):
                if data["warmup"] or data["runs"]:
                    time.sleep(args.rest)
                guard(host)
                memory_check()
                trial = measure(lm,tok,host,mode,data,group)
                data[group].append(trial)
                guard(host)
                memory_check()
                counts = check_run(trial,saved,data,group)
                print(group,mode,trial["result"]["seconds"],counts,flush=True)
            print(json.dumps(audit(data),indent=2))
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)
