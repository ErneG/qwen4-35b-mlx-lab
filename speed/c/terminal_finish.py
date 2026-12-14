"""Stop the terminal batch on its last live token. Never reuse this discarded cache."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from unittest.mock import patch

import batch_tasks
from batch_verify import fingerprint, guard, load_model, pipeline, require, state_hashes
import nax_tasks
import terminal_protocol
import terminal_queue


def decode(mx, lm, cache, bonus, eos, delimiter, constrain, check, queue, limit=1024):
    """Keep row order and padding inside a turn. Never advance past the last stop."""
    outputs = [[] for _ in range(len(bonus))]
    stops = [0]*len(outputs)
    ends = [None]*len(outputs)
    end_ids = eos | {delimiter}
    for step in range(1, limit+1):
        if step > 1:
            if step == 2 or (step-1) % nax_tasks.WINDOW == 0:
                check()
            choices = constrain(outputs, stops)
            if queue is None:
                bonus = nax_tasks.select_tokens(mx, lm(bonus, cache=cache).logits, choices)
            else:
                # The next forward is safe only when a live row cannot stop now.
                safe = step < limit and step % nax_tasks.WINDOW != 0 and any(
                    not stops[i] and ids and end_ids.isdisjoint(ids) for i, ids in choices.items())
                bonus = queue(mx, lm, cache, bonus, choices, 2 if safe else 1)
        for i, tokens in enumerate(bonus.tolist()):
            stop = nax_tasks.consume(outputs, stops, i, tokens, eos)
            if stop is not None:
                ends[i] = stop
        if all(stops):
            require(queue is None or queue.pending is None, "Queued beyond the final token")
            return bonus, outputs, stops, ends
    raise ValueError("Incomplete terminal turn")


def generate(lm, tok, requests, host, overlap, *, draft, paced, constrain, queue):
    import mlx.core as mx
    from bench import engine, guard as memory_check
    require(not overlap and not paced and draft is None and constrain is not None
            and all(r["max_tokens"] == 1024 and r.get("thinking_token_budget") is None
                    for r in requests), "Expected unpaced greedy terminal tasks")
    ids = [batch_tasks.encode(tok, body) for body in requests]
    require(len(ids[0]) > 8, "Short prefill")
    eos = set(json.loads((engine.D/"generation_config.json").read_text())["eos_token_id"])
    delimiter, = tok.encode("</tool_call>", add_special_tokens=False)

    def check():
        guard(host)
        memory_check()

    check()
    cache, bonus, hidden = pipeline(lm, ids, host, False)
    bonus, outputs, stops, ends = decode(mx, lm, cache, bonus, eos, delimiter, constrain, check, queue)
    mx.eval(bonus, hidden, [entry.state for entry in cache])
    step = max(stops)
    offsets = [len(row)+step-1 for row in ids]
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if not layer.is_linear:
            require(entry.offset.tolist() == offsets, "Wrong attention positions")
    hashes = state_hashes(lm, cache)
    require(len(hashes) == 30, "Incomplete recurrent state")
    checkpoint = dict(step=step, live=list(range(len(ids))), offsets=offsets, state=fingerprint(hashes))
    info = dict(inputs=fingerprint(ids), outputs=fingerprint(outputs), rows=len(ids),
                lengths=list(map(len, ids)), steps=step, stopped=len(ids), stops=stops, ends=ends,
                padded_steps=step, checkpoints=[checkpoint], forced=[], pair_cycles=0)
    check()
    print("turn", len(ids), step, info["outputs"], flush=True)
    return [batch_tasks.reply(tok, row, True) for row in outputs], info


def measure(lm, tok, host, mode):
    if mode == "control":
        return terminal_queue.measure(lm, tok, host, mode)
    queue = terminal_queue.QueuedStep() if mode == "finish" else None
    with patch.object(nax_tasks, "generate", partial(generate, queue=queue)):
        result = terminal_protocol.run(lm, tok, host, "grammar")
    return dict(mode=mode, result=result, work=queue.work if queue else None)


def check_exact(trial, saved, greedy):
    result, work = trial["result"], trial["work"]
    require(result.keys() == saved.keys() and result["mode"] == saved["mode"] == "grammar"
            and len(result["turns"]) == len(saved["turns"])
            and len(result["rows"]) == len(saved["rows"]), "Changed terminal structure")
    for row, ref in zip(terminal_queue.outcomes(result), terminal_queue.outcomes(saved), strict=True):
        task = ref["id"]
        require(row["id"] == task, f"Changed terminal task order at {task}")
        require(row["actions"] == ref["actions"], f"Changed terminal actions for {task}")
        require((row["output"], row["thinking"]) == (ref["output"], ref["thinking"]),
                f"Changed terminal token counts for {task} (output, thinking) "
                f"from {(ref['output'], ref['thinking'])} to {(row['output'], row['thinking'])}")
        require(row == ref, f"Changed terminal outcome for {task}")
    require(result["passed"] == saved["passed"], "Changed terminal score")
    require(math.isfinite(result["seconds"]) and all(
        0 < row["first_action_s"] <= row["seconds"] <= result["seconds"] for row in result["rows"]),
        "Invalid terminal time")
    calls = 0
    for turn, ref in zip(result["turns"], saved["turns"], strict=True):
        step = ref["steps"]
        calls += step-1
        checks = turn["checkpoints"]
        require(turn == dict(ref, padded_steps=step, checkpoints=checks) and len(checks) == 1
                and turn["stopped"] == turn["rows"], "Changed tokens or stop positions")
        state = checks[0]["state"]
        require(re.fullmatch("[0-9a-f]{64}", state)
                and checks[0] == dict(step=step, live=list(range(turn["rows"])),
                                      offsets=[n+step-1 for n in turn["lengths"]], state=state),
                "Wrong exact-stop checkpoint")
        if step == ref["padded_steps"]:
            require(checks == ref["checkpoints"], "Changed aligned state")
    if trial["mode"] == "greedy":
        require(work is None, "Expected independent greedy reference")
    else:
        require(trial["mode"] == "finish" and result["turns"] == greedy["result"]["turns"],
                "Recurrent state differs at final stop")
        require(all(type(v) is int for v in work.values()) and work["forwards"] == calls
                and 0 < work["queued"] <= calls-len(result["turns"])
                and 0 <= work["skipped_heads"] <= calls-work["queued"]
                and work["queued"]+work["skipped_heads"] <= work["constrained_rows"] <=
                sum((t["steps"]-1)*t["rows"] for t in result["turns"]), "Wrong forward counts")
    return calls


def schedule(pairs):
    yield "greedy", "greedy"
    if pairs == 1:
        yield "runs", "finish"
    else:
        for i in range(-1, pairs):
            modes = ("finish", "control") if i > 0 and i % 2 else ("control", "finish")
            for mode in modes:
                yield "warmup" if i < 0 else "runs", mode


def audit(data):
    pairs = data["pairs"]
    require("invalid" not in data and data["deploy"] is False and type(data["stock"]) is bool
            and type(pairs) is int and pairs in (1, 5), "Invalid comparison")
    trials = [("greedy", data["greedy"])] + [(group, trial) for group in ("warmup", "runs")
                                             for trial in data[group]]
    require([(group, trial["mode"]) for group, trial in trials] == list(schedule(pairs)),
            "Incomplete comparison")
    saved = terminal_queue.reference_run(data["stock"])
    solved, padded = terminal_queue.check_run(data, dict(mode="control", result=saved, work=None), saved)
    work = next(t["work"] for t in data["runs"] if t["mode"] == "finish")
    for group, trial in trials:
        if trial["mode"] == "control":
            terminal_queue.check_run(data, trial, saved)
        else:
            calls = check_exact(trial, saved, data["greedy"])
            require(group == "greedy" or trial["work"] == work, "Changed queue counts")
    summary = dict(solved=solved, exact_stop_parity=True, padded_forwards=padded,
                   saved_forwards=padded-calls, work=work, deploy=False, timing=None)
    if pairs == 5:
        timing = {}
        for mode in ("control", "finish"):
            times = [r["result"]["seconds"] for r in data["runs"] if r["mode"] == mode]
            timing[mode] = dict(median_s=statistics.median(times), min_s=min(times), max_s=max(times))
        pairs_s = [dict((t["mode"], t["result"]["seconds"]) for t in data["runs"][i:i+2])
                   for i in range(0, len(data["runs"]), 2)]
        ratios = [r["control"]/r["finish"] for r in pairs_s]
        timing.update(pair_speedups=ratios, wins=sum(x > 1 for x in ratios),
                      median_speedup=statistics.median(ratios))
        base, trial = timing["control"], timing["finish"]
        timing["verdict"] = ("faster" if trial["max_s"] < base["min_s"] else
                             "slower" if base["max_s"] < trial["min_s"] else "overlap")
        summary["timing"] = timing
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--pairs", type=int, choices=(1, 5), default=1)
    parser.add_argument("--rest", type=int, default=0, choices=range(31), metavar="SECONDS",
                        help="Idle between complete trials. Exclude the rest from both clocks.")
    args = parser.parse_args()
    require(bool(args.out) != bool(args.audit), "Choose a fresh output or --audit")
    if args.audit:
        print(json.dumps(audit(json.loads(args.audit.read_text())), indent=2))
        return
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    saved = terminal_queue.reference_run(args.stock)
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    import native_mtp  # Load the batch parity module before the mapped embedding changes sys.path.

    data = dict(stock=args.stock, pairs=args.pairs, deploy=False, warmup=[], runs=[], rest_s=args.rest)
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            guard(host)
            memory_check()
            for group, mode in schedule(args.pairs):
                if group != "greedy" and args.rest:
                    time.sleep(args.rest)
                    guard(host)
                    memory_check()
                trial = measure(lm, tok, host, mode)
                if group == "greedy":
                    data["greedy"] = trial
                else:
                    data[group].append(trial)
                guard(host)
                memory_check()
                if mode == "control":
                    terminal_queue.check_run(data, trial, saved)
                else:
                    check_exact(trial, saved, data["greedy"])
                print(group, mode, trial["result"]["seconds"], trial["work"], flush=True)
            print(json.dumps(audit(data), indent=2))
        except BaseException as e:
            data["invalid"] = type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
