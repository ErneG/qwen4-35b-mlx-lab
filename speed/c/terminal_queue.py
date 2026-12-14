"""Measure one-step lookahead on the closed terminal grammar. Keep T3 unchanged."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

from batch_verify import guard, load_model, require
import nax_tasks
import terminal_protocol

MODES = ("control", "queued")


class QueuedStep:
    """Overlap the next forward with reading this token. Never predict an action."""

    def __init__(self):
        self.pending = None
        self.work = dict(forwards=0, queued=0, skipped_heads=0, constrained_rows=0)

    def __call__(self, mx, lm, cache, bonus, choices, remaining):
        batch = len(bonus)
        self.work["constrained_rows"] += len(choices)
        # A stopped row still contributes to the padded recurrent state.
        # It has no choices and must continue ordinary greedy decoding.
        if self.pending is None and len(choices) == batch and all(len(v) == 1 for v in choices.values()):
            lm(bonus, cache=cache, skip_logits=True)
            mx.async_eval([entry.state for entry in cache])
            self.work["forwards"] += 1
            self.work["skipped_heads"] += 1
            return mx.array([choices[i] for i in range(batch)], dtype=bonus.dtype)

        if self.pending is None:
            logits = lm(bonus, cache=cache).logits
            self.work["forwards"] += 1
            selected = nax_tasks.select_tokens(mx, logits, choices)
            mx.async_eval(selected)
        else:
            logits, selected = self.pending
            self.pending = None
            if choices:
                # The prefix is known only now. Discard the unconstrained choice.
                selected = nax_tasks.select_tokens(mx, logits, choices)
                mx.async_eval(selected)
        # Every row must advance to the same window boundary, even after EOS.
        # Hold off when all rows are constrained. The next head may be redundant.
        if remaining > 1 and len(choices) < batch:
            logits = lm(selected, cache=cache).logits
            self.pending = logits, mx.argmax(logits, axis=-1)
            mx.async_eval(*self.pending)
            self.work["forwards"] += 1
            self.work["queued"] += 1
        return selected


def measure(lm, tok, host, mode):
    step = QueuedStep() if mode == "queued" else None
    generate = partial(nax_tasks.generate, greedy_step=step)
    with patch.object(nax_tasks, "generate", generate):
        result = terminal_protocol.run(lm, tok, host, "grammar")
    require(step is None or step.pending is None, "Undrained terminal queue")
    return dict(mode=mode, result=result, work=step.work if step else None)


def outcomes(run):
    return [{k: v for k, v in row.items() if k not in ("seconds", "first_action_s")}
            for row in run["rows"]]


def check_run(data, trial, reference):
    result, work = trial["result"], trial["work"]
    record = dict(mode="grammar", nax=False, stock=data["stock"], identity=data["identity"],
                  deploy=False, runs=[result])
    report = terminal_protocol.audit(record)["reports"]["grammar"]
    require(report["complete"] and report["boundaries"] > 0
            and (data["stock"] or report["solved"] == list(nax_tasks.TERMINAL)),
            "Incomplete terminal tasks")
    require(result["turns"] == reference["turns"] and outcomes(result) == outcomes(reference),
            "Terminal tokens, state or actions changed")
    seconds = result["seconds"]
    require(math.isfinite(seconds) and all(0 < r["first_action_s"] <= r["seconds"] <= seconds
                                           for r in result["rows"]), "Invalid terminal time")
    turns = result["turns"]
    calls = sum(t["padded_steps"]-1 for t in turns)
    if trial["mode"] == "control":
        require(work is None, "Control has queue counters")
    else:
        windows = sum(t["padded_steps"]//nax_tasks.WINDOW for t in turns)
        rows = sum(t["rows"]*(t["padded_steps"]-1) for t in turns)
        require(all(type(v) is int for v in work.values()) and work["forwards"] == calls
                and 0 < work["queued"] <= calls-windows
                and 0 <= work["skipped_heads"] <= calls-work["queued"]
                and work["skipped_heads"] < work["constrained_rows"] <= rows,
                "Invalid terminal work")
    return report["solved"], calls


def reference_run(stock):
    data = nax_tasks.read("expo-protocol-grammar-stock" if stock else "expo-protocol-grammar")
    require(data["stock"] is stock and data["nax"] is False, "Wrong saved grammar policy")
    terminal_protocol.audit(data)
    return data["runs"][0]


def audit(data):
    pairs, runs, warmup = data["pairs"], data["runs"], data["warmup"]
    order = [m for i in range(pairs) for m in MODES[::(-1 if i % 2 else 1)]]
    require("invalid" not in data and data["deploy"] is False and type(data["stock"]) is bool
            and pairs in (1, 5) and [r["mode"] for r in runs] == order
            and [r["mode"] for r in warmup] == (list(MODES) if pairs == 5 else []),
            "Incomplete terminal comparison")
    reference = reference_run(data["stock"])
    for trial in warmup + runs:
        solved, calls = check_run(data, trial, reference)
        if trial["mode"] == "queued":
            require(trial["work"] == runs[1]["work"], "Queue work changed")
    summary = dict(exact=True, solved=solved, all_passed=solved == list(nax_tasks.TERMINAL),
                   control_forwards=calls, queued_work=runs[1]["work"], deploy=False, timing=None)
    if pairs == 5:
        timing = {}
        for mode in MODES:
            results = [r["result"] for r in runs if r["mode"] == mode]
            times = [r["seconds"] for r in results]
            first = [max(row["first_action_s"] for row in r["rows"]) for r in results]
            timing[mode] = dict(median_s=statistics.median(times), min_s=min(times), max_s=max(times),
                                median_all_first_actions_s=statistics.median(first))
        control, queued = (timing[m] for m in MODES)
        timing["verdict"] = ("faster" if queued["max_s"] < control["min_s"] else
                             "slower" if control["max_s"] < queued["min_s"] else "overlap")
        summary["timing"] = timing
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--pairs", type=int, choices=(1, 5), default=1)
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    require(bool(args.out) != bool(args.audit), "Choose a fresh output or --audit")
    if args.audit:
        print(json.dumps(audit(json.loads(args.audit.read_text())), indent=2))
        return
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    reference = reference_run(args.stock)
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    import native_mtp  # Load the batch parity module before the mapped embedding changes sys.path.

    data = dict(stock=args.stock, pairs=args.pairs, warmup=[], runs=[], deploy=False)
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            guard(host)
            memory_check()
            for i in range(-int(args.pairs == 5), args.pairs):
                for mode in MODES[::(-1 if i > 0 and i % 2 else 1)]:
                    trial = measure(lm, tok, host, mode)
                    data["warmup" if i < 0 else "runs"].append(trial)
                    guard(host)
                    memory_check()
                    check_run(data, trial, reference)
                    print(i, mode, trial["result"]["seconds"], trial["work"], flush=True)
            print(json.dumps(audit(data), indent=2))
        except BaseException as e:
            data["invalid"] = type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
