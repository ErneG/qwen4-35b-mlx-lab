"""Compare one cold text prompt with and without joining experts across chunks."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from batch_verify import fingerprint, guard, load_model, require
from prefill_fast import CHUNKS
from prefill_grouped import digest
import prefill_routes

MODES = ("control", "joined")
# Keep the last token on the native decode path. Both schedules sync four times.
STOPS = (14, 27, 40)
PROMPT = "2aa30a6b6720902297e8e4aa8389c7ce44564f9f84c671349d18ff2a0e05e997"


def chunks(lm, ids, cache, mx, language):
    """Use one unpadded cache. Advance it in prompt order inside each layer."""
    require(ids.shape == (1, sum(CHUNKS)), "Expected one complete prompt")
    model = lm.model
    rows = []
    offset = 0
    for size in CHUNKS[:-1]:
        inputs = ids[:, offset:offset + size]
        positions, deltas = lm.get_rope_index(inputs)
        if offset == 0:
            lm._position_ids, lm._rope_deltas = positions, deltas
        else:
            positions = positions + offset
        x = mx.tile(model.embed_tokens(inputs), (1, 1, model.args.hc_count))
        fa = language._create_qwen4_exp_attention_mask(x, cache[model.fa_idx])
        ssm = language._create_qwen3_5_ssm_mask(x, cache[model.ssm_idx])
        require(isinstance(fa, str) and fa == "causal" and ssm is None,
                "Only unpadded causal text is supported")
        rows.append(SimpleNamespace(inputs=inputs, positions=positions, cache=cache,
                                    fa=fa, ssm=ssm, x=x))
        offset += size
    return rows


def joined_prefix(lm, ids, cache, mx, language):
    rows = chunks(lm, ids, cache, mx, language)
    start = 0
    for stop in STOPS:
        for i in range(start, stop):
            prefill_routes.advance(rows, i, lm.model.layers[i])
        hidden = [row.x for row in rows]
        mx.eval(hidden, [entry.state for entry in cache[start:stop]])
        yield hidden
        start = stop


def measure(lm, ids, host, mode):
    import mlx.core as mx
    from bench import guard as memory_check
    from mlx_vlm.models.qwen4_exp import language

    def check():
        guard(host)
        memory_check()

    check()
    cache = lm.make_cache()
    require(len(cache) == len(lm.model.layers) == STOPS[-1], "Unexpected depth")
    lm._position_ids = lm._rope_deltas = None
    mx.clear_cache()
    mx.reset_peak_memory()
    elapsed, hidden, joins = [], [], []
    original = prefill_routes.routed_batch

    def counted(switch, inputs, routes):
        lengths = tuple(x.shape[1] for x in inputs)
        require(lengths == CHUNKS[:-1] and prefill_routes.route_groups(lengths) == [[], [0, 1, 2]],
                "Expected one matrix group across three chunks")
        result = original(switch, inputs, routes)
        joins.append(id(switch))
        return result

    if mode == "joined":
        with patch.object(prefill_routes, "routed_batch", counted):
            stages = joined_prefix(lm, ids, cache, mx, language)
            for _ in STOPS:
                start = time.perf_counter()
                hidden = next(stages)
                elapsed.append(time.perf_counter() - start)
                check()
            require(joins == [id(layer.mlp.switch_mlp) for layer in lm.model.layers],
                    "Missing expert join")
            stages.close()
    else:
        require(mode == "control", "Unknown mode")
        offset = 0
        for size in CHUNKS[:-1]:
            start = time.perf_counter()
            out = lm(ids[:, offset:offset+size], cache=cache, return_hidden=True,
                     skip_logits=True, logits_to_keep=1)
            x = out.hidden_states[0]
            mx.eval(x, [entry.state for entry in cache])
            elapsed.append(time.perf_counter() - start)
            hidden.append(x)
            offset += size
            check()

    start = time.perf_counter()
    out = lm(ids[:, -1:], cache=cache, return_hidden=True, logits_to_keep=1)
    x = out.hidden_states[0]
    mx.eval(x, [entry.state for entry in cache], out.logits)
    elapsed.append(time.perf_counter() - start)
    hidden.append(x)
    peak = mx.get_peak_memory() / 1024**3
    check()
    require([x.shape[:2] for x in hidden] == [(1, n) for n in CHUNKS], "Incomplete output")
    require(out.logits.shape == (1, 1, lm.args.vocab_size)
            and mx.all(mx.isfinite(out.logits)).item(), "Invalid final logits")
    states = []
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if not layer.is_linear:
            n = sum(CHUNKS)
            require(entry.offset == n and entry.index_keys.shape[1] == n
                    and entry.index_block_keys.shape[2] == n // 4, "Incomplete attention cache")
        states.append((getattr(entry, "offset", None), entry.state))
    return dict(mode=mode, stages_s=elapsed, peak_gib=peak, joined_layers=len(joins),
                hidden=digest(hidden), logits=digest(out.logits), states=digest(states),
                positions=digest((lm._position_ids, lm._rope_deltas)))


def check_run(run, ref):
    require(run["mode"] in MODES and run["joined_layers"] == (40 if run["mode"] == "joined" else 0),
            "Wrong number of joined layers")
    require(len(run["stages_s"]) == 4 and all(math.isfinite(x) and x > 0
            for x in [*run["stages_s"], run["peak_gib"]]), "Invalid measurement")
    for key in ("hidden", "states", "logits", "positions"):
        require(isinstance(run[key], str) and re.fullmatch("[0-9a-f]{64}", run[key])
                and run[key] == ref[key], f"{key} mismatch")


def order(i):
    return MODES[::-1] if i > 0 and i % 2 else MODES


def summarize(data):
    pairs, runs, warmup = data["pairs"], data["runs"], data["warmup"]
    require("invalid" not in data and pairs in (1, 5) and tuple(data["chunks"]) == CHUNKS
            and tuple(data["layer_stops"]) == STOPS and data["inputs"] == PROMPT
            and [r["mode"] for r in runs] == [m for i in range(pairs) for m in order(i)]
            and [r["mode"] for r in warmup] == (list(MODES) if pairs == 5 else []),
            "Incomplete comparison")
    for row in warmup + runs:
        check_run(row, runs[0])
    summary = dict(exact=True, correctness_only=pairs == 1)
    if pairs == 5:
        times = {}
        for mode in MODES:
            times[mode] = [sum(r["stages_s"]) for r in runs if r["mode"] == mode]
            seconds = times[mode]
            median = statistics.median(seconds)
            summary[mode] = dict(median_s=median, min_s=min(seconds), max_s=max(seconds),
                                 tokens_per_second=sum(CHUNKS)/median)
        summary["speedup"] = summary["control"]["median_s"]/summary["joined"]["median_s"]
        summary["pair_speedups"] = [c/j for c, j in zip(times["control"], times["joined"], strict=True)]
        summary["wins"] = sum(x > 1 for x in summary["pair_speedups"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--pairs", type=int, choices=(1, 5), default=1)
    args = parser.parse_args()
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import ROOT, guard as memory_check

    data = dict(scope="MLX fresh cache through final logits, excludes host checks and hashing",
                chunks=CHUNKS, layer_stops=STOPS, pairs=args.pairs, warmup=[], runs=[], deploy=False)
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(args.stock)
            guard(host)
            memory_check()
            prompt = runpy.run_path(str(ROOT / "bench.py"))["long_prompt"]()
            tokens = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                             add_generation_prompt=True, tokenize=True,
                                             enable_thinking=False)
            if not isinstance(tokens, list):
                tokens = tokens["input_ids"]
            data["inputs"] = fingerprint(tokens)
            require(data["inputs"] == PROMPT and len(tokens) == sum(CHUNKS), "Unexpected prompt")
            ids = mx.array([tokens])
            mx.eval(ids)
            for i in range(-int(args.pairs == 5), args.pairs):
                for mode in order(i):
                    row = measure(lm, ids, host, mode)
                    data["warmup" if i < 0 else "runs"].append(row)
                    print(i, row, flush=True)
                    check_run(row, (data["warmup"] or data["runs"])[0])
            guard(host)
            memory_check()
            data["summary"] = summarize(data)
            print(data["summary"], flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
