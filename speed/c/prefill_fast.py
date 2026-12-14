"""Private MLX prefill comparison on every token of the fixed long prompt."""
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
from unittest.mock import patch

from batch_verify import fingerprint, guard, load_model, require
from prefill_grouped import digest

CHUNKS = (2048, 2048, 198, 1)
MODES = ("control", "prefix")
TILE = 512


def tiles(length):
    """Keep 32-token stripes intact in the indexed softmax reduction."""
    require(length == 2048, "Expected a full first chunk")
    for start in range(0, length, TILE):
        end = start + TILE
        # The kernel sorts -1 slots first. Removing 32 slots of four tokens
        # each removes four empty steps per SIMD group, without shifting lanes.
        yield start, end, end // 4


def prefix_dispatch(mx, language, hits):
    """Replace only the first unpadded singleton chunk in this comparison."""
    original = language.dispatch_qsa_attention

    def dispatch(q, k, v, blocks, ends, **kwargs):
        if (q.shape[0] != 1 or q.shape[2] != 2048 or k.shape[2] != 2048
                or blocks.shape != (1, 2048, 512) or kwargs["block_size"] != 4
                or not kwargs["causal"] or kwargs["mask"] is not None
                or type(kwargs["cache"]) is not language.QSAKVCache):
            return original(q, k, v, blocks, ends, **kwargs)
        # MLX builds the indexer lazily. Its raw and pooled key cache still runs.
        # All complete blocks fit, so the scores and top-k are now unreachable.
        hits.append(1)
        outputs = []
        for start, stop, width in tiles(q.shape[2]):
            query_ends = ends[:, start:stop]
            ids = mx.arange(width, dtype=mx.int32)
            picks = mx.where(ids < query_ends[..., None] // 4, ids, -1)
            outputs.append(original(q[:, :, start:stop], k, v, picks, query_ends, **kwargs))
        return mx.concatenate(outputs, axis=2)

    return dispatch


def measure(lm, ids, host, mode):
    import mlx.core as mx
    from bench import guard as memory_check
    from mlx_vlm.models.qwen4_exp import language

    guard(host)
    memory_check()
    cache = lm.make_cache()
    lm._position_ids = lm._rope_deltas = None
    mx.clear_cache()
    mx.reset_peak_memory()
    hits, hidden, elapsed = [], [], []
    offset = 0
    dispatch = (prefix_dispatch(mx, language, hits) if mode == "prefix"
                else language.dispatch_qsa_attention)
    with patch.object(language, "dispatch_qsa_attention", dispatch):
        for size in CHUNKS:
            started = time.perf_counter()
            out = lm(ids[:, offset:offset+size], cache=cache, return_hidden=True,
                     skip_logits=size != 1, logits_to_keep=1)
            x = out.hidden_states[0]
            mx.eval(x, [entry.state for entry in cache], [out.logits] if size == 1 else [])
            elapsed.append(time.perf_counter() - started)
            hidden.append(x)
            offset += size
            require(x.shape[:2] == (1, size), "Incomplete hidden sequence")
            guard(host)
            memory_check()
    peak = mx.get_peak_memory() / 1024**3
    require(len(cache) == 40 and offset == ids.shape[1], "Incomplete prefill")
    require(len(hits) == (10 if mode == "prefix" else 0), "Unexpected attention dispatch")
    require(out.logits.shape == (1, 1, lm.args.vocab_size)
            and mx.all(mx.isfinite(out.logits)).item(), "Invalid final logits")
    states = []
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if not layer.is_linear:
            require(entry.offset == offset and entry.index_keys.shape[1] == offset
                    and entry.index_block_keys.shape[2] == offset // 4, "Incomplete attention cache")
        states.append((getattr(entry, "offset", None), entry.state))
    return dict(mode=mode, chunks_s=elapsed, peak_gib=peak, prefix_layers=len(hits),
                hidden=digest(hidden), logits=digest(out.logits), states=digest(states))


def check_run(run, ref):
    require(len(run["chunks_s"]) == len(CHUNKS)
            and all(math.isfinite(x) and x > 0 for x in run["chunks_s"]), "Invalid chunk timing")
    require(run["prefix_layers"] == (10 if run["mode"] == "prefix" else 0),
            "Wrong number of prefix calls")
    for key in ("hidden", "states", "logits"):
        require(isinstance(run[key], str) and re.fullmatch("[0-9a-f]{64}", run[key])
                and run[key] == ref[key], f"{key} mismatch")


def summarize(data):
    pairs, runs, warmup = data["pairs"], data["runs"], data["warmup"]
    order = [m for i in range(pairs) for m in MODES[::(-1 if i % 2 else 1)]]
    require("invalid" not in data and pairs in (1, 5) and tuple(data["chunks"]) == CHUNKS
            and [r["mode"] for r in runs] == order
            and [r["mode"] for r in warmup] == (list(MODES) if pairs == 5 else []),
            "Incomplete comparison")
    for row in warmup + runs:
        check_run(row, runs[0])
    summary = dict(exact=True, correctness_only=pairs == 1)
    if pairs == 5:
        for mode in MODES:
            times = [r["chunks_s"] for r in runs if r["mode"] == mode]
            seconds = list(map(sum, times))
            median = statistics.median(seconds)
            summary[mode] = dict(median_s=median, min_s=min(seconds), max_s=max(seconds),
                                 median_first_chunk_s=statistics.median(t[0] for t in times),
                                 tokens_per_second=sum(CHUNKS)/median)
        summary["speedup"] = summary["control"]["median_s"]/summary["prefix"]["median_s"]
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
                chunks=CHUNKS, pairs=args.pairs, warmup=[], runs=[], deploy=False)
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
            require(len(tokens) == sum(CHUNKS), "Unexpected prompt length")
            data["inputs"] = fingerprint(tokens)
            ids = mx.array([tokens])
            mx.eval(ids)
            for i in range(-int(args.pairs == 5), args.pairs):
                for mode in MODES[::(-1 if i > 0 and i % 2 else 1)]:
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
