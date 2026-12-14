"""Measure layer-first text prefill on a private model with mapped Q8 experts."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
from pathlib import Path
import statistics
import sys
import time

from batch_verify import fingerprint, guard, load_model, prompts, require


@contextmanager
def stage(mlp, mx):
    """Expose the original switch for one layer. Never change its router or weights."""
    routed = mlp.switch_mlp
    if not hasattr(routed, "fields"):
        yield
        return
    with stage_fields(routed, mx):
        try:
            mlp.switch_mlp = routed.switch
            yield
        finally:
            mlp.switch_mlp = routed


@contextmanager
def stage_fields(routed, mx, rows=None):
    scratch = getattr(routed, "scratch", None)
    require(len(routed.fields) == 9 and all(field not in op for op, field, _ in routed.fields)
            and (scratch is None or not scratch.busy), "Expected idle mapped expert projections")
    if scratch is not None:
        scratch.busy = True
    try:
        for slot, (op, field, raw) in enumerate(routed.fields):
            values = mx.array(raw) if scratch is None else scratch.load(slot, raw, rows)
            op[field] = values if field == "weight" else values.view(mx.bfloat16)
        yield
    finally:
        for op, field, _ in routed.fields:
            op.pop(field, None)
        if scratch is not None:
            scratch.busy = False


class Row:
    """One fresh text prompt with its own positions, masks and cache."""
    def __init__(self, lm, tokens):
        import mlx.core as mx
        from mlx_vlm.models.qwen4_exp import language
        m = lm.model
        self.cache = lm.make_cache()
        self.inputs = mx.array([tokens])
        self.positions, self.deltas = lm.get_rope_index(self.inputs)
        self.x = mx.tile(m.embed_tokens(self.inputs), (1, 1, m.args.hc_count))
        self.fa = language._create_qwen4_exp_attention_mask(self.x, self.cache[m.fa_idx])
        self.ssm = language._create_qwen3_5_ssm_mask(self.x, self.cache[m.ssm_idx])

    def advance(self, index, layer):
        self.x = layer(self.x, self.inputs, mask=self.ssm if layer.is_linear else self.fa,
                       cache=self.cache[index], position_ids=self.positions)


def forward(lm, ids, host, depth, grouped, join=False):
    import mlx.core as mx
    from bench import guard as memory_check
    from mlx_vlm.models.base import project_logits
    layers = lm.model.layers
    require(1 <= depth <= len(layers) and ids and all(len(row) > 1 for row in ids),
            "Expected unpadded singleton text prefills")
    require(not lm.args.tie_word_embeddings, "Expected separate language head")
    full = depth == len(layers)
    caches, hidden, logits = [], [], []
    streamed = hasattr(layers[0].mlp.switch_mlp, 'fields')
    if not grouped:
        for tokens in ids:
            if full:
                cache = lm.make_cache()
                out = lm(mx.array([tokens]), cache=cache, return_hidden=True, logits_to_keep=1)
                hidden.append(out.hidden_states[0])
                logits.append(out.logits)
            else:
                row = Row(lm, tokens)
                for i, layer in enumerate(layers[:depth]):
                    row.advance(i, layer)
                cache = row.cache[:depth]
                hidden.append(row.x)
            mx.eval(hidden[-1], logits[-1:], [entry.state for entry in cache])
            caches.append(cache)
            if full and not streamed:
                guard(host)
                memory_check()
        return caches, hidden, logits

    rows = [Row(lm, tokens) for tokens in ids]
    # The mapped control checks the host once per row at the final mapped layer.
    # Spread the same checks over the layer sequence in the full grouped run.
    checks = len(rows) if full else 0
    for i, layer in enumerate(layers[:depth]):
        with stage(layer.mlp, mx):
            if join:
                from prefill_routes import advance
                advance(rows,i,layer)
            else:
                for row in rows:
                    row.advance(i, layer)
            mx.eval([row.x for row in rows], [row.cache[i].state for row in rows])
        for _ in range((i+1)*checks//depth - i*checks//depth):
            guard(host)
            memory_check()
    if full:
        longest = max(rows, key=lambda row: row.inputs.shape[-1])
        lm._position_ids, lm._rope_deltas = longest.positions, longest.deltas
        for row in rows:
            mixed = lm.model.hyper_connection_mixer(row.x)
            logits.append(project_logits(mixed, lm.lm_head, 1))
        mx.eval(logits)
    return [row.cache[:depth] for row in rows], [row.x for row in rows], logits


def grouped_pipeline(lm, ids, host, overlap=False):
    """Drop-in prefill for batch_verify.leg on a private model."""
    import mlx.core as mx
    from bench import guard as memory_check, merge_rows
    require(not overlap, "Grouped prefill cannot overlap other requests")
    caches, hidden, logits = forward(lm, ids, host, len(lm.model.layers), True)
    guard(host)
    memory_check()
    return (merge_rows(caches), mx.concatenate([mx.argmax(y[:, -1:], axis=-1) for y in logits]),
            mx.concatenate([x[:, -1:] for x in hidden]))


def digest(values):
    """Hash shapes, types and exact bytes, including BF16 and optional cache fields."""
    import mlx.core as mx
    import numpy as np
    h = hashlib.sha256()

    def add(x):
        if isinstance(x, (list, tuple)):
            h.update(f"[{len(x)}]".encode())
            for value in x:
                add(value)
        elif isinstance(x, mx.array):
            h.update(f"{x.shape}/{x.dtype}:".encode())
            h.update(np.asarray(mx.contiguous(x.reshape(-1)).view(mx.uint8)).tobytes())
        else:
            h.update(json.dumps(x, allow_nan=False).encode() + b";")
    add(values)
    return h.hexdigest()


def measure(lm, ids, host, depth, mode):
    import mlx.core as mx
    from bench import guard as memory_check
    guard(host)
    memory_check()
    lm._position_ids = lm._rope_deltas = None
    mx.clear_cache()
    mx.reset_peak_memory()
    started = time.perf_counter()
    caches, hidden, logits = forward(lm, ids, host, depth, mode in ("grouped","joined"), mode == "joined")
    elapsed = time.perf_counter() - started
    peak = mx.get_peak_memory()/1024**3
    guard(host)
    memory_check()
    require(len(hidden) == len(caches) == len(ids) and all(len(c) == depth for c in caches)
            and len(logits) == (len(ids) if depth == len(lm.model.layers) else 0), "Incomplete prefill")
    states = []
    for tokens, x, cache in zip(ids, hidden, caches, strict=True):
        require(x.shape[:2] == (1, len(tokens)), "Truncated hidden output")
        for i, entry in enumerate(cache):
            if not lm.model.layers[i].is_linear:
                require(entry.offset == len(tokens), "Attention offset changed")
            states.append((getattr(entry, "offset", None), entry.state))
    return dict(mode=mode, seconds=elapsed, peak_gib=peak, states=digest(states),
                hidden=digest(hidden), logits=digest(logits) if logits else None)


def summarize(data):
    require("invalid" not in data and data["layers"] in (1, 4, 40), "Interrupted or invalid run")
    pairs, runs = data["pairs"], data["runs"]
    modes = ["resident" if data.get("resident") else "mapped", "joined" if data.get("join") else "grouped"]
    warm = data["warmup"]
    order = [mode for i in range(pairs) for mode in (modes if i % 2 == 0 else modes[::-1])]
    require(pairs in (1, 5) and [r["mode"] for r in runs] == order
            and [r["mode"] for r in warm] == (modes if pairs > 1 else []), "Incomplete pairs")
    for run in warm + runs:
        require(math.isfinite(run["seconds"]) and run["seconds"] > 0, "Invalid timing")
        for key in ("states", "hidden", "logits"):
            ref = runs[0][key]
            if key == "logits" and data["layers"] < 40:
                require(run[key] is None, "Unexpected partial logits")
            else:
                require(isinstance(ref, str) and re.fullmatch("[0-9a-f]{64}", ref)
                        and ref == run[key], f"{key} mismatch")
    if pairs == 1:
        return dict(exact=True, correctness_only=True)
    stats = dict(exact=True, correctness_only=False)
    for mode in modes:
        times = [r["seconds"] for r in runs if r["mode"] == mode]
        stats[mode] = dict(median_s=statistics.median(times), min_s=min(times), max_s=max(times))
    stats["speedup"] = stats[modes[0]]["median_s"]/stats[modes[1]]["median_s"]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layers", type=int, choices=(1, 4, 40), default=1)
    parser.add_argument("--pairs", type=int, choices=(1, 5), default=1)
    parser.add_argument("--batch", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--resident",action="store_true",help="Compare with resident singleton prefill")
    parser.add_argument("--join",action="store_true",help="Group expert projections across prompts")
    args = parser.parse_args()
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import engine, guard as memory_check
    from mapped_experts import install
    control = "resident" if args.resident else "mapped"
    data = dict(scope=f"MLX {control} prefill before cache merge", deploy=False, resident=args.resident, join=args.join,
                layers=args.layers, batch=args.batch, pairs=args.pairs, warmup=[], runs=[])
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(args.stock)
            require(len(lm.model.layers) == 40, "Unexpected checkpoint depth")
            mx.set_cache_limit(128*1024**2)
            if not args.resident:
                install(lm, engine.D, 40, host)
            guard(host)
            memory_check()
            names, ids = prompts(tok, args.batch)
            data.update(names=names, inputs=fingerprint(ids), lengths=list(map(len, ids)))
            for i in range(-int(args.pairs > 1), args.pairs):
                modes = (control, "joined" if args.join else "grouped")
                for mode in (modes if i <= 0 or i % 2 == 0 else modes[::-1]):
                    run = measure(lm, ids, host, args.layers, mode)
                    data["warmup" if i < 0 else "runs"].append(run)
                    print(i, run, flush=True)
                    ref = (data["warmup"] or data["runs"])[0]
                    require(all(run[k] == ref[k] for k in ("states", "hidden", "logits")),
                            "Prefill changed output or cache")
            guard(host)
            data["summary"] = summarize(data)
            print(data["summary"], flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
