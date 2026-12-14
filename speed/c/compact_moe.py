"""Fit a small recovery and keep only the selected 8-bit expert tensors."""

import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import mlx.core as mx

from bench import GIB, advance, engine, guard, host_state, join_ple, load, prefill, record, stable_host
import moe_surgery as moe
from q8_state import install as state_format, pack_prefill


def route(block, x, gates, indices):
    scores = mx.take_along_axis(gates, indices, axis=-1)
    if block.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return (block.switch_mlp(x, indices) * scores[..., None]).sum(axis=-2)


def fit(lm, tok, kept, routes, output):
    train_cache, token = prefill(lm, moe.calibration_ids(tok))
    ids = {id(layer.mlp): i for i, layer in enumerate(lm.model.layers)}
    accum = [mx.zeros((3, lm.args.hidden_size), dtype=mx.float32) for _ in ids]

    def collect(block, x):
        index = ids[id(block)]
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        top, _ = moe.top(gates, block.top_k)
        pool = kept[index]
        selected, _ = moe.top(mx.take(gates, pool, axis=-1), routes)
        teacher = route(block, x, gates, top)
        student = route(block, x, gates, pool[selected])
        t, s = teacher.astype(mx.float32), student.astype(mx.float32)
        accum[index] = accum[index] + mx.sum(mx.stack([s * s, s * t, t * t]), axis=(1, 2))
        return teacher + block._shared_expert_scale(x) * block.shared_expert(x)

    with patch.object(moe.qwen.Qwen4ExpSparseMoeBlock, "__call__", collect):
        for _ in range(4):
            guard()
            token = advance(lm, train_cache, token, 8)
            mx.eval(accum)
    scales, errors, fitted = [], [], []
    for diagonal, cross, target in accum:
        ridge = 0.01 * mx.mean(diagonal) + 1e-6
        scale = mx.clip((cross + ridge) / (diagonal + ridge), 0.5, 1.5)
        errors.append(float((mx.sum(diagonal - 2 * cross + target) / mx.sum(target)).item()))
        error = mx.sum(scale * scale * diagonal - 2 * scale * cross + target) / mx.sum(target)
        fitted.append(float(error.item()))
        scales.append(scale)
    record(output, "expert-scale-fit/routed-relative-mse", statistics.mean(fitted), "fraction", fitted,
           "Diagonal ridge fit on 16 stock thinking-on train prompts, 32 tokens each. Training fit.",
           control="unit-scale", per_layer_before=errors, per_layer_after=fitted, routes=routes)
    return scales


def compact(lm, kept, routes):
    for layer, pool in zip(lm.model.layers, kept):
        block = layer.mlp
        switch = block.switch_mlp
        for projection in (block.gate, switch.gate_proj, switch.up_proj, switch.down_proj):
            for name in ("weight", "scales", "biases", "bias"):
                old = getattr(projection, name, None)
                if old is not None:
                    packed = mx.take(old, pool, axis=0)
                    mx.eval(packed)
                    setattr(projection, name, packed)
        block.num_experts = len(pool)
        block.top_k = routes
        guard()
    mx.clear_cache()


def recovery_context(lm, scales):
    if scales is None:
        return nullcontext()
    by_id = {id(layer.mlp): scale for layer, scale in zip(lm.model.layers, scales)}

    def restored(block, x):
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        indices, _ = moe.top(gates, block.top_k)
        repaired = route(block, x, gates, indices) * by_id[id(block)].astype(x.dtype)
        return repaired + block._shared_expert_scale(x) * block.shared_expert(x)

    return patch.object(moe.qwen.Qwen4ExpSparseMoeBlock, "__call__", restored)


@contextmanager
def temporary_compaction(lm, pools, routes):
    original = []
    for layer in lm.model.layers:
        block = layer.mlp
        original.extend((block, name, getattr(block, name)) for name in ("num_experts", "top_k"))
        for projection in (block.gate, block.switch_mlp.gate_proj, block.switch_mlp.up_proj, block.switch_mlp.down_proj):
            for name in ("weight", "scales", "biases", "bias"):
                old = getattr(projection, name, None)
                if old is not None:
                    original.append((projection, name, old))
    try:
        compact(lm, pools, routes)
        yield
    finally:
        for module, name, value in original:
            setattr(module, name, value)
        mx.clear_cache()


def load_pools(calibration):
    rows = [json.loads(line) for line in calibration.read_text().splitlines()]
    row = next(row for row in reversed(rows) if row["name"] == "prune64/retained-gate-mass")
    return [mx.array(pool) for pool in row["pool"]]


def number_of_expert_bytes(lm):
    result = 0
    for layer in lm.model.layers:
        switch = layer.mlp.switch_mlp
        for projection in (switch.gate_proj, switch.up_proj, switch.down_proj):
            for name in ("weight", "scales", "biases", "bias"):
                tensor = getattr(projection, name, None)
                if tensor is not None:
                    result += tensor.nbytes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--routes", type=int, default=4)
    parser.add_argument("--state", choices=("fp32", "q8"), default="q8")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--fit", type=Path, help="Fit recovery coefficients and save them here")
    parser.add_argument("--use-fit", type=Path)
    parser.add_argument("--joined", action="store_true", help="Join the PLE table after pruning")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.routes <= 8 or args.batch < 2:
        parser.error("Use a batch of at least two and one to eight routes.")
    if (args.fit or args.use_fit) and not args.calibration:
        parser.error("Recovery requires the expert census.")
    lm, tok = load("checkpoint" if args.joined else "mapped")
    old_bytes = number_of_expert_bytes(lm)
    scales = None
    if args.calibration:
        pools = load_pools(args.calibration)
        if args.fit:
            scales = fit(lm, tok, pools, args.routes, args.output)
            mx.save_safetensors(args.fit, {str(i): value for i, value in enumerate(scales)})
        if args.use_fit:
            saved = mx.load(args.use_fit)
            scales = [saved[str(i)] for i in range(len(pools))]
        compact(lm, pools, args.routes)
    else:
        for layer in lm.model.layers:
            layer.mlp.top_k = args.routes
    if args.joined:
        join_ple(lm)
    new_bytes = number_of_expert_bytes(lm)
    format_cache = (lambda cache: pack_prefill(lm, cache)) if args.state == "q8" else None
    before_prefill = host_state()
    mx.reset_peak_memory()
    with recovery_context(lm, scales):
        start = time.perf_counter()
        cache, token = prefill(lm, engine.bench_prompts(tok, args.batch), prepare_cache=format_cache)
        mx.eval(token)
        prefill_s = time.perf_counter() - start
        samples = []
        with state_format(args.state):
            token = advance(lm, cache, token, 12)
            before = host_state()
            for _ in range(6):
                guard()
                start = time.perf_counter()
                token = advance(lm, cache, token, 8)
                samples.append(args.batch * 8 / (time.perf_counter() - start))
    after = host_state()
    expert_label = "compact64" if args.calibration else "full256"
    recovery_label = "-recovered" if scales is not None else ""
    ple_label = "joined" if args.joined else "mapped"
    record(
        args.output, f"{expert_label}-k{args.routes}-{args.state}{recovery_label}-{ple_label}-b{args.batch}/decode",
        statistics.median(samples), "tok/s", samples,
        "Eight-bit checkpoint. Physically compact expert tensors when selected. Twelve warm-up forwards.",
        control=f"full256-k8-{args.state}-{ple_label}-b{args.batch}", expert_bytes=new_bytes, original_expert_bytes=old_bytes,
        batch=args.batch, samples=samples, prefill_s=prefill_s, peak_gib=mx.get_peak_memory() / GIB,
        valid=stable_host(before, after), host_before=before, host_after=after, before_prefill=before_prefill,
        token_range=[int(mx.min(token).item()), int(mx.max(token).item())],
    )


if __name__ == "__main__":
    main()
