"""Screen smaller expert pools against the ERN-649 decode path."""

import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import mlx.core as mx

from bench import GIB, advance, engine, guard, host_state, load, prefill, record, stable_host
from levers import qwen


EXPERIMENTS = ("control", "top4", "prune64", "pool64", "reuse-next")
EXPERTS = 256
POOL = 64


def top(gates, width):
    indices = mx.argpartition(gates, kth=-width, axis=-1)[..., -width:]
    return mx.stop_gradient(indices), mx.take_along_axis(gates, indices, axis=-1)


def teacher_mass(block, x):
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    _, scores = top(gates, block.top_k)
    mask = gates >= mx.min(scores, axis=-1, keepdims=True)
    return gates, mx.where(mask, gates, 0)


def chat_ids(tokenizer, prompt, instruction="You are a helpful assistant."):
    chat = tokenizer.apply_chat_template(
        [{"role": "system", "content": instruction}, {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not chat.rstrip().endswith("<think>"):
        raise ValueError("Expected the thinking-on chat template.")
    return tokenizer.encode(chat, add_special_tokens=False)


def calibration_ids(tokenizer):
    from datasets import load_dataset

    data = load_dataset("mlabonne/harmless_alpaca", split="train[:16]")
    return [chat_ids(tokenizer, row["text"]) for row in data]


def calibrate(lm, tokenizer, destination):
    ids = calibration_ids(tokenizer)
    cache, token = prefill(lm, ids)
    blocks = [layer.mlp for layer in lm.model.layers]
    mass = {id(block): mx.zeros((EXPERTS,), dtype=mx.float32) for block in blocks}
    original = qwen.Qwen4ExpSparseMoeBlock.__call__

    def collect(block, x):
        _, selected = teacher_mass(block, x)
        key = id(block)
        mass[key] = mass[key] + mx.sum(selected.astype(mx.float32), axis=(0, 1))
        return original(block, x)

    with patch.object(qwen.Qwen4ExpSparseMoeBlock, "__call__", collect):
        for _ in range(4):
            token = advance(lm, cache, token, 8)
            mx.eval(list(mass.values()))
    guard()
    pool, retained = [], []
    for block in blocks:
        weights = mass[id(block)]
        ids, chosen = top(weights, POOL)
        pool.append(ids)
        retained.append(float((mx.sum(chosen) / mx.sum(weights)).item()))
    record(
        destination, "prune64/retained-gate-mass", statistics.mean(retained), "fraction", retained,
        "Fraction of stock top-eight gate mass in the selected pool. 16 train prompts and 32 decode tokens.",
        per_layer=retained, pool=[ids.tolist() for ids in pool],
    )
    return pool


@contextmanager
def install(lm, mode, pools=None):
    if mode == "control":
        yield
        return
    if mode == "top4":
        with ExitStack() as stack:
            for layer in lm.model.layers:
                stack.enter_context(patch.object(layer.mlp, "top_k", 4))
            yield
        return

    static_pools = {}
    if mode == "prune64":
        static_pools = {id(layer.mlp): pool for layer, pool in zip(lm.model.layers, pools)}
    previous = {}
    original = qwen.Qwen4ExpSparseMoeBlock.__call__

    def run(block, x):
        # Prefill uses the unchanged model. Qwen's step input has shape B x 1 x H.
        if x.shape[1] != 1:
            return original(block, x)
        if mode == "reuse-next":
            key = id(block)
            routed = previous.pop(key, None)
            if routed is None:
                gates = mx.softmax(block.gate(x), axis=-1, precise=True)
                routes, scores = top(gates, block.top_k)
                if block.norm_topk_prob:
                    scores = scores / scores.sum(axis=-1, keepdims=True)
                routed = (block.switch_mlp(x, routes) * scores[..., None]).sum(axis=-2)
                previous[key] = routed
            return routed + block._shared_expert_scale(x) * block.shared_expert(x)
        if mode == "prune64":
            gates = mx.softmax(block.gate(x), axis=-1, precise=True)
            pool = static_pools[id(block)]
        else:
            gates, selected = teacher_mass(block, x)
            pool, _ = top(mx.sum(selected.astype(mx.float32), axis=(0, 1)), POOL)
        local, scores = top(mx.take(gates, pool, axis=-1), 4)
        if block.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        routed = (block.switch_mlp(x, pool[local]) * scores[..., None]).sum(axis=-2)
        return routed + block._shared_expert_scale(x) * block.shared_expert(x)

    with patch.object(qwen.Qwen4ExpSparseMoeBlock, "__call__", run):
        yield


def measure(lm, ids, mode, pools, steps, output, leg):
    before = host_state()
    mx.clear_cache()
    mx.reset_peak_memory()
    start = time.perf_counter()
    cache, token = prefill(lm, ids)
    mx.eval(token)
    prefill_s = time.perf_counter() - start
    samples = []
    with install(lm, mode, pools):
        token = advance(lm, cache, token, 8)
        for _ in range(6):
            guard()
            start = time.perf_counter()
            token = advance(lm, cache, token, steps)
            samples.append(len(ids) * steps / (time.perf_counter() - start))
    after = host_state()
    record(
        output, f"{mode}-b{len(ids)}/decode", statistics.median(samples), "tok/s", samples,
        "Eight warm-up forwards. Six timed windows. Mapped PLE. Stock prefill and FP32 GDN.",
        batch=len(ids), steps=steps * 6, samples=samples, leg=leg, control=f"control-b{len(ids)}",
        host_before=before, host_after=after, valid=stable_host(before, after), prefill_s=prefill_s,
        peak_gib=mx.get_peak_memory() / GIB,
        token_range=[int(mx.min(token).item()), int(mx.max(token).item())],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--steps", type=int, default=4, help="decode steps per timed window")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", nargs="+", choices=EXPERIMENTS,
                        default=["control", "top4", "control", "prune64", "control", "pool64", "control"])
    args = parser.parse_args()
    lm, tok = load()
    pools = calibrate(lm, tok, args.output) if "prune64" in args.sequence else None
    ids = engine.bench_prompts(tok, args.batch)
    for leg, mode in enumerate(args.sequence):
        measure(lm, ids, mode, pools, args.steps, args.output, leg)


if __name__ == "__main__":
    main()
