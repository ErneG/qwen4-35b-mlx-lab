#!/usr/bin/env python3
"""Fit a DFlash2 selector adapter from held-out-safe Qwen4 thinking traces."""

import argparse
import json
import os
import statistics

os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from bench_splash import append_measurement
from mlx_probe import RUNS, guard, load_dflash, load_target, plain, speculative
from train_draft import TRACE


class SelectorProjection(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.base.freeze()
        width, hidden = base.weight.shape
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.up.weight = mx.zeros_like(self.up.weight)

    def __call__(self, hidden):
        update = self.up(self.down(hidden.astype(mx.float32)))
        return (self.base(hidden).astype(mx.float32) + update).astype(hidden.dtype)


def examples(lm, draft, traces, width):
    selector = draft.candidate_selector
    data = []
    for row in traces:
        guard()
        prompt, generated = row["prompt"], row["generated"]
        if len(generated) < width + 1:
            continue
        captured = []
        lm.model(mx.array([prompt + generated[:-1]]), cache=lm.make_cache(),
                 capture_layer_ids=draft.config.target_layer_ids, hidden_sink=captured)
        full = mx.concatenate(captured, axis=-1)
        draft.bind(lm)
        anchors = range(0, len(generated) - width + 1, max(width // 2, 1))
        for index in anchors:
            prefix = len(prompt) + index
            seeds = mx.array([[generated[index]] + [draft.config.mask_token_id] * (width - 1)])
            hidden = draft._hidden(seeds, full[:, :prefix], draft.make_cache())[:, 1:]
            logits = draft._logits(hidden)
            actual = mx.array(generated[index + 1:index + width])
            previous = mx.array(generated[index:index + width - 1])
            candidate = mx.argpartition(logits, -selector.top_k, axis=-1)[0, :, -selector.top_k:]
            unary = mx.take_along_axis(logits[0], candidate, axis=-1)
            batch = (hidden[0], unary, candidate, previous, actual)
            mx.eval(batch)
            data.append(batch)
        mx.clear_cache()
    if not data:
        raise RuntimeError("No complete blocks for DFlash2 distillation")
    return tuple(mx.stack(parts) for parts in zip(*data))


def fit(draft, projection, data, epochs, *, prefix_loss=False):
    hidden, unary, candidates, previous, actual = data
    selector = draft.candidate_selector
    prev_codes = selector.predecessor_codebook(previous)
    next_codes = selector.successor_codebook(candidates)
    matches = candidates == actual[..., None]
    included = mx.any(matches, axis=-1)
    if prefix_loss:
        # A missing candidate ends the usable prefix. Later positions cannot extend this block.
        discounts = mx.array([0.75 ** i for i in range(included.shape[-1])])
        included = mx.cumprod(included.astype(mx.float32), axis=-1) * discounts
    labels = mx.argmax(matches, axis=-1)
    mx.eval(prev_codes, next_codes, included, labels)
    optimizer = optim.AdamW(learning_rate=3e-4)

    def objective(model, which):
        mid = model(hidden[which]) * prev_codes[which]
        scores = unary[which] + mx.sum(mid[..., None, :] * next_codes[which], axis=-1)
        mask = included[which]
        loss = nn.losses.cross_entropy(scores, labels[which], reduction="none")
        return (loss * mask).sum() / mx.maximum(mask.sum(), 1)

    gradient = nn.value_and_grad(projection, objective)
    for epoch in range(epochs):
        order = mx.random.permutation(len(hidden))
        losses = []
        for start in range(0, len(order), 16):
            loss, grad = gradient(projection, order[start:start + 16])
            optimizer.update(projection, grad)
            mx.eval(loss, projection.trainable_parameters(), optimizer.state)
            losses.append(loss.item())
        print(f"Selector epoch {epoch + 1} cross entropy {statistics.mean(losses):.3f}", flush=True)


def assessment(draft, data):
    hidden, unary, candidates, previous, actual = data
    selector = draft.candidate_selector
    projected = selector.hidden_projection(hidden)
    predecessor = previous[:, 0]
    chosen = []
    for index in range(hidden.shape[1]):
        code = selector.predecessor_codebook(predecessor)
        next_codes = selector.successor_codebook(candidates[:, index])
        scores = unary[:, index] + mx.sum((code * projected[:, index])[:, None, :] * next_codes, axis=-1)
        winner = mx.argmax(scores, axis=-1)
        predecessor = mx.take_along_axis(candidates[:, index], winner[:, None], axis=-1)[:, 0]
        chosen.append(predecessor)
    predicted = mx.stack(chosen, axis=-1)
    matches = predicted == actual
    oracle = mx.any(candidates == actual[..., None], axis=-1)
    return (1 + mx.cumprod(matches.astype(mx.int32), axis=-1).sum(axis=-1)).tolist(), (
        1 + mx.cumprod(oracle.astype(mx.int32), axis=-1).sum(axis=-1)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    before = guard()
    traces = json.loads(TRACE.read_text())
    lm = load_target()
    guard()
    draft, kind = load_dflash()
    draft.prefer_requested_block_size = True
    selector = draft.candidate_selector
    train = examples(lm, draft, traces["train"][:24], args.width)
    test = examples(lm, draft, traces["test"], args.width)
    stock, oracle = assessment(draft, test)

    base = selector.hidden_projection
    mx.random.seed(656)
    projection = SelectorProjection(base, 32)
    fit(draft, projection, train, args.epochs)
    selector.hidden_projection = projection
    adapted, _ = assessment(draft, test)
    name = f"distilled-dflash{args.width}"
    mx.save_safetensors(str(RUNS / f"{name}.safetensors"),
                        {"down": projection.down.weight, "up": projection.up.weight})
    result = {"stock": stock, "adapted": adapted, "oracle": oracle, "training_blocks": len(train[0]),
              "before": before, "live": {}}
    out = RUNS / f"{name}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    for variant, values in (("stock", stock), ("adapted", adapted), ("top 16 oracle", oracle)):
        append_measurement(f"{name}-{variant}", "thinking-prefix replay", values, "tok/cycle",
                           "same MLX thinking anchors", None, out.name, value=statistics.mean(values))
        print(variant, "mean tok/cycle", f"{statistics.mean(values):.3f}", flush=True)

    prompts = traces["test"][:6]
    reference = [plain(lm, row["prompt"], 96)["tokens"] for row in prompts]
    variants = [("control-a", base, args.width), ("candidate", projection, args.width),
                ("control-b", base, args.width)]
    if args.width != draft.config.block_size:
        variants = [("stock-width-a", base, draft.config.block_size), *variants,
                    ("stock-width-b", base, draft.config.block_size)]
    for variant, adapter, width in variants:
        selector.hidden_projection = adapter
        rows = [speculative(lm, row["prompt"], 96, draft, kind, width) for row in prompts]
        exact = sum(row["tokens"] == ref for row, ref in zip(rows, reference))
        result["live"][variant] = rows
        for key, unit in (("seconds", "tok/s"), ("cycles", "tok/cycle")):
            values = [row["timed_tokens"] / row[key] for row in rows]
            append_measurement(f"{name}-{variant}", "live decode", values, unit, "MLX DFlash2",
                               {"matched": exact, "n": len(rows), "tokens": 96}, out.name)
            print(variant, f"{statistics.median(values):.3f}", unit, f"exact {exact}/{len(rows)}", flush=True)
    result["after"] = guard()
    if result["after"]["thermal"] != before["thermal"]:
        raise RuntimeError("Thermal state changed")
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
