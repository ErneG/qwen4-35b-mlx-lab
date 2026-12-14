#!/usr/bin/env python3
"""Fit a small block drafter to the model's own thinking tokens."""

import argparse
from collections import Counter
import json
import os
import random
import statistics
import time
from types import SimpleNamespace

os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from datasets import load_dataset

from bench_splash import append_measurement
from mlx_probe import RUNS, batch, guard, load_target, plain, speculative, tokens_from
from native import thinking_tokenizer

TRACE = RUNS / "mlx-thinking-traces.json"
THINK_END = 248069
TRAIN_SEED = 656


def collect(lm, train_count, length):
    _, thinking_ids = thinking_tokenizer()
    dataset = load_dataset("mlabonne/harmless_alpaca", split="train")
    indices = sorted(random.Random(TRAIN_SEED).sample(range(len(dataset)), train_count))
    train = [(str(i), thinking_ids(dataset[i]["text"])) for i in indices]
    test = [(path.stem, tokens_from(path)) for path in
            sorted((RUNS / "prompts").glob("alpaca-*.txt"))[::8][:12]]
    if len(test) != 12:
        raise RuntimeError("The fixed held-out thinking prompt set is missing")

    def generate(rows, width):
        output = []
        for start in range(0, len(rows), width):
            guard()
            chunk = rows[start:start + width]
            started = time.perf_counter()
            cache, first = batch.prefill_rows(lm, [prompt for _, prompt in chunk])
            guesses = batch.decode(lm, cache, first, length).tolist()
            for (name, prompt), guess in zip(chunk, guesses):
                end = guess.index(THINK_END) + 1 if THINK_END in guess else len(guess)
                output.append({"name": name, "prompt": prompt, "generated": guess[:end]})
            print(f"Recorded {len(output)}/{len(rows)} prompts in {time.perf_counter() - started:.2f} s",
                  flush=True)
            del cache
            mx.clear_cache()
        return output

    # Training uses the fast batched kernels. Test traces use the one-stream control.
    invariant = lm._supports_batch_invariant_decode
    lm._supports_batch_invariant_decode = lambda: False
    try:
        trained = generate(train, 16)
    finally:
        lm._supports_batch_invariant_decode = invariant
    return {"train": trained, "test": generate(test, 1)}


class ParallelHead(nn.Module):
    """Predict each future token from the verified state and the known anchor."""

    def __init__(self, hidden, rank, vocabulary, depth):
        super().__init__()
        self.encoder = nn.Linear(hidden * 2, rank)
        self.projections = nn.Linear(rank, vocabulary * depth)
        self.depth = depth
        self.vocabulary = vocabulary

    def __call__(self, features):
        encoded = nn.silu(self.encoder(features))
        return self.projections(encoded).reshape(-1, self.depth, self.vocabulary)


class ParallelDraft(nn.Module):
    """Connect the trained head to the stock target verifier and cache rollback."""

    prefer_requested_block_size = True

    def __init__(self, head, vocabulary):
        super().__init__()
        self.head = head
        self.vocabulary = vocabulary
        self.config = SimpleNamespace(block_size=head.depth + 1, target_layer_ids=[39])

    def reset(self, target):
        self.embed_tokens = target.model.embed_tokens
        self.accept_lens = []
        self.draft_lens = []

    def make_cache(self):
        return []

    def draft_block(self, anchor, hidden, cache, block_size, sampler, token_dtype):
        del cache, sampler
        token = mx.array([anchor], token_dtype)
        joined = features(hidden[:, -1], self.embed_tokens(token))
        indices = mx.argmax(self.head(joined)[:, :block_size - 1], axis=-1)
        return self.vocabulary[indices].astype(token_dtype)


def features(hidden, anchor_embedding):
    def normalize(x):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)

    return mx.concatenate([normalize(hidden.astype(mx.float32)),
                           normalize(anchor_embedding.astype(mx.float32))], axis=-1)


def capture(lm, row, depth):
    prompt, output = row["prompt"], row["generated"]
    if len(output) <= depth:
        return None
    ids = mx.array([prompt + output[:-1]])
    hidden = []
    final = lm.model(ids, cache=lm.make_cache(), capture_layer_ids=[23, 31], hidden_sink=hidden)
    begin = len(prompt) - 1
    end = begin + len(output)
    anchors = mx.array(output[:-depth])
    combined = features(final[0, begin:end - depth], lm.model.embed_tokens(anchors))
    early = [mx.argmax(lm.lm_head(state[0, begin:end]), axis=-1) for state in hidden]
    full = mx.argmax(lm.lm_head(final[0, begin:end]), axis=-1)
    labels = np.lib.stride_tricks.sliding_window_view(np.asarray(output[1:], np.int32), depth).copy()
    mx.eval(combined, early, full)
    return combined, labels, [np.asarray(array) for array in early], np.asarray(full)


def cycles_for(matches):
    """Replay the accepted prefix of each block, with one full target token per cycle."""
    cursor = cycles = 0
    while cursor < len(matches):
        accepted = 0
        for correct in matches[cursor]:
            if not correct:
                break
            accepted += 1
        cursor += accepted + 1
        cycles += 1
    return min(cursor, len(matches)) / cycles


def train(lm, traces, args):
    depth = args.depth
    counts = Counter(token for row in traces["train"] for token in row["generated"])
    vocab = np.asarray([tok for tok, _ in counts.most_common(args.vocab)], np.int32)
    reverse = np.full(lm.args.vocab_size, -1, np.int32)
    reverse[vocab] = np.arange(len(vocab))
    train_rows = []
    for row in traces["train"]:
        result = capture(lm, row, depth)
        if result is not None:
            train_rows.append(result[:2])
    if not train_rows:
        raise RuntimeError("No complete training blocks")
    x = mx.concatenate([row[0] for row in train_rows])
    y = mx.array(reverse[np.concatenate([row[1] for row in train_rows])])
    mx.eval(x, y)

    mx.random.seed(TRAIN_SEED)
    head = ParallelHead(lm.args.hidden_size, args.rank, len(vocab), depth)
    optimizer = optim.AdamW(learning_rate=3e-4)

    def loss(model, x, y):
        logits = model(x)
        included = y >= 0
        ce = nn.losses.cross_entropy(logits, mx.maximum(y, 0), reduction="none")
        return (ce * included).sum() / mx.maximum(included.sum(), 1)

    value_and_grad = nn.value_and_grad(head, loss)
    for epoch in range(args.epochs):
        order = mx.random.permutation(x.shape[0])
        losses = []
        for start in range(0, len(order), 64):
            which = order[start:start + 64]
            value, grad = value_and_grad(head, x[which], y[which])
            optimizer.update(head, grad)
            mx.eval(head.parameters(), optimizer.state, value)
            losses.append(value.item())
        print(f"Epoch {epoch + 1} cross entropy {statistics.mean(losses):.3f}", flush=True)
    head.save_weights(str(RUNS / f"{args.name}.safetensors"))
    np.save(RUNS / f"{args.name}-vocabulary.npy", vocab)
    return head, vocab, int(x.shape[0])


def validate(lm, traces, head, vocabulary, args):
    stats = []
    for row in traces["test"]:
        guard()
        result = capture(lm, row, args.depth)
        if result is None:
            continue
        feature, labels, early, full = result
        pred = vocabulary[np.asarray(mx.argmax(head(feature), axis=-1))]
        expected = np.asarray(row["generated"])
        early_match = [state == expected for state in early]
        stats.append({
            "prompt": row["name"], "length": len(expected), "full_top1": float((expected == full).mean()),
            "head_top1": float((pred[:, 0] == labels[:, 0]).mean()),
            "head_replay": cycles_for(pred == labels),
            "shortlist_coverage": float(np.isin(labels, vocabulary).mean()),
            "early_top1": [float(compare.mean()) for compare in early_match],
            "early_replay": [cycles_for(np.lib.stride_tricks.sliding_window_view(
                compare[1:], args.depth)) for compare in early_match],
        })
    if len(stats) < 6:
        raise RuntimeError("Need at least six held-out traces")
    for metric, samples in (
        ("trained head replay", [row["head_replay"] for row in stats]),
        ("exit 24 replay", [row["early_replay"][0] for row in stats]),
        ("exit 32 replay", [row["early_replay"][1] for row in stats]),
    ):
        append_measurement(args.name, metric, samples, "tok/cycle", "MLX greedy traces", None,
                           "Held-out stock prefixes. Timings are separate.")
        print(f"{metric}: {statistics.median(samples):.3f} tokens per cycle", flush=True)
    return stats


def live(lm, traces, draft, args):
    prompts = traces["test"][:6]
    length = max(64, args.tokens)
    results = {}
    for variant in ("control-a", "candidate", "control-b"):
        samples = []
        for row in prompts:
            guard()
            prompt = row["prompt"]
            sample = (speculative(lm, prompt, length, draft, "dflash", args.depth + 1)
                      if variant == "candidate" else plain(lm, prompt, length))
            samples.append(sample)
        results[variant] = samples
        exact = sum(a["tokens"] == b["tokens"] for a, b in zip(samples, results["control-a"]))
        for metric, values, unit in (
            ("MLX thinking decode", [x["timed_tokens"] / x["seconds"] for x in samples], "tok/s"),
            ("tokens per cycle", [x["timed_tokens"] / x["cycles"] for x in samples], "tok/cycle"),
        ):
            append_measurement(f"{args.name}-{variant}", metric, values, unit, "MLX plain",
                               {"matched": exact, "n": len(samples), "tokens": length},
                               "One live stream with stock verifier and cache rollback.")
            print(f"{variant} {statistics.median(values):.3f} {unit}, exact {exact}/{len(samples)}",
                  flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--train-prompts", type=int, default=48)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    before = guard()
    lm = load_target()
    if TRACE.exists():
        traces = json.loads(TRACE.read_text())
    else:
        traces = collect(lm, args.train_prompts, args.tokens)
        TRACE.write_text(json.dumps(traces) + "\n")
    out = RUNS / f"{args.name}.json"
    if out.exists():
        report = json.loads(out.read_text())
        if report["args"] != vars(args):
            raise RuntimeError("Use a fresh name when changing the training settings")
        vocab = np.load(RUNS / f"{args.name}-vocabulary.npy")
        head = ParallelHead(lm.args.hidden_size, args.rank, len(vocab), args.depth)
        head.load_weights(str(RUNS / f"{args.name}.safetensors"))
    else:
        head, vocab, examples = train(lm, traces, args)
        stats = validate(lm, traces, head, vocab, args)
        report = {"examples": examples, "args": vars(args), "stats": stats, "before": before}
        out.write_text(json.dumps(report, indent=2) + "\n")
    draft = ParallelDraft(head, mx.array(vocab))
    report["live"] = live(lm, traces, draft, args)
    report["after"] = guard()
    if report["after"]["thermal"] != before["thermal"]:
        raise RuntimeError("The thermal status changed during the run")
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
