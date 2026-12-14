"""Measure reference top-64 KL and 128-token thinking-on greedy parity."""

import argparse
from pathlib import Path
import statistics
from unittest.mock import patch

import mlx.core as mx

from bench import engine, guard, load, prefill, record
from levers import CONFIGS, gd, install, stock_gdn

PROMPT_COUNT = 100
TOKEN_COUNT = 128
TOP_K = 64


def prompts(tok):
    from datasets import load_dataset

    rows = load_dataset("mlabonne/harmless_alpaca", split="test[:100]")
    result = []
    for row in rows:
        text = tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": row["text"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        if not text.rstrip().endswith("<think>"):
            raise ValueError("The tokenizer did not use the thinking-on template.")
        result.append(tok.encode(text, add_special_tokens=False))
    if len(result) != PROMPT_COUNT:
        raise ValueError(f"Expected {PROMPT_COUNT} prompts.")
    return result


def top_logprobs(logits, top):
    logits = logits.astype(mx.float32)
    return mx.take_along_axis(logits, top, axis=-1) - mx.logsumexp(logits, axis=-1, keepdims=True)


def reference_group(lm, ids, offset):
    stock_invariant = type(lm)._supports_batch_invariant_decode.__get__(lm)
    golden = []
    with patch.object(gd, "gated_delta_kernel", stock_gdn), patch.object(
        lm, "_supports_batch_invariant_decode", stock_invariant
    ):
        cache, logits = prefill(lm, ids, last_logits=True)
        for index in range(TOKEN_COUNT):
            if index % 16 == 0:
                guard()
                print(f"stock rows {offset + 1} to {offset + len(ids)}, token {index}/{TOKEN_COUNT}", flush=True)
            token = mx.argmax(logits, axis=-1)
            top = mx.argpartition(logits, kth=-TOP_K, axis=-1)[:, -TOP_K:]
            logp = top_logprobs(logits, top)
            mx.eval(token, top, logp)
            golden.append((token, top, logp))
            if index + 1 != TOKEN_COUNT:
                logits = lm(token[:, None], cache=cache).logits[:, -1]
    return golden


def reference(lm, ids, batch):
    groups = [
        reference_group(lm, ids[offset : offset + batch], offset)
        for offset in range(0, len(ids), batch)
    ]
    return [
        tuple(mx.concatenate(column, axis=0) for column in zip(*step))
        for step in zip(*groups)
    ]


def compare_group(lm, tok, ids, golden, batch, name):
    count = len(ids)
    fillers = engine.bench_prompts(tok, batch - count)
    cache, logits = prefill(lm, ids + fillers, last_logits=True)
    kl, conditional_kl, matches = [], [], []
    with install(name):
        for index, (ref_token, top, logp) in enumerate(golden):
            if index % 16 == 0:
                guard()
            token = mx.argmax(logits, axis=-1)
            logq = top_logprobs(logits[:count], top)
            divergence = mx.sum(mx.exp(logp) * (logp - logq), axis=-1)
            p64 = logp - mx.logsumexp(logp, axis=-1, keepdims=True)
            q64 = logq - mx.logsumexp(logq, axis=-1, keepdims=True)
            conditional = mx.sum(mx.exp(p64) * (p64 - q64), axis=-1)
            match = token[:count] == ref_token
            mx.eval(divergence, conditional, match)
            kl.append(divergence)
            conditional_kl.append(conditional)
            matches.append(match)
            if index + 1 != TOKEN_COUNT:
                inputs = mx.concatenate([ref_token, token[count:]], axis=0)
                logits = lm(inputs[:, None], cache=cache).logits[:, -1]
    per_prompt = mx.mean(mx.stack(kl, axis=1), axis=1).tolist()
    conditional_per_prompt = mx.mean(mx.stack(conditional_kl, axis=1), axis=1).tolist()
    exact = int(mx.sum(mx.all(mx.stack(matches, axis=1), axis=1)).item())
    return per_prompt, conditional_per_prompt, exact


def compare(lm, tok, ids, golden, batch, name, output):
    per_prompt, conditional_per_prompt, exact = [], [], 0
    for offset in range(0, len(ids), batch):
        end = offset + batch
        group = [tuple(a[offset:end] for a in entry) for entry in golden]
        divergence, conditional, matched = compare_group(lm, tok, ids[offset:end], group, batch, name)
        per_prompt.extend(divergence)
        conditional_per_prompt.extend(conditional)
        exact += matched
    avg_kl = statistics.mean(per_prompt)
    parity = {"mean_kl": avg_kl, "conditional_kl": statistics.mean(conditional_per_prompt),
              "greedy_match": exact, "prompts": PROMPT_COUNT,
              "tokens": TOKEN_COUNT, "passed": avg_kl < 0.001 and exact >= 95}
    record(output, f"{name}-b{batch}/top64-kl", avg_kl, "nats", per_prompt,
           "Stock MLX 8-bit reference with its invariant path. Stock continuation fed to each candidate.",
           control="stock-invariant", parity=parity, batch=batch)
    record(output, f"{name}-b{batch}/greedy-match", exact, "prompts", [],
           "A prompt matches only if its first 128 argmax tokens all equal stock.",
           control="stock-invariant", parity=parity, batch=batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=PROMPT_COUNT)
    parser.add_argument("--stock-batch", type=int, default=64)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch, args.stock_batch) < 1:
        parser.error("Batch sizes must be positive.")
    lm, tok = load()
    ids = prompts(tok)
    golden = reference(lm, ids, args.stock_batch)
    for name in args.configs:
        compare(lm, tok, ids, golden, args.batch, name, args.output)
        mx.clear_cache()


if __name__ == "__main__":
    main()
