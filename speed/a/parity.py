"""Check last-prompt-token KL and exact model state on 100 local Alpaca prompts."""

import argparse
import os
import statistics

import mlx.core as mx
from mlx.utils import tree_flatten

from measure import record, system_state
from mlx_prefill import load_model, prefill, set_patches, PROMPT_TOKENS


def payload(cache):
    return [
        c.state if not hasattr(c, "index_keys") else
        (c.state, c.index_keys, c.index_position_ids, c.index_block_keys)
        for c in cache
    ]


def identical(a, b):
    a_fields, b_fields = tree_flatten(a), tree_flatten(b)
    if len(a_fields) != len(b_fields):
        return False
    equal = []
    for (a_key, a_value), (b_key, b_value) in zip(a_fields, b_fields):
        if a_key != b_key:
            return False
        if isinstance(a_value, mx.array) or isinstance(b_value, mx.array):
            if not isinstance(a_value, mx.array) or not isinstance(b_value, mx.array):
                return False
            if a_value.shape != b_value.shape or a_value.dtype != b_value.dtype:
                return False
            equal.append(mx.array_equal(a_value, b_value))
        elif a_value != b_value:
            return False
    return not equal or bool(mx.all(mx.stack(equal)).item())


def kl64(reference, candidate):
    reference = reference.astype(mx.float32)
    candidate = candidate.astype(mx.float32)
    top = mx.argpartition(reference, -64)[-64:]
    logp = reference[top] - mx.logsumexp(reference)
    logq = candidate[top] - mx.logsumexp(candidate)
    p = mx.exp(logp)
    p_res = mx.maximum(1 - mx.sum(p), 1e-8)
    q_res = mx.maximum(1 - mx.sum(mx.exp(logq)), 1e-8)
    return max(0.0, float((mx.sum(p * (logp - logq)) + p_res * (mx.log(p_res) - mx.log(q_res))).item()))


def decode(lm, logits, cache, tokens):
    out = []
    for i in range(tokens):
        token = mx.argmax(logits)
        mx.eval(token)
        out.append(token)
        if i + 1 < tokens:
            logits = lm(token[None, None], cache=cache).logits[0, -1]
    return mx.stack(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["ple", "quality-full", "combined-full"])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--decode-count", type=int, default=0)
    parser.add_argument("--mapped", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    from datasets import load_dataset

    ds = load_dataset("mlabonne/harmless_alpaca", split=f"test[:{args.count}]")
    lm, tok, state = load_model(mapped=args.mapped)
    for case in args.cases:
        kl, greedy_match, observed_match, exact_cache = [], [], [], []
        for i, example in enumerate(ds):
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": example["text"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            if not rendered.rstrip().endswith("<think>"):
                raise RuntimeError("The template failed to enable thinking")
            ids = mx.array(tok.encode(rendered, add_special_tokens=False))[None]
            set_patches("stock")
            _, ref, ref_cache = prefill(lm, ids, 2048)
            set_patches(case)
            _, actual, actual_cache = prefill(lm, ids, PROMPT_TOKENS if case.endswith("-full") else 2048)
            kl.append(kl64(ref, actual))
            greedy_match.append(int(mx.argmax(ref).item() == mx.argmax(actual).item()))
            exact_cache.append(int(identical(payload(ref_cache), payload(actual_cache)) and mx.array_equal(ref, actual).item()))
            if i < args.decode_count:
                set_patches("stock")
                reference_tokens = decode(lm, ref, ref_cache, 128)
                set_patches(case)
                candidate_tokens = decode(lm, actual, actual_cache, 128)
                observed_match.append(int(mx.array_equal(reference_tokens, candidate_tokens).item()))
            if (i + 1) % 10 == 0:
                print(f"{case}: {i + 1} prompts", flush=True)
        parity = {"mean_kl": statistics.mean(kl), "first_token_equal": sum(greedy_match),
                  "identical_prefill_state_and_logits": sum(exact_cache),
                  "matched_all_128_actual": sum(observed_match), "decoded_prompts": len(observed_match),
                  "prompts": len(ds), "thinking": True}
        record(f"{case} top64 plus other probability", "prefill KL", kl, "nats",
               control="stock MLX", parity=parity, notes={"before": state, "after": system_state(), "mapped": args.mapped})


if __name__ == "__main__":
    main()
