"""Screen the bundled Qwen4 MTP head with a batched two-token verifier."""

import argparse
from pathlib import Path
import statistics
import time

import mlx.core as mx
from mlx_vlm.speculative.cache_state import start_speculative_cache
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import Qwen4ExpMTPSplitter

from bench import GIB, engine, guard, host_state, load, merge_rows, record, stable_host
from moe_surgery import chat_ids
from parity import prompts as parity_prompts


BF16 = Path.home() / "models/Qwen4-35B-A3B"


def prefill(lm, prompts):
    states, tokens, hidden = [], [], []
    for i, ids in enumerate(prompts):
        if i % 8 == 0:
            guard()
        cache = lm.make_cache()
        out = lm(mx.array([ids]), cache=cache, return_hidden=True, logits_to_keep=1)
        first = mx.argmax(out.logits[:, -1:], axis=-1)
        last_hidden = out.hidden_states[0][:, -1:]
        mx.eval(first, last_hidden, [entry.state for entry in cache])
        states.append(cache)
        tokens.append(first)
        hidden.append(last_hidden)
    return merge_rows(states), mx.concatenate(tokens), mx.concatenate(hidden)


def verified_step(lm, draft, cache, bonus, hidden):
    # The stateless head omits draft KV reads. The target still verifies both positions.
    proposal = propose(lm, draft, bonus, hidden)
    inputs = mx.concatenate((bonus, proposal), axis=1)
    position = cache[lm.model.fa_idx].offset[:, None] + mx.arange(2)[None, :]
    transaction = start_speculative_cache(cache, 2)
    try:
        target = lm(inputs, cache=cache, return_hidden=True, position_ids=position)
        tokens = mx.argmax(target.logits, axis=-1)
        accepted = (tokens[:, :1] == proposal).astype(mx.int32)
        mx.eval(tokens, accepted)
        retained = (accepted[:, 0] + 1).tolist()
        transaction.commit(retained)
    except BaseException:
        transaction.abort()
        raise
    hidden = mx.take_along_axis(target.hidden_states[0], accepted[..., None], axis=1)
    next_bonus = mx.take_along_axis(tokens, accepted, axis=1)
    return next_bonus, hidden, sum(retained), tokens, retained


def propose(lm, draft, bonus, hidden):
    drafted, _ = draft._forward_hidden(lm.model.embed_tokens(bonus), hidden, bonus, None)
    return mx.argmax(lm.lm_head(drafted), axis=-1)


def screen_head(lm, draft, prompts, output):
    state, bonus, hidden = prefill(lm, prompts)
    samples, matches = [], []
    before = host_state()
    for step in range(26):
        guard()
        start = time.perf_counter()
        proposed = propose(lm, draft, bonus, hidden)
        mx.eval(proposed)
        duration = 1000 * (time.perf_counter() - start)
        target = lm(bonus, cache=state, return_hidden=True)
        bonus = mx.argmax(target.logits, axis=-1)
        hidden = target.hidden_states[0]
        accepted = int(mx.sum(proposed == bonus).item())
        mx.eval(hidden, [entry.state for entry in state])
        if step >= 2:
            samples.append(duration)
            matches.append(accepted / len(prompts))
    after = host_state()
    record(
        output, f"stateless-mtp-b{len(prompts)}/proposal-ms", statistics.median(samples), "ms", samples,
        "Two warm steps and 24 proposals. Compare every proposal to the greedy target at the same prefix.",
        batch=len(prompts), acceptance=statistics.mean(matches), samples=samples, host_before=before,
        host_after=after, valid=stable_host(before, after),
    )


def greedy_step(lm, cache, bonus):
    return mx.argmax(lm(bonus, cache=cache).logits, axis=-1)


def measure(lm, draft, prompts, mode, rounds, output, leg):
    before = host_state()
    mx.clear_cache()
    mx.reset_peak_memory()
    cache, bonus, hidden = prefill(lm, prompts)
    batch = len(prompts)
    emitted = [[int(token)] for token in bonus[:, 0].tolist()]

    def step():
        nonlocal bonus, hidden
        if mode == "control":
            bonus = greedy_step(lm, cache, bonus)
            mx.async_eval(bonus)
            return batch
        bonus, hidden, count, verified, retained = verified_step(lm, draft, cache, bonus, hidden)
        # Keep a sample of the actual emitted prefixes for the equality check.
        if len(emitted[0]) < 128:
            for row, tokens, length in zip(emitted, verified.tolist(), retained):
                row.extend(tokens[:length])
        return count

    for _ in range(3):
        step()
    mx.eval(bonus, [entry.state for entry in cache])
    samples, per_row, times = [], [], []
    for _ in range(6):
        guard()
        start = time.perf_counter()
        count = sum(step() for _ in range(rounds))
        mx.eval(bonus, [entry.state for entry in cache])
        seconds = time.perf_counter() - start
        samples.append(count / seconds)
        per_row.append(count / (rounds * batch))
        times.append(seconds * 1000 / rounds)
    after = host_state()
    peak = mx.get_peak_memory()
    del cache, bonus, hidden
    parity = None
    if mode == "mtp":
        mx.clear_cache()
        ref_cache, token, _ = prefill(lm, prompts)
        tokens = [token[:, 0]]
        for _ in range(max(map(len, emitted)) - 1):
            token = greedy_step(lm, ref_cache, token)
            mx.async_eval(token)
            tokens.append(token[:, 0])
        expected = mx.stack(tokens, axis=1).tolist()
        parity = {
            "whole_measured_prefix_matches": sum(row == ref[:len(row)] for row, ref in zip(emitted, expected)),
            "rows": batch,
            "emitted_length_range": [min(map(len, emitted)), max(map(len, emitted))],
        }
    record(
        output, f"{mode}-mtp-b{batch}/decode", statistics.median(samples), "tok/s", samples,
        "BF16 native MTP head without draft KV. Eight-bit target. Two target positions, with per-row cache commits.",
        control=f"control-mtp-b{batch}", parity=parity, batch=batch, leg=leg, samples=samples,
        tokens_per_row_round=per_row, ms_per_round=times, peak_gib=peak / GIB,
        host_before=before, host_after=after, valid=stable_host(before, after),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lm, tok = load()
    guard()
    # The checkpoint's local model file bypasses automatic MTP extraction.
    # Resolve the splitter directly so this loads only mtp.* tensors.
    draft = Qwen4ExpMTPSplitter().load(BF16, lazy=True)
    for field in ("hidden_size", "hc_count", "vocab_size"):
        if getattr(draft.args, field) != getattr(lm.args, field):
            raise ValueError(f"Native MTP geometry differs in {field}.")
    draft.eval()
    ids = parity_prompts(tok)
    if len(ids) < args.batch:
        ids += [chat_ids(tok, "Explain what makes an argument clear.")] * (args.batch - len(ids))
    screen_head(lm, draft, ids[:args.batch], args.output)
    for leg, mode in enumerate(("control", "mtp", "control")):
        measure(lm, draft, ids[:args.batch], mode, args.rounds, args.output, leg)


if __name__ == "__main__":
    main()
