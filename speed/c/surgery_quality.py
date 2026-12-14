"""Compare decode surgery with stock on the local 100-prompt quality set."""

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import statistics

import mlx.core as mx

from bench import engine, guard, host_state, load, prefill, record, stable_host
from compact_moe import compact, load_pools, recovery_context
import levers
import moe_surgery as moe
from parity import PROMPT_COUNT, TOKEN_COUNT, prompts, reference, top_logprobs
import q8_state


MODES = (*moe.EXPERIMENTS, "fp16", "q8", "q8-early", "fp16-glue", "compact-q8", "recovered-q8")


def load_reference(lm, ids, path, stock_batch):
    fingerprint = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if path.exists():
        arrays, meta = mx.load(str(path), return_metadata=True)
        if meta["prompts"] != fingerprint or arrays["token"].shape != (TOKEN_COUNT, PROMPT_COUNT):
            raise ValueError(f"{path} belongs to a different prompt set.")
        return [
            (arrays["token"][i], arrays["top"][i], arrays["logp"][i])
            for i in range(TOKEN_COUNT)
        ]
    golden = reference(lm, ids, stock_batch)
    arrays = {key: mx.stack(column) for key, column in zip(("token", "top", "logp"), zip(*golden))}
    mx.save_safetensors(str(path), arrays, {"prompts": fingerprint})
    return golden


def divergences(logp, logq):
    p = mx.exp(logp)
    logp_mass = mx.logsumexp(logp, axis=-1, keepdims=True)
    logq_mass = mx.logsumexp(logq, axis=-1, keepdims=True)
    cond = mx.sum(mx.exp(logp - logp_mass) * (logp - logp_mass - logq + logq_mass), axis=-1)
    p_tail = mx.maximum(1 - mx.sum(p, axis=-1), 1e-12)
    q_tail = mx.maximum(1 - mx.sum(mx.exp(logq), axis=-1), 1e-12)
    bucket = mx.sum(p * (logp - logq), axis=-1) + p_tail * (mx.log(p_tail) - mx.log(q_tail))
    return cond, bucket


@contextmanager
def install(lm, mode, pools):
    with ExitStack() as stack:
        if mode in moe.EXPERIMENTS:
            stack.enter_context(moe.install(lm, mode, pools))
        elif mode == "fp16-glue":
            stack.enter_context(levers.install(mode))
        elif mode == "q8-early" or mode.endswith("q8"):
            stack.enter_context(q8_state.install("q8"))
        else:
            stack.enter_context(q8_state.install(mode))
        yield


def measure(lm, ids, golden, mode, pools, chunk, output, scales=None, fillers=()):
    conditionals, buckets, matches = [], [], []
    before = host_state()
    for offset in range(0, len(ids), chunk):
        guard()
        group = ids[offset:offset + chunk]
        count = len(group)
        compressed_prefill = mode in ("q8-early", "compact-q8", "recovered-q8")
        prepare_cache = (lambda cache: q8_state.pack_prefill(lm, cache)) if compressed_prefill else None
        steps = []
        with recovery_context(lm, scales):
            cache, logits = prefill(lm, group + list(fillers), last_logits=True, prepare_cache=prepare_cache)
        with recovery_context(lm, scales), install(lm, mode, pools):
            for i, (token, top, logp) in enumerate(golden):
                group_slice = slice(offset, offset + len(group))
                token, top, logp = token[group_slice], top[group_slice], logp[group_slice]
                logq = top_logprobs(logits[:count], top)
                cond, bucket = divergences(logp, logq)
                next_tokens = mx.argmax(logits, axis=-1)
                match = next_tokens[:count] == token
                mx.eval(cond, bucket, match)
                steps.append((cond, bucket, match))
                if i % 16 == 0:
                    guard()
                if i + 1 < TOKEN_COUNT:
                    inputs = mx.concatenate([token, next_tokens[count:]]) if fillers else token
                    logits = lm(inputs[:, None], cache=cache).logits[:, -1]
        cond, bucket, match = (mx.stack(values) for values in zip(*steps))
        conditionals.extend(mx.mean(cond, axis=0).tolist())
        buckets.extend(mx.mean(bucket, axis=0).tolist())
        matches.extend(mx.all(match, axis=0).tolist())
        print(f"{mode}: {offset + len(group)}/{len(ids)} prompts", flush=True)
        del cache, logits
    after = host_state()
    info = {
        "top64_conditional_kl": statistics.mean(conditionals),
        "top64_plus_tail_kl": statistics.mean(buckets),
        "greedy_match": sum(matches), "prompts": len(matches), "tokens": TOKEN_COUNT,
        "passed": statistics.mean(conditionals) < 0.001 and statistics.mean(buckets) < 0.001 and sum(matches) >= 95,
    }
    record(
        output, f"{mode}-b{chunk + len(fillers)}/top64-kl", info["top64_conditional_kl"], "nats", conditionals,
        "Stock invariant reference. Same stock continuation fed to each path. The second KL adds a tail bucket.",
        control="stock-invariant", parity=info, batch=chunk + len(fillers), valid=stable_host(before, after),
        filler_rows=len(fillers),
        host_before=before, host_after=after,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--pad-to", type=int, help="Add benchmark rows to test this decode width")
    parser.add_argument("--stock-batch", type=int, default=25)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    lm, tok = load()
    ids = prompts(tok)
    if not 1 <= args.batch <= len(ids) or len(ids) % args.batch:
        parser.error("Use a quality batch size that divides the 100 scored prompts.")
    if args.pad_to is not None and args.pad_to < args.batch:
        parser.error("The padded width must be at least the quality batch size.")
    fillers = engine.bench_prompts(tok, (args.pad_to or args.batch) - args.batch)
    golden = load_reference(lm, ids, args.ref, args.stock_batch)
    compact_modes = {"compact-q8", "recovered-q8"}
    pools = None
    if {"prune64", *compact_modes}.intersection(args.modes):
        if args.calibration is None:
            parser.error("Pruning requires the expert census.")
        pools = load_pools(args.calibration)
        if len(pools) != len(lm.model.layers):
            raise ValueError("The calibration file needs one pool per layer.")
    for mode in args.modes:
        if mode in compact_modes:
            continue
        measure(lm, ids, golden, mode, pools, args.batch, args.output, fillers=fillers)
    if compact_modes.intersection(args.modes):
        compact(lm, pools, 4)
        for mode in args.modes:
            if mode not in compact_modes:
                continue
            scales = None
            if mode == "recovered-q8":
                if args.recovery is None:
                    parser.error("The recovered model requires its fitted coefficients.")
                saved = mx.load(args.recovery)
                scales = [saved[str(i)] for i in range(len(pools))]
            measure(lm, ids, golden, mode, pools, args.batch, args.output, scales, fillers)


if __name__ == "__main__":
    main()
