"""Measure DFlash2 at modest batch widths and check its greedy prefix."""

import argparse
from pathlib import Path
import statistics
import time

import mlx.core as mx
from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
from mlx_vlm.speculative.utils import make_speculative_batch, speculative_hidden_state

from bench import engine, guard, host_state, load, merge_rows, prefill, record
from levers import measure as measure_control


def sample(logits):
    return mx.argmax(logits, axis=-1)


def draft_prefill(lm, tok, batch, drafter, kind, block):
    caches, first, hidden = [], [], []
    layer_ids = list(drafter.config.target_layer_ids)
    prompts = engine.bench_prompts(tok, batch)
    for prompt in prompts:
        guard()
        cache = lm.make_cache()
        out = lm(mx.array([prompt]), cache=cache, capture_layer_ids=layer_ids)
        selected = speculative_hidden_state(kind, out)
        token = sample(out.logits[:, -1])
        mx.eval(selected, token, [c.state for c in cache])
        caches.append(cache)
        first.append(token)
        hidden.append(mx.pad(selected, [(0, 0), (34 - len(prompt), 0), (0, 0)]))
    cache = merge_rows(caches)
    return make_speculative_batch(
        lm, drafter, cache, mx.concatenate(hidden), draft_kind=kind,
        first_bonus=mx.concatenate(first), sampler=sample, draft_block_size=block,
        greedy_sampling=True,
    )


def measure(lm, tok, drafter, kind, batch, block, args):
    before = host_state()
    mx.reset_peak_memory()
    decoder = draft_prefill(lm, tok, batch, drafter, kind, block)
    got = [[t] for t in decoder.bonus]

    def step():
        new = decoder.step([32768] * batch, [len(row) for row in got])
        for old, emitted in zip(got, new):
            old.extend(emitted)
        return sum(map(len, new))

    for _ in range(3):
        step()
    samples = []
    tokens_per_round = []
    for _ in range(6):
        guard()
        start = time.perf_counter()
        count = sum(step() for _ in range(args.rounds))
        mx.eval([c.state for c in decoder.cache])
        samples.append(count / (time.perf_counter() - start))
        tokens_per_round.append(count / (batch * args.rounds))
    del decoder
    mx.clear_cache()
    peak = mx.get_peak_memory()
    steps = min(map(len, got))
    cache, first = prefill(lm, engine.bench_prompts(tok, batch))
    expected = engine.decode(lm, cache, first, steps).tolist()
    exact = sum(g[:steps] == e for g, e in zip(got, expected))
    record(args.output, f"dflash{block}-b{batch}/decode", statistics.median(samples), "tok/s", samples,
           "Greedy target verification. Six windows after three warm-up rounds. Same-width patched control prefix.",
           batch=batch, control=f"baseline-b{batch}", samples=samples, peak_gib=peak / 1024**3,
           parity={"matched_rows": exact, "rows": batch, "tokens_per_row": steps},
           tokens_per_row_round=tokens_per_round, host_before=before, host_after=host_state())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--blocks", type=int, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lm, tok = load()
    guard()
    path = Path.home() / "models/omlx-models/Qwen4-35B-A3B-Dflash2"
    drafter, kind = load_drafter(str(path), kind="dflash")
    validate_drafter_compatibility(lm, drafter, kind)
    prompts = engine.bench_prompts(tok, args.batch)
    measure_control(lm, prompts, "control", 8, args.output, 0)
    for index, block in enumerate(args.blocks, start=1):
        measure(lm, tok, drafter, kind, args.batch, block, args)
        mx.clear_cache()
        measure_control(lm, prompts, "control", 8, args.output, index)


if __name__ == "__main__":
    main()
