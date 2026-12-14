"""Time decode with real attention and index caches at long histories."""

import argparse
from pathlib import Path
import statistics
import time

import mlx.core as mx

from bench import GIB, ROOT, advance, guard, host_state, load, merge_rows, record, stable_host
from q8_state import install, pack_prefill


def shape(lm, tokenizer, batch, length, state, output):
    guard()
    before = host_state()
    mx.clear_cache()
    mx.reset_peak_memory()
    ids = tokenizer.encode((ROOT / "long_context.txt").read_text(), add_special_tokens=False)
    if not ids:
        raise ValueError("The local prompt text is empty.")
    ids = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
    cache = lm.make_cache()
    start = time.perf_counter()
    scores = lm(mx.array([ids]), cache=cache, logits_to_keep=1).logits[0, -1]
    token = mx.argpartition(scores, kth=-batch)[-batch:]
    mx.eval(token, [entry.state for entry in cache])
    if state == "q8":
        pack_prefill(lm, cache)
    merged = merge_rows([list(cache) for _ in range(batch)])
    del cache
    mx.eval(token, [entry.state for entry in merged])
    setup = time.perf_counter() - start
    initial_cache_bytes = sum(entry.nbytes for entry in merged)
    samples = []
    with install(state):
        token = advance(lm, merged, token, 8)
        for _ in range(6):
            guard()
            start = time.perf_counter()
            token = advance(lm, merged, token, 4)
            samples.append(batch * 4 / (time.perf_counter() - start))
    after = host_state()
    record(
        output, f"{state}-b{batch}-l{length}/context-decode", statistics.median(samples), "tok/s", samples,
        "Real prefill and cache merge. One shared benign history, with distinct initial continuation tokens.",
        control=f"{state}-b{batch}-l32", batch=batch, context=length, samples=samples,
        cache_gib=initial_cache_bytes / GIB, setup_s=setup, peak_gib=mx.get_peak_memory() / GIB,
        valid=stable_host(before, after), host_before=before, host_after=after,
        token_range=[int(mx.min(token).item()), int(mx.max(token).item())],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", nargs="+", required=True, help="batch:length pairs")
    parser.add_argument("--state", choices=("fp32", "q8"), default="fp32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lm, tok = load()
    for pair in args.shape:
        batch, length = map(int, pair.split(":"))
        if batch < 2 or length < 1:
            parser.error("Use batch >= 2 and a positive history length.")
        shape(lm, tok, batch, length, args.state, args.output)


if __name__ == "__main__":
    main()
