"""Measure non-overlapping module timings with eval barriers."""

import argparse
import collections
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta
from mlx_vlm.models.qwen4_exp import language as model
from mlx_vlm.models.switch_layers import SwitchGLU

from bench import advance, engine, guard, host_state, load, prefill, record


def profile(lm, tok, batch, output):
    enabled = False
    active = collections.defaultdict(float)
    classes = {
        model.Qwen4ExpGatedDeltaNet: "gdn",
        model.Qwen4ExpAttention: "qsa",
        model.Qwen4ExpSparseMoeBlock: "moe",
        model.Qwen4ExpPLELayer: "ple",
        model.Qwen4ExpGatedResidual: "hyper",
        SwitchGLU: "experts",
    }

    def instrument(func, label):
        def wrapped(self, *args, **kwargs):
            if not enabled:
                return func(self, *args, **kwargs)
            mx.eval(args[0])
            start = time.perf_counter()
            result = func(self, *args, **kwargs)
            mx.eval(result)
            active[label] += (time.perf_counter() - start) * 1000
            return result
        return wrapped

    cache, y = prefill(lm, engine.bench_prompts(tok, batch))
    y = advance(lm, cache, y, 8)
    originals = {cls: cls.__call__ for cls in classes}
    gdn = gated_delta.gated_delta_kernel

    def time_recurrent(*args, **kwargs):
        if not enabled:
            return gdn(*args, **kwargs)
        mx.eval(args[:5])
        start = time.perf_counter()
        result = gdn(*args, **kwargs)
        mx.eval(result)
        active["recurrent"] += (time.perf_counter() - start) * 1000
        return result

    samples = collections.defaultdict(list)
    try:
        for cls, label in classes.items():
            cls.__call__ = instrument(originals[cls], label)
        gated_delta.gated_delta_kernel = time_recurrent
        before = host_state()
        enabled = True
        for _ in range(6):
            guard()
            active.clear()
            start = time.perf_counter()
            y = advance(lm, cache, y, 1)
            total = (time.perf_counter() - start) * 1000
            samples["total"].append(total)
            nested = active["experts"] + active["recurrent"]
            samples["other"].append(total - (sum(active.values()) - nested))
            for label, value in active.items():
                samples[label].append(value)
        after = host_state()
    finally:
        for cls, func in originals.items():
            cls.__call__ = func
        gated_delta.gated_delta_kernel = gdn
    for label, values in samples.items():
        record(output, f"profile-b{batch}/{label}", statistics.median(values), "ms", values,
               "Wall time with MX eval after each module. Compare shares within this run.",
               batch=batch, samples=values, host_before=before, host_after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    lm, tok = load()
    for size in options.sizes:
        profile(lm, tok, size, options.output)
        mx.clear_cache()
