#!/usr/bin/env python3
"""Fit recovered top-k output scales against the stock MoE on thinking rows."""

import argparse
import json
import os
import statistics

os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")

import mlx.core as mx
import numpy as np

from bench_splash import append_measurement
from mlx_probe import RUNS, guard, load_target
from train_draft import TRACE


def probe(module, inputs, k):
    router = module.gate(inputs).astype(mx.float32)
    selected = mx.argsort(-router, axis=-1)[..., :8]
    logits = mx.take_along_axis(router, selected, axis=-1)
    outputs = module.switch_mlp(inputs, selected).astype(mx.float32)
    weights = mx.softmax(logits, axis=-1, precise=True)
    stock = (weights[..., None] * outputs).sum(axis=-2)
    limited = mx.softmax(logits[..., :k], axis=-1, precise=True)[..., None] * outputs[..., :k, :]
    residual = stock - limited.sum(axis=-2)
    gram = mx.einsum("...id,...jd->...ij", limited, limited)
    rhs = mx.einsum("...id,...d->...i", limited, residual)
    energy = mx.sum(mx.square(residual), axis=-1)
    return selected[..., :k], gram, rhs, energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, choices=[4, 6], default=6)
    parser.add_argument("--prompts", type=int, default=24)
    args = parser.parse_args()
    before = guard()
    traces = json.loads(TRACE.read_text())["train"][:args.prompts]
    lm = load_target()
    blocks = [layer.mlp for layer in lm.model.layers]
    layers = {id(block): index for index, block in enumerate(blocks)}
    experts = blocks[0].num_experts
    gram = np.zeros((len(blocks), experts, experts), dtype=np.float64)
    rhs = np.zeros((len(blocks), experts), dtype=np.float64)
    energy = np.zeros(len(blocks), dtype=np.float64)
    captures = {}
    use_positions = None
    block_class = type(blocks[0])
    original = block_class.__call__

    def capture(self, x):
        index = layers[id(self)]
        captures[index] = probe(self, x[:, use_positions], args.top)
        return original(self, x)

    block_class.__call__ = capture
    count = 0
    try:
        for row in traces:
            guard()
            prompt, generated = row["prompt"], row["generated"]
            positions = np.unique(np.linspace(len(prompt), len(prompt) + len(generated) - 1,
                                              min(24, len(generated)), dtype=np.int32))
            use_positions = mx.array(positions)
            tokens = mx.array([prompt + generated])
            result = lm.model(tokens, cache=lm.make_cache())
            mx.eval(result, captures)
            if len(captures) != len(blocks):
                raise RuntimeError("The target did not visit every expert layer")
            for layer, tensors in captures.items():
                ids, dots, delta, gap = [np.asarray(tensor)[0] for tensor in tensors]
                np.add.at(gram[layer], (ids[:, :, None], ids[:, None, :]), dots)
                np.add.at(rhs[layer], ids, delta)
                energy[layer] += gap.sum()
            count += len(positions)
            captures.clear()
            mx.clear_cache()
    finally:
        block_class.__call__ = original

    scales = np.ones_like(rhs, dtype=np.float32)
    reductions = []
    for layer, cross in enumerate(gram):
        diagonal = np.diag(cross)
        regularizer = np.diag(0.10 * diagonal + 0.01 * diagonal.max() + 1e-6)
        change = np.clip(np.linalg.solve(cross + regularizer, rhs[layer]), -0.4, 0.4)
        scales[layer] = 1.0 + change
        improvement = 2 * np.dot(change, rhs[layer]) - np.dot(change, cross @ change)
        reductions.append(float(improvement / max(energy[layer], 1e-9)))
    name = f"expert-recovery-k{args.top}"
    scales.astype("<f4").tofile(RUNS / f"{name}.f32")
    after = guard()
    if after["thermal"] != before["thermal"]:
        raise RuntimeError("Thermal state changed")
    record = {"rows_per_layer": count, "fit_reduction": reductions, "top": args.top,
              "scale_range": [float(scales.min()), float(scales.max())],
              "before": before, "after": after}
    (RUNS / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
    append_measurement(name, "training MoE residual energy saved", reductions, "fraction",
                       f"unadjusted top-{args.top}", None, f"{count} stock thinking rows per layer")
    print(f"{count} rows/layer. Median training error reduction {statistics.median(reductions):.4f}")


if __name__ == "__main__":
    main()
