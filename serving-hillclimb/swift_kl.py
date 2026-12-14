"""Measure full-vocabulary KL on fixed Swift prefixes. Do not retain prompts or logits."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

from reasoning_weights import TASKS, reasoning_adapter
from swift_draft import DEST, REV, engine, guard, mx, packed, prompts, require, swift_target

LENGTH = 32


def log_probs(lm, ids, continuation):
    guard()
    seq = ids + continuation[:-1]
    logits = lm(mx.array([seq]), cache=lm.make_cache()).logits[0, len(ids)-1:].astype(mx.float32)
    require(logits.shape == (LENGTH, 248320), "Incomplete scores")
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    mx.eval(lp)
    return lp


def apply(lm, name, strength):
    keys = sorted(json.loads((DEST / "swift-verified.json").read_text())["changed"])
    index = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
    adapter = reasoning_adapter(name, keys) if name else {}
    for i, key in enumerate(keys):
        if not i % 10:
            guard()
        _, _, _, layer, kind, attr, _ = key.split(".")
        proj = getattr(getattr(lm.model.layers[int(layer)], kind), attr)
        # Each variant starts from the same unmodified Swift BF16 matrices.
        q = packed(DEST, index[key], key, adapter.get(key), strength)
        mx.eval(q)
        proj.weight, proj.scales, proj.biases = q
    mx.clear_cache()


def main(path, tasks=False):
    guard(start=True)
    require(not path.exists(), "Use a fresh output file")
    _, test = prompts()
    lm = swift_target()
    references = []
    for ids in test:
        guard()
        tokens = engine.plain(lm, ids, LENGTH)["tokens"]
        require(not set(tokens) & {248044, 248046}, "Short sample")
        references.append((ids, tokens, log_probs(lm, ids, tokens)))
    out = {"revision": REV, "precision": "MLX affine 8-bit group 64", "length": LENGTH,
           "prompts": len(test), "prompt_hash": hashlib.sha256(json.dumps(test).encode()).hexdigest(),
           "measure": "KL(Swift || variant), nats per position", "runs": []}
    trials = [("A1", 1.0), ("B1", 1.0), ("B1", 0.5)]
    if tasks:
        trials = [(task, 0.04) for task in TASKS] + [("Task", 1.0), ("Mix", 1.0), ("Mix", 0.5)]
    for name, strength in [*trials, (None, 0.0)]:
        apply(lm, name, strength)
        values, changed = [], 0
        for ids, tokens, teacher in references:
            trial = log_probs(lm, ids, tokens)
            values.extend((mx.exp(teacher) * (teacher - trial)).sum(axis=-1).tolist())
            changed += int((mx.argmax(teacher, axis=-1) != mx.argmax(trial, axis=-1)).sum().item())
        row = dict(adapter=name or "restore", strength=strength, n=len(values),
                   mean_kl=statistics.mean(values), changed_top1=changed)
        print(row, flush=True)
        out["runs"].append(row)
    require(abs(row["mean_kl"]) < 1e-6 and not changed, "Swift restore failed")
    guard()
    with path.open("x") as f:
        print(json.dumps(out, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--tasks", action="store_true")
    args = parser.parse_args()
    main(args.path, args.tasks)
