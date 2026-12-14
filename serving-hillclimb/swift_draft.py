"""Small offline Swift DFlash2 training experiment. Never writes to a base checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

from paired import MODELS, HERE, available
from swift_weights import BASE, DEST, REV, PROJ, require, header

sys.path.insert(0, str(HERE.parent / "speed/b"))
os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import numpy as np
import mlx.core as mx
import mlx_probe as engine
import distill_dflash as distill


def guard(start=False):
    lock = MODELS / "rt/gpu.lock"
    require(lock.read_text().startswith(f"pid {os.getppid()} "), "Run via ../bin/gpu-lock --try")
    available(start=start)
    engine.guard()


def packed(folder, name, key, update=None, scale=1.0):
    path = folder / name
    offset, entries = header(path)
    entry = entries[key]
    require(entry["dtype"] == "BF16", key)
    begin, end = entry["data_offsets"]
    with path.open("rb") as src:
        src.seek(offset + begin)
        raw = np.frombuffer(src.read(end - begin), dtype="<u2").reshape(entry["shape"])
    w = mx.array(raw).view(mx.bfloat16)
    if update is not None:
        a, b = update
        w = (w.astype(mx.float32) + scale * (mx.array(b) @ mx.array(a))).astype(mx.bfloat16)
    return mx.quantize(w, group_size=64, bits=8, mode="affine")


def swift_target():
    manifest = json.loads((DEST / "swift-verified.json").read_text())
    index = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
    keys = sorted(key for key in index if PROJ.fullmatch(key))
    require(manifest["revision"] == REV and len(keys) == 130 and keys == sorted(manifest["changed"]),
            "Unexpected Swift release")
    lm = engine.load_target()
    for i, key in enumerate(keys):
        if i % 10 == 0:
            guard()
        _, _, _, layer, kind, name, _ = key.split(".")
        proj = getattr(getattr(lm.model.layers[int(layer)], kind), name)
        require((proj.bits, proj.group_size, proj.mode) == (8, 64, "affine"), key)
        old = packed(BASE, index[key], key)
        new = packed(DEST, index[key], key)
        current = (proj.weight, proj.scales, proj.biases)
        require(all(mx.array_equal(a, b).item() for a, b in zip(old, current)), f"Stock mismatch {key}")
        require(not all(mx.array_equal(a, b).item() for a, b in zip(old, new)), f"No change {key}")
        mx.eval(new)
        proj.weight, proj.scales, proj.biases = new
    mx.clear_cache()
    print("Verified and replaced 130 MLX projections in memory.", flush=True)
    return lm


TRAIN = [
    "Return the longest run of identical adjacent values in a list.",
    "Merge two sorted lists without changing either input.",
    "Count words ignoring case and return the most common three.",
    "Split an array into chunks and keep the last partial chunk.",
    "Convert a grid of strings to aligned text columns.",
    "Find the smallest missing positive integer in an unsorted list.",
    "Check if a sequence of nested brackets is balanced.",
    "Implement binary search for the first value greater than a threshold.",
]
TEST = [
    "Write a Python function to order build tasks with dependencies. Detect cycles.",
    "Write a TypeScript function to apply non-overlapping edits to source text. Check the ranges.",
    "Design a Rust iterator that lazily merges adjacent time intervals. Show the code.",
    "Implement a Python least recently used cache with constant time lookup.",
    "Fix this Python function so independent callers never share state. def add(x, buf=[]): buf.append(x); return buf",
    "Fix this JavaScript code to await each item in order. rows.forEach(async r => await save(r));",
    "Test a Python CSV parser for quoted newlines and escaped quotes using unittest.",
    "Write Go tests for a ring buffer that overwrites its oldest element at capacity.",
]
FRESH = [
    "Write Python code that groups UTC timestamps into 15-minute buckets. Include tests.",
    "Implement a TypeScript function to sort semantic version triples. Test equal versions.",
    "Use Rust to build an iterator that interleaves two slices until both are exhausted.",
    "Write a Python function that returns all shortest paths between two nodes of a small graph.",
    "Fix this Python generator to preserve the first zero: def items(xs): return filter(None, xs)",
    "Debug an event listener leak in a JavaScript carousel and show a small clean implementation.",
    "Write Python unittest cases for converting negative decimal currency values to cents.",
    "Write Go table tests for a parser of comma-separated quoted fields.",
]
SEED, WIDTH, LENGTH, RANK, EPOCHS = 1412, 8, 96, 32, 5


def prompts(fresh=False):
    from jinja2 import Environment
    from tokenizers import Tokenizer
    folder = DEST / "tokenizer-compat"
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    template = Environment().from_string((folder / "chat_template.jinja").read_text()
                                         .replace("{%- generation -%}", "").replace("{%- endgeneration -%}", ""))

    def encode(text):
        rendered = template.render(reasoning_effort="xhigh", messages=[{"role": "user", "content": text}],
                                   add_generation_prompt=True)
        require(rendered.rstrip().endswith("<think>"), "Expected thinking prompt")
        return tok.encode(rendered, add_special_tokens=False).ids

    train = [f"Implement this in {lang} with two tests. {task}"
             for lang in ("Python", "TypeScript", "Go") for task in TRAIN]
    inputs = [encode(t) for t in train + (FRESH if fresh else TEST)]
    require(len({tuple(x) for x in inputs}) == len(inputs), "Duplicate prompt")
    return inputs[:len(train)], inputs[len(train):]


def collect(lm, inputs):
    rows = []
    for ids in inputs:
        guard()
        tokens = engine.plain(lm, ids, LENGTH)["tokens"]
        require(not set(tokens) & {248044, 248046}, "Unexpected end of output")
        rows.append({"prompt": ids, "generated": tokens})
        print("Collected", len(rows), "of", len(inputs), flush=True)
    return rows


def replay(draft, data):
    values, oracle = distill.assessment(draft, data)
    return {"blocks": len(values), "accepted_mean": statistics.mean(values),
            "oracle_mean": statistics.mean(oracle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix-loss", action="store_true", help="Train only reachable positions and use the fresh test set")
    args = parser.parse_args()
    epochs = 2 if args.prefix_loss else EPOCHS
    guard(start=True)
    train_ids, test_ids = prompts(args.prefix_loss)
    args.out.mkdir(parents=True, exist_ok=False)
    mx.random.seed(SEED)
    lm = swift_target()
    draft, kind = engine.load_dflash()
    require(draft.config.block_size == WIDTH, "Unexpected draft width")
    draft.prefer_requested_block_size = True
    selector = draft.candidate_selector
    base = selector.hidden_projection
    traces = collect(lm, train_ids + test_ids)
    held = traces[len(train_ids):]
    distill.guard = guard
    train = distill.examples(lm, draft, traces[:len(train_ids)], WIDTH)
    test = distill.examples(lm, draft, held, WIDTH)
    before = replay(draft, test)
    projection = distill.SelectorProjection(base, RANK)
    distill.fit(draft, projection, train, epochs, prefix_loss=args.prefix_loss)
    weights = args.out / "selector.safetensors"
    mx.save_safetensors(str(weights), {"down": projection.down.weight, "up": projection.up.weight})
    loaded = mx.load(str(weights))
    restored = distill.SelectorProjection(base, RANK)
    restored.down.weight, restored.up.weight = loaded["down"], loaded["up"]
    selector.hidden_projection = restored
    after = replay(draft, test)
    result = {"swift_revision": REV, "draft": engine.DFLASH.name, "seed": SEED, "rank": RANK,
              "effort": "xhigh", "width": WIDTH, "epochs": epochs, "length": LENGTH,
              "prefix_loss": args.prefix_loss,
              "train_prompts": len(train_ids), "held_out_prompts": len(test_ids),
              "prompt_hash": hashlib.sha256(json.dumps(train_ids + test_ids).encode()).hexdigest(),
              "training_blocks": len(train[0]), "replay_before": before, "replay_after": after,
              "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(), "live": {}}
    print(result, flush=True)
    baseline = []
    for name, head in (("before", base), ("trained", restored), ("after", base)):
        selector.hidden_projection = head
        rows = []
        for example in held:
            guard()
            row = engine.speculative(lm, example["prompt"], LENGTH, draft, kind, WIDTH)
            tokens = row.pop("tokens")
            if name == "before":
                baseline.append(tokens)
            row["exact"] = tokens == example["generated"]
            row["matches_control"] = tokens == baseline[len(rows)]
            row["first_difference"] = next((i + 1 for i, (x, y) in enumerate(
                zip(tokens, example["generated"], strict=True)) if x != y), None)
            rows.append(row)
        tokens = sum(r["timed_tokens"] for r in rows)
        result["live"][name] = {"exact": sum(r["exact"] for r in rows),
                                "tokens_per_cycle": tokens / sum(r["cycles"] for r in rows),
                                "tokens_per_second": tokens / sum(r["seconds"] for r in rows),
                                "rows": rows}
        print(name, result["live"][name]["exact"], result["live"][name]["tokens_per_cycle"], flush=True)
        (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    guard()


if __name__ == "__main__":
    main()
