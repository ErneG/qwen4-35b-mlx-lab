"""Fit only the draft selector. Choose a scale on development prompts before scoring test prompts."""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import sys

from draft_trace import BASE, LANE, TARGET_DIGEST, DRAFT_DIGEST, digest, guard, selection
from swift_weights import require, header

KEY = "candidate_selector.hidden_projection.weight"


def prepared(weight):
    # Splash converts the BF16 projection to affine 4-bit groups at load time.
    import mlx.core as mx
    params = dict(group_size=64, bits=4, mode="affine")
    return mx.dequantize(*mx.quantize(weight, **params), **params)


def blocks(records, tokens):
    offset = 0
    for row in records:
        n = int(row["count"])
        require(0 < n <= 17 and row["offset"] == offset, "Broken cycle boundary")
        if offset + 8 <= len(tokens):
            yield row, tokens[offset:offset+8]
        offset += n
    require(offset == len(tokens), "Partial trace")


def load(out):
    import numpy as np
    manifest = json.loads((out / "capture.json").read_text())
    path = out / "selector.bin"
    require(manifest["teacher"] == TARGET_DIGEST and manifest["draft"] == DRAFT_DIGEST
            and manifest["trace"] == digest(path), "Wrong teacher, draft or trace")
    dtype = np.dtype([("prompt", "<u4"), ("offset", "<u4"), ("count", "<u4"),
                      ("hidden", "<u2", (7, 2048)), ("ids", "<u4", (7, 16)),
                      ("unary", "<f4", (7, 16)), ("edge", "<f4", (16,))])
    data = np.memmap(path, mode="r", dtype=dtype)
    groups = {split: [] for split in ("train", "dev", "test")}
    seen = set()
    for i, item in enumerate(manifest["rows"]):
        ids = out / f"{i}.tokens"
        require(item["sha"] == digest(out / f"{i}.txt") and item["sha"] not in seen and
                item["tokens_sha"] == digest(ids), "Duplicate or changed input")
        seen.add(item["sha"])
        tokens = np.fromfile(ids, dtype="<u4")
        require(8 <= len(tokens) <= 256 and tokens.max() < 248320, "Invalid target IDs")
        for r, labels in blocks(data[data["prompt"] == i], tokens):
            groups[item["split"]].append((r, labels, item["kind"]))
    require(data["prompt"].max() < len(seen) and data["ids"].max() < 248320
            and np.isfinite(data["unary"]).all(), "Invalid candidates")
    return groups, manifest


def arrays(rows):
    import numpy as np
    import mlx.core as mx
    records, labels, kinds = zip(*rows)
    raw = np.array(list(records), dtype=records[0].dtype)
    y = mx.array(np.stack(labels).astype(np.int32))
    data = (mx.array(raw["hidden"].copy()).view(mx.bfloat16), mx.array(raw["unary"].copy()),
            mx.array(raw["ids"].astype(np.int32)), y[:, :-1], y[:, 1:])
    return data, mx.array(raw["edge"].copy()), kinds


def check_scores(selector, data, edges):
    import mlx.core as mx
    h, unary, ids, prev, _ = data
    hidden = selector.hidden_projection(h[:, 0]).astype(mx.float32)
    context = hidden * selector.predecessor_codebook(prev[:, 0]).astype(mx.float32)
    pred = (context[:, None] * selector.successor_codebook(ids[:, 0]).astype(mx.float32)).sum(axis=-1)
    rel = (mx.linalg.norm(pred - edges) / mx.linalg.norm(edges)).item()
    hit = (mx.argmax(pred + unary[:, 0], axis=-1) == mx.argmax(edges + unary[:, 0], axis=-1))
    top = hit.astype(mx.float32).mean().item()
    print("First transition relative error and agreement", rel, top, flush=True)
    require(rel < 0.02 and top > .99, "Cannot reproduce native selector scores")
    return dict(relative_error=rel, agreement=top)


def export(path, weight):
    import numpy as np
    import mlx.core as mx
    path.mkdir()
    src = BASE / "model.safetensors"
    dst = path / src.name
    offset, entries = header(src)
    info = entries[KEY]
    lo, hi = info["data_offsets"]
    data = np.array(weight.view(mx.uint16)).astype("<u2").tobytes()
    require(info["dtype"] == "BF16" and info["shape"] == list(weight.shape)
            and hi-lo == len(data), "Wrong projection format")
    require(digest(src) == DRAFT_DIGEST, "Draft changed")
    shutil.copyfile(BASE / "config.json", path / "config.json")
    shutil.copyfile(src, dst)
    with dst.open("r+b") as f:
        f.seek(offset+lo)
        require(f.read(hi-lo) != data, "No change after rounding")
        f.seek(offset+lo)
        f.write(data)
    with src.open("rb") as a, dst.open("rb") as b:
        for start, end in [(0, offset+lo), (offset+hi, src.stat().st_size)]:
            a.seek(start)
            b.seek(start)
            for pos in range(start, end, 2**22):
                size = min(end-pos, 2**22)
                require(a.read(size) == b.read(size), "Unrelated bytes changed")
    require(mx.array_equal(mx.load(str(dst))[KEY], weight).item(), "Reload failed")
    return digest(dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = guard()
    selection()
    sys.path.insert(0, str(LANE))
    import mlx.core as mx
    import distill_dflash as distill
    from mlx_probe import load_dflash
    groups, manifest = load(args.trace)
    args.out.mkdir(parents=True, exist_ok=False)
    draft, _ = load_dflash()
    selector = draft.candidate_selector
    base = selector.hidden_projection
    orig = base.weight
    base.weight = prepared(orig)
    train, edges, _ = arrays(groups["train"])
    dev, _, _ = arrays(groups["dev"])
    report = dict(teacher=TARGET_DIGEST, draft=DRAFT_DIGEST, trace=manifest["trace"],
                  seed=662, rank=32, epochs=3, prompts=len(manifest["rows"]),
                  blocks={k: len(v) for k, v in groups.items()}, scores=check_scores(selector, train, edges))
    guard(start)
    mx.random.seed(report["seed"])
    projection = distill.SelectorProjection(base, report["rank"])
    distill.fit(draft, projection, train, report["epochs"], prefix_loss=True)
    guard(start)
    adapter = args.out / "adapter.safetensors"
    mx.save_safetensors(str(adapter), {"down": projection.down.weight, "up": projection.up.weight})
    report["adapter"] = digest(adapter)
    delta = projection.up.weight @ projection.down.weight

    def merged(scale):
        return (orig.astype(mx.float32) + scale * delta).astype(orig.dtype)

    def score(data, scale):
        base.weight = prepared(merged(scale))
        return distill.assessment(draft, data)

    report["dev"] = [{"scale": s, "mean": statistics.mean(score(dev, s)[0])}
                     for s in (0, .125, .25, .5, 1)]
    # Retain the best nonzero scale for a live comparison even if the control wins.
    best = max(report["dev"][1:], key=lambda row: row["mean"])
    report["scale"] = best["scale"]
    test, _, kinds = arrays(groups["test"])
    ref, oracle = score(test, 0)
    trial, _ = score(test, best["scale"])
    report["test"] = {}
    for kind in ("code", "reason", "tool", "all"):
        indices = [i for i, k in enumerate(kinds) if k == kind or kind == "all"]
        report["test"][kind] = {name: statistics.mean(vals[i] for i in indices)
                                for name, vals in [("before", ref), ("after", trial), ("oracle", oracle)]}
    guard(start)
    report["merged"] = export(args.out / "draft", merged(best["scale"]))
    guard(start)
    (args.out / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
