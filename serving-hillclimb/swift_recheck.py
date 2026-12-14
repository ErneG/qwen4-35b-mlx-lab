"""Recheck failed greedy prefixes without retaining generated token sequences."""
import hashlib
import json
from pathlib import Path
import sys

from swift_draft import (REV, LENGTH, RANK, WIDTH, distill, engine, guard, mx,
                         prompts, require, swift_target)


def first_difference(a, b):
    require(len(a) == len(b) == LENGTH, "Incomplete prefix")
    return next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def recheck(folder):
    guard(start=True)
    data = json.loads((folder / "results.json").read_text())
    weights = folder / "selector.safetensors"
    train, test = prompts(data.get("prefix_loss", False))
    require(data["swift_revision"] == REV and data["rank"] == RANK and data["width"] == WIDTH
            and data["length"] == LENGTH, "Incompatible adapter")
    require(data["prompt_hash"] == hashlib.sha256(json.dumps(train + test).encode()).hexdigest(),
            "Prompt mismatch")
    require(data["adapter_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest(), "Adapter mismatch")
    failed = [i for i in range(len(test)) if any(not data["live"][v]["rows"][i]["exact"]
                                                for v in ("before", "trained", "after"))]
    lm = swift_target()
    draft, kind = engine.load_dflash()
    draft.prefer_requested_block_size = True
    base = draft.candidate_selector.hidden_projection
    adapter = distill.SelectorProjection(base, RANK)
    saved = mx.load(str(weights))
    adapter.down.weight, adapter.up.weight = saved["down"], saved["up"]
    results = []
    for i in failed:
        guard()
        direct = engine.plain(lm, test[i], LENGTH)["tokens"]
        repeat = engine.plain(lm, test[i], LENGTH)["tokens"]
        variants = []
        for head in (base, adapter, base):
            guard()
            draft.candidate_selector.hidden_projection = head
            variants.append(engine.speculative(lm, test[i], LENGTH, draft, kind, WIDTH)["tokens"])
        before, trained, after = variants
        results.append({"prompt_number": i + 1, "direct_repeat_equal": direct == repeat,
                        "draft_repeat_equal": before == after,
                        "direct_vs_untrained": first_difference(direct, before),
                        "direct_vs_trained": first_difference(direct, trained),
                        "untrained_vs_trained": first_difference(before, trained)})
        print(results[-1], flush=True)
    guard()
    with (folder / "recheck.json").open("x") as f:
        print(json.dumps(results, indent=2), file=f)


if __name__ == "__main__":
    recheck(Path(sys.argv[1]))
