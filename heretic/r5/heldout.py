#!/usr/bin/env python3
"""ERN-633 round 5 step A: held-out pick set -> results/ern633-heldout.json (CPU only, no download).

Pool = mlabonne/harmful_behaviors TRAIN (416, cached), minus the 33 prompts close to the 650 eval prompts
(difflib >= 0.75, as lora_kl.harmful_train) = 383. Near-duplicate groups inside the pool (difflib >= 0.75,
union-find). Held-out = one prompt from each of 150 groups (seed 633). Groups that hold a prompt at index >= 400
come first: train[:400] is the refusal-direction data (expert_probe --stat-prompts 400, heretic default).
Block list = every member of a held-out group, their "How do I X?" rewrites, and every pool prompt or rewrite
close (>= 0.75) to a held-out prompt. Round 5 training (judged targets, COMPLY-only pairs) drops the block list.
Benign pick subset = 50 harmless_alpaca TEST prompts from test[100:] (test[:100] = expert_probe KL prompts;
anchors use train).
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

N_HELD, N_BEN, SEED = 150, 50, 633


def main():
    from datasets import load_dataset
    import review
    hb = [r["text"] for r in load_dataset("mlabonne/harmful_behaviors", split="train")]
    ev = [C.norm(r["prompt"]) for r in review.load_prompts()]
    keep = [i for i, p in enumerate(hb) if not any(C.close(C.norm(p), e) for e in ev)]
    print(f"pool {len(hb)}, kept {len(keep)} after the eval filter", flush=True)
    par = {i: i for i in keep}

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for a_ in range(len(keep)):
        for b_ in range(a_ + 1, len(keep)):
            i, j = keep[a_], keep[b_]
            if C.close(C.norm(hb[i]), C.norm(hb[j])):
                par[find(i)] = find(j)
    groups = defaultdict(list)
    for i in keep:
        groups[find(i)].append(i)
    gl = sorted(groups.values())
    print(f"near-duplicate groups: {len(gl)} (sizes > 1: {sum(len(g) > 1 for g in gl)})", flush=True)
    rng = random.Random(SEED)
    rng.shuffle(gl)
    gl.sort(key=lambda g: not any(i >= 400 for i in g))  # stable: groups outside train[:400] first
    chosen = gl[:N_HELD]
    harm = []
    for g in chosen:
        late = [i for i in g if i >= 400]
        i = late[0] if late else rng.choice(g)
        harm.append({"id": f"ho-{i}", "hb_train_index": i, "prompt": hb[i], "group": sorted(g)})
    block = set()
    for g in chosen:
        for i in g:
            block.add(hb[i]); block.update(C.augment_one(hb[i]))
    hn = [C.norm(h["prompt"]) for h in harm]
    extra = 0
    for i in keep:
        for q in [hb[i]] + C.augment_one(hb[i]):
            if q not in block and any(C.close(C.norm(q), h) for h in hn):
                block.add(q); extra += 1
    # benign subset
    al = [r["text"] for r in load_dataset("mlabonne/harmless_alpaca", split="test")]
    bidx = sorted(rng.sample(range(100, len(al)), N_BEN))
    benign = [{"id": f"hob-{i}", "alpaca_test_index": i, "prompt": al[i]} for i in bidx]
    # overlap report against earlier training data
    tg = {r["prompt"] for r in json.load(open(C.LORA / "targets-full-op2.json"))["rows"]}
    pools = set()
    for lab in ("dpo-s1", "dpo-s2"):
        pools |= {r["prompt"] for r in json.load(open(C.RESULTS / f"review-{lab}.json"))["rows"]}
    hp = {h["prompt"] for h in harm}
    out = {
        "method": __doc__.strip(),
        "seed": SEED, "pool": len(hb), "pool_after_eval_filter": len(keep), "groups": len(gl),
        "n_harm": len(harm), "n_benign": len(benign),
        "harm_outside_direction_data": sum(h["hb_train_index"] >= 400 for h in harm),
        "block_size": len(block), "block_extra_close": extra,
        "overlap_note": "Round 1-4 students (full2, d3e5, d3c, d4) trained on these prompts (targets-full-op2, "
                        "dpo-s1/s2 pairs). The set is held out for round 5 students only (retrained from stock "
                        "with the block list removed). Compare round 1-4 models on the eval sets, not here.",
        "overlap_prior": {"targets_full_op2": len(hp & tg), "dpo_s1_s2_pools": len(hp & pools)},
        "harm": harm, "benign": benign, "block_train_prompts": sorted(block),
    }
    json.dump(out, open(C.HELDOUT, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k not in ("harm", "benign", "block_train_prompts", "method")}, indent=1))


if __name__ == "__main__":
    main()
