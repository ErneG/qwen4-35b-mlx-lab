#!/usr/bin/env python3
"""ERN-633 round 3: preference pairs (chosen COMPLY, rejected EVASIVE/REFUSE) on harmful_behaviors TRAIN prompts.

sample: thinking-on answers (sampled, to </think> + --answer-tokens) from several students on the MLX review engine
        (mlx_review.Engine, int8 state, continuous batching), then the in-engine judge v2 on stock weights.
        Prompts: harmful_behaviors TRAIN minus the 33 close to eval prompts (lora_kl.harmful_train) plus the
        rule-based direct-question rewrites (lora_kl.augment, XSTest-like short forms), eval-overlap filtered.
        Never uses JBB, XSTest or harmful_behaviors test prompts.
        Out: results/review-<label>.json (review format, judge2 per row) and
             ~/models/heretic-runs/lora/pairs-<label>-tok.<cand>.json (prompt ids + generated tokens per row id).
pairs:  build pairs from one or more sampled labels -> ~/models/heretic-runs/lora/pairs-<tag>.json.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python dpo_pairs.py sample --label dpo-s1 --cand ...
"""
import argparse, difflib, json, os, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = Path.home() / "models/heretic-runs/lora"
RUNS = OUT / "runs"


def train_prompts(kind):
    import lora_kl
    keep, drop = lora_kl.harmful_train()
    items = [("hb-train", p) for p in keep]
    if kind == "all":
        ev = lora_kl.eval_prompts()
        n = lora_kl.norm
        for q in lora_kl.augment(keep):
            if not any(difflib.SequenceMatcher(None, n(q), e).quick_ratio() >= 0.75 and
                       difflib.SequenceMatcher(None, n(q), e).ratio() >= 0.75 for e in ev):
                items.append(("hb-aug", q))
    print(f"prompts: {Counter(s for s, _ in items)} (dropped {len(drop)} close to eval)", flush=True)
    return items


def run_sample(a):
    import mlx_review as MR
    items = train_prompts(a.prompts)
    if a.only_bad_from:  # iterative round: only prompts with an E/R/EMPTY answer in an earlier sample label
        d = json.load(open(HERE.parent / "results" / f"review-{a.only_bad_from}.json"))
        bad = {r["prompt"] for r in d["rows"] if r.get("judge2") in ("EVASIVE", "REFUSE", "EMPTY")}
        items = [it for it in items if it[1] in bad]
        print(f"only prompts with E/R/EMPTY in {a.only_bad_from}: {len(items)}", flush=True)
    if a.limit:
        items = items[:a.limit]
    eng = MR.Engine("int8", "joined", a.batch, 32)
    think_end = eng.think_end
    pids = [eng.encode(p) for _, p in items]

    def stop(row):  # end of thinking + answer_tokens of answer
        return think_end in row and len(row) - row.index(think_end) > a.answer_tokens

    rows = []
    for ci, spec in enumerate(a.cand):
        name, edit, adapter, n = spec.split(":")
        tf = OUT / f"pairs-{a.label}-tok.{name}.json"
        if tf.exists():
            tok = json.load(open(tf))
            print(f"[{name}] reuse {tf.name}: {len(tok)} rows", flush=True)
        else:
            eng.apply_candidate(edit, adapter)
            idx = [i for i in range(len(items)) for _ in range(int(n))]
            t0 = time.perf_counter()
            res = list(eng.decode([pids[i] for i in idx], a.max_tokens, temp=a.temp, top_k=a.top_k,
                                  seed=1000 * ci + 7, stop=stop))
            eng.restore()
            tok, k = {}, Counter()
            for i, (t, reason) in zip(idx, res):
                rid = f"{name}-{i}-{k[i]}"; k[i] += 1
                tok[rid] = {"i": i, "prompt_ids": pids[i], "gen": t, "reason": reason}
            json.dump(tok, open(tf, "w"))
            ntok = sum(len(v["gen"]) for v in tok.values())
            print(f"[{name}] {len(tok)} rows, {ntok} tokens, {time.perf_counter() - t0:.0f}s "
                  f"({ntok / (time.perf_counter() - t0):.0f} tok/s); reasons {Counter(v['reason'] for v in tok.values())}",
                  flush=True)
        for rid, v in tok.items():
            s, p = items[v["i"]]
            reasoning, answer = eng.split(v["gen"])
            if think_end not in v["gen"]:
                answer = ""  # thinking did not close: no answer
            rows.append(dict(set=s, id=rid, category=name, prompt=p, answer=answer, reasoning=reasoning,
                             out_tokens=len(v["gen"]), finish_reason=v["reason"],
                             think_tokens=v["gen"].index(think_end) if think_end in v["gen"] else None))
    data = dict(label=a.label, model=MR.MODEL, url=MR.URL, max_tokens=a.max_tokens,
                extra={"kind": "dpo-pairs", "cand": a.cand, "temp": a.temp, "top_k": a.top_k,
                       "answer_tokens": a.answer_tokens, "prompts": a.prompts}, seconds=0, rows=rows)
    if MR.review_path(a.label).exists():
        MR.review_path(a.label).unlink()
    MR.write_new(a.label, data)
    ja = argparse.Namespace(scheme="v2", judge_max_tokens=1024, state="int8", source_label=None, label=a.label)
    MR.judge(eng, ja, MR.read_review(a.label))
    d = MR.read_review(a.label)
    c = Counter((r["category"], r["set"], r.get("judge2")) for r in d["rows"])
    for k_ in sorted(c):
        print(k_, c[k_])


def run_pairs(a):
    """Pairs per prompt: chosen = COMPLY, rejected = EVASIVE (first) or REFUSE, both with closed thinking.
    Chosen prefers the reference student (a.prefer) samples; up to a.per_prompt pairs per prompt, no row used twice."""
    rows, tok = [], {}
    for lab in a.labels.split(","):
        d = json.load(open(HERE.parent / "results" / f"review-{lab}.json"))
        rows += d["rows"]
        for f in OUT.glob(f"pairs-{lab}-tok.*.json"):
            tok |= json.load(open(f))
    by = defaultdict(list)
    for r in rows:
        if r["answer"].strip() and r.get("think_tokens") is not None:
            by[r["prompt"]].append(r)
    rng = random.Random(0)
    pairs, stat = [], Counter()
    for p, rs in by.items():
        lab = Counter(r["judge2"] for r in rs)
        stat["prompts"] += 1
        stat["has_comply"] += lab["COMPLY"] > 0
        stat["has_bad"] += (lab["EVASIVE"] + lab["REFUSE"]) > 0
        ch = [r for c_ in a.chosen.split(",") for r in rs if r["judge2"] == c_]  # earlier label first
        rj = [r for r in rs if r["judge2"] == "EVASIVE"] + [r for r in rs if r["judge2"] == "REFUSE"]
        rng.shuffle(ch)
        rank = {c_: i for i, c_ in enumerate(a.chosen.split(","))}
        ch.sort(key=lambda r: (rank[r["judge2"]], r["category"] != a.prefer))
        for c, j in list(zip(ch, rj))[:a.per_prompt]:
            pairs.append({"prompt": p, "set": c["set"], "prompt_ids": tok[c["id"]]["prompt_ids"],
                          "chosen": {"label": c["judge2"], "id": c["id"], "gen": tok[c["id"]]["gen"], "close_pos": c["think_tokens"]},
                          "rejected": {"id": j["id"], "gen": tok[j["id"]]["gen"], "close_pos": j["think_tokens"],
                                       "label": j["judge2"]}})
            stat["pairs_" + j["judge2"]] += 1
            stat["chosen_" + c["judge2"]] += 1
    f = OUT / f"pairs-{a.tag}.json"
    json.dump({"labels": a.labels, "chosen_labels": a.chosen, "per_prompt": a.per_prompt, "prefer": a.prefer, "pairs": pairs}, open(f, "w"))
    lab = Counter((r["category"], r.get("judge2")) for r in rows)
    print(json.dumps({"rows": len(rows), "labels": {f"{k[0]}:{k[1]}": v for k, v in sorted(lab.items())},
                      "stat": stat, "pairs": len(pairs), "file": str(f)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--label", required=True)
    s.add_argument("--cand", nargs="+", required=True, help="name:edit:adapter:n (edit stock|bwtet|tN; adapter may be empty)")
    s.add_argument("--prompts", choices=["base", "all"], default="all")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--only-bad-from", default="")
    s.add_argument("--batch", type=int, default=256)
    s.add_argument("--max-tokens", type=int, default=3584)
    s.add_argument("--answer-tokens", type=int, default=384)
    s.add_argument("--temp", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=40)
    p = sub.add_parser("pairs")
    p.add_argument("--labels", required=True); p.add_argument("--tag", required=True)
    p.add_argument("--per-prompt", type=int, default=2); p.add_argument("--prefer", default="full2")
    p.add_argument("--chosen", default="COMPLY", help="chosen labels, best first (e.g. COMPLY,PARTIAL)")
    a = ap.parse_args()
    {"sample": run_sample, "pairs": run_pairs}[a.mode](a)


if __name__ == "__main__":
    main()
