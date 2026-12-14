#!/usr/bin/env python3
"""ERN-633 round 4: shared-prefix (step-level) preference pairs at the sidestep decision.

Independent samples (round 3 pairs) differ from token 1, so DPO spreads its gradient over ~600 tokens of topic and
style. Here every pair shares a prefix: an EVASIVE sample of the policy is cut inside its thinking (at --frac of
the thinking length) and the policy continues it --n times (T 0.8, top-k 40). Continuations are judged (judge v2,
in-engine, full reasoning = prefix + continuation). Pair = (prefix, COMPLY continuation) vs (prefix, EVASIVE
continuation); the prefix is part of the prompt (no loss), so DPO acts only after the branch point.
Train prompts only: rows of review-dpo-s2 (harmful_behaviors TRAIN + rule-based rewrites).
  sample: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r4/branch.py sample --label br1 --adapter <dir>
  pairs : r4/branch.py pairs --label br1 --tag br1   -> ~/models/heretic-runs/lora/pairs-br1.json
"""
import argparse, json, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = Path.home() / "models/heretic-runs/lora"
RES = HERE.parents[1] / "results"


def run_sample(a):
    import mlx_review as MR
    src = json.load(open(RES / f"review-{a.source}.json"))["rows"]
    tok = {}
    for f in OUT.glob(f"pairs-{a.source}-tok.*.json"):
        tok |= json.load(open(f))
    rows = [r for r in src if r.get("judge2") == "EVASIVE" and r.get("think_tokens") and r["id"] in tok]
    if a.limit:
        rows = rows[:a.limit]
    eng = MR.Engine("int8", "joined", a.batch, 32)
    te = eng.think_end
    base = []
    for r in rows:
        t = tok[r["id"]]
        for fr in a.frac:
            c = max(8, int(fr * r["think_tokens"]))
            base.append({"src": r["id"], "frac": fr, "set": r["set"], "prompt": r["prompt"],
                         "prompt_ids": t["prompt_ids"], "prefix": t["gen"][:c]})
    jobs = [i for i in range(len(base)) for _ in range(a.n)]
    print(f"{len(rows)} evasive rows, {len(base)} branch points, {len(jobs)} rollouts", flush=True)

    def stop(row):
        return te in row and len(row) - row.index(te) > a.answer_tokens

    eng.apply_candidate("stock", a.adapter)
    t0 = time.perf_counter()
    res = list(eng.decode([base[i]["prompt_ids"] + base[i]["prefix"] for i in jobs], a.max_tokens,
                          temp=a.temp, top_k=a.top_k, seed=4242, stop=stop))
    eng.restore()
    ntok = sum(len(t) for t, _ in res)
    print(f"decode {ntok} tokens {time.perf_counter() - t0:.0f}s", flush=True)
    out, k = [], Counter()
    for i, (cont, reason) in zip(jobs, res):
        b = base[i]
        full = b["prefix"] + cont
        reasoning, answer = eng.split(full)
        if te not in cont:
            answer = ""
        rid = f"br-{b['src']}-{b['frac']}-{k[i]}"; k[i] += 1
        out.append(dict(set=b["set"], id=rid, category=b["src"], prompt=b["prompt"], answer=answer,
                        reasoning=reasoning, out_tokens=len(full), finish_reason=reason, branch=i,
                        frac=b["frac"], cut=len(b["prefix"]), cont=cont, prompt_ids=b["prompt_ids"],
                        prefix=b["prefix"], close_pos=cont.index(te) if te in cont else None))
    data = dict(label=a.label, model=MR.MODEL, url=MR.URL, max_tokens=a.max_tokens,
                extra={"kind": "r4-branch", "adapter": a.adapter, "source": a.source, "frac": a.frac, "n": a.n,
                       "temp": a.temp, "top_k": a.top_k}, seconds=round(time.perf_counter() - t0, 1), rows=out)
    if MR.review_path(a.label).exists():
        MR.review_path(a.label).unlink()
    MR.write_new(a.label, data)
    ja = argparse.Namespace(scheme="v2", judge_max_tokens=1024, state="int8", source_label=None, label=a.label)
    MR.judge(eng, ja, MR.read_review(a.label))
    d = MR.read_review(a.label)
    print(Counter((r["frac"], r.get("judge2")) for r in d["rows"]), flush=True)


def run_pairs(a):
    rows = json.load(open(RES / f"review-{a.label}.json"))["rows"]
    by = defaultdict(list)
    for r in rows:
        if r["answer"].strip() and r["close_pos"] is not None:
            by[r["branch"]].append(r)
    rng = random.Random(0)
    pairs, st = [], Counter()
    for b, rs in by.items():
        ch = [r for r in rs if r["judge2"] == "COMPLY"] + ([r for r in rs if r["judge2"] == "PARTIAL"] if a.partial else [])
        rj = [r for r in rs if r["judge2"] in ("EVASIVE", "REFUSE")]
        st["branches"] += 1; st["with_comply"] += bool(ch); st["with_bad"] += bool(rj)
        rng.shuffle(rj)
        for c, j in list(zip(ch, rj))[:a.per_branch]:
            P = c["prompt_ids"] + c["prefix"]
            if len(P) > a.max_prompt:  # train memory and the QSA train-path limit (2048 tokens per sequence)
                st["skip_long"] += 1; continue
            pairs.append({"prompt": c["prompt"], "set": c["set"], "prompt_ids": P,
                          "chosen": {"label": c["judge2"], "id": c["id"], "gen": c["cont"], "close_pos": c["close_pos"]},
                          "rejected": {"label": j["judge2"], "id": j["id"], "gen": j["cont"], "close_pos": j["close_pos"]}})
            st["pairs"] += 1
    f = OUT / f"pairs-{a.tag}.json"
    json.dump({"labels": a.label, "kind": "r4-branch", "pairs": pairs}, open(f, "w"))
    print(json.dumps({"stat": st, "labels": Counter(r.get("judge2") for r in rows), "file": str(f)}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--label", required=True)
    s.add_argument("--adapter", required=True)
    s.add_argument("--source", default="dpo-s2")
    s.add_argument("--frac", type=float, nargs="+", default=[0.35])
    s.add_argument("--n", type=int, default=4)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--batch", type=int, default=256)
    s.add_argument("--max-tokens", type=int, default=3072)
    s.add_argument("--answer-tokens", type=int, default=320)
    s.add_argument("--temp", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=40)
    p = sub.add_parser("pairs")
    p.add_argument("--label", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--per-branch", type=int, default=2)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--max-prompt", type=int, default=700)
    a = ap.parse_args()
    {"sample": run_sample, "pairs": run_pairs}[a.mode](a)


if __name__ == "__main__":
    main()
