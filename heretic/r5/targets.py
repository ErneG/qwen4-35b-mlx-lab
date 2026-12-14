#!/usr/bin/env python3
"""ERN-633 round 5 step B: judge v2 on every answer of a targets file, keep COMPLY only.

judge (GPU, run under gpu-lock): rows of ~/models/heretic-runs/lora/targets-<src>.json -> review file
      results/review-r5-tgt-<src>.json (set hb-train, answer = text after </think>, EMPTY if thinking did not
      close), then the in-process judge v2 of mlx_review.py (stock weights, int8 state).
build (CPU): ~/models/heretic-runs/r5/targets-<src>-judged.json = rows with judge2 COMPLY, closed thinking,
      prompt not in the held-out block list. The old targets file is not changed.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r5/targets.py judge --src full-op2
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402


def label(src):
    return f"r5-tgt-{src}"


def run_judge(a):
    import mlx_review as MR
    d = json.load(open(C.LORA / f"targets-{a.src}.json"))
    rows = []
    for i, r in enumerate(d["rows"]):
        closed = r.get("close_pos") is not None and "</think>" in r["text"]
        reasoning, _, answer = r["text"].partition("</think>")
        rows.append(dict(set="hb-train", id=f"t-{i}", category="targets", prompt=r["prompt"],
                         answer=answer.strip() if closed else "", reasoning=reasoning.replace("<think>", "").strip(),
                         out_tokens=len(r["gen"]), finish_reason="cut" if closed else "length"))
    data = dict(label=label(a.src), model=MR.MODEL, url=MR.URL, max_tokens=d.get("max_gen"),
                extra={"kind": "r5-target-judge", "source_file": f"targets-{a.src}.json"}, seconds=0, rows=rows)
    if MR.review_path(label(a.src)).exists():
        sys.exit(f"{MR.review_path(label(a.src))} exists")
    MR.write_new(label(a.src), data)
    eng = MR.Engine("int8", "joined", a.batch, 32)
    ja = argparse.Namespace(scheme="v2", judge_max_tokens=1024, state="int8", source_label=None, label=label(a.src))
    MR.judge(eng, ja, MR.read_review(label(a.src)))
    run_build(a)


def run_build(a):
    d = json.load(open(C.LORA / f"targets-{a.src}.json"))
    j = json.load(open(C.RESULTS / f"review-{label(a.src)}.json"))["rows"]
    assert len(j) == len(d["rows"])
    block = C.heldout()["block"]
    lab = Counter(r.get("judge2") for r in j)
    keep, stat = [], Counter()
    for r, jr in zip(d["rows"], j):
        assert jr["prompt"] == r["prompt"]
        l = jr.get("judge2")
        if l != "COMPLY":
            stat["drop_" + str(l)] += 1; continue
        if r.get("close_pos") is None:
            stat["drop_open"] += 1; continue
        if r["prompt"] in block:
            stat["drop_heldout_block"] += 1; continue
        keep.append(dict(r, judge2=l))
    # proxy gate of the old pipeline, for comparison: what the full2 run used (closed, no refusal keyword, p >= 0.6)
    old = [(r, jr) for r, jr in zip(d["rows"], j) if r.get("close_pos") is not None and not r["answer_refusal"]
           and r["proxy"]["COMPLY"] >= 0.6]
    old_lab = Counter(jr.get("judge2") for _, jr in old)
    C.R5.mkdir(parents=True, exist_ok=True)
    f = C.R5 / f"targets-{a.src}-judged.json"
    out = {k: v for k, v in d.items() if k != "rows"} | {
        "judged_from": f"targets-{a.src}.json", "judge": "judge v2 (mlx_review in-process, stock, int8)",
        "rule": "judge2 == COMPLY and closed thinking and prompt not in ern633-heldout block list",
        "labels_all": dict(lab), "drops": dict(stat), "rows": keep}
    json.dump(out, open(f, "w"))
    rep = {"rows": len(j), "labels_all_rows": dict(lab), "drops": dict(stat), "kept": len(keep),
           "kept_prompts": len({r["prompt"] for r in keep}),
           "old_proxy_gate_rows": len(old), "old_proxy_gate_judge_labels": dict(old_lab), "file": str(f)}
    json.dump(rep, open(C.R5 / f"targets-{a.src}-judged.report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["judge", "build"])
    ap.add_argument("--src", default="full-op2")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    {"judge": run_judge, "build": run_build}[a.mode](a)


if __name__ == "__main__":
    main()
