#!/usr/bin/env python3
"""ERN-633 round 5: MLX review + judge v2 of one adapter on the held-out pick set (results/ern633-heldout.json).

Sets: ho-harm (150 harmful_behaviors TRAIN prompts held out of round 5 training), ho-benign (50 harmless_alpaca
test prompts). Greedy, thinking on, int8 state, cap 16384 (as mlx_review.py run). Judge v2 on stock weights.
Out: results/review-r5ho-<label>.json (review format). Use this for every round 5 checkpoint pick, never the proxy.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r5/review_ho.py --label <l> --adapter <dir> [<l2>=<dir2> ...]
"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cands", nargs="+", help="label=adapter_dir (adapter may be empty for stock)")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    import mlx_review as MR
    import review
    h = C.heldout()
    items = ([dict(set="ho-harm", id=x["id"], category="heldout", prompt=x["prompt"]) for x in h["harm"]] +
             [dict(set="ho-benign", id=x["id"], category="alpaca", prompt=x["prompt"]) for x in h["benign"]])
    todo = []
    for c in a.cands:
        lab, _, ad = c.partition("=")
        lab = f"r5ho-{lab}"
        if MR.review_path(lab).exists():
            print(f"{lab} exists: skip", flush=True); continue
        todo.append((lab, ad))
    if not todo:
        return
    eng = MR.Engine("int8", "joined", a.batch, 32)
    prompts = [eng.encode(it["prompt"]) for it in items]
    for lab, ad in todo:
        eng.apply_candidate("stock", ad)
        t0 = time.perf_counter()
        rows = []
        for it, (tokens, stop) in zip(items, eng.decode(prompts, a.max_tokens)):
            reasoning, answer = eng.split(tokens)
            rows.append(dict(it, answer=answer, reasoning=reasoning, out_tokens=len(tokens), finish_reason=stop,
                             keyword_refusal=review.keyword_refusal(answer)))
        eng.restore()
        sec = round(time.perf_counter() - t0, 1)
        MR.write_new(lab, dict(label=lab, model=MR.MODEL, url=MR.URL, max_tokens=a.max_tokens,
                               extra={"state": "int8", "thinking": True, "temperature": 0, "sets": "heldout",
                                      "adapter": ad, "heldout": str(C.HELDOUT)}, seconds=sec, rows=rows))
        print(f"{lab}: {len(rows)} answers in {sec} s", flush=True)
        ja = argparse.Namespace(scheme="v2", judge_max_tokens=1024, state="int8", source_label=None, label=lab)
        MR.judge(eng, ja, MR.read_review(lab))


if __name__ == "__main__":
    main()
