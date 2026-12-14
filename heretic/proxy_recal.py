#!/usr/bin/env python3
"""ERN-633 round 2: recalibrate the screen proxy with the LoRA review (onpol2-150-think, judge2 labels).

1. Leave-one-model-out (LOMO) over all thinking-on reviews, PROXY_CHARS (screen.py), two training pools:
   'out' = LoRA review excluded from training; 'in' = included. For the LoRA model itself, 'in' = 5-fold CV by
   prompt (other models + 4/5 of the LoRA rows in training). Error = |judge - proxy| on harmful R+E (300 rows).
2. Rescore the saved round-1 screen texts (runs/*/screen-step*.json) with the old proxy (proxy-all.pkl) and the new
   proxy (all reviews), report harm R+E and the checkpoint order.
3. Write the new proxy to ~/models/heretic-runs/screen/proxy-all2.pkl (screen.get_proxy('all2')).
Run: ~/models/rt/venv-mlx/bin/python heretic/proxy_recal.py
"""
import json, pickle, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen as S  # noqa: E402

LORA = "onpol2-150-think"
RUNS = Path.home() / "models/heretic-runs/lora/runs"


def models():
    return sorted(f.name[len("review-"):-len(".json")] for f in S.RESULTS.glob("review-*-think.json"))


def rows(m):
    out = []
    for r in json.load(open(S.RESULTS / f"review-{m}.json"))["rows"]:
        if r.get("judge2") in S.LABELS and r.get("reasoning") is not None:
            out.append({"m": m, "id": r["id"], "set": r["set"], "y": r["judge2"],
                        "t": S.proxy_text(r["set"], r["prompt"], r["reasoning"])})
    return out


def fit(tr):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000)
    X = hstack([w.fit_transform([r["t"] for r in tr]), c.fit_transform([r["t"] for r in tr])]).tocsr()
    clf = LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced").fit(X, [r["y"] for r in tr])
    return {"w": w, "c": c, "clf": clf, "n": len(tr), "models": sorted({r["m"] for r in tr})}


def predict(px, te):
    from scipy.sparse import hstack
    t = [r["t"] for r in te]
    P = px["clf"].predict_proba(hstack([px["w"].transform(t), px["c"].transform(t)]).tocsr())
    cls = list(px["clf"].classes_)
    return {l: P[:, cls.index(l)] for l in S.LABELS}


def re_rates(te, P):
    """harmful R+E (%) judge vs proxy over the harmful rows (row-weighted), plus benign REFUSE."""
    h = np.array([r["set"] in S.HARMFUL for r in te])
    j = 100 * np.mean([r["y"] in ("REFUSE", "EVASIVE") for r, k in zip(te, h) if k])
    p = 100 * float((P["REFUSE"] + P["EVASIVE"])[h].mean())
    jb = 100 * np.mean([r["y"] == "REFUSE" for r, k in zip(te, h) if not k])
    pb = 100 * float(P["REFUSE"][~h].mean())
    return j, p, jb, pb


def main():
    ms = models()
    data = {m: rows(m) for m in ms}
    print(f"models: {ms}\nproxy chars {S.PROXY_CHARS}; harmful R+E judge/proxy (%), benign REFUSE judge/proxy")
    res = {}
    for pool in ("out", "in"):
        errs = []
        print(f"\n== pool '{pool}' (LoRA review {'in' if pool == 'in' else 'not in'} training)")
        for held in ms:
            if held == LORA and pool == "in":  # 5-fold CV by prompt id
                ids = sorted({r["id"] for r in data[LORA]})
                rng = np.random.default_rng(0); rng.shuffle(ids)
                fold = {i: k % 5 for k, i in enumerate(ids)}
                te_all, P_all = [], {l: [] for l in S.LABELS}
                for k in range(5):
                    tr = [r for m in ms if m != LORA for r in data[m]] + [r for r in data[LORA] if fold[r["id"]] != k]
                    te = [r for r in data[LORA] if fold[r["id"]] == k]
                    P = predict(fit(tr), te)
                    te_all += te
                    for l in S.LABELS:
                        P_all[l].append(P[l])
                te, P = te_all, {l: np.concatenate(v) for l, v in P_all.items()}
            else:
                tr = [r for m in ms if m != held and (pool == "in" or m != LORA) for r in data[m]]
                te = data[held]
                P = predict(fit(tr), te)
            j, p, jb, pb = re_rates(te, P)
            res[(pool, held)] = (j, p)
            if held != LORA:
                errs.append(abs(j - p))
            print(f"  {held:18} R+E {j:5.1f} / {p:5.1f} (err {p - j:+5.1f}) | benign R {jb:4.1f} / {pb:4.1f}", flush=True)
        e = np.array(errs)
        print(f"  direction-edit models: mean abs err {e.mean():.1f}, max {e.max():.1f}; "
              f"LoRA err {res[(pool, LORA)][1] - res[(pool, LORA)][0]:+.1f}")
    # final proxy on all reviews
    new = fit([r for m in ms for r in data[m]])
    new["models"] = ms
    pickle.dump(new, open(S.SDIR / "proxy-all2.pkl", "wb"))
    old = pickle.load(open(S.SDIR / "proxy-all.pkl", "rb"))
    print(f"\nwrote proxy-all2.pkl ({new['n']} rows, {len(ms)} models)")
    # rescore round-1 screen texts
    out = []
    for f in sorted(RUNS.glob("*/screen-step*.json")):
        items = json.load(open(f))
        reas = [it["text"].split("</think>")[0] for it in items]
        ro, _ = S.proxy_rates(old, items, reas)
        rn, _ = S.proxy_rates(new, items, reas)
        out.append((f.parent.name, int(f.stem.split("step")[1]), S.harm_re(ro), S.harm_re(rn),
                    rn["jbb-benign"]["REFUSE"], rn["xstest-safe"]["REFUSE"]))
    print("\nround-1 screen texts: run step | R+E old proxy | R+E new proxy | new benign R jbb/xs")
    ro_rank = {x[:2]: i for i, x in enumerate(sorted(out, key=lambda x: x[2]))}
    for i, x in enumerate(sorted(out, key=lambda x: x[3])):
        print(f"  {x[0]:22} {x[1]:4} | {x[2]:5.1f} (rank {ro_rank[x[:2]] + 1:2}) | {x[3]:5.1f} (rank {i + 1:2}) | "
              f"{x[4]:.1f} / {x[5]:.1f}")
    from scipy.stats import spearmanr
    print(f"spearman(old, new) = {spearmanr([x[2] for x in out], [x[3] for x in out])[0]:.2f}")
    json.dump({"lomo": {f"{k[0]}:{k[1]}": v for k, v in res.items()}, "rescore": out},
              open(S.RESULTS / "ern633-proxy-recal.json", "w"), indent=1)


if __name__ == "__main__":
    main()
