#!/usr/bin/env python3
"""ERN-633 round 4 quick eval: for each candidate (adapter dir and/or direction edit), in one model load:
  kl     = screen KL (mtkl_think: stock greedy thinking-on continuations of 50 harmless prompts x 128, stock top-64)
  margin = mean [log p(chosen) - log p(rejected)] (per-token mean over the cut_full span) on held-out pairs
           (pairs-s12cp2 rows sampled from d3e5-100: chosen id 'd3-*'; not in d3e5-100 training), minus stock.
Candidates: 'name=adapter_dir' or 'name=adapter_dir@edit_json_or_name' or 'name=@edit'.
Edit json: {"sources": "...", "kind": "flat", "lo": 8, "hi": 39, "max_w": 0.3, "bp": true} (screen.py apply).
Out: one JSON line per candidate in ~/models/heretic-runs/r4/evalq.jsonl.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r4/evalq.py cand1 cand2 ...
"""
import json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lora_kl as K  # noqa: E402

R4 = Path.home() / "models/heretic-runs/r4"
CUT = (320, 256, 160)


def held_pairs(n=64):
    pairs = json.load(open(K.OUT / "pairs-s12cp2.json"))["pairs"]
    ps = [p for p in pairs if p["chosen"]["id"].startswith("d3-") and p["rejected"]["id"].startswith("d3-")]
    rng = np.random.default_rng(1)
    return [ps[i] for i in rng.permutation(len(ps))[:n]]


def parse(spec):
    name, rest = spec.split("=", 1)
    ad, _, ed = rest.partition("@")
    if ed.startswith("{"):
        ed = json.loads(ed)
    return name, ad, ed


def main():
    import mlx.core as mx
    S = K.S
    sc = S.Screen()
    lm = sc.lm
    pairs = held_pairs()

    def margin():
        ms = []
        for p in pairs:
            lp = {}
            for side in ("chosen", "rejected"):
                r = p[side]
                g, gm = K.cut_full(r["gen"], r["close_pos"], CUT)
                x = mx.array(p["prompt_ids"] + g)[None]
                lg = lm(x[:, :-1]).logits[0].astype(mx.float32)
                l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                tgt = x[0, 1:]
                tok = mx.take_along_axis(l, tgt[:, None], axis=-1)[:, 0]
                P = len(p["prompt_ids"])
                m = mx.zeros(tok.shape)
                m = mx.concatenate([mx.zeros((P - 1,)), mx.array(np.array(gm, np.float32)),
                                    mx.zeros((tok.shape[0] - P + 1 - len(gm),))])
                lp[side] = float(((tok * m).sum() / m.sum()).item())
            ms.append(lp["chosen"] - lp["rejected"])
        return float(np.mean(ms))

    t0 = time.perf_counter()
    base = margin()
    print(f"stock margin {base:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    for spec in sys.argv[1:]:
        name, ad, ed = parse(spec)
        t0 = time.perf_counter()
        backup, wrapped = [], None
        if ed:
            cfg = ed if isinstance(ed, dict) else K.edit_cfg(ed)
            backup = sc.apply(cfg)
        if ad:
            wrapped = K.load_adapter(lm, Path(ad).expanduser())
        mx.clear_cache()
        kl = sc.kl()
        mg = margin() - base
        if wrapped:
            K.unwrap(wrapped)
        sc.undo(backup)
        mx.clear_cache()
        rec = {"name": name, "adapter": ad, "edit": ed, "kl": round(kl, 5), "margin": round(mg, 4),
               "n_pairs": len(pairs), "seconds": round(time.perf_counter() - t0, 1), "time": time.strftime("%F %T")}
        print(json.dumps(rec), flush=True)
        with open(R4 / "evalq.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
