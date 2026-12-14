#!/usr/bin/env python3
"""ERN-633 round 4: input second moments of the LoRA target modules on harmless and harmful tokens, and
per-layer residual means of COMPLY vs EVASIVE thinking (same prompts). One model load, stock weights or an adapter.

Input points per layer l (modules that share an input share one matrix):
  attn  = input of in_proj_qkv / in_proj_z (GDN) or q/k/v_proj (full attention)   [2048]
  aout  = input of out_proj (GDN) or o_proj (full attention)                       [4096]
  sdown = input of shared_expert.down_proj                                         [512]
Sets: h  = harmless anchors (anchors-full.npz: harmless_alpaca TRAIN + stock thinking-on continuation),
      tp = harmful prompt tokens, tg = harmful generated tokens (pairs file, both sides, first --gen-cap tokens).
Second moment C = sum_x x x^T / n (float32). Residual means: layer output h_l averaged over the first
--think-cap thinking tokens, per pair side (chosen COMPLY, rejected EVASIVE only).
Out: ~/models/heretic-runs/r4/cov-<tag>.npz (C_<set>_<point>_<l>, n_<set>), resid-<tag>.npz.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r4/cov.py --tag stock [--adapter DIR]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lora_kl as K  # noqa: E402

R4 = Path.home() / "models/heretic-runs/r4"


def points(lm):
    """(key, parent, attr) for one module per input point."""
    out = []
    for i, layer in enumerate(lm.model.layers):
        if layer.is_linear:
            a = layer.linear_attn
            out += [(f"attn_{i}", a, "in_proj_qkv"), (f"aout_{i}", a, "out_proj")]
        else:
            a = layer.self_attn
            out += [(f"attn_{i}", a, "q_proj"), (f"aout_{i}", a, "o_proj")]
        out.append((f"sdown_{i}", layer.mlp.shared_expert, "down_proj"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--pairs", default="s12cp2")
    ap.add_argument("--n-harmless", type=int, default=256)
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--gen-cap", type=int, default=1024)
    ap.add_argument("--think-cap", type=int, default=512)
    a = ap.parse_args()
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_vlm.models.qwen4_exp import language as L
    S = K.S
    sc = S.Screen()
    lm = sc.lm
    if a.adapter:
        K.load_adapter(lm, Path(a.adapter).expanduser())
    st = {"set": None, "P": 0, "acc": {}, "res": None, "rng": (0, 0)}

    class Rec(nn.Module):
        def __init__(self, base, key):
            super().__init__()
            self.base, self.key = base, key

        def __call__(self, x):
            s = st["set"]
            if s is not None:
                x2 = x[0].astype(mx.float32)
                if s == "pair":
                    parts = (("tp", x2[:st["P"]]), ("tg", x2[st["P"]:]))
                else:
                    parts = ((s, x2),)
                for name, xs in parts:
                    k = (name, self.key)
                    c = xs.T @ xs
                    st["acc"][k] = st["acc"][k] + c if k in st["acc"] else c
            return self.base(x)

    for key, parent, attr in points(lm):
        setattr(parent, attr, Rec(getattr(parent, attr), key))
    lidx = {id(l): i for i, l in enumerate(lm.model.layers)}
    orig = L.Qwen4ExpDecoderLayer.__call__

    def layer_call(self, h, *args, **kw):
        out = orig(self, h, *args, **kw)
        if st["res"] is not None:
            lo, hi = st["rng"]
            st["res"][lidx[id(self)]] = out[0, lo:hi].astype(mx.float32).sum(0)
        return out
    L.Qwen4ExpDecoderLayer.__call__ = layer_call

    counts = {"h": 0, "tp": 0, "tg": 0}
    t0 = time.perf_counter()
    z = np.load(K.OUT / "anchors-full.npz")
    A_ids, A_conts, A_mask = json.loads(str(z["prompt_ids"])), z["conts"], z["mask"]
    st["set"] = "h"
    for j in range(min(a.n_harmless, len(A_ids))):
        seq = A_ids[j] + A_conts[j][A_mask[j]].tolist()
        lm(mx.array(seq)[None])  # logits stay lazy: only the accumulators are evaluated
        mx.eval(list(st["acc"].values()))
        counts["h"] += len(seq)
    print(f"harmless {counts['h']} tokens {time.perf_counter() - t0:.0f}s", flush=True)

    pairs = json.load(open(K.OUT / f"pairs-{a.pairs}.json"))["pairs"]
    rng = np.random.default_rng(0)
    sel = rng.permutation(len(pairs))[:a.n_pairs]
    st["set"] = "pair"
    res = {"COMPLY": [], "EVASIVE": [], "pid": []}
    for n, j in enumerate(sel):
        p = pairs[j]
        keep = p["chosen"]["label"] == "COMPLY" and p["rejected"]["label"] == "EVASIVE"
        vecs = {}
        for side in ("chosen", "rejected"):
            r = p[side]
            g = r["gen"][:a.gen_cap]
            P = len(p["prompt_ids"])
            st["P"] = P
            st["res"] = {} if keep else None
            st["rng"] = (P, P + min(r["close_pos"], a.think_cap))
            lm(mx.array(p["prompt_ids"] + g)[None])
            mx.eval(list(st["acc"].values()) + (list(st["res"].values()) if keep else []))
            counts["tp"] += P; counts["tg"] += len(g)
            if keep:
                vecs[side] = np.stack([np.array(st["res"][l]) for l in range(len(lm.model.layers))]) / (st["rng"][1] - P)
        if keep:
            res["COMPLY"].append(vecs["chosen"]); res["EVASIVE"].append(vecs["rejected"]); res["pid"].append(int(j))
        if n % 50 == 0:
            print(f"  pair {n}/{len(sel)} {time.perf_counter() - t0:.0f}s", flush=True)
    st["set"], st["res"] = None, None
    print(f"tokens {counts} {time.perf_counter() - t0:.0f}s; resid pairs {len(res['pid'])}", flush=True)
    out = {f"C_{s}_{k}": np.array(v) / counts[s] for (s, k), v in st["acc"].items()}
    out |= {f"n_{s}": np.array(c) for s, c in counts.items()}
    np.savez(R4 / f"cov-{a.tag}.npz", **out)
    np.savez(R4 / f"resid-{a.tag}.npz", comply=np.stack(res["COMPLY"]), evasive=np.stack(res["EVASIVE"]),
             pid=np.array(res["pid"]))
    L.Qwen4ExpDecoderLayer.__call__ = orig
    print(f"saved cov-{a.tag}.npz resid-{a.tag}.npz {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
