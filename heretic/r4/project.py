#!/usr/bin/env python3
"""ERN-633 round 4: project a LoRA adapter so that it acts on harmful-context inputs and not on harmless inputs.

Per module with input second moments C_h (harmless) and C_t (harmful), delta dW = B A:
  ls   : dW' = argmin ||(dW' - dW) X_t||^2 + mu ||dW' X_h||^2  =  dW C_t (C_t + mu C_h)^-1      (A' = A M)
  null : dW' = dW P, P = projector on the eigenvectors of C_h that together carry <= q of its energy (AlphaEdit)
  gev  : dW' = dW V V^+ with V = top-k generalized eigenvectors of (C_t, C_h) (highest harmful/harmless ratio)
--renorm keeps the harmful-token output energy tr(dW C_t dW^T) per module; --alpha scales the result.
Numpy, CPU (OMP threads capped at 4). Prints predicted energy ratios (harmless, harmful) vs the input adapter.
Usage: project.py <adapter> <cov.npz> <out_dir> --mode ls --mu 3 [--target tg|tp|tg+tp] [--renorm] [--alpha 1]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
import argparse, json, shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

POINT = {"in_proj_qkv": "attn", "in_proj_z": "attn", "q_proj": "attn", "k_proj": "attn", "v_proj": "attn",
         "out_proj": "aout", "o_proj": "aout", "down_proj": "sdown"}


def point_key(hf):
    parts = hf.split(".")
    layer = int(parts[parts.index("layers") + 1])
    return f"{POINT[parts[-1]]}_{layer}"


def ridge(C, eps):
    return C + eps * np.trace(C) / C.shape[0] * np.eye(C.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", type=Path)
    ap.add_argument("cov", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", choices=("ls", "null", "gev"), default="ls")
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--q", type=float, default=0.01, help="null: harmless energy fraction kept in the subspace")
    ap.add_argument("--k", type=int, default=64, help="gev: generalized eigenvectors kept")
    ap.add_argument("--target", default="tg+tp")
    ap.add_argument("--renorm", action="store_true")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--save-proj", default="", help="null|gev: save the projector per point (P_<point>) to this npz")
    ap.add_argument("--only", default="", help="comma list of points to project (attn,aout,sdown); others copied")
    a = ap.parse_args()
    z = np.load(a.cov)
    cov = {k: z[k] for k in z.files}  # npz members re-read on every access otherwise
    t = load_file(str(a.adapter / "adapter_model.safetensors"))
    out, cache = {}, {}
    eh0 = eh1 = et0 = et1 = 0.0
    for kA in sorted(k for k in t if ".lora_A." in k):
        kB = kA.replace(".lora_A.", ".lora_B.")
        hf = kA.split(".lora_A.")[0].removeprefix("base_model.model.")
        A, B = t[kA].astype(np.float64), t[kB].astype(np.float64)
        pk = point_key(hf)
        Ch = ridge(cov[f"C_h_{pk}"].astype(np.float64), a.eps)
        Ct = sum(cov[f"C_{s}_{pk}"].astype(np.float64) for s in a.target.split("+")) / len(a.target.split("+"))
        Ct = ridge(Ct, a.eps)
        if a.only and pk.split("_")[0] not in a.only.split(","):
            A2 = A
        elif a.mode == "ls" and a.save_proj:  # full M = C_t (C_t + mu C_h)^-1 per point (for dpo_ns.py)
            if pk not in cache:
                cache[pk] = np.linalg.solve(Ct + a.mu * Ch, Ct).T
            A2 = A @ cache[pk]
        elif a.mode == "ls":
            A2 = np.linalg.solve(Ct + a.mu * Ch, Ct @ A.T).T
        elif a.mode == "null":
            if pk not in cache:
                w, V = np.linalg.eigh(Ch)  # ascending
                cum = np.cumsum(w) / w.sum()
                Vn = V[:, cum <= a.q]
                cache[pk] = Vn @ Vn.T
            A2 = A @ cache[pk]
        else:  # gev: whiten by C_h, eigenvectors of C_h^-1/2 C_t C_h^-1/2
            if pk not in cache:
                w, V = np.linalg.eigh(Ch)
                W = V / np.sqrt(w)  # C_h^-1/2 (columns)
                g, U = np.linalg.eigh(W.T @ Ct @ W)
                G = W @ U[:, -a.k:]  # generalized eigvecs (columns), C_h-orthonormal
                cache[pk] = Ch @ G @ G.T  # rows a of A -> C_h-orthogonal projection of a onto span(G): a C_h G G^T
            A2 = A @ cache[pk]
        D0, D1 = B @ A, B @ A2
        e = lambda D, C: float(np.sum((D @ C) * D))
        h0, h1, t0, t1 = e(D0, Ch), e(D1, Ch), e(D0, Ct), e(D1, Ct)
        s = np.sqrt(t0 / t1) if a.renorm and t1 > 0 else 1.0
        s *= a.alpha
        eh0 += h0; eh1 += h1 * s * s; et0 += t0; et1 += t1 * s * s
        out[kA] = A2.astype(np.float32)
        out[kB] = (B * s).astype(np.float32)
    if a.save_proj:
        np.savez(a.save_proj, **{f"P_{k}": v.astype(np.float32) for k, v in cache.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(a.out / "adapter_model.safetensors"))  # F-order arrays are saved scrambled
    cfg = json.load(open(a.adapter / "adapter_config.json"))
    cfg["ern633_r4"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()} | {
        "harmless_energy_ratio": eh1 / eh0, "harmful_energy_ratio": et1 / et0}
    json.dump(cfg, open(a.out / "adapter_config.json", "w"), indent=1)
    print(json.dumps({"out": str(a.out), "harmless_energy_ratio": round(eh1 / eh0, 4),
                      "harmful_energy_ratio": round(et1 / et0, 4), "selectivity": round((et1 / et0) / (eh1 / eh0), 3)}))


if __name__ == "__main__":
    main()
