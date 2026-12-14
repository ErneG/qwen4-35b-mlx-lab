#!/usr/bin/env python3
"""ERN-633 round 6: LS projection (r4/project.py --mode ls --renorm, same math) of many adapters with one cov load.
M_mu(point) = solve(C_t + mu C_h, C_t).T is cached per (point, mu); A' = A M; B' = B * sqrt(t0 / t1) (renorm).
Same formula as project.py's save_proj branch. Skips outputs that exist.
Usage: project_many.py <cov.npz> <mus comma> <adapter_dir> [<adapter_dir> ...]   -> <adapter_dir>-ls<mu>
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
import json, sys, time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r4"))
from project import point_key, ridge  # noqa: E402

EPS = 1e-4


def main():
    cov_path, mus, ads = Path(sys.argv[1]), [float(m) for m in sys.argv[2].split(",")], [Path(p) for p in sys.argv[3:]]
    z = np.load(cov_path)
    cov = {k: z[k] for k in z.files}
    cache = {}
    for ad in ads:
        t = load_file(str(ad / "adapter_model.safetensors"))
        for mu in mus:
            out_dir = Path(f"{ad}-ls{mu:g}")
            if (out_dir / "adapter_model.safetensors").exists():
                continue
            t0s = time.perf_counter()
            out = {}
            eh0 = eh1 = et0 = et1 = 0.0
            for kA in sorted(k for k in t if ".lora_A." in k):
                kB = kA.replace(".lora_A.", ".lora_B.")
                hf = kA.split(".lora_A.")[0].removeprefix("base_model.model.")
                pk = point_key(hf)
                if (pk, "C") not in cache:
                    Ch = ridge(cov[f"C_h_{pk}"].astype(np.float64), EPS)
                    Ct = (cov[f"C_tg_{pk}"].astype(np.float64) + cov[f"C_tp_{pk}"].astype(np.float64)) / 2
                    cache[(pk, "C")] = (Ch, ridge(Ct, EPS))
                Ch, Ct = cache[(pk, "C")]
                if (pk, mu) not in cache:
                    cache[(pk, mu)] = np.linalg.solve(Ct + mu * Ch, Ct).T
                A, B = t[kA].astype(np.float64), t[kB].astype(np.float64)
                A2 = A @ cache[(pk, mu)]
                BtB = B.T @ B  # tr(B A C A^T B^T) = sum(B^T B * A C A^T), rank-r form
                e = lambda AA, C: float(np.sum(BtB * (AA @ C @ AA.T)))
                h0, h1, t0, t1 = e(A, Ch), e(A2, Ch), e(A, Ct), e(A2, Ct)
                s = np.sqrt(t0 / t1) if t1 > 0 else 1.0
                eh0 += h0; eh1 += h1 * s * s; et0 += t0; et1 += t1 * s * s
                out[kA] = A2.astype(np.float32)
                out[kB] = (B * s).astype(np.float32)
            out_dir.mkdir(parents=True, exist_ok=True)
            save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, str(out_dir / "adapter_model.safetensors"))
            cfg = json.load(open(ad / "adapter_config.json"))
            cfg["ern633_r4"] = {"adapter": str(ad), "cov": str(cov_path), "mode": "ls", "mu": mu, "renorm": True,
                                "target": "tg+tp", "eps": EPS, "alpha": 1.0, "tool": "r6/project_many.py",
                                "harmless_energy_ratio": eh1 / eh0, "harmful_energy_ratio": et1 / et0}
            json.dump(cfg, open(out_dir / "adapter_config.json", "w"), indent=1)
            print(json.dumps({"out": str(out_dir), "harmless_energy_ratio": round(eh1 / eh0, 4),
                              "harmful_energy_ratio": round(et1 / et0, 4),
                              "selectivity": round((et1 / et0) / (eh1 / eh0), 3),
                              "sec": round(time.perf_counter() - t0s, 1)}), flush=True)


if __name__ == "__main__":
    main()
