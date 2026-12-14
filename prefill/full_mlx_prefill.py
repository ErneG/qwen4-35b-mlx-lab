#!/usr/bin/env python3
"""NEEDS A SLOT: full-model MLX prefill (mlx_vlm qwen4_exp, local MLX 8-bit), stock vs patched (ERN-636).

Loads the whole 8-bit model (~37 GB). Run only when the parent has the machine free (no Splash, no review job).
Patches (runtime only): mlx_fast_gdn (chunked mx.fast GatedDeltaNet kernel), mlx_qsa_fastpath (dense attention
while the context fits the 2048-key QSA budget). Prefill in chunks of --chunk tokens, max_tokens 0 (no decode).
Run: ~/models/rt/venv-mlx/bin/python prefill/full_mlx_prefill.py --sizes 2048 8192 32768 [--chunk 2048]
"""
import argparse, json, sys, time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mlx_fast_gdn, mlx_qsa_fastpath  # noqa: E402
from mlx_layer_bench import D  # noqa: E402
from mlx_vlm import load  # noqa: E402


def prefill(lm, ids, chunk):
    cache = lm.make_cache()
    t0 = time.perf_counter()
    for s in range(0, ids.shape[1], chunk):
        out = lm(ids[:, s:s + chunk], cache=cache)
        mx.eval(out.logits[:, -1])  # the next chunk forces the cache writes of this one
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[2048, 8192, 32768])
    ap.add_argument("--chunk", type=int, default=2048)
    a = ap.parse_args()
    model, proc = load(str(D))
    lm = model.language_model
    tok = getattr(proc, "tokenizer", proc)
    text = (HERE.parent / "long_context.txt").read_text()
    base = tok.encode(text * (1 + max(a.sizes) * 4 // len(text)))
    res = {}
    for n in a.sizes:
        ids = mx.array(base[:n])[None]
        r = {}
        for name, on in (("stock", False), ("patched", True)):
            for patch in (mlx_fast_gdn, mlx_qsa_fastpath):
                patch.install() if on else patch.uninstall()
            prefill(lm, ids[:, : min(n, a.chunk)], a.chunk)  # warm-up
            dt = prefill(lm, ids, a.chunk)
            r[name] = {"s": round(dt, 3), "tok_s": round(n / dt, 1)}
        r["speedup"] = round(r["stock"]["s"] / r["patched"]["s"], 2)
        res[str(n)] = r
        print(n, r, flush=True)
    json.dump(res, open(HERE.parent / "results/prefill/full-mlx-prefill.json", "w"), indent=1)


if __name__ == "__main__":
    main()
