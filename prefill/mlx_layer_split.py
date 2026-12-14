#!/usr/bin/env python3
"""Per-component time of ONE MLX decoder layer (mlx_vlm 0.8.4 qwen4_exp, local MLX 8-bit weights) (ERN-636).

Times each part on its own, with an eval barrier between parts: attention-side hyper-connection, mixer
(GatedDeltaNet with the stock per-token kernel and with mx.fast.gated_delta_update, or QSA attention),
MLP-side hyper-connection, router, shared expert, routed experts (= MoE block minus router and shared).
Compare the sum with the roofline in results/prefill-roofline.md.
Run: ~/models/rt/venv-mlx/bin/python mlx_layer_split.py [--shapes 1x2048 32x64] [--json out]
Peak memory: about 2 GB. Never loads the full model.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlx_layer_bench import D, LG, TextConfig, load_layer  # noqa: E402
import mlx_fast_gdn  # noqa: E402


def tm(fn, it=5):
    mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(it):
        mx.eval(fn())
    return (time.perf_counter() - t0) / it * 1e3


def split(layer, x, tag):
    r = {}
    r["hc attn side"] = tm(lambda: layer.attn_hyper_connection(x))
    mixed, hin, iw = layer.attn_hyper_connection(x); mx.eval(mixed, hin, iw)
    if tag == "gdn":
        mlx_fast_gdn.uninstall()
        r["mixer GDN (stock per-token kernel)"] = tm(lambda: layer.linear_attn(mixed, mask=None, cache=None))
        mlx_fast_gdn.install()
        r["mixer GDN (mx.fast chunked kernel)"] = tm(lambda: layer.linear_attn(mixed, mask=None, cache=None))
        mlx_fast_gdn.uninstall()
        br = layer.linear_attn(mixed, mask=None, cache=None)
    else:
        r["mixer QSA attention"] = tm(lambda: layer.self_attn(mixed, mask="causal", cache=LG.QSAKVCache(), position_ids=None))
        br = layer.self_attn(mixed, mask="causal", cache=LG.QSAKVCache(), position_ids=None)
    r["inject"] = tm(lambda: LG._qwen4_inject(br, hin, iw))
    h = LG._qwen4_inject(br, hin, iw); mx.eval(h)
    r["hc mlp side"] = tm(lambda: layer.mlp_hyper_connection(h))
    m2, _, _ = layer.mlp_hyper_connection(h); mx.eval(m2)
    mlp = layer.mlp
    r["moe block total"] = tm(lambda: mlp(m2))
    r["router"] = tm(lambda: mlp.gate(m2))
    r["shared expert"] = tm(lambda: mlp.shared_expert(m2))
    r["routed experts (by difference)"] = r["moe block total"] - r["router"] - r["shared expert"]
    r["layer total (stock)"] = tm(lambda: layer(x, None, None if tag == "gdn" else "causal",
                                               None if tag == "gdn" else LG.QSAKVCache(), None))
    return {k: round(v, 3) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["1x2048", "32x64"])
    ap.add_argument("--json")
    a = ap.parse_args()
    busy = lambda: bool(subprocess.run(["pgrep", "-f", "review.py"], capture_output=True).stdout.strip())
    b0 = busy()
    full = json.load(open(D / "config.json"))
    tc = full["text_config"]
    cfg = TextConfig.from_dict(tc) if hasattr(TextConfig, "from_dict") else TextConfig(**tc)
    layers = {"gdn": load_layer(cfg, 4, full["quantization"]), "attn": load_layer(cfg, 3, full["quantization"])}
    res = {}
    for shp in a.shapes:
        B, T = map(int, shp.split("x"))
        x = (mx.random.normal((B, T, cfg.hc_count * cfg.hidden_size)) * 0.5).astype(mx.bfloat16)
        for tag, layer in layers.items():
            r = split(layer, x, tag)
            res[f"{shp}:{tag}"] = r
            print(f"{shp} {tag}: " + "  ".join(f"{k}={v:.2f}" for k, v in r.items()), flush=True)
    res["_meta"] = {"noisy_review_running": b0 or busy()}
    print(res["_meta"])
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
