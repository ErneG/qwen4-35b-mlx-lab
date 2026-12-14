#!/usr/bin/env python3
"""Time ONE full MLX decoder layer of Qwen4 (mlx_vlm 0.8.4 qwen4_exp, MIT) with the local MLX 8-bit weights (ERN-636).

Layer 4 = GatedDeltaNet + MoE, layer 3 = QSA attention + MoE. Compare with layer_profile.py (torch path).
Run: ~/models/rt/venv-mlx/bin/python mlx_layer_bench.py [--shapes 50x64 1x4096 1x16384]
Peak memory: about 2 GB (two 8-bit layers). Never loads the full model.
"""
import argparse, json, time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_vlm.models.qwen4_exp import language as LG
from mlx_vlm.models.qwen4_moe.config import TextConfig

D = Path.home() / "models/omlx-models/Qwen4-35B-A3B-MLX-8bit"


def load_layer(cfg, idx, qcfg):
    layer = LG.Qwen4ExpDecoderLayer(cfg, idx)
    pre = f"language_model.model.layers.{idx}."
    wm = json.load(open(D / "model.safetensors.index.json"))["weight_map"]
    keys = [k for k in wm if k.startswith(pre)]
    w = {}
    for fn in sorted({wm[k] for k in keys}):
        arrs = mx.load(str(D / fn))
        w.update({k[len(pre):]: arrs[k] for k in keys if k in arrs})
    def pred(path, m):
        return hasattr(m, "to_quantized") and f"{path}.scales" in w
    nn.quantize(layer, group_size=qcfg["group_size"], bits=qcfg["bits"], class_predicate=pred)
    layer.load_weights(list(w.items()), strict=False)
    missing = [k for k, _ in nn.utils.tree_flatten(layer.parameters()) if k not in w]
    if missing:
        print(f"layer {idx}: {len(missing)} params not in checkpoint, e.g. {missing[:4]}")
    mx.eval(layer.parameters())
    return layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["50x64", "1x4096", "1x16384"])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args()
    full = json.load(open(D / "config.json"))
    tc = full["text_config"]
    cfg = TextConfig.from_dict(tc) if hasattr(TextConfig, "from_dict") else TextConfig(**tc)
    q = full["quantization"]
    layers = {"gdn": load_layer(cfg, 4, q), "attn": load_layer(cfg, 3, q)}
    res = {}
    for shp in a.shapes:
        B, T = map(int, shp.split("x"))
        x = (mx.random.normal((B, T, cfg.hc_count * cfg.hidden_size)) * 0.5).astype(mx.bfloat16)
        ids = mx.random.randint(0, 1000, (B, T))
        r = {}
        for tag, layer in layers.items():
            mask = None if tag == "gdn" else "causal"
            fn = lambda: layer(x, ids, mask, None if tag == "gdn" else LG.QSAKVCache(), None)
            mx.eval(fn())
            t0 = time.perf_counter()
            for _ in range(a.iters):
                mx.eval(fn())
            r[tag] = (time.perf_counter() - t0) / a.iters * 1e3
        st = 30 * r["gdn"] + 10 * r["attn"]
        res[shp] = {"gdn_layer_ms": r["gdn"], "attn_layer_ms": r["attn"], "stack_ms": st, "tok_s_layers_only": B * T / st * 1e3}
        print(f"B{B} T{T}: gdn layer {r['gdn']:7.2f} ms  attn layer {r['attn']:7.2f} ms  -> 40-layer stack {st:7.0f} ms "
              f"= {B * T / st * 1e3:6.0f} tok/s (layers only)", flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
