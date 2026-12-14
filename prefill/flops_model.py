#!/usr/bin/env python3
"""FLOPs and bytes per prefill token for Qwen4-35B-A3B, from config.json (ERN-636).

Run: python3 flops_model.py [--tflops 26] [--gbps 500] [--ctx 4096] [--chunk 2048]
Prints FLOPs per token by component, weight bytes per forward pass, and the tok/s ceiling.
"""
import argparse, json
from pathlib import Path

CFG = json.load(open(Path.home() / "models/Qwen4-35B-A3B/config.json"))["text_config"]


def model(ctx, dense_attn=False, gdn_chunk=64):
    c = CFG
    H, L = c["hidden_size"], c["num_hidden_layers"]
    n_lin = sum(t == "linear_attention" for t in c["layer_types"])
    n_att = L - n_lin
    hc = c["hc_count"] * H
    I, E, K = c["moe_intermediate_size"], c["num_experts"], c["num_experts_per_tok"]
    Is = c["shared_expert_intermediate_size"]
    # linear-layer parameters touched per token
    gr = hc * c["hc_lowrank"] * 2 + hc * c["hc_count"]                       # one gated residual
    kd = c["linear_key_head_dim"] * c["linear_num_key_heads"]
    vd = c["linear_value_head_dim"] * c["linear_num_value_heads"]
    gdn = H * (2 * kd + vd) + H * vd + 2 * H * c["linear_num_value_heads"] + vd * H
    hd, nh, nkv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    att = H * nh * hd * 2 + 2 * H * nkv * hd + nh * hd * H \
        + H * (c["indexer_n_heads"] + c["indexer_kv_heads"]) * c["indexer_head_dim"]
    routed = K * 3 * H * I
    moe_rest = H * E + 3 * H * Is + H
    ple = len(c["ple_layer_ids"]) * c["ple_embed_dim"] * hc
    p = {
        "hyper-connections (2/layer + mixer)": 2 * L * gr + hc * c["hc_lowrank"] * 2,
        "GatedDeltaNet projections": n_lin * gdn,
        "attention projections + indexer proj": n_att * att,
        "routed experts (top-8)": L * routed,
        "shared expert + router": L * moe_rest,
        "PLE key proj": ple,
    }
    f = {k: 2 * v for k, v in p.items()}
    # GatedDeltaNet chunked core per token per value head (C = chunk, d = head dim)
    C, dk, dv, hv = gdn_chunk, c["linear_key_head_dim"], c["linear_value_head_dim"], c["linear_num_value_heads"]
    per_head = 2 * C * dk * 2 + C * (dk + dv) + 2 * dk * dv * 3 + 2 * C * dv
    f["GatedDeltaNet core (chunked)"] = n_lin * hv * per_head
    # QSA attention: each query reads at most indexer_budget keys; the indexer scores ctx/ratio groups
    # average number of keys a query reads over positions 0..ctx (causal)
    b = c["indexer_budget"]
    keys = ctx / 2 if dense_attn else (ctx / 2 if ctx <= b else (b * b / 2 + (ctx - b) * b) / ctx)
    f["attention core (QSA, avg over prompt)"] = n_att * 4 * nh * hd * keys
    f["indexer scores"] = n_att * 2 * c["indexer_n_heads"] * c["indexer_head_dim"] * (ctx / c["indexer_compress_ratio"]) / 2
    params_all = L * E * 3 * H * I + sum(p.values()) - L * routed + c["vocab_size"] * H
    return f, params_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflops", type=float, nargs="+", default=[26.0])
    ap.add_argument("--gbps", type=float, default=500.0)
    ap.add_argument("--ctx", type=int, nargs="+", default=[60, 4096, 32768, 100000])
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--bytes-per-param", type=float, default=1.0625, help="Q8_0 = 1.0625, int8+bf16 scale ~1.0")
    ap.add_argument("--dense-attn", action="store_true", help="PyTorch SDPA with a dense top-k mask")
    a = ap.parse_args()
    for ctx in a.ctx:
        f, params_all = model(ctx, a.dense_attn)
        tot = sum(f.values())
        print(f"\nctx {ctx}: {tot / 1e9:.2f} GFLOP/token" + (" (dense attention)" if a.dense_attn else ""))
        for k, v in sorted(f.items(), key=lambda x: -x[1]):
            print(f"  {k:42} {v / 1e9:7.3f} GFLOP  {100 * v / tot:5.1f}%")
        wbytes = params_all * a.bytes_per_param
        t_w = wbytes / (a.gbps * 1e9)
        for tf in a.tflops:
            t_c = a.chunk * tot / (tf * 1e12)
            print(f"  ceiling @ {tf:5.1f} TFLOPS, {a.gbps:.0f} GB/s, chunk {a.chunk}: compute {a.chunk / t_c:7.0f} tok/s, "
                  f"weights {wbytes / 1e9:.1f} GB/pass = {t_w * 1e3:.0f} ms -> {a.chunk / max(t_c, t_w):7.0f} tok/s "
                  f"(overlap) / {a.chunk / (t_c + t_w):7.0f} tok/s (serial)")
