#!/usr/bin/env python3
"""Per-component time of ONE GatedDeltaNet decoder layer (4) and ONE attention decoder layer (3), real weights,
the in-process torch path (QuantExperts, transformers reference GDN), at a heretic-like batch (ERN-636).

Mode "torch": the current path. Mode "hybrid": routed experts and the GDN core run in MLX (with copies).
Extrapolates to 30 GDN + 10 attention layers. Not measured here: embedding, PLE n-gram lookup (CPU mmap),
the PLE layer, final mixer and lm_head ("needs a slot": profile_step.py on the full model).
Run: ~/models/rt/venv-mlx/bin/python layer_profile.py [--bs 50 --seq 64] [--mode torch hybrid]
Peak memory: about 8 GB (two layers).
"""
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "heretic")); sys.path.insert(0, str(HERE))
import qwen4_loader as L  # noqa: E402

P = Path.home() / "models/Qwen4-35B-A3B"
T_ = defaultdict(float)


def timed(name, fn):
    def w(*a, **k):
        torch.mps.synchronize(); t = time.perf_counter()
        r = fn(*a, **k)
        torch.mps.synchronize(); T_[name] += time.perf_counter() - t
        return r
    return w


def build(cfg, idx, wm):
    with torch.device("meta"):
        layer = mq.Qwen4MoeTextDecoderLayer(cfg, idx).to(torch.bfloat16)
    layer.mlp.experts = L.QuantExperts(cfg)
    layer = layer.to_empty(device="mps")
    pre = f"model.language_model.layers.{idx}."
    tg = dict(layer.named_parameters()); tg.update(dict(layer.named_buffers()))
    for name in list(tg):
        if name.startswith("mlp.experts."):
            continue
        with safe_open(str(P / wm[pre + name]), "pt") as f:
            tg[name].data.copy_(f.get_tensor(pre + name).to("mps"))
    for n, s in (("gate_up_proj", "gate_up"), ("down_proj", "down")):
        k = pre + "mlp.experts." + n
        with safe_open(str(P / wm[k]), "pt") as f:
            L._quantize_into(f.get_tensor(k), getattr(layer.mlp.experts, s + "_q"), getattr(layer.mlp.experts, s + "_s"))
    return layer.eval()


def wrap(layer, tag):
    subs = {"hyper-connections": [layer.attn_hyper_connection, layer.mlp_hyper_connection],
            "router": [layer.mlp.gate], "shared expert": [layer.mlp.shared_expert],
            "routed experts": [layer.mlp.experts]}
    subs["mixer"] = [layer.linear_attn] if hasattr(layer, "linear_attn") else [layer.self_attn]
    for name, mods in subs.items():
        for m in mods:
            m.forward = timed(f"{tag}:{name}", m.forward)


def hybridize(layers):
    import mlx.core as mx
    from mlx_experts import MLXQuantExperts, pack_int8_rows
    from mlx_interop import to_mx, to_torch
    import proto_gdn
    mq.torch_chunk_gated_delta_rule = proto_gdn.mlx_chunk_gated_delta_rule
    for tag, layer in layers.items():
        A = layer.mlp.experts
        pk = lambda s: pack_int8_rows(getattr(A, s + "_q").cpu().numpy(), getattr(A, s + "_s").cpu().view(torch.int16).numpy())
        B = MLXQuantExperts(pk("gate_up"), pk("down"))

        def fwd(x, idx, w, B=B):
            y = B(to_mx(x), to_mx(idx.to(torch.int32)), to_mx(w)); mx.eval(y)
            return to_torch(y)
        A.forward = timed(f"{tag}:routed experts", fwd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--mode", nargs="+", default=["torch", "hybrid"])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--json")
    a = ap.parse_args()
    L._patch_moe_block(mq)
    cfg = AutoConfig.from_pretrained(P, trust_remote_code=True).text_config
    cfg._attn_implementation = "sdpa"
    wm = json.load(open(P / "model.safetensors.index.json"))["weight_map"]
    layers = {"gdn": build(cfg, 4, wm), "attn": build(cfg, 3, wm)}
    B, T = a.bs, a.seq
    g = torch.Generator(device="mps").manual_seed(0)
    x = torch.randn(B, T, cfg.hc_count * cfg.hidden_size, device="mps", dtype=torch.bfloat16, generator=g)
    am = torch.ones(B, T, device="mps", dtype=torch.long)
    emb = torch.empty(B, T, cfg.hidden_size, device="meta")
    rot = mq.Qwen4MoeTextRotaryEmbedding(cfg).to("mps")
    pos = torch.arange(T, device="mps").view(1, 1, -1).expand(3, B, -1)
    pe = rot(x[..., : cfg.hidden_size], pos)
    mk = dict(config=cfg, inputs_embeds=x[..., : cfg.hidden_size], attention_mask=am, cache=None)
    masks = {"indexed_attention": mq.create_compression_mask(**mk), "linear_attention": mq.create_recurrent_attention_mask(**mk)}
    kw = dict(position_embeddings=pe, attention_mask=masks["indexed_attention"], conv_mask=masks["linear_attention"])
    out, res = {}, {"bs": B, "seq": T}
    for mode in a.mode:
        if mode == "hybrid":
            hybridize(layers)
        for tag, layer in layers.items():
            if mode == a.mode[0]:
                wrap(layer, tag)
            with torch.no_grad():
                y = layer(x, **kw); torch.mps.synchronize()
                T_.clear(); t0 = time.perf_counter()
                for _ in range(a.iters):
                    y = layer(x, **kw)
                torch.mps.synchronize()
            tot = (time.perf_counter() - t0) / a.iters
            out[(mode, tag)] = y
            comp = {k.split(":", 1)[1]: v / a.iters for k, v in T_.items() if k.startswith(tag + ":")}
            comp["other (residual math)"] = tot - sum(comp.values())
            res[f"{mode}:{tag}"] = {"total_ms": tot * 1e3, **{k: v * 1e3 for k, v in comp.items()}}
            print(f"[{mode}] {tag:4} layer {tot * 1e3:7.1f} ms  " + "  ".join(f"{k} {v * 1e3:.1f}" for k, v in comp.items()), flush=True)
        # extrapolate to the 40-layer stack
        n_tok = B * T
        st = 30 * res[f"{mode}:gdn"]["total_ms"] + 10 * res[f"{mode}:attn"]["total_ms"]
        split = defaultdict(float)
        for tag, n in (("gdn", 30), ("attn", 10)):
            for k, v in res[f"{mode}:{tag}"].items():
                if k != "total_ms":
                    split[("gated deltanet" if tag == "gdn" else "attention") if k == "mixer" else k] += n * v
        res[f"{mode}:stack"] = {"ms": st, "tok_s_layers_only": n_tok / st * 1e3,
                                "split_pct": {k: round(100 * v / st, 1) for k, v in sorted(split.items(), key=lambda x: -x[1])}}
        print(f"[{mode}] 40-layer stack {st:.0f} ms for {n_tok} tokens = {n_tok / st * 1e3:.0f} tok/s (layers only); split %:",
              res[f"{mode}:stack"]["split_pct"], flush=True)
    if ("hybrid", "gdn") in out and ("torch", "gdn") in out:
        for tag in ("gdn", "attn"):
            ya, yb = out[("torch", tag)].float(), out[("hybrid", tag)].float()
            print(f"parity {tag}: relL2 hybrid vs torch {((yb - ya).norm() / ya.norm()).item():.2e}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
