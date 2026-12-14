"""Memory-constrained loader for Qwen4MoeForConditionalGeneration on Apple MPS.

Layout in memory:
  * routed experts: int8 + per-output-row scale on MPS (about 33 GB)
  * PLE n-gram tables (41 GB): never copied, mmapped from the safetensors files
  * everything else: bf16 on MPS
Install into heretic with install_into_heretic().
"""

import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

DEV = torch.device("mps")
CHUNK = 32
# Expert segments with at most this many tokens use torch._weight_int8pack_mm.
# Above it, dequantize + linear is faster (measured crossover between 8 and 12).
SMALL_M = int(os.environ.get("QWEN4_SMALL_M", "8"))


class QuantExperts(nn.Module):
    """Drop-in for Qwen4MoeTextExperts. int8 weights, scale applied after the matmul."""

    def __init__(self, config):
        super().__init__()
        from transformers.activations import ACT2FN

        self.num_experts = config.num_experts
        h = config.hidden_size
        i = config.moe_intermediate_size
        e = self.num_experts
        self.register_buffer("gate_up_q", torch.empty(e, 2 * i, h, dtype=torch.int8))
        self.register_buffer("gate_up_s", torch.empty(e, 2 * i, dtype=torch.bfloat16))
        self.register_buffer("down_q", torch.empty(e, h, i, dtype=torch.int8))
        self.register_buffer("down_s", torch.empty(e, h, dtype=torch.bfloat16))
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        n_tok, k = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        token_ids = order // k
        w = top_k_weights.reshape(-1)[order].to(hidden_states.dtype)
        xs = hidden_states[token_ids]
        ys = torch.empty_like(xs)
        start = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            seg = slice(start, start + cnt)
            start += cnt
            if cnt <= SMALL_M:
                # Decode: few tokens per expert. The int8 kernel reads the int8 weights
                # directly; measured 4-5x faster than dequantize + linear on M5 Max.
                gu = torch._weight_int8pack_mm(xs[seg], self.gate_up_q[e], self.gate_up_s[e])
                gate, up = gu.chunk(2, dim=-1)
                y = torch._weight_int8pack_mm(self.act_fn(gate) * up, self.down_q[e], self.down_s[e])
            else:
                gu = F.linear(xs[seg], self.gate_up_q[e].to(xs.dtype)) * self.gate_up_s[e]
                gate, up = gu.chunk(2, dim=-1)
                y = F.linear(self.act_fn(gate) * up, self.down_q[e].to(xs.dtype)) * self.down_s[e]
            ys[seg] = y * w[seg, None]
        out = torch.zeros_like(hidden_states)
        out.index_add_(0, token_ids, ys)
        return out


class MmapNGramTable(nn.Module):
    """Read-only lookup over the 128 PLE shards, concatenated on dim 0, served from mmap."""

    def __init__(self, maps, rows_per_shard, dim, total_rows):
        super().__init__()
        self.maps = maps
        self.rows = rows_per_shard
        self.dim = dim
        self.num_embeddings = total_rows
        self.weight = torch.empty(0)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().numpy()
        shard = flat // self.rows
        loc = flat % self.rows
        out = np.empty((flat.size, self.dim), dtype=np.int16)
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.maps[int(s)][loc[m]]
        t = torch.from_numpy(out).view(torch.bfloat16)
        return t.reshape(*ids.shape, self.dim)


def _header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def _quantize_into(src, q, s):
    """src: [E, R, C] bf16 cpu tensor. Symmetric int8 per (e, r) row."""
    for c0 in range(0, src.shape[0], CHUNK):
        x = src[c0 : c0 + CHUNK].to(DEV, torch.float32)
        scale = (x.abs().amax(dim=-1) / 127.0).clamp_min(1e-12)
        q[c0 : c0 + CHUNK] = torch.round(x / scale[..., None]).clamp_(-127, 127).to(torch.int8)
        s[c0 : c0 + CHUNK] = scale.to(torch.bfloat16)
        del x, scale
    torch.mps.synchronize()


def _patch_moe_block(mq):
    """Pass the shared expert a 3D input. heretic's module-IO hook reads inputs[0][:, -1, :]."""

    def forward(self, hidden_states):
        b, t, h = hidden_states.shape
        flat = hidden_states.reshape(-1, h)
        shared = self.shared_expert(hidden_states)
        _, routing_weights, selected = self.gate(flat)
        routed = self.experts(flat, selected, routing_weights).reshape(b, t, h)
        return routed + torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared

    mq.Qwen4MoeTextSparseMoeBlock.forward = forward


def load_qwen4(path, log=print):
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    path = str(path)
    t0 = time.time()
    _patch_moe_block(mq)
    config = AutoConfig.from_pretrained(path)
    config.name_or_path = path
    tc = config.text_config

    with torch.device("meta"):
        model = mq.Qwen4MoeForConditionalGeneration._from_config(
            config, attn_implementation="sdpa", dtype=torch.bfloat16
        )

    wm = json.load(open(Path(path) / "model.safetensors.index.json"))["weight_map"]

    ple_layers = {}
    for name, mod in model.named_modules():
        if isinstance(mod, mq.Qwen4MoeTextSparseMoeBlock):
            mod.experts = QuantExperts(tc)
        elif isinstance(mod, mq.Qwen4MoeTextNGramEmbedding):
            ple_layers[name] = mod

    shard_info = {}
    for name, mod in ple_layers.items():
        prefix = f"{name}.ngram_embedding.shard_"
        parts = []
        for i in range(tc.split_ngram_parts):
            key = f"{prefix}{i}.weight"
            fn = str(Path(path) / wm[key])
            hdr, base = _header(fn)
            meta = hdr[key]
            assert meta["dtype"] == "BF16" and len(meta["shape"]) == 2
            parts.append((fn, base + meta["data_offsets"][0], tuple(meta["shape"])))
        rows = parts[0][2][0]
        assert all(p[2] == parts[0][2] for p in parts)
        assert rows * len(parts) == mod.ngram_embedding.num_embeddings, "PLE row count mismatch"
        maps = [np.memmap(fn, dtype=np.int16, mode="r", offset=off, shape=shp) for fn, off, shp in parts]
        mod.ngram_embedding = MmapNGramTable(maps, rows, parts[0][2][1], rows * len(parts))
        shard_info[name] = len(parts)

    model.to_empty(device=DEV)
    model.model.language_model.rotary_emb = mq.Qwen4MoeTextRotaryEmbedding(tc).to(DEV)
    with torch.device(DEV):
        model.model.visual.rotary_emb = mq.Qwen4MoeVisionRotaryEmbedding(config.vision_config)

    targets = dict(model.named_parameters())
    targets.update(dict(model.named_buffers()))
    expert_q = {}
    for name in [n for n in targets if n.endswith(".mlp.experts.gate_up_q")]:
        base = name[: -len("gate_up_q")]
        expert_q[base + "gate_up_proj"] = (targets[base + "gate_up_q"], targets[base + "gate_up_s"])
        expert_q[base + "down_proj"] = (targets[base + "down_q"], targets[base + "down_s"])

    loaded = set()
    by_file = {}
    for k, fn in wm.items():
        by_file.setdefault(fn, []).append(k)
    for fn, keys in sorted(by_file.items()):
        with safe_open(str(Path(path) / fn), framework="pt", device="cpu") as f:
            for k in keys:
                if k.startswith("mtp.") or ".ngram_embedding.shard_" in k:
                    continue
                if k in expert_q:
                    _quantize_into(f.get_tensor(k), *expert_q[k])
                    loaded.add(k)
                    continue
                tgt = targets[k]
                tgt.data.copy_(f.get_tensor(k).to(DEV))
                loaded.add(k)
        log(f"  loaded {fn} ({time.time() - t0:.0f}s)")

    quant_names = {"gate_up_q", "gate_up_s", "down_q", "down_s"}
    missing = [
        k for k in model.state_dict() if k not in loaded and k.rsplit(".", 1)[-1] not in quant_names
    ]
    assert not missing, f"unloaded tensors: {missing[:5]} (+{len(missing)})"
    assert len(expert_q) == 2 * tc.num_hidden_layers

    for name, mod in ple_layers.items():
        emb = mod
        for b in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            setattr(emb, b, getattr(emb, b).cpu())
        _wrap_ple_forward(type(emb))

    model.eval()
    torch.mps.synchronize()
    log(f"model ready in {time.time() - t0:.0f}s")
    return model


_wrapped = False


def _wrap_ple_forward(cls):
    """Hash ids on CPU (int64 wraparound must match the reference) and return on MPS."""
    global _wrapped
    if _wrapped:
        return
    orig = cls.forward

    def fwd(self, input_ids, cache, **kwargs):
        return orig(self, input_ids.cpu(), cache, **kwargs).to(DEV)

    cls.forward = fwd
    _wrapped = True


def install_into_heretic():
    from transformers import AutoModelForImageTextToText

    def from_pretrained(cls, path, *args, **kwargs):
        return load_qwen4(path)

    AutoModelForImageTextToText.from_pretrained = classmethod(from_pretrained)

    from transformers import AutoProcessor, AutoTokenizer

    for auto in (AutoTokenizer, AutoProcessor):
        orig = auto.from_pretrained.__func__

        def wrapped(cls, *a, _orig=orig, **kw):
            kw.setdefault("trust_remote_code", True)
            return _orig(cls, *a, **kw)

        auto.from_pretrained = classmethod(wrapped)


def rss_gb():
    import subprocess

    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()
    return int(out) / 1024 / 1024
