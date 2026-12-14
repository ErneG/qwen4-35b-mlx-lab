"""ERN-649 runtime patches for batched decode (nothing on disk changes).

gdn():  route GatedDeltaNet decode (T == 1) and prefill to mx.fast.gated_delta_update (bit-identical state on the
        decode test in gdn_decode_bench.py; ~15% faster at B >= 128).
ple(lm): join the 128 8-bit PLE n-gram shards into one QuantizedEmbedding, so a lookup is one gather instead of a
        host sync plus one gather and one scatter per touched shard. Checks equality on random ids before it swaps.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5 import gated_delta as GD

_orig = GD.gated_delta_kernel


def _fast(q, k, v, g, beta, state, mask=None, *a, **kw):
    if g.ndim != 3:
        return _orig(q, k, v, g, beta, state, mask, *a, **kw)
    if mask is not None and mask.dtype != mx.bool_:
        mask = mask.astype(mx.bool_)
    out, st = mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=state, mask=mask)
    return out.astype(q.dtype), st


def gdn():
    GD.gated_delta_kernel = _fast


class JoinedEmbedding(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.emb = emb

    def __call__(self, indices):
        return self.emb(indices.astype(mx.uint32))


def ple(lm):
    for layer in lm.model.layers:
        if "ple" not in layer:
            continue
        ng = layer.ple.ple_embedding
        old = ng.ngram_embedding
        if not hasattr(old, "shards"):
            return f"skip: {type(old).__name__}"
        s0 = old.shards[0]
        if not isinstance(s0, nn.QuantizedEmbedding):
            return f"skip: shard type {type(s0).__name__}"
        rows = old.shard_offsets[-1]
        emb = nn.QuantizedEmbedding(1, old.dims, group_size=s0.group_size, bits=s0.bits)
        emb.weight = mx.concatenate([s.weight for s in old.shards])
        emb.scales = mx.concatenate([s.scales for s in old.shards])
        emb.biases = mx.concatenate([s.biases for s in old.shards])
        emb.num_embeddings = rows
        mx.eval(emb.parameters())
        new = JoinedEmbedding(emb)
        ids = mx.random.randint(0, rows, (64, 1, 16)).astype(mx.int64)
        ids = mx.concatenate([ids, mx.array([[[0] * 15 + [rows - 1]]], dtype=mx.int64)])
        same = bool(mx.array_equal(old(ids), new(ids)).item())
        if not same:
            return "skip: joined table differs"
        ng.ngram_embedding = new
        del old
        mx.clear_cache()
        return f"ok: {rows} rows, {emb.weight.nbytes / 1e9:.1f} GB weight"
    return "skip: no PLE layer"
