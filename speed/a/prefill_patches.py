"""Bounded prefill patches for the installed Qwen4 MLX path."""

import mlx.core as mx
import numpy as np
from mlx_vlm.models.qwen4_exp import language as lg
from mlx_vlm.models.qwen4_exp.qsa_kernel import scaled_dot_product_attention

_original_dispatch = lg.dispatch_qsa_attention
_original_embedding = lg.ShardedEmbedding.__call__


def masked_sdpa(queries, keys, values, block_indices, query_ends, *, cache, scale,
                block_size, causal, mask, mask_factory, allow_sparse_decode=False):
    """Use the same selected key set with the tiled attention kernel at 4K."""
    if causal and queries.shape[2] > 1 and keys.shape[2] <= 8192:
        return scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=scale,
            mask=mask_factory() if mask is None else mask,
        )
    return _original_dispatch(
        queries, keys, values, block_indices, query_ends, cache=cache,
        scale=scale, block_size=block_size, causal=causal, mask=mask,
        mask_factory=mask_factory, allow_sparse_decode=allow_sparse_decode,
    )


def grouped_embedding(self, indices):
    """Group the existing sharded lookup by shard with one stable sort."""
    if indices.ndim < 2 or indices.size < 256:
        return _original_embedding(self, indices)
    flat = np.array(indices.reshape(-1), copy=False)
    offsets = np.asarray(self.shard_offsets)
    if flat.min() < 0 or flat.max() >= offsets[-1]:
        raise IndexError("embedding index is outside the sharded vocabulary")
    unique, inverse = np.unique(flat, return_inverse=True)
    boundaries = np.searchsorted(unique, offsets)
    parts = []
    for shard, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if start < end:
            local = (unique[start:end] - offsets[shard]).astype(np.int32)
            parts.append(self.shards[shard](mx.array(local)))
    rows = mx.concatenate(parts, axis=0)
    return rows[mx.array(inverse.astype(np.int32))].reshape(*indices.shape, self.dims)



def configure(*, masked=False, ple=False):
    lg.dispatch_qsa_attention = masked_sdpa if masked else _original_dispatch
    lg.ShardedEmbedding.__call__ = grouped_embedding if ple else _original_embedding
