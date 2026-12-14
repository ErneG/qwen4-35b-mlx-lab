"""Read only the requested 8-bit PLE rows from the local checkpoint."""

import json
from pathlib import Path
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class MappedEmbedding(nn.Module):
    """Use the original per-group weights, scales and biases without pinning the table."""

    def __init__(self, path, prefix, source, weight_map):
        super().__init__()
        self.dims = source.dims
        self.offsets = np.asarray(source.shard_offsets)
        self.group_size = source.shards[0].group_size
        self.bits = source.shards[0].bits
        self.mode = source.shards[0].mode
        if (self.group_size, self.bits, self.mode) != (64, 8, "affine"):
            raise ValueError("Mapped embedding expects the Qwen4 affine 8-bit checkpoint")
        headers = {}
        mapped = []
        for shard in range(len(source.shards)):
            columns = []
            for field, storage, dtype in (("weight", "U32", "<u4"), ("scales", "BF16", "<u2"), ("biases", "BF16", "<u2")):
                key = f"{prefix}.{shard}.{field}"
                filename = Path(path) / weight_map[key]
                if filename not in headers:
                    with filename.open("rb") as file:
                        count = struct.unpack("<Q", file.read(8))[0]
                        headers[filename] = (count + 8, json.loads(file.read(count)))
                start, header = headers[filename]
                entry = header[key]
                if entry["dtype"] != storage:
                    raise ValueError(f"Unexpected checkpoint tensor type for {key}")
                columns.append(np.memmap(filename, dtype=dtype, mode="r",
                                         offset=start + entry["data_offsets"][0], shape=tuple(entry["shape"])))
            mapped.append(tuple(columns))
        self.mapped = tuple(mapped)

    def __call__(self, indices):
        if indices.size == 0:
            return mx.zeros((*indices.shape, self.dims), dtype=mx.bfloat16)
        flat = np.asarray(indices.reshape(-1))
        if flat.min() < 0 or flat.max() >= self.offsets[-1]:
            raise IndexError("embedding index is outside the sharded vocabulary")
        # Unique global rows are ordered by shard and then by disk offset.
        unique, inverse = np.unique(flat, return_inverse=True)
        starts = np.searchsorted(unique, self.offsets)
        arrays = []
        for shard, (first, last) in enumerate(zip(starts[:-1], starts[1:])):
            if first < last:
                rows = unique[first:last] - self.offsets[shard]
                arrays.append(tuple(column[rows] for column in self.mapped[shard]))
        weights, scales, biases = (mx.array(np.concatenate(column)) for column in zip(*arrays))
        lookup = mx.dequantize(weights, scales.view(mx.bfloat16), biases.view(mx.bfloat16),
                               group_size=self.group_size, bits=self.bits, mode=self.mode)
        return lookup[mx.array(inverse.astype(np.int32))].reshape(*indices.shape, self.dims)


def install(lm, model_path):
    weight_map = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    for layer_id, layer in enumerate(lm.model.layers):
        if "ple" not in layer:
            continue
        embedding = layer.ple.ple_embedding
        old = embedding.ngram_embedding
        prefix = f"language_model.model.layers.{layer_id}.ple.ple_embedding.ngram_embedding.shards"
        new = MappedEmbedding(model_path, prefix, old, weight_map)
        # Sample boundary rows within two shards without loading the complete table.
        sample = mx.array([[0, 17, old.shard_offsets[1] - 1, old.shard_offsets[1], old.shard_offsets[1] + 8]])
        if not mx.array_equal(old(sample), new(sample)).item():
            raise RuntimeError(f"Mapped rows differ in PLE layer {layer_id}")
        embedding.ngram_embedding = new
    mx.clear_cache()
