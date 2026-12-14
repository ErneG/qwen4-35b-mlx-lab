"""Fetch only selected expert rows for full-model correctness checks on a busy host."""
import json
from math import prod
import struct

from block_state import require


def read_projection(directory, index, headers, name, shape, dtype):
    import numpy as np
    path = directory / index[name]
    if path not in headers:
        with path.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            headers[path] = size+8, json.loads(f.read(size))
    base, entries = headers[path]
    entry = entries[name]
    start, stop = entry["data_offsets"]
    encoding = {"BF16": "<u2", "U32": "<u4"}[dtype]
    require(tuple(entry["shape"]) == tuple(shape) and entry["dtype"] == dtype
            and stop-start == prod(shape)*np.dtype(encoding).itemsize, "Unexpected expert tensor")
    return np.memmap(path, dtype=encoding, mode="r", offset=base+start, shape=tuple(shape))


def install(lm, directory, count, host):
    """Use a private model. Preserve the router, all expert IDs and the original projection operations."""
    import numpy as np
    import mlx.core as mx
    from bench import guard as memory_check
    from draft_trace import guard
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    require(1 <= count <= len(lm.model.layers), "Bad mapped layer count")

    class Routed:
        def __init__(self, layer, switch):
            self.switch = switch
            self.fields = []
            for proj in ("gate_proj", "up_proj", "down_proj"):
                op = getattr(switch, proj)
                require((op.group_size,op.bits,op.mode) == (64,8,"affine") and "bias" not in op,
                        "Expected affine Q8 experts")
                for field in ("weight","scales","biases"):
                    name = f"language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.{field}"
                    raw = read_projection(directory, index, headers, name, op[field].shape,
                                          "U32" if field=="weight" else "BF16")
                    require(raw.shape[0] == 256, "Wrong expert count")
                    self.fields.append((op,field,raw))
                    del op[field]
            self.check_host = layer == count-1

        def __call__(self, x, indices):
            flat = np.asarray(indices).reshape(-1)
            rows, inverse = np.unique(flat, return_inverse=True)
            require(rows.size and rows[0] >= 0 and rows[-1] < 256, "Invalid expert route")
            local = mx.array(inverse.astype(np.int32)).reshape(indices.shape).astype(indices.dtype)
            try:
                for op,field,raw in self.fields:
                    values = mx.array(raw[rows])
                    op[field] = values if field=="weight" else values.view(mx.bfloat16)
                out = self.switch(x,local)
                mx.eval(out)
            finally:
                for op,field,_ in self.fields:
                    op.pop(field,None)
            if self.check_host:
                guard(host)
                memory_check()
            return out

    for layer, block in enumerate(lm.model.layers[:count]):
        block.mlp.switch_mlp = Routed(layer,block.mlp.switch_mlp)
    mx.clear_cache()
