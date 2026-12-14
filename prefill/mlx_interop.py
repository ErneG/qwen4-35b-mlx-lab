"""torch (MPS) <-> MLX tensor transfer for prototypes (ERN-636).

There is no zero-copy path from a torch MPS tensor to MLX in Python today, so this copies through
unified-memory CPU buffers. bf16 goes through an int16 view because numpy has no bf16.
"""
import mlx.core as mx
import numpy as np
import torch

_T2M = {torch.bfloat16: (torch.int16, mx.bfloat16), torch.float16: (torch.float16, None),
        torch.float32: (torch.float32, None), torch.int8: (torch.int8, None), torch.int64: (torch.int64, None),
        torch.int32: (torch.int32, None), torch.uint8: (torch.uint8, None)}
_M2T = {mx.bfloat16: torch.bfloat16, mx.float16: torch.float16, mx.float32: torch.float32,
        mx.int32: torch.int32, mx.int64: torch.int64, mx.uint32: torch.int32}


def to_mx(t: torch.Tensor) -> mx.array:
    view, mxv = _T2M[t.dtype]
    a = mx.array(t.detach().contiguous().view(view).cpu().numpy())
    return a.view(mxv) if mxv is not None else a


def to_torch(a: mx.array, device="mps") -> torch.Tensor:
    dt = _M2T[a.dtype]
    if a.dtype == mx.bfloat16:
        t = torch.from_numpy(np.array(a.view(mx.int16), copy=False)).view(torch.bfloat16)
    else:
        t = torch.from_numpy(np.array(a, copy=False))
    return t.to(device)
