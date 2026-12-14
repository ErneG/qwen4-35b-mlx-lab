"""Route mlx_vlm's GatedDeltaNet prefill to MLX's chunked NAX kernel (ERN-636).

mlx_vlm 0.8.4 (qwen3_5 / qwen4_exp) runs prefill through its own per-token Metal kernel
(`gated_delta_kernel`). MLX >= 0.32.3 ships `mx.fast.gated_delta_update`, a chunked kernel that uses
the M5 neural accelerators. Same inputs (q, k already normalized; g is the linear-space decay).
install() patches the symbol at runtime; nothing on disk changes. Decode (T == 1) keeps the old kernel.
"""
import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta as GD

_orig = GD.gated_delta_kernel


def fast_kernel(q, k, v, g, beta, state, mask=None, *a, **kw):
    if q.shape[1] == 1 or g.ndim != 3:
        return _orig(q, k, v, g, beta, state, mask, *a, **kw)
    if mask is not None and mask.dtype != mx.bool_:
        mask = mask.astype(mx.bool_)
    out, st = mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=state, mask=mask)
    return out.astype(q.dtype), st


def install():
    GD.gated_delta_kernel = fast_kernel


def uninstall():
    GD.gated_delta_kernel = _orig
