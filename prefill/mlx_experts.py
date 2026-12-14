"""Grouped int8 routed-expert MoE for MLX, bit-compatible with qwen4_loader.QuantExperts weights (ERN-636).

QuantExperts stores symmetric int8 per output row: w = q * s, q in [-127, 127].
MLX 8-bit affine stores w = u * scale + bias per group, u in [0, 255].
With u = q + 128, scale = s (repeated per group) and bias = -128 * s the dequantized weights are equal,
so one weight set serves both paths. The matmul is one mx.gather_qmm per projection (grouped NAX
kernel on M5) instead of a Python loop over up to 256 experts.
"""
import mlx.core as mx
import numpy as np

GROUP = 64


def pack_int8_rows(q_i8: np.ndarray, s_bf16_as_i16: np.ndarray):
    """q_i8: [E, R, C] int8; s: [E, R] bf16 bits as int16. Returns (w_packed uint32, scales, biases) in MLX format."""
    E, R, C = q_i8.shape
    u = (q_i8.astype(np.int16) + 128).astype(np.uint8)
    w = mx.array(np.ascontiguousarray(u).view(np.uint32).reshape(E, R, C // 4))
    s = mx.array(s_bf16_as_i16).view(mx.bfloat16)  # [E, R]
    scales = mx.broadcast_to(s[..., None], (E, R, C // GROUP))
    biases = scales * -128.0  # exact in bf16 (power-of-two multiply)
    return w, mx.contiguous(scales), mx.contiguous(biases)


class MLXQuantExperts:
    def __init__(self, gate_up, down):
        self.gu_w, self.gu_s, self.gu_b = gate_up
        self.dn_w, self.dn_s, self.dn_b = down

    def __call__(self, x, top_k_index, top_k_weights):
        """x: [T, H] bf16; top_k_index: [T, K] int; top_k_weights: [T, K]. Returns [T, H]."""
        T, K = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = mx.argsort(flat)
        rhs = flat[order]
        tok = order // K
        xs = x[tok][:, None, :]
        q = dict(transpose=True, group_size=GROUP, bits=8, sorted_indices=True)
        gu = mx.gather_qmm(xs, self.gu_w, self.gu_s, self.gu_b, rhs_indices=rhs, **q)
        gate, up = mx.split(gu, 2, axis=-1)
        h = (gate * mx.sigmoid(gate)) * up
        y = mx.gather_qmm(h, self.dn_w, self.dn_s, self.dn_b, rhs_indices=rhs, **q)[:, 0, :]
        y = y * top_k_weights.reshape(-1)[order].astype(y.dtype)[:, None]
        return mx.zeros_like(x).at[tok].add(y)
