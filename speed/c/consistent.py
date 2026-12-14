"""Preserve one-position reduction shapes inside a private two-position MLX call."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch


def serial_delta(q, k, v, a, b, A_log, dt_bias, *, mask, use_kernel, cache):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update
    if mask is not None or not use_kernel or cache.history_capacity != 2 or q.shape[1] != 2:
        raise ValueError("Expected unmasked two-position transaction")
    outputs = []
    for i in (0, 1):
        x = [mx.contiguous(t[:,i:i+1]) for t in (q,k,v,a,b)]
        y, state = gated_delta_update(*x, A_log, dt_bias, cache=cache)
        outputs.append(y)
    return mx.concatenate(outputs, axis=1), state


@contextmanager
def arithmetic(lm, batch, *, full=False, serial=False):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as model
    from batch_verify import split_projection

    layers = lm.model.layers
    routed = {id(layer.mlp.gate) for layer in layers}
    conv = {id(layer.linear_attn.conv1d):layer.linear_attn for layer in layers if layer.is_linear}
    linear_type = type(layers[0].mlp.gate)
    original = linear_type.__call__
    attn = model.Qwen4ExpAttention.__call__
    conv_type = type(next(iter(conv.values())).conv1d)
    convolution = conv_type.__call__
    # The 8-row case crosses the vector/matrix dispatch boundary at width two.
    split_all = full or batch < 32

    def project(op, x):
        if x.ndim == 3 and x.shape[1] == 2 and (split_all or id(op) in routed):
            return split_projection(lambda row: original(op, row), x)
        return original(op, x)

    def decode_conv(op, x):
        layer = conv.get(id(op))
        if layer is None or x.shape[1] != layer.conv_kernel_size + 1:
            return convolution(op, x)
        return mx.concatenate([layer._causal_conv1d_decode(mx.contiguous(x[:, i:i+layer.conv_kernel_size]))
                               for i in (0,1)], axis=1)

    def attention(op, x, mask=None, cache=None, position_ids=None, **kw):
        if x.shape[1] != 2:
            return attn(op, x, mask=mask, cache=cache, position_ids=position_ids, **kw)
        # Rebuild the decode mask after the first KV append. The cache offset
        # supplies the absolute position, as it does on the greedy path.
        outputs = []
        for i in (0,1):
            row = mx.contiguous(x[:,i:i+1])
            current = model._create_qwen4_exp_attention_mask(row, cache)
            outputs.append(attn(op, row, mask=current, cache=cache, position_ids=None))
        return mx.concatenate(outputs, axis=1)

    with ExitStack() as stack:
        if full:
            # Keep both the base and the adapter products at one-position width.
            wrapper = layers[0].linear_attn.in_proj_qkv
            if hasattr(wrapper, "lora_a"):
                adapter_type = type(wrapper)
                apply_adapter = adapter_type.__call__
                def single_adapter(op, x):
                    return split_projection(lambda row: apply_adapter(op, row), x)
                stack.enter_context(patch.object(adapter_type, "__call__", single_adapter))
        if serial:
            from mlx_vlm.models.qwen3_5 import language as base
            stack.enter_context(patch.object(base, "gated_delta_update", serial_delta))
        stack.enter_context(patch.object(model, "_row_invariant_quantized_projection", split_projection))
        stack.enter_context(patch.object(linear_type, "__call__", project))
        stack.enter_context(patch.object(model.Qwen4ExpAttention, "__call__", attention))
        stack.enter_context(patch.object(conv_type, "__call__", decode_conv))
        yield
