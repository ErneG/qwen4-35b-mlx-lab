"""Join two positions for Qwen4 routed experts only. Leave the router and reduction intact."""
from contextlib import contextmanager
from unittest.mock import patch


def grouped(batch, routes=8, experts=256):
    """Match the one-position GatherQMM dispatch threshold in MLX 0.32.5."""
    return batch * routes >= 4 * experts


def project_pair(switch, x, indices, *, original_batch=None):
    import mlx.core as mx
    from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

    # Group both positions by expert for cache reuse. A sorted input may
    # still need the vector path if only doubling the rows crosses B/E = 4.
    use_matrix = grouped(x.shape[0] if original_batch is None else original_batch)
    rows, selected, undo = _gather_sort(mx.expand_dims(x, (-2, -3)), indices)
    up = switch.up_proj(rows, selected, sorted_indices=use_matrix)
    gate = switch.gate_proj(rows, selected, sorted_indices=use_matrix)
    mixed = switch.activation(up, gate)
    down = switch.down_proj(mixed, selected, sorted_indices=use_matrix)
    return _scatter_unsort(down, undo, indices.shape).squeeze(-2)


@contextmanager
def paired_experts(lm):
    """Scope this patch to an isolated verification experiment."""
    import mlx.core as mx
    from mlx_vlm.models.switch_layers import SwitchGLU, QuantizedSwitchLinear

    selected = set()
    for layer in lm.model.layers:
        obj = layer.mlp.switch_mlp
        switch = getattr(obj, "switch", obj)  # On-demand reader restores tensors before each call.
        if type(switch) is not SwitchGLU or switch.num_experts != 256 or switch.training:
            continue
        ops = (switch.gate_proj, switch.up_proj, switch.down_proj)
        if all(type(op) is QuantizedSwitchLinear and (op.mode,op.bits,op.group_size)==("affine",8,64)
               for op in ops):
            selected.add(id(switch))

    original = SwitchGLU.__call__
    stats = {"eligible": len(selected), "calls": 0}
    def joined(switch,x,indices,*args,**kwargs):
        if (id(switch) not in selected or args or kwargs or x.ndim != 3 or x.shape[1:] != (2,2048)
                or x.dtype != mx.bfloat16 or indices.shape != (x.shape[0],2,8)
                or not 8 <= x.shape[0] <= 512):
            return original(switch,x,indices,*args,**kwargs)
        stats["calls"] += 1
        return project_pair(switch,x,indices)

    with patch.object(SwitchGLU,"__call__",joined):
        yield stats
