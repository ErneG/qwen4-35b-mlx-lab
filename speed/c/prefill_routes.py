"""Join prefill expert work across independent prompts without changing routing math."""
from itertools import accumulate

from block_state import require
from expert_pair import grouped


def route_groups(lengths):
    require(lengths and min(lengths) >= 16, "Only full prefill prompts are supported")
    return [[i for i,n in enumerate(lengths) if grouped(n) == matrix] for matrix in (False,True)]


def routed_batch(switch, inputs, routes):
    import mlx.core as mx
    from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

    lengths = [x.shape[1] for x in inputs]
    out = [None]*len(lengths)
    for matrix, group in zip((False,True),route_groups(lengths)):
        if not group:
            continue
        x = mx.concatenate([inputs[i] for i in group], axis=1)
        ids = mx.concatenate([routes[i] for i in group], axis=1)
        values, selected, undo = _gather_sort(mx.expand_dims(x,(-2,-3)),ids)
        gate = switch.gate_proj(values,selected,sorted_indices=matrix)
        up = switch.up_proj(values,selected,sorted_indices=matrix)
        y = switch.down_proj(switch.activation(up,gate),selected,sorted_indices=matrix)
        joined = _scatter_unsort(y,undo,ids.shape).squeeze(-2)
        offsets = list(accumulate(lengths[i] for i in group))[:-1]
        parts = mx.split(joined,offsets,axis=1) if offsets else [joined]
        for i,part in zip(group,parts,strict=True):
            out[i] = part
    return out


def advance(rows,index,layer):
    """Keep the PLE, attention, cache and router computations local to each prompt."""
    import mlx.core as mx
    block = layer.mlp
    require(block.top_k == 8 and block.num_experts == 256 and not block.training,
            "Unexpected expert configuration")
    inputs, routes, weights, residuals = [], [], [], []
    for row in rows:
        mask = row.ssm if layer.is_linear else row.fa
        cache = row.cache[index]
        x = row.x
        if "ple" in layer:
            x = x + layer.ple(x,row.inputs,cache,mask)
        mixed, skip, scale = layer.attn_hyper_connection(x)
        if layer.is_linear:
            branch = layer.linear_attn(mixed,mask=mask,cache=cache)
        else:
            branch = layer.self_attn(mixed,mask=mask,cache=cache,position_ids=row.positions)
        x = skip + (branch[...,None,:]*scale[...,None]).reshape(skip.shape)
        x, skip, scale = layer.mlp_hyper_connection(x)
        gates = mx.softmax(block.gate(x),axis=-1,precise=True)
        ids = mx.argpartition(gates,kth=-8,axis=-1)[...,-8:]
        scores = mx.take_along_axis(gates,ids,axis=-1)
        if block.norm_topk_prob:
            scores = scores/scores.sum(axis=-1,keepdims=True)
        inputs.append(x)
        routes.append(ids)
        weights.append(scores)
        residuals.append((skip,scale))

    routed = routed_batch(block.switch_mlp,inputs,routes)
    for row,x,y,scores,(skip,scale) in zip(rows,inputs,routed,weights,residuals,strict=True):
        branch = (y*scores[...,None]).sum(axis=-2)
        branch = branch + block._shared_expert_scale(x)*block.shared_expert(x)
        row.x = skip + (branch[...,None,:]*scale[...,None]).reshape(skip.shape)
