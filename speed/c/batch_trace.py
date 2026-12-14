"""Locate the first changed activation for a two-position verification pass."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

from batch_verify import guard, load_model, prompts, require


def trace(lm, ids, host, width, mode, position=0):
    import mlx.core as mx
    from batch_verify import pipeline
    from mlx_vlm.models.qwen4_exp import language as model
    from mlx_vlm.models.qwen3_5 import language as base

    cache, first, _ = pipeline(lm, ids, host, False)
    if position and width == 1:
        mx.eval(lm(first, cache=cache, return_hidden=True).logits)
    column = min(position, width-1)
    guard(host)
    path = {}
    modules = {}
    for i, layer in enumerate(lm.model.layers[:5]):
        modules[id(layer.attn_hyper_connection)] = f"{i}.attention_mixer"
        modules[id(layer.mlp_hyper_connection)] = f"{i}.expert_mixer"
        modules[id(layer.mlp.gate)] = f"{i}.router"
        modules[id(layer.mlp.switch_mlp)] = f"{i}.experts"
        modules[id(layer.mlp.shared_expert)] = f"{i}.shared"
        modules[id(layer.mlp)] = f"{i}.moe"
        if layer.is_linear:
            gdn = layer.linear_attn
            for key in ("in_proj_qkv", "in_proj_z", "out_proj"):
                modules[id(getattr(gdn, key))] = f"{i}.{key}"
        else:
            modules[id(layer.self_attn)] = f"{i}.attention"
    observed = {}
    def record(name, value):
        observed.setdefault(name, []).append(value)

    def wrap(fn):
        def observe(obj, *args, **kwargs):
            result = fn(obj, *args, **kwargs)
            if id(obj) in modules:
                if modules[id(obj)].endswith(".experts"):
                    record(modules[id(obj)] + ".indices", args[1])
                values = result if isinstance(result, tuple) else (result,)
                for k, x in enumerate(values):
                    record(f"{modules[id(obj)]}.{k}", x)
            return result
        return observe
    original = base.gated_delta_update
    count = 0
    def capture(*args, **kwargs):
        nonlocal count
        if count == 0:
            from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta
            q,k,v,a,b,al,dt = args
            g,beta = _compute_g_beta(al,a,b,dt)
            path["g"] = g[:,column]
            path["beta"] = beta[:,column]
            st = kwargs["cache"][1]
            for idx in range(column):
                _, st = mx.fast.gated_delta_update(*(mx.contiguous(t[:,idx:idx+1]) for t in (q,k,v,g,beta)),
                                                   initial_state=st)
            path["before"] = st
            isolated, _ = mx.fast.gated_delta_update(
                *(mx.contiguous(t[:,column:column+1]) for t in (q,k,v,g,beta)), initial_state=st)
            path["isolated"] = isolated[:,0].astype(q.dtype)
        result = original(*args, **kwargs)
        if count == 0:
            path["local_error"] = path["isolated"] != result[0][:,column]
        if count < 4:
            for name, value in zip(("q", "k", "v", "a", "b", "out"), (*args[:5], result[0])):
                path[f"recurrence{count}.{name}"] = value[:,column]
        count += 1
        return result
    gdn = lm.model.layers[lm.model.ssm_idx].linear_attn
    with ExitStack() as stack:
        if width == 2 and mode in ("consistent", "full", "serial"):
            from consistent import arithmetic
            stack.enter_context(arithmetic(lm, len(ids), full=mode=="full", serial=mode=="serial"))
            from batch_verify import Delayed
            from mlx_vlm.speculative.cache_state import start_speculative_cache
            stack.enter_context(start_speculative_cache(cache, 2))
            if mode == "serial":
                original = base.gated_delta_update
            else:
                delayed = Delayed(mx,len(ids))
                delayed.begin()
                original = delayed.update
        if mode == "direct":
            stack.enter_context(patch.object(model, "_row_invariant_quantized_projection",
                                             lambda linear, x: linear(x)))
        if mode == "split":
            from batch_verify import split_projection
            stack.enter_context(patch.object(model, "_row_invariant_quantized_projection", split_projection))
        for cls in {model.Qwen4ExpGatedResidual, model.Qwen4ExpSparseMoeBlock, model.Qwen4ExpAttention,
                    type(gdn.in_proj_qkv), type(gdn.in_proj_a), type(lm.model.layers[0].mlp.gate),
                    type(lm.model.layers[0].mlp.switch_mlp), type(lm.model.layers[0].mlp.shared_expert)}:
            stack.enter_context(patch.object(cls, "__call__", wrap(cls.__call__)))
        stack.enter_context(patch.object(base, "gated_delta_update", capture))
        kwargs = {}
        if width == 2:
            kwargs["position_ids"] = cache[lm.model.fa_idx].offset[:,None] + mx.arange(2)[None,:]
        out = lm(mx.tile(first, (1,width)), cache=cache, return_hidden=True, **kwargs)
        for name, calls in observed.items():
            require(sum(x.shape[1] for x in calls) == width, f"Unexpected trace width for {name}")
            path[name] = mx.concatenate(calls, axis=1)[:,column] if len(calls)>1 else calls[0][:,column]
        path["logits"] = out.logits[:,column]
        mx.eval(path)
    guard(host)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--position", type=int, choices=[0,1], default=0)
    parser.add_argument("--mode", choices=["default","direct","split","consistent","full","serial"],
                        default="default", help="consistent and full use delayed Metal. serial uses MLX.")
    args = parser.parse_args()
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    lm, tok, identity = load_model(False)
    _, ids = prompts(tok, args.batch)
    ref, trial = [trace(lm, ids, host, w, args.mode, args.position) for w in (1, 2)]
    require(ref.keys() == trial.keys(), f"Different calls {ref.keys() ^ trial.keys()}")
    checks = {name:int(mx.sum(ref[name] != trial[name]).item()) for name in ref}
    local_errors = [int(p["local_error"].sum().item()) for p in (ref,trial)]
    print("isolated reference / trial differences", *local_errors)
    print(checks)
    with args.out.open("x") as f:
        json.dump(dict(identity=identity, batch=len(ids), mode=args.mode,
                       position=args.position, isolated_errors=local_errors, mismatches=checks), f, indent=2)
        print(file=f)


if __name__ == "__main__":
    main()
