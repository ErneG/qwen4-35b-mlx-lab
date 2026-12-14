"""Replay one real layer without evaluating the rest of the checkpoint."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from batch_verify import fingerprint, guard, load_model, prompts, require
from block_state import make_verifier
from consistent import arithmetic


def probe(lm, ids, host, first, candidate=None):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import language as base
    from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta
    from bench import guard as memory_check, merge_rows

    model = lm.model
    require(model.ssm_idx == 0, "Expected a recurrent first layer")
    layer = model.layers[0]
    if first:
        # Only the length changes. Discard both the output and the scratch state.
        q = mx.zeros((1,first,16,128), dtype=mx.bfloat16)
        v = mx.zeros((1,first,32,128), dtype=mx.bfloat16)
        g = mx.ones((1,first,32), dtype=mx.float32)
        mx.eval(mx.fast.gated_delta_update(q, q, v, g, g.astype(q.dtype)))
    def run(tokens, cache):
        ids_in = mx.array(tokens)
        x = mx.tile(model.embed_tokens(ids_in), (1, 1, model.args.hc_count))
        if "ple" in layer:
            x = x + layer.ple(x, ids_in, cache, None)
        mixed, _, _ = layer.attn_hyper_connection(x)
        return layer.linear_attn(mixed, mask=None, cache=cache)

    caches = []
    for row in ids:
        cache = lm.make_cache()[0]
        mx.eval(run([row[:-2]], cache), cache.state)
        caches.append([cache])
        memory_check()
    cache, = merge_rows(caches)
    guard(host)
    captured = []
    def capture(q, k, v, a, b, al, dt, **kw):
        g, beta = _compute_g_beta(al, a, b, dt)
        captured.extend((q, k, v, g, beta, kw["cache"][1]))
        return v, kw["cache"][1]

    with arithmetic(lm, len(ids)), patch.object(base, "gated_delta_update", capture):
        run([row[-2:] for row in ids], cache)
    mx.eval(captured)
    state = captured.pop()
    kernel = make_verifier(mx)
    keep = mx.zeros((len(ids),), dtype=mx.int32)
    def trial(inputs):
        y, _ = kernel(inputs, inputs[1:], state, keep)
        st = state
        check = {}
        for i in range(2):
            single = [mx.contiguous(t[:,i:i+1]) for t in inputs]
            out, st = mx.fast.gated_delta_update(*single, initial_state=st)
            _, commit = kernel(inputs, inputs[1:], state, keep+i+1, flush=True)
            check[f"out_{i}"] = int((out[:,0].astype(y.dtype) != y[:,i]).sum().item())
            check[f"state_{i}"] = int((st != commit).sum().item())
            check[f"max_abs_{i}"] = float(mx.abs(st-commit).max().item())
        return check
    import numpy as np
    result = dict(prefill_state=hashlib.sha256(np.asarray(state)).hexdigest(),
                  first_length=first or len(ids[0])-2, mismatches=trial(captured))
    if candidate:
        from nax_decode import make_delayed
        kernel = make_delayed(mx)
        result["fused"] = trial(captured)
        require(not any(result["fused"].values()), "Fused verification differs")
        result["decode"] = candidate(mx, captured, state, host)
    memory_check()
    guard(host)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--decode", action="store_true", help="Time native, single and all-accepted verification")
    group.add_argument("--replay", type=Path, help="Replay recorded full-model acceptance lengths")
    parser.add_argument("--packed", action="store_true", help="Include the packed matrix variant in replay")
    group.add_argument("--first", type=int, choices=[1,8,9], help="Run a scratch call before prefill")
    args = parser.parse_args()
    require(not args.packed or args.replay, "Packed variant needs an acceptance trace")
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use a clean MLX configuration")
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    data = {}
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(False)
            mx.set_cache_limit(128*1024**2)
            guard(host)
            memory_check()
            _, ids = prompts(tok, 8)
            candidate = None
            if args.replay:
                from functools import partial
                from consistency_audit import audit, read
                from nax_decode import check_decode
                record = json.loads(args.replay.read_text())
                require(record["identity"] == data["identity"] and
                        record["batch"] in (8,32) and record["steps"] == 16, "Wrong replay control")
                baseline = read("consistent-03" if record["batch"] == 32 else "batch-05")
                report = audit(record,baseline)
                require(report["exact"] and report["candidate"] == "nax", "Inexact verification")
                run = record["runs"][1]
                require("lengths_by_round" in run, "Missing acceptance trace")
                data["schedule"] = run["retained"]
                data["packed"] = args.packed
                candidate = partial(check_decode, schedule=run["lengths_by_round"], test_packed=args.packed)
            elif args.decode:
                from nax_decode import check_decode
                candidate = check_decode
            data.update(inputs=fingerprint(ids), **probe(lm, ids, host, args.first, candidate),
                        peak_gib=mx.get_peak_memory()/1024**3)
            if candidate:
                from consistency_audit import read
                normal = read("recurrent-natural")
                require(all(data[key] == normal[key] for key in
                            ("identity", "inputs", "prefill_state", "first_length")),
                        "Layer reference changed")
            print(data, flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
