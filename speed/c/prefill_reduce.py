"""Fuse the inverse expert permutation and weighted sum on full text prefill."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import sys
from unittest.mock import patch

from batch_verify import SHA, fingerprint, guard, load_model, require
from prefill_fast import CHUNKS, check_run, measure
from prefill_grouped import digest
from prefill_join_chunks import PROMPT

MODES = ("control", "reduce")
LAYERS = 40
# Each lane processes four adjacent output channels. Keep the product rounding
# separate from accumulation, as in the unfused multiply and column sum.
SOURCE = r"""
    const uint t = thread_position_in_grid.y;
    const uint col = 4 * thread_position_in_grid.x;
    bfloat sums[Parts][4] = {};
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 8; ++r) {
        const uint route = 8 * t + r;
        const uint base = uint(undo[route]) * 2048 + col;
        const float scale = float(scores[route]);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 4; ++c) {
            bfloat term = bfloat(float(down[base + c]) * scale);
            sums[r % Parts][c] = bfloat(float(sums[r % Parts][c]) + float(term));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 4; ++c) {
        bfloat total = sums[0][c];
        for (uint j = 1; j < Parts; ++j)
            total = bfloat(float(total) + float(sums[j][c]));
        output[t*2048 + col + c] = total;
    }
"""


def make_reduce(mx):
    kernel = mx.fast.metal_kernel(name="prefill_weighted_unsort", input_names=["down","undo","scores"],
                                  output_names=["output"], source=SOURCE)

    def reduce(down, undo, scores, parts):
        n = scores.shape[1]
        require(parts in (1,2,4) and scores.shape == (1,n,8) and scores.dtype == mx.bfloat16
                and down.shape == (8*n,1,2048) and down.dtype == scores.dtype
                and undo.shape == (8*n,) and undo.dtype == mx.uint32, "Unexpected reduction layout")
        return kernel(inputs=[down,undo,scores], template=[("Parts",parts)], grid=(512,n,1),
                      threadgroup=(128,1,1), output_shapes=[(1,n,2048)], output_dtypes=[down.dtype])[0]
    return reduce


def calibrate(mx, reduce):
    """Match the installed column reduction order on independent synthetic data."""
    mx.random.seed(123)
    order = {}
    for n in sorted(set(CHUNKS[:-1])):
        down = mx.random.normal((8*n,1,2048)).astype(mx.bfloat16)
        undo = mx.argsort(mx.random.normal((8*n,)))
        scores = mx.softmax(mx.random.normal((1,n,8)).astype(mx.bfloat16), axis=-1, precise=True)
        reference = (down[undo].reshape(1,n,8,2048)*scores[...,None]).sum(axis=-2)
        expected = digest(reference)
        for parts in (1,2,4):
            if digest(reduce(down, undo, scores, parts)) == expected:
                order[str(n)] = parts
                break
        require(str(n) in order, f"Unknown MLX reduction order at {n} tokens")
    return order


def fused_block(mx, gather, reduce, parts, block, x):
    switch = block.switch_mlp
    weights = mx.softmax(block.gate(x), axis=-1, precise=True)
    ids = mx.stop_gradient(mx.argpartition(weights, kth=-8, axis=-1)[...,-8:])
    scores = mx.take_along_axis(weights, ids, axis=-1)
    if block.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    rows, routes, undo = gather(mx.expand_dims(x, (-2,-3)), ids)
    up = switch.up_proj(rows, routes, sorted_indices=True)
    gate = switch.gate_proj(rows, routes, sorted_indices=True)
    down = switch.down_proj(switch.activation(up,gate), routes, sorted_indices=True)
    routed = reduce(down, undo, scores, parts)
    shared = block.shared_expert(x)
    return routed + block._shared_expert_scale(x) * shared


@contextmanager
def install(lm, mx, reduce, order, calls):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
    from mlx_vlm.models.switch_layers import SwitchGLU, _gather_sort
    blocks = [layer.mlp for layer in lm.model.layers]
    require(len(blocks) == LAYERS and all(type(b) is Qwen4ExpSparseMoeBlock and not b.training
            and type(b.switch_mlp) is SwitchGLU and b.top_k == 8
            and b.num_experts == b.switch_mlp.num_experts == 256 for b in blocks),
            "Unsupported expert layers")
    original = Qwen4ExpSparseMoeBlock.__call__

    def run(block, x):
        if x.shape[1] == 1:
            return original(block,x)
        n = x.shape[1]
        require(x.shape == (1,n,2048) and n in CHUNKS[:-1] and block is blocks[len(calls)%LAYERS],
                "Unexpected prefill order")
        y = fused_block(mx, _gather_sort, reduce, order[str(n)], block, x)
        calls.append(n)
        return y

    with patch.object(Qwen4ExpSparseMoeBlock,"__call__",run):
        yield


def reference(stock):
    name = "expo-prefill-fast-stock.json" if stock else "expo-prefill-fast.json"
    saved = json.loads((Path(__file__).resolve().parents[2]/"results"/name).read_text())
    model = saved["identity"]
    require("invalid" not in saved and saved["inputs"] == PROMPT and tuple(saved["chunks"]) == CHUNKS
            and saved["runs"][0]["mode"] == "control" and (model["adapter"] is None if stock else
            model["sha256"] == SHA and model["modules"] == 170), "Wrong saved control")
    return model, saved["runs"][0]


def check(row, ref):
    check_run(row, ref)
    require(row["mode"] in MODES and row["prefix_layers"] == 0
            and row["calls"] == ([n for n in CHUNKS[:-1] for _ in range(LAYERS)]
                                 if row["mode"]=="reduce" else [])
            and math.isfinite(row["peak_gib"]) and row["peak_gib"] > 0, "Incorrect measured work")


def order(i, reverse):
    return MODES[::-1] if bool(max(0,i)%2) != reverse else MODES


def summarize(data):
    pairs, runs, warmup = data["pairs"], data["runs"], data["warmup"]
    reverse = data.get("reverse",False)
    model, ref = reference(data["stock"])
    require("invalid" not in data and data["deploy"] is False and data["identity"] == model
            and data["inputs"] == PROMPT and tuple(data["chunks"]) == CHUNKS
            and set(data["order"]) == {str(n) for n in CHUNKS[:-1]}
            and all(parts in (1,2,4) for parts in data["order"].values())
            and type(reverse) is bool and pairs in (1,5) and [r["mode"] for r in runs] ==
            [m for i in range(pairs) for m in order(i,reverse)]
            and [r["mode"] for r in warmup] == (list(order(-1,reverse)) if pairs == 5 else []),
            "Incomplete comparison")
    for row in warmup+runs:
        check(row,ref)
    summary = dict(exact=True, correctness_only=pairs==1)
    if pairs == 5:
        times = {}
        for mode in MODES:
            times[mode] = [sum(r["chunks_s"]) for r in runs if r["mode"] == mode]
            median = statistics.median(times[mode])
            summary[mode] = dict(median_s=median, min_s=min(times[mode]), max_s=max(times[mode]),
                                 tokens_per_second=sum(CHUNKS)/median)
        summary["pair_speedups"] = [c/r for c,r in zip(times["control"], times["reduce"], strict=True)]
        summary["wins"] = sum(x > 1 for x in summary["pair_speedups"])
        summary["speedup"] = summary["control"]["median_s"]/summary["reduce"]["median_s"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--reverse", action="store_true", help="Run the candidate first in the first pair.")
    parser.add_argument("--pairs", type=int, choices=(1,5), default=1)
    args = parser.parse_args()
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    model, ref = reference(args.stock)
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import ROOT, guard as memory_check
    data = dict(scope="MLX fresh cache through final logits, excludes host checks and hashing",
                chunks=CHUNKS, stock=args.stock, pairs=args.pairs, reverse=args.reverse, warmup=[], runs=[], deploy=False)
    with args.out.open("x") as f:
        try:
            reduce = make_reduce(mx)
            data["order"] = calibrate(mx,reduce)
            print("reduction order",data["order"],flush=True)
            guard(host)
            memory_check()
            lm,tok,data["identity"] = load_model(args.stock)
            require(data["identity"] == model, "Wrong model")
            prompt = runpy.run_path(str(ROOT/"bench.py"))["long_prompt"]()
            tokens = tok.apply_chat_template([dict(role="user",content=prompt)],
                                             add_generation_prompt=True, tokenize=True,
                                             enable_thinking=False)
            if not isinstance(tokens,list):
                tokens = tokens["input_ids"]
            data["inputs"] = fingerprint(tokens)
            require(len(tokens) == sum(CHUNKS) and data["inputs"] == PROMPT, "Changed prompt")
            ids = mx.array([tokens])
            mx.eval(ids)
            for i in range(-int(args.pairs==5),args.pairs):
                for mode in order(i,args.reverse):
                    calls = []
                    if mode == "reduce":
                        with install(lm,mx,reduce,data["order"],calls):
                            row = measure(lm,ids,host,"control")
                    else:
                        row = measure(lm,ids,host,"control")
                    row.update(mode=mode,calls=calls)
                    data["warmup" if i < 0 else "runs"].append(row)
                    check(row,ref)
                    print(i,mode,len(calls),sum(row["chunks_s"]),flush=True)
            guard(host)
            memory_check()
            data["summary"] = summarize(data)
            print(data["summary"],flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__ == "__main__":
    main()
