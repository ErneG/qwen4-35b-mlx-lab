#!/usr/bin/env python3
"""Time a device copy and a read. Count the bytes a greedy step needs."""

import json
import os
import statistics
import subprocess
import time

from bench_splash import HERE, MODELS, append_measurement, check_resources, snapshot


def bandwidth():
    import mlx.core as mx

    size = 2 * 1024**3
    source = mx.random.uniform(low=-1, high=1, shape=(size // 2,), dtype=mx.float16)
    mx.eval(source)
    copy = subprocess.check_output([HERE / "runs/device-copy"], text=True)
    samples = {"device copy": [float(x) for x in copy.split()],
               "device read": []}
    for i in range(10):
        start = time.perf_counter()
        result = source.sum()
        mx.eval(result)
        if i:
            samples["device read"].append(size / (time.perf_counter() - start) / 1e9)
    for name, rates in samples.items():
        print(name, round(statistics.median(rates), 1), "GB/s", flush=True)
    return samples


def bytes_per_step():
    reader = MODELS / "rt/venv-gguf/bin/python"
    gguf = MODELS / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"
    read_sizes = """
import gguf, json, sys
print(json.dumps({t.name: t.n_bytes for t in gguf.GGUFReader(sys.argv[1]).tensors}))
"""
    weights = json.loads(subprocess.check_output([reader, "-c", read_sizes, gguf]))
    expert = sum(size for name, size in weights.items() if "_exps." in name)
    tables = ["per_layer_token_embd.weight", "token_embd.weight"]
    dense = sum(weights.values()) - expert - sum(weights[k] for k in tables)
    config = json.loads((MODELS / "Qwen4-35B-A3B/config.json").read_text())["text_config"]
    gdn = config["layer_types"].count("linear_attention")
    attn = len(config["layer_types"]) - gdn
    state = (
        gdn * config["linear_num_value_heads"] * config["linear_key_head_dim"]
        * config["linear_value_head_dim"] * 4
    )
    kv_per_cached_token = attn * config["num_key_value_heads"] * config["head_dim"] * 2
    return {"routed_total": expert, "routed_top_k": expert * config["num_experts_per_tok"]
            // config["num_experts"], "dense_with_head": dense, "gdn_fp32_read": state,
            "kv_int8_read_per_cached_token": kv_per_cached_token}


if __name__ == "__main__":
    if not os.environ.get("LANE_B_LOCKED"):
        raise RuntimeError("Run under gpu-lock with LANE_B_LOCKED=1")
    start = snapshot()
    check_resources(start)
    samples = bandwidth()
    end = snapshot()
    check_resources(end)
    if start["thermal"] != end["thermal"]:
        raise RuntimeError("Thermal status changed")
    sizes = bytes_per_step()
    print(sizes, flush=True)
    out = HERE / "runs/roofline-random.json"
    out.write_text(json.dumps({"start": start, "end": end, "samples": samples,
                               "byte_counts": sizes}, indent=2) + "\n")
    for name, values in samples.items():
        append_measurement("roofline", name, values, "GB/s", True, None, str(out.name))
