#!/usr/bin/env python3
"""Profile Splash verification and check logits on the same token prefixes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

from bench_splash import HERE, MODELS, append_measurement, check_resources, prompts, snapshot

UPSTREAM = HERE / "upstream-splash"
RUNS = HERE / "runs"
VOCABULARY = 248_320
os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")


def model_root():
    selection = {
        "target": str(MODELS / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"),
        "draft": str(MODELS / "Qwen4-35B-A3B-Dflash2"),
        "mmproj": None,
        "language_only": True,
    }
    digest = hashlib.sha256(json.dumps(selection, separators=(",", ":")).encode())
    return Path.home() / "Library/Application Support/Splash/models/.selections" / digest.hexdigest()


def thinking_tokenizer():
    sys.path.insert(0, str(UPSTREAM))
    from dev.benchmarks.chat_prompts import encode, model_tokenizer
    from server.chat_templates import render_chat_template, template_options

    tokenizer = model_tokenizer(model_root())
    options = template_options(reasoning_effort="high", preserve_thinking=None,
                               tools=None, add_generation_prompt=True)

    def thinking_ids(text):
        rendered = render_chat_template(tokenizer, [{"role": "user", "content": text}],
                                        {"tokenize": False, **options})
        if not rendered.rstrip().endswith("<think>"):
            raise RuntimeError("The chat template did not open a thinking block")
        return encode(tokenizer, rendered)

    return tokenizer, thinking_ids


def write_prompt(path, ids):
    path.write_text(" ".join(map(str, ids)) + "\n")


def prepare():
    from datasets import load_dataset

    _, thinking_ids = thinking_tokenizer()

    dataset = load_dataset("mlabonne/harmless_alpaca", split="test")
    indices = sorted(random.Random(656).sample(range(len(dataset)), 100))
    out = RUNS / "prompts"
    out.mkdir(exist_ok=True)
    for i, index in enumerate(indices):
        write_prompt(out / f"alpaca-{i:03}.txt", thinking_ids(dataset[index]["text"]))
    write_prompt(out / "profile.txt", thinking_ids(prompts()["reason-03"]))
    (out / "alpaca-indices.json").write_text(json.dumps(indices) + "\n")


def prepare_sweep():
    _, thinking_ids = thinking_tokenizer()
    out = RUNS / "speed-prompts"
    out.mkdir(exist_ok=True)
    for name, prompt in prompts().items():
        write_prompt(out / f"{name}.txt", thinking_ids(prompt))


def run(name, flags, mode):
    if not os.environ.get("LANE_B_LOCKED"):
        raise RuntimeError("Run under gpu-lock with LANE_B_LOCKED=1")
    start = snapshot()
    check_resources(start)
    out = RUNS / name
    out.mkdir(exist_ok=False)
    if mode == "parity":
        paths = sorted((RUNS / "prompts").glob("alpaca-*.txt"))
        if len(paths) != 100:
            raise RuntimeError("Expected 100 saved prompt files")
        kwargs = ["--prompt", ",".join(map(str, paths)), "--answer-tokens", "128",
                  "--parity-out", str(out), "--warmups", "on", "--warmup-widths", "1"]
    elif mode == "sweep":
        paths = sorted((RUNS / "speed-prompts").glob("*.txt"))
        if len(paths) < 6:
            raise RuntimeError("Run prepare-sweep to create the thinking-on prompts")
        route_trace = "--route-trace" in flags
        if route_trace:
            paths = [path for path in paths if path.stem.startswith("reason-")][:6]
        kwargs = ["--prompt", ",".join(map(str, paths)), "--answer-tokens", "128" if route_trace else "512",
                  "--sweep-out", str(out), "--cycles", "8", "--warmups", "off"]
        (out / "prompt-names.json").write_text(json.dumps([path.stem for path in paths]))
    else:
        kwargs = ["--prompt", str(RUNS / "prompts/profile.txt"), "--answer-tokens", "512",
                  "--cycles", "48", "--warmups", "off"]
    command = [UPSTREAM / "build/engine-tests/decode-profile",
               UPSTREAM / "build/splash.metallib", model_root(),
               "--widths", "1", "--attribute", "off", "--prompt-tokens",
               "6144" if mode == "sweep" else "1024",
               *kwargs, *flags]
    with (out / "native.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 550
            while process.poll() is None:
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    check_resources(snapshot())
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Native run exceeded its time limit")
            if process.returncode:
                raise RuntimeError(f"Native run failed. See {out / 'native.log'}")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
    end = snapshot()
    check_resources(end)
    if start["thermal"] != end["thermal"]:
        raise RuntimeError("Thermal status changed")
    (out / "system.json").write_text(json.dumps(
        {"start": start, "end": end, "command": list(map(str, command))}, indent=2))
    if mode == "sweep":
        record_sweep(name, paths, flags)
    elif mode == "profile":
        record_profile(name)


def record_sweep(name, paths, flags):
    out = RUNS / name
    log = (out / "native.log").read_text()
    raw = re.findall(r"^sweep (\d+) (\d+) (\d+) ([\d.]+) ([\d.]+)$", log, re.M)
    if len(raw) != len(paths):
        raise RuntimeError(f"Expected {len(paths)} successful prompts, got {len(raw)}")
    rows = {}
    for index, (order, tokens, cycles, wall, gpu) in enumerate(raw):
        tokens, cycles = int(tokens), int(cycles)
        if index != int(order) or (out / f"{index}.tokens").stat().st_size != tokens * 4 or tokens > 512:
            raise RuntimeError(f"Wrong order or token count for prompt {index}")
        rows[paths[index].stem] = {"tokens": tokens, "cycles": cycles, "wall_s": float(wall),
                                  "gpu_s": float(gpu), "tok_s": tokens / float(wall),
                                  "tok_cycle": tokens / cycles}
    (out / "result.json").write_text(json.dumps(rows, indent=2) + "\n")
    if "--route-trace" in flags:
        return
    control = name.startswith("radical-stock")
    for field, metric, unit in (("tok_s", "native thinking decode", "tok/s"),
                                ("tok_cycle", "tokens per cycle", "tok/cycle")):
        samples = [row[field] for row in rows.values()]
        append_measurement(name, metric, samples, unit, control, None, str(out.name))
        print(f"{name} {metric} {statistics.median(samples):.3f} "
              f"[{min(samples):.3f}, {max(samples):.3f}], n={len(samples)}", flush=True)


def record_profile(name):
    log = (RUNS / name / "native.log").read_text()
    times = re.search(r"^B1 [^:\n]+: fused gpu ms in order:([^\n]+)", log, re.M)
    if not times:
        raise RuntimeError(f"No timed cycle data for {name}")
    values = [float(x) for x in times[1].split()]
    control = name.startswith("native-all")
    append_measurement(name, "fused GPU cycle", values, "ms", control, None, name)
    for line in log.splitlines():
        if "median fused" in line or "routed experts:" in line:
            print(name, line, flush=True)


def track_logits(path):
    import numpy as np

    records = np.memmap(path, mode="r", dtype=[
        ("position", "<u4"), ("logits", "<f4", (VOCABULARY,)),
    ])
    return {int(record["position"]): record["logits"] for record in records}


def score(reference, candidate):
    import numpy as np
    from scipy.special import logsumexp

    def logs(vector, ids):
        vector = vector.astype(np.float64)
        normalizer = logsumexp(vector)
        head = vector[ids] - normalizer
        vector[ids] = -np.inf
        tail = logsumexp(vector) - normalizer
        return np.append(head, tail)

    top = np.argpartition(reference, -64)[-64:]
    p = logs(reference, top)
    q = logs(candidate, top)
    return max(0.0, float(np.sum(np.exp(p) * (p - q))))


def compare(reference, candidate, mode=None):
    import numpy as np

    values = []
    greedy = []
    rows = 0
    for i in range(100):
        reference_ids, candidate_ids = [
            np.fromfile(RUNS / tag / f"{i}.tokens", dtype="<u4")
            for tag in (reference, candidate)
        ]
        if min(len(reference_ids), len(candidate_ids)) != 128:
            raise RuntimeError(f"Prompt {i} did not return 128 token IDs on each side")
        greedy.append(int(np.array_equal(reference_ids, candidate_ids)))
        suffix = "forced" if mode == "forced" else "logits"
        a, b = [track_logits(RUNS / tag / f"{i}.{suffix}") for tag in (reference, candidate)]
        per_prompt = []
        for position, logits in a.items():
            if position in b and (mode == "forced" or np.array_equal(reference_ids[:position], candidate_ids[:position])):
                per_prompt.append(score(logits, b[position]))
        if not per_prompt:
            raise RuntimeError(f"No common logit context for prompt {i}")
        values.append(statistics.mean(per_prompt))
        rows += len(per_prompt)
    result = {"reference": reference, "candidate": candidate, "matched": sum(greedy),
              "n": len(greedy), "mean_kl": statistics.mean(values), "rows": rows}
    print(json.dumps(result), flush=True)
    (RUNS / candidate / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    append_measurement(candidate, "greedy match at 128", greedy, "fraction",
                       reference, result, "100 local harmless_alpaca test prompts",
                       value=statistics.mean(greedy))
    append_measurement(candidate, "KL on stock top 64 plus other mass", values, "nats",
                       reference, result, f"same token prefixes, {rows} positions",
                       value=result["mean_kl"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "prepare-sweep", "profile", "parity", "sweep",
                                         "compare", "record-profile"])
    parser.add_argument("rest", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "prepare-sweep":
        prepare_sweep()
    elif args.mode == "record-profile":
        record_profile(*args.rest)
    elif args.mode == "compare":
        compare(*args.rest)
    else:
        run(args.rest[0], args.rest[1:], args.mode)
