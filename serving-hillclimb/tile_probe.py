"""Full-prompt expert tile test. Each prefill begins a cold native request."""
import argparse
import json
from pathlib import Path
import re
import sys

from draft_trace import SPLASH, TARGET_DIGEST, digest, guard, selection, native_run
from swift_weights import require
from work_bench import documents


def run(tile, root, inputs, out, start, tokenizer):
    out.mkdir()
    build = SPLASH / "build"
    command = [build / f"tile-probe/tile{tile}", build / "splash.metallib", root,
               "--widths", "1", "--attribute", "off", "--prompt-tokens", "6144",
               "--prompt", ",".join(str(p) for p, _, _ in inputs), "--answer-tokens", "64",
               "--sweep-out", out, "--cycles", "8", "--warmups", "off",
               "--verify-rows", "all", "--activations", "bf16"]
    native_run(command, out, start)
    output = (out / "native.log").read_text()
    dispatches = re.findall(r"^expert (\S+) (\d+) ([\d.]+)$", output, re.M)
    require(any(name.startswith(f"moe_expert_gguf_m{tile}_") and int(n) > 0
                for name, n, _ in dispatches), "Expected tile absent from dispatch profile")
    values = re.findall(r"^cold (\d+) (\d+) ([\d.]+) ([\d.]+)$", output, re.M)
    require(len(values) == len(inputs), "Missing cold prompt")
    rows = []
    import numpy as np
    for i, (path, count, expected) in enumerate(inputs):
        idx, n, wall, gpu = values[i]
        require(int(idx) == i and int(n) == count and float(gpu) > 0, "Invalid prefill sample")
        tokens = out / f"{i}.tokens"
        logits = out / f"{i}.logits"
        scores = np.fromfile(logits, dtype="<f4")
        ids = np.fromfile(tokens, dtype="<u4")
        require(len(scores) == 248320 and np.isfinite(scores).all() and 0 < len(ids) < 64,
                "Incomplete outputs")
        text = tokenizer.decode(ids.tolist(), skip_special_tokens=True).strip()
        rows.append(dict(input=count, prompt=digest(path), seconds=float(wall), gpu_s=float(gpu),
                         rate=count/float(wall), logits=digest(logits), tokens=digest(tokens),
                         correct=text == expected))
    print(tile, [(round(r["rate"]), r["correct"]) for r in rows], flush=True)
    return dict(tile=tile, rows=rows, dispatches=dispatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    start = guard()
    root = selection()
    sys.path.insert(0, str(SPLASH))
    from dev.benchmarks.chat_prompts import model_tokenizer, render
    tokenizer = model_tokenizer(root)
    args.out.mkdir(parents=True)
    inputs = []
    for i in range(3):
        doc, query, expected = next(documents(78121+i))
        ids = render(tokenizer, doc + "\n" + query)
        require(4096 < len(ids) <= 6144, "Need two full prefill chunks")
        path = args.out / f"{i}.txt"
        path.write_text(" ".join(map(str, ids)) + "\n")
        inputs.append((path, len(ids), expected))
    report = dict(teacher=TARGET_DIGEST, runs=[])
    with args.report.open("x") as f:
        try:
            for i, tile in enumerate([32, 64]*5):
                trial = run(tile, root, inputs, args.out / f"pass{i}", start, tokenizer)
                report["runs"].append(trial)
                control = report["runs"][0]
                for key in ("prompt", "tokens", "logits"):
                    require([r[key] for r in trial["rows"]] == [r[key] for r in control["rows"]],
                            f"Changed {key}")
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
