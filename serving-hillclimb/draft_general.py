"""Compare native tree cycles on longer, unseen tasks. Never execute generated text."""
import argparse
import json
from pathlib import Path
import re
import sys

from draft_trace import BASE, DRAFT_DIGEST, TARGET_DIGEST, SPLASH, digest, guard, native_run, selection
from swift_weights import require


def prompts():
    for q in (
        "Implement an immutable Python trie with add and longest_prefix methods and tests.",
        "Write a TypeScript generator that yields overlapping windows of size n. Test invalid n.",
        "Write a Go package to format decimal file sizes and test rounding at unit boundaries.",
        "Build a Rust iterator that yields the indices of local minima. Include tests.",
    ):
        yield "code", "none", q
    for q in (
        "Count the six-digit numbers with distinct digits divisible by 25. Explain the count.",
        "Two fair dice are rolled until their sum exceeds 8. Find the expected number of rolls and justify it.",
        "How many shortest grid paths from (0,0) to (9,7) avoid (4,3) and (5,4)? Show your work.",
        "A 40 by 30 floor is tiled with 2 by 3 tiles. Prove the minimum number of tiles and give a layout.",
    ):
        yield "reason", "high", q
    for topic in ("yearly rainfall", "weekly sales", "hourly temperature", "daily ridership"):
        yield "json", "none", (f"Create 12 synthetic observations of {topic} for Riga. Return only a JSON "
                               "array of objects with period, city, value, units and a short unique note.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    start = guard()
    fit = json.loads((args.fit / "fit.json").read_text())
    draft = args.fit.resolve() / "draft"
    require(fit["teacher"] == TARGET_DIGEST and fit["draft"] == DRAFT_DIGEST and
            digest(draft / "model.safetensors") == fit["merged"] and
            digest(draft / "config.json") == digest(BASE / "config.json"), "Unexpected draft")
    sys.path.insert(0, str(SPLASH))
    from dev.benchmarks.chat_prompts import encode, model_tokenizer
    from server.chat_templates import render_chat_template, template_options
    tok = model_tokenizer(selection())
    args.out.mkdir(parents=True)
    inputs = []
    for i, (kind, effort, text) in enumerate(prompts()):
        opts = template_options(reasoning_effort=effort, preserve_thinking=None,
                                tools=None, add_generation_prompt=True)
        rendered = render_chat_template(tok, [{"role": "user", "content": text}], {"tokenize": False, **opts})
        path = args.out / f"{i}.txt"
        path.write_text(" ".join(map(str, encode(tok, rendered))) + "\n")
        inputs.append((path, kind))
    report = dict(teacher=TARGET_DIGEST, runs=[])
    with args.report.open("x") as f:
        try:
            for leg, (folder, sha) in enumerate([(BASE,DRAFT_DIGEST),(draft,fit["merged"]),(BASE,DRAFT_DIGEST)]):
                out = args.out / str(leg)
                out.mkdir()
                cmd = [SPLASH / "build/engine-tests/decode-profile", SPLASH / "build/splash.metallib",
                       selection(folder,sha), "--widths", "1", "--attribute", "off", "--prompt-tokens", "1024",
                       "--prompt", ",".join(str(p) for p, _ in inputs), "--answer-tokens", "384",
                       "--sweep-out", out, "--cycles", "8", "--warmups", "off", "--verify-rows", "all"]
                native_run(cmd, out, start)
                raw = re.findall(r"^sweep (\d+) (\d+) (\d+) ([\d.]+) ([\d.]+)$",
                                 (out / "native.log").read_text(), re.M)
                require(len(raw) == len(inputs), "Missing request")
                rows = []
                for i, (order, n, cycles, wall, gpu) in enumerate(raw):
                    path, kind = inputs[i]
                    ids = out / f"{i}.tokens"
                    require(i == int(order) and ids.stat().st_size == 4*int(n) and
                            0 < int(cycles) <= int(n) <= 384, "Malformed native measurement")
                    rows.append(dict(kind=kind, prompt=digest(path), tokens=digest(ids), count=int(n),
                                     cycles=int(cycles), seconds=float(wall), gpu_s=float(gpu)))
                report["runs"].append(dict(draft=sha, rows=rows))
                print(leg, sum(r["cycles"] for r in rows), flush=True)
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
