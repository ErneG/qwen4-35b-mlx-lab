"""Collect DFlash2 training data from the custom Q8 target. Keep all traces private."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from paired import CFG, HERE, MODELS, available
from swift_weights import require

LANE = HERE.parent / "speed/b"
SPLASH = LANE / "upstream-splash"
BASE = MODELS / CFG["draft"]
TARGET = MODELS / CFG["weights"]["updated"]
TARGET_DIGEST = "3d93b0fd7feba27c543064a0a880e0409b8aff480983646a83d0496408563a16"
DRAFT_DIGEST = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def selection(draft=BASE, expected=DRAFT_DIGEST):
    key = dict(target=str(TARGET), draft=str(draft), mmproj=None, language_only=True)
    name = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
    root = Path.home() / "Library/Application Support/Splash/models/.selections" / name
    files = json.loads((root / "model.json").read_text())["files"]
    for rel, src, sha in [(f"target/{TARGET.name}", TARGET, TARGET_DIGEST),
                          ("draft/model.safetensors", draft / "model.safetensors", expected)]:
        entry = files[rel]
        stat = src.stat()
        require((root / rel).samefile(src) and entry["digest"] == sha and
                entry["bytes"] == stat.st_size and entry["mtime_ns"] == stat.st_mtime_ns
                and entry["ctime_ns"] == stat.st_ctime_ns, f"Unexpected weights {rel}")
    return root


def guard(initial=None):
    lock = MODELS / "rt/gpu.lock"
    require(lock.read_text().startswith(f"pid {os.getppid()} "), "Run through gpu-lock --try")
    available(start=initial is None)
    therm = subprocess.check_output(["pmset", "-g", "therm"], text=True)
    swap = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    used = float(re.search(r"used =\s*([\d.]+)M", swap)[1])
    require("No thermal warning" in therm and "No performance warning" in therm, therm)
    if initial is not None:
        require(initial[0] == therm and used <= initial[1] + 512, "Thermal change or swap growth")
    return therm, used


def tasks():
    problems = [
        "group rows by key in stable order", "flatten nested lists", "compute a running median",
        "deduplicate file names ignoring case", "rotate a list left by k", "count adjacent word pairs",
        "check a rectangular grid for a winning diagonal", "parse a comma separated list of integers",
        "find duplicate pairs summing to k", "calculate a checksum of decimal digits",
        "merge date ranges", "interleave uneven arrays", "compute the edit distance of two words",
        "partition a list by predicate", "handle a circular queue", "sort release version numbers",
        "split paragraphs into lines of at most n characters", "transpose a ragged table",
        "evaluate postfix arithmetic", "generate all subsets of size k",
        "compute a moving average", "match balanced parentheses", "schedule jobs with dependencies",
        "encode runs of characters", "count inversions", "implement a sparse dot product",
        "evaluate a polynomial", "map a tree to its level order traversal"]
    for i, subject in enumerate(problems):
        split = "train" if i < 20 else "dev" if i < 24 else "test"
        lang = ["Python", "TypeScript", "Go", "Rust"][i % 4]
        yield split, "code", "none", f"Write a {lang} function to {subject}. Include two tests. Code only."
        yield split, "reason", "high", (
            f"How many ways can {i+7} identical coins be split into {i%4+3} labeled jars "
            f"if each holds at least one coin and at most {i//3+4}? Explain and check your result."
            if i % 2 else f"Trace this Python and explain the final list.\na = list(range({i+9}))\n"
            f"for j in range(1,len(a)): a[j] = (a[j-1]*{i+2}+a[j]) % {i+11}\nprint(a)")
        yield split, "tool", "none", (
            f"Return only a JSON array with four example calls to a tool named format_code. "
            f"Each object has name and arguments. Arguments has language, file and purpose. "
            f"Use {lang}, files task{i}a through task{i}d. Describe four ways to {subject}.")


def native_run(cmd, out, start, *, trace=False):
    env = dict(os.environ)
    env.pop("SPLASH_SELECTOR_TRACE", None)
    if trace:
        env["SPLASH_SELECTOR_TRACE"] = "1"
    guard(start)
    with (out / "native.log").open("x") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            deadline = time.monotonic() + 480
            while proc.poll() is None:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    guard(start)
                    require(time.monotonic() < deadline, "Native run timed out")
            require(proc.returncode == 0, f"Check {out / 'native.log'}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
    guard(start)


def capture(out):
    start = guard()
    root = selection()
    sys.path.insert(0, str(SPLASH))
    from dev.benchmarks.chat_prompts import encode, model_tokenizer
    from server.chat_templates import render_chat_template, template_options
    tok = model_tokenizer(root)
    out.mkdir(parents=True, exist_ok=False)
    paths, rows = [], []
    for i, (split, kind, effort, text) in enumerate(tasks()):
        opts = template_options(reasoning_effort=effort, preserve_thinking=None,
                                tools=None, add_generation_prompt=True)
        rendered = render_chat_template(tok, [{"role": "user", "content": text}], {"tokenize": False, **opts})
        ids = encode(tok, rendered)
        require(0 < len(ids) <= 1024, "Prompt out of range")
        path = out / f"{i}.txt"
        path.write_text(" ".join(map(str, ids)) + "\n")
        rows.append(dict(split=split, kind=kind, effort=effort, sha=digest(path)))
        paths.append(str(path))
    require(len({r["sha"] for r in rows}) == len(rows), "Repeated prompt")
    cmd = [SPLASH / "build/engine-tests/decode-profile", SPLASH / "build/splash.metallib",
           root, "--widths", "1", "--attribute", "off", "--prompt-tokens", "1024",
           "--prompt", ",".join(paths), "--answer-tokens", "256", "--sweep-out", out,
           "--cycles", "8", "--warmups", "off", "--verify-rows", "all"]
    native_run(cmd, out, start, trace=True)
    for i, row in enumerate(rows):
        row["tokens_sha"] = digest(out / f"{i}.tokens")
    meta = dict(rows=rows, teacher=TARGET_DIGEST, draft=DRAFT_DIGEST, trace=digest(out / "selector.bin"))
    (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("Captured", len(rows), "prompts", meta["trace"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    capture(p.parse_args().out.resolve())
