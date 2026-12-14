"""Offline quality check across precisions. Run via ../bin/gpu-lock --try."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from paired import CFG, MODELS, HERE, PORT, available
from panel import cases, compare, valid_lookup, LOOKUP

SERVER = MODELS / "rt/llama-b13077/llama-b13077/llama-server"
URL = f"http://127.0.0.1:{PORT}"
OPTIONS = ["--offline", "--host", "127.0.0.1", "--port", str(PORT), "--ctx-size", "2048",
           "--threads", "1", "--threads-batch", "1", "--parallel", "1", "--no-warmup",
           "--override-tensor", "per_layer_token_embd.weight=CPU", "--reasoning", "off",
           "--load-mode", "mmap", "--lazy-mode", "on", "--no-repack", "--n-cpu-moe", "5",
           "--jinja", "--no-cache-prompt"]
SETTINGS = {"temperature": 0, "max_tokens": 128}


def check_original(path):
    source = MODELS / "Qwen4-35B-A3B"
    shards = set(json.loads((source / "model.safetensors.index.json").read_text())["weight_map"].values())
    if len(shards) != 33:
        raise RuntimeError("Unexpected original checkpoint index")
    for shard in shards:
        meta = source / ".cache/huggingface/download" / (shard + ".metadata")
        if not (source / shard).is_file() or meta.read_text().splitlines()[0] != CFG["revision"]:
            raise RuntimeError(f"Missing or mismatched shard {shard}")
    # Only the local conversion environment has the matching GGUF reader.
    verify = """
from collections import Counter
import sys
sys.path.insert(0, sys.argv[1])
import gguf
tensors = gguf.GGUFReader(sys.argv[2]).tensors
types = Counter(t.tensor_type.name for t in tensors)
if types != {"BF16": 558, "F32": 324}:
    raise ValueError(f"Unexpected original model types {types}")
"""
    subprocess.run([sys.executable, "-I", "-c", verify,
                    MODELS / "rt/llama-src/gguf-py", path], check=True)


def submit(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)["choices"][0]


def score(task, prompt, answer, request=submit):
    messages = [{"role": "user", "content": prompt}]
    body = dict(SETTINGS, messages=messages)
    if task == "tool":
        body["tools"] = [LOOKUP]
    choice = request(body)
    lookup = task == "tool" and valid_lookup(choice)
    if lookup:
        message = choice["message"]
        messages.extend([message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"],
                                   "content": answer}])
        choice = request(body)
    text = (choice["message"].get("content") or "").strip()
    ok = choice["finish_reason"] == "stop" and text == answer and (task != "tool" or lookup)
    return {"id": task, "ok": ok, "finish": choice["finish_reason"],
            **({} if ok else {"visible_excerpt": text[:128]})}


def run(role, tasks, record):
    available(start=True)
    path = MODELS / CFG["weights"][role]
    if role == "original":
        check_original(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    cmd = [str(SERVER), "-m", str(path), *OPTIONS]
    record.update(role=role, file=path.name, bytes=path.stat().st_size, rows=[])
    stop = threading.Event()
    errors = []
    proc = subprocess.Popen(cmd, env={k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")})

    def monitor():
        while not stop.wait(2):
            try:
                record["min_free_pct"] = min(record.get("min_free_pct", 100), available())
            except Exception as exc:
                errors.append(str(exc))
                proc.terminate()
                return

    watch = threading.Thread(target=monitor, daemon=True)
    watch.start()
    try:
        deadline = time.monotonic() + 180
        while proc.poll() is None and not errors and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(URL + "/health", timeout=3) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(1)
        else:
            raise RuntimeError(errors or "llama-server startup failed")
        owner = subprocess.check_output(["lsof", "-nP", "-t", f"-iTCP:{PORT}", "-sTCP:LISTEN"], text=True)
        if owner.strip() != str(proc.pid):
            raise RuntimeError("Unexpected server PID")
        for case in tasks:
            if errors or proc.poll() is not None:
                raise RuntimeError(errors or "Server stopped")
            row = score(*case)
            record["rows"].append(row)
            print(role, row["id"], row["ok"], flush=True)
        if errors:
            raise RuntimeError(errors)
        available()
    finally:
        stop.set()
        watch.join()
        if proc.poll() is None and not errors:
            proc.terminate()
        proc.wait(timeout=60)
        if errors:
            record["interrupted"] = errors


def frozen_controls(report, tasks):
    saved = json.loads((HERE.parent / "results/swift-solospec.json").read_text())["llama_quality"]
    for key in ("engine", "options", "settings", "revision", "swift_revision", "panel_sha256"):
        if report[key] != saved[key]:
            raise ValueError(f"Original test differs in {key}")
    scores = {}
    for run in saved["runs"]:
        if [row["id"] for row in run["rows"]] != [k for k, _, _ in tasks]:
            raise ValueError("Incomplete original test")
        scores[run["role"]] = {row["id"]: row["ok"] for row in run["rows"]}
    if "invalid" in saved or set(scores) != {"original", "stock", "updated", "swift"}:
        raise ValueError("Missing or invalid controls")
    report["control_time"] = saved["time"]
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare-adapters", action="store_true",
                        help="Repeat Swift and compare reasoning adapters with saved original scores")
    group.add_argument("--compare-mix", action="store_true", help="Repeat Swift and test the task mixture")
    args = parser.parse_args()
    if not (MODELS / "rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        raise SystemExit("Run via ../bin/gpu-lock --try")
    tasks = [(k, q + "\nYour whole response must be the exact requested value. No explanation, markup or work.", a)
             for k, q, a in cases(6) if k not in ("cold", "warm")]
    report = {"time": datetime.datetime.now().astimezone().isoformat(),
              "engine": "llama.cpp b13077", "options": OPTIONS, "settings": SETTINGS,
              "revision": CFG["revision"], "swift_revision": CFG["swift_revision"],
              "panel_sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(), "runs": []}
    controls = {}
    roles = ("original", "stock", "updated", "swift")
    if args.compare_adapters or args.compare_mix:
        controls = frozen_controls(report, tasks)
        roles = ("swift", "swift-Mix") if args.compare_mix else ("swift", "swift-A1", "swift-B1", "swift-B1-half")
    try:
        for role in roles:
            record = {}
            report["runs"].append(record)
            run(role, tasks, record)
            scores = {row["id"]: row["ok"] for row in record["rows"]}
            if args.compare_adapters or args.compare_mix:
                record["vs_saved"] = {name: compare(ref, scores) for name, ref in controls.items()}
                if role == "swift" and scores != controls["swift"]:
                    raise ValueError("Swift scores changed since the original test")
            elif role == "original":
                controls["original"] = scores
            else:
                record["vs_original"] = compare(controls["original"], scores)
            print(role, sum(scores.values()), "of", len(scores), flush=True)
            time.sleep(3)
    except BaseException as e:
        report["invalid"] = str(e) or type(e).__name__
        raise
    finally:
        with (HERE / "original-ledger.jsonl").open("a") as out:
            print(json.dumps(report), file=out)


if __name__ == "__main__":
    main()
