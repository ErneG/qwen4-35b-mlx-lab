"""Paired Splash screen. Acquires ../bin/gpu-lock on a quiet Mac."""
import argparse
import contextlib
import datetime
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from panel import cases, compare, LOOKUP, valid_lookup

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "configs/paired.json").read_text())
MODELS = Path.home() / "models"
PORT = 8359


def api(port, body=None, *, timeout=180):
    url = f"http://127.0.0.1:{port}"
    if body is None:
        req = url + "/status"
    else:
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3 if body is None else timeout) as response:
        return json.load(response)


def available(start=False):
    for port in (8300, 8301):
        try:
            d = api(port)
        except urllib.error.URLError as e:
            if getattr(e.reason, "errno", None) == errno.ECONNREFUSED:
                continue
            raise
        if (d["active_requests"] or d["admission"]["waiting"] or d["weights"]["restoring"]
                or not d["weights"]["released"]):
            raise RuntimeError(f"Port {port} still in use or weights resident")
        if d["memory_pressure"] == "critical" or d["thermal_state"] != "nominal":
            raise RuntimeError(f"Port {port} reports {d['memory_pressure']} memory and {d['thermal_state']} thermal state")
    if "AC Power" not in subprocess.check_output(["pmset", "-g", "batt"], text=True):
        raise RuntimeError("AC power required")
    free = subprocess.check_output(["memory_pressure", "-Q"], text=True)
    pct = int(re.search(r"memory free percentage: (\d+)%", free)[1])
    if pct < (45 if start else 12):
        raise RuntimeError(f"Low memory ({pct}% free)")
    return pct


def monitor(stop, problems, proc, audit):
    while not stop.wait(2):
        try:
            audit["min_free_pct"] = min(audit.get("min_free_pct", 100), available())
            try:
                status = api(PORT)
            except urllib.error.URLError:
                continue
            if status["memory_pressure"] == "critical" or status["thermal_state"] != "nominal":
                raise RuntimeError("Critical memory pressure or thermal change")
            if status["memory_pressure"] != "normal":
                audit["pressure_seen"] = True
        except Exception as e:
            problems.append(str(e))
            if proc.poll() is None:
                proc.terminate()
            return


def target_id(role):
    experiment = CFG.get("experimental_drafts", {}).get(role)
    return experiment["target_id"] if experiment else CFG["target_ids"].get(role)


def check(status, role, *, verifier="all", vision_id=None):
    cache = status["identity"]["cache"]
    target = status["identity"]["kv"]["target_model_sha256"]
    if not target or target != (vision_id or target_id(role)):
        raise RuntimeError(f"Unexpected target identity for {role}: {target}")
    if status["memory_pressure"] == "critical" or status["thermal_state"] != "nominal":
        raise RuntimeError("Memory or thermal pressure during run")
    if verifier not in ("all", "auto") or status["verify_rows"] != verifier or status["active_requests"]:
        raise RuntimeError("Unexpected verifier or competing requests")
    return {"target": target, "engine": cache["build_id"], "kv": status["identity"]["kv"]["format"],
            "states": cache["cached_states"], "activations": cache["activations"]}


@contextlib.contextmanager
def serve(role, audit, *, exact_cache=False, ple=None, verifier="all", ram_only=False,
          draft_dir=None, request_timeout=150, vision=None):
    # macOS can take several seconds to reclaim memory after a server exits.
    deadline = time.monotonic() + 90
    while True:
        try:
            audit["start_free_pct"] = available(start=True)
            break
        except RuntimeError as exc:
            if time.monotonic() >= deadline or "Low memory" not in str(exc):
                raise
            time.sleep(2)
    experiment = CFG.get("experimental_drafts", {}).get(role)
    path = MODELS / CFG["weights"][experiment["role"] if experiment else role]
    if not path.exists():
        raise FileNotFoundError(path)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    if verifier not in ("all", "auto"):
        raise ValueError("Unknown draft verification policy")
    draft = MODELS / CFG["draft"] if draft_dir is None else draft_dir.resolve(strict=True)
    if experiment:
        if draft_dir is None:
            raise ValueError("Missing experimental draft")
        with (draft / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != experiment["sha256"]:
                raise ValueError("Unexpected experimental draft")
    elif draft != MODELS / CFG["draft"]:
        raise ValueError("Unregistered draft")
    cmd = ["splash", "serve", "--model", CFG["model"], "--model-dir", str(path),
           "--draft-model", str(draft), "--offline", "--language-only",
           "--weights", "original", "--max-memory", "56G", "--verify-rows", verifier, "--port", str(PORT),
           "--host", "127.0.0.1", "--request-timeout", str(request_timeout), "--shutdown-timeout", "15"]
    if vision is not None:
        cmd.remove("--language-only")
        cmd.extend(["--mmproj",str(vision.projector),"--max-request-size","128M"])
    if exact_cache:
        cmd.extend(["--cached-states", "exact"])
    if ram_only:
        cmd.extend(["--max-cache-disk", "0"])
    if ple is not None:
        if ple not in ("auto", "off"):
            raise ValueError("Unexpected embedding cache mode")
        cmd[cmd.index("--max-memory")+1] = "72G"
        cmd.extend(["--ple-memory", ple])
    audit["command"] = cmd
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPLASH_")}
    stop, problems = threading.Event(), []
    start = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, stdout=sys.stderr)
    watch = threading.Thread(target=monitor, args=(stop, problems, proc, audit), daemon=True)
    watch.start()
    try:
        while proc.poll() is None and time.monotonic() - start < 240 and not problems:
            try:
                status = api(PORT)
                if status["ready"]:
                    break
            except (urllib.error.URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError(problems or "Splash startup failed")
        if status["instance"]["pid"] != proc.pid:
            raise RuntimeError("Unexpected server PID")
        audit["startup_s"] = round(time.monotonic() - start, 3)
        audit["memory_start"] = status["memory_pressure"]
        if vision is None:
            audit["identity"] = check(status, role, verifier=verifier)
        else:
            audit["identity"] = check(status, role, verifier=verifier,
                                      vision_id=vision.verify(status,role,path,draft))
        if exact_cache and audit["identity"]["states"] != "exact":
            raise RuntimeError("Server did not enable exact state caching")
        yield problems
        audit["end_free_pct"] = available()
        if problems:
            raise RuntimeError(problems)
    finally:
        stop.set()
        watch.join()
        if proc.poll() is None:
            proc.terminate()  # Splash drains on SIGTERM. Never kill a shared server.
        proc.wait(timeout=180)


def one(task, prompt, answer, settings, request):
    messages = [{"role": "user", "content": prompt}]
    body = dict(settings, model=CFG["model"], messages=messages)
    tool = task == "tool" or task.startswith("tool/")
    if tool:
        body["tools"] = [LOOKUP]
    stats = []
    start = time.monotonic()
    for turn in range(2):
        data = request(body)
        choice, usage, timing = data["choices"][0], data["usage"], data["timings"]
        stats.append({"input": usage["prompt_tokens"], "output": usage["completion_tokens"],
                      "thinking": usage["completion_tokens_details"]["reasoning_tokens"],
                      "cached": usage["prompt_tokens_details"]["cached_tokens"],
                      "ttft_ms": data["metrics"]["request_latency"]["ttft_ms"],
                      "decode": timing["predicted_per_second"], "prefill": timing["prompt_per_second"],
                      "finish": choice["finish_reason"]})
        if not tool or turn or not valid_lookup(choice, task.partition("/")[2] or "main"):
            break
        msg = choice["message"]
        messages.extend([msg, {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"],
                               "content": answer}])
    text = (choice["message"].get("content") or "").strip()
    ok = choice["finish_reason"] == "stop" and text == answer and (not tool or turn == 1)
    row = {"id": task, "ok": ok, "wall_s": round(time.monotonic() - start, 5), "calls": stats}
    if not ok:
        row["visible_excerpt"] = text[:256]
    return row


def measure(role, settings, tasks, record, *, run_case=one, exact_cache=False, verifier="all",
            draft_dir=None, before_request=None):
    record.update(role=role, settings=settings, rows=[])
    with serve(role, record, exact_cache=exact_cache, verifier=verifier, draft_dir=draft_dir) as problems:
        def request(body):
            if problems:
                raise RuntimeError(problems)
            if before_request:
                before_request()
            return api(PORT, body)

        request(dict(settings, max_tokens=16, model=CFG["model"],
                     messages=[{"role": "user", "content": "Reply only OK."}]))
        for case in tasks:
            row = run_case(*case, settings, request)
            record["rows"].append(row)
            print(role, row["id"], row["ok"], row["wall_s"], flush=True)
        status = api(PORT)
        if check(status, role, verifier=verifier) != record["identity"] or status["requests"]["submitted"] != 1 + sum(
                len(r["calls"]) for r in record["rows"]):
            raise RuntimeError("Unexpected server change or extra traffic")
        record["memory_end"] = status["memory_pressure"]
        record["peak_engine_bytes"] = status["memory_actual"]["peak_bytes"]
    record["summary"] = summarize(record["rows"])


def summarize(rows):
    calls = [c for r in rows for c in r["calls"]]
    rates = [c["decode"] for c in calls if c["decode"] > 0]
    by_id = {r["id"]: r["calls"][0] for r in rows}
    cold, warm = by_id["cold"], by_id["warm"]
    if len(rates) < 6 or cold["cached"] or warm["cached"] < 0.9 * cold["input"]:
        raise RuntimeError("Insufficient decode samples or invalid cache pair")
    return {"passed": sum(r["ok"] for r in rows), "tasks": len(rows),
            "seconds": round(sum(r["wall_s"] for r in rows), 3),
            "median_decode": statistics.median(rates), "thinking": sum(c["thinking"] for c in calls),
            "cold_tokens": cold["input"], "cold_prefill": cold["prefill"],
            "warm_ttft_ms": warm["ttft_ms"]}


def verdict(runs):
    a, b, c = runs
    if a["identity"] != c["identity"] or a["settings"] != c["settings"]:
        raise ValueError("Reference drift")
    for field in ("engine", "kv", "states", "activations"):
        if a["identity"][field] != b["identity"][field]:
            raise ValueError(f"Different {field}")
    if (a["role"] == b["role"]) != (a["identity"]["target"] == b["identity"]["target"]):
        raise ValueError("Wrong weights for comparison")
    scores = [{r["id"]: r["ok"] for r in run["rows"]} for run in runs]
    left, right = compare(scores[0], scores[1]), compare(scores[2], scores[1])
    drift = compare(scores[0], scores[2])
    shared = sorted(k for k in scores[0] if all(score[k] for score in scores))
    matched = [{"role": run["role"],
                "thinking": sum(call["thinking"] for row in run["rows"] if row["id"] in shared
                                for call in row["calls"])}
               for run in runs]
    warnings = []
    if any(run.get("pressure_seen") or run.get(key, "normal") != "normal"
           for run in runs for key in ("memory_start", "memory_end")):
        warnings.append("memory pressure, quality only")
    if drift["lost"] or drift["gained"]:
        warnings.append("unstable control")
    if left["lost"] or right["lost"]:
        warnings.append("lost tasks")
    if not all(scores[1].values()):
        warnings.append("unsolved tasks")
    limit = CFG["slowdown_limit"]
    for field in ("seconds", "median_decode", "cold_prefill", "warm_ttft_ms"):
        for ref in (a, c):
            base, trial = ref["summary"][field], b["summary"][field]
            if (trial > base * (1 + limit) if field in ("seconds", "warm_ttft_ms")
                    else trial < base * (1 - limit)):
                warnings.append(f"review {field}")
                break
    faster = all(b["summary"]["seconds"] < r["summary"]["seconds"] for r in (a, c))
    if "original" in (a["role"], b["role"]):
        warnings.append("BF16 quality reference only")
    return {"vs_first": left, "vs_last": right, "warnings": warnings,
            "shared_successes": shared, "shared_cost": matched,
            "repeat_candidate": faster and not warnings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=tuple(CFG["target_ids"]), default="stock")
    parser.add_argument("--candidate", choices=tuple(CFG["target_ids"]), default="updated")
    parser.add_argument("--effort", choices=("low", "high", "xhigh", "off"), default="high")
    parser.add_argument("--budget", type=int, help="Change only the thinking cap on the same weights")
    parser.add_argument("--wait-minutes", type=int, default=0, help="Wait for an idle Mac before taking the GPU lock")
    parser.add_argument("--harder", action="store_true", help="Add eight held-out reasoning tasks")
    parser.add_argument("--count", type=int, default=12, help="Number of math and Python tasks")
    args = parser.parse_args()
    if args.count < 6 or (args.reference == args.candidate) != (args.budget is not None):
        parser.error("Use at least six problems. Only use --budget on equal weights.")
    if args.budget is not None and not 0 < args.budget < CFG["settings"]["max_tokens"]:
        parser.error("Invalid budget")
    if args.wait_minutes < 0:
        parser.error("Wait time must be nonnegative")
    if not os.environ.get("PAIRED_UNDER_LOCK"):
        deadline = time.monotonic() + 60 * args.wait_minutes
        while True:
            try:
                available(start=True)
            except (RuntimeError, OSError) as exc:
                if time.monotonic() >= deadline:
                    with (HERE / "paired-ledger.jsonl").open("a") as out:
                        print(json.dumps({"time": datetime.datetime.now().astimezone().isoformat(),
                                          "skipped": str(exc), "args": vars(args)}), file=out)
                    sys.exit(f"Skipped before launch: {exc}")
                print(f"Waiting for idle host: {exc}", flush=True)
            else:
                code = subprocess.call([str(HERE.parent / "bin/gpu-lock"), "--try",
                                        sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                                       env=dict(os.environ, PAIRED_UNDER_LOCK="1"))
                if code != 75 or time.monotonic() >= deadline:
                    sys.exit(code)
            time.sleep(min(60, max(0, deadline - time.monotonic())))
    with (MODELS / "rt/gpu.lock").open() as lock:
        if not lock.read().startswith(f"pid {os.getppid()} "):
            sys.exit("Missing GPU lock")
        tasks = list(cases(args.count, args.harder))
        report = {"time": datetime.datetime.now().astimezone().isoformat(),
                  "panel_sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
                  "config": CFG, "args": vars(args), "runs": []}
        try:
            for i, role in enumerate((args.reference, args.candidate, args.reference)):
                settings = dict(CFG["settings"], reasoning_effort=args.effort)
                if i == 1 and args.budget:
                    settings["thinking_token_budget"] = args.budget
                record = {}
                report["runs"].append(record)
                measure(role, settings, tasks, record)
            report["verdict"] = verdict(report["runs"])
            print(report["verdict"])
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            with (HERE / "paired-ledger.jsonl").open("a") as out:
                print(json.dumps(report), file=out)


if __name__ == "__main__":
    main()
