#!/usr/bin/env python3
"""Run one Splash setting on the fixed thinking-on prompt set."""

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from bench import PROMPTS, long_prompt, run_one
from evalset import make_problems

MODEL = "Qwen/Qwen4-35B-A3B"
MODELS = Path.home() / "models"
EXTRA = {"chat_template_kwargs": {"enable_thinking": True},
         "reasoning_effort": "high", "seed": 654}


def snapshot():
    commands = {
        "power": ["pmset", "-g", "batt"],
        "thermal": ["pmset", "-g", "therm"],
        "memory": ["memory_pressure", "-Q"],
        "swap": ["sysctl", "vm.swapusage"],
    }
    return {key: subprocess.check_output(cmd, text=True).strip()
            for key, cmd in commands.items()}


def check_resources(state):
    free = re.search(r"memory free percentage: (\d+)%", state["memory"])
    if "AC Power" not in state["power"] or not free or int(free[1]) < 12:
        raise RuntimeError(f"Power or memory outside test limits: {state}")


def prompts():
    return {**PROMPTS, "long4k": long_prompt(),
            **{f"reason-{i:02}": row["q"]
               for i, row in enumerate(make_problems(16, 656))}}


def append_measurement(name, metric, samples, unit, control, parity, notes, *, value=None):
    median = statistics.median(samples)
    row = {"lane": "b", "name": name, "metric": metric,
           "value": median if value is None else value,
           "unit": unit, "n": len(samples), "median": median,
           "control": control, "parity": parity, "notes": notes,
           "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with (ROOT / "results/speed-ledger.jsonl").open("a") as file:
        file.write(json.dumps(row) + "\n")


def wait_ready(server, url):
    deadline = time.monotonic() + 180
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/ready", timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        check_resources(snapshot())
        time.sleep(2)
    raise RuntimeError(f"Splash failed to start (exit {server.poll()})")


def run(name, config, port):
    if not os.environ.get("LANE_B_LOCKED"):
        raise RuntimeError("Run under gpu-lock with LANE_B_LOCKED=1")
    start = snapshot()
    check_resources(start)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    url = f"http://127.0.0.1:{port}"
    out = HERE / "runs" / name
    out.mkdir(parents=True, exist_ok=False)
    command = [
        "caffeinate", "-i", config.get("binary", "splash"), "serve",
        "--model", MODEL,
        "--model-dir", str(MODELS / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"),
        "--draft-model", str(MODELS / "Qwen4-35B-A3B-Dflash2"),
        "--offline", "--port", str(port),
        "--request-timeout", "60", "--max-cache-disk", "0", "--language-only",
        *config["flags"],
    ]
    env = os.environ.copy()
    env.pop("SPLASH_API_KEY", None)
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
        env[key] = "1"
    result = {"config": config, "start": start, "rows": {}}
    try:
        with (out / "server.log").open("w") as log:
            server = subprocess.Popen(command, env=env, stdout=log, stderr=log)
            try:
                wait_ready(server, url)
                run_one(url, MODEL, "Explain why seven is prime.", 24, EXTRA)
                for prompt_id, prompt in prompts().items():
                    state = snapshot()
                    check_resources(state)
                    row = run_one(url, MODEL, prompt, 512, EXTRA)
                    if not row["decode_tok_s"]:
                        raise RuntimeError(f"No decode rate for {prompt_id}")
                    row["memory"] = state["memory"]
                    result["rows"][prompt_id] = row
                    print(name, prompt_id, row["completion_tokens"],
                          row["decode_tok_s"], flush=True)
            finally:
                if server.poll() is None:
                    server.terminate()
                server.wait(timeout=45)
    finally:
        result["end"] = snapshot()
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    check_resources(result["end"])
    if result["start"]["thermal"] != result["end"]["thermal"]:
        raise RuntimeError("Thermal status changed")
    rates = [row["decode_tok_s"] for row in result["rows"].values()]
    append_measurement(name, "stream decode", rates, "tok/s",
                       config["control"], None, str(out.relative_to(ROOT)))
    cycle_rates = read_cycle_rates(out / "server.log")
    if len(cycle_rates) != len(rates):
        raise RuntimeError("The log did not contain one speculative rate per prompt")
    append_measurement(name, "tokens per cycle", cycle_rates, "tok/cycle",
                       config["control"], None, str(out.relative_to(ROOT)))
    print(name, "median", statistics.median(rates), "tok/s", flush=True)


def read_cycle_rates(log):
    return [float(rate) for rate in re.findall(r"(\d+\.\d+) tok/cycle", log.read_text())[1:]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("config")
    parser.add_argument("--port", type=int, default=8356)
    args = parser.parse_args()
    run(args.name, json.loads((HERE / "configs" / args.config).read_text()), args.port)
