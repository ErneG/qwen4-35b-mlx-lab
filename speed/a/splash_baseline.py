"""Measure fresh and repeated 4,295-token prompts on the resident Splash server."""

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from measure import ROOT, record, system_state

sys.path.insert(0, str(ROOT))
from bench import long_prompt

MODEL = "Qwen/Qwen4-35B-A3B"
PREFILL_ROWS = "splash_target_prefill_rows_total"
USES = "splash_prefill_input_tokens_total"


def get(url, path):
    with urllib.request.urlopen(url + path, timeout=30) as response:
        return response.read().decode()


def counters(url):
    lines = get(url, "/metrics").splitlines()
    return {key: next(int(line.split()[-1]) for line in lines if line.startswith(key + " "))
            for key in (PREFILL_ROWS, USES)}


def run(url, prompt):
    before = counters(url)
    payload = {
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 8, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        url + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    first = None
    usage = {}
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=180) as response:
        for raw in response:
            if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(raw[6:])
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    first = time.perf_counter()
    if first is None or usage.get("completion_tokens", 0) <= 0 or usage.get("prompt_tokens", 0) <= 0:
        raise RuntimeError(f"Missing token or usage: {usage}")
    after = counters(url)
    return {
        "seconds": first - start, "usage": usage,
        "target_rows": after[PREFILL_ROWS] - before[PREFILL_ROWS],
        "prefill_input_tokens": after[USES] - before[USES],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8300")
    parser.add_argument("--seed", type=int, default=655)
    args = parser.parse_args()
    before = system_state()
    print(before, flush=True)
    if "AC Power" not in before["power"]:
        raise RuntimeError("Run on AC power")
    status = json.loads(get(args.url, "/status"))
    if status["active_requests"] or status["memory_pressure"] != "normal":
        raise RuntimeError("Splash is busy or memory pressure is high")
    run(args.url, "Say hi.")
    original_prompt = long_prompt()
    result = run(args.url, original_prompt)
    print("same text as ERN-636", json.dumps(result), flush=True)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        str(Path.home() / "models/omlx-models/Qwen4-35B-A3B-MLX-8bit"),
        local_files_only=True, trust_remote_code=True,
    )
    raw_count = len(tokenizer.encode(original_prompt, add_special_tokens=False))
    cold, warm = [], []
    # The common suffix is the original document. Use early markers that prevent cache reuse.
    # Check the server's actual count and adjust the last words if required.
    for _ in range(24):
        if len(cold) == 6:
            break
        marker = rng.choice(("Please", "Now", "First", "Carefully", "Next", "Kindly"))
        marker += f" {rng.randrange(100, 1000)} {rng.randrange(100, 1000)}"
        prompt = marker + ". " + original_prompt
        for _ in range(12):
            count = len(tokenizer.encode(prompt, add_special_tokens=False))
            if count <= raw_count:
                prompt += " the" * (raw_count - count)
                break
            prompt = prompt.rsplit(" ", 1)[0]
        result = run(args.url, prompt)
        count = result["usage"]["prompt_tokens"]
        if count != 4295 or result["target_rows"] != count or result["usage"]["prompt_tokens_details"]["cached_tokens"]:
            print("skipped", json.dumps(result), flush=True)
            continue
        hit = run(args.url, prompt)
        if hit["usage"]["prompt_tokens_details"]["cached_tokens"] == 0:
            raise RuntimeError(f"The repeated prompt did not hit the cache: {hit}")
        cold.append(result)
        warm.append(hit)
        print("cold", json.dumps(result), "hit", json.dumps(hit), flush=True)
    if len(cold) < 5:
        raise RuntimeError(f"Only {len(cold)} accepted 4,295-token samples")
    after = system_state()
    metadata = {"before": before, "after": after, "port": args.url}
    for name, calls in (("Splash cold", cold), ("Splash prefix and state hit", warm)):
        record(name, "ttft", [row["seconds"] * 1000 for row in calls], "ms", notes={**metadata, "calls": calls})
    record("Splash cold", "prefill", [4295 / row["seconds"] for row in cold], "tok/s",
           notes={**metadata, "prompt_tokens": 4295, "cold_rows": [row["target_rows"] for row in cold]})


if __name__ == "__main__":
    main()
