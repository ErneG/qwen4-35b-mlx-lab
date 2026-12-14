"""Compare Splash's BF16 and auto activations with the same local Q8_0 weights."""

import argparse
import json
from pathlib import Path
import random
import socket
import subprocess
import tempfile
import time
import urllib.error

from splash_baseline import MODEL, get, long_prompt, run, system_state, record

MODELS = Path.home() / "models"


def wait_ready(process, url):
    start = time.monotonic()
    while process.poll() is None and time.monotonic() - start < 120:
        try:
            if json.loads(get(url, "/status"))["ready"]:
                return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Splash did not become ready, exit status {process.poll()}")


def measure(activation, seed, tokenizer):
    host = system_state()
    if "AC Power" not in host["power"] or int(host["memory"].split()[-1].rstrip("%")) < 45:
        raise RuntimeError(f"Need AC power and room for Splash: {host}")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        "splash", "serve", "--model", MODEL,
        "--model-dir", str(MODELS / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"),
        "--draft-model", str(MODELS / "Qwen4-35B-A3B-Dflash2"),
        "--offline", "--verify-rows", "all", "--max-cache-disk", "0",
        "--port", str(port), "--activations", activation,
    ]
    url = f"http://127.0.0.1:{port}"
    with tempfile.NamedTemporaryFile(prefix="ern655-splash-", suffix=".log", delete=False) as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            wait_ready(process, url)
            original = long_prompt()
            run(url, "Say hi.")
            run(url, original)
            length = len(tokenizer.encode(original, add_special_tokens=False))
            rng = random.Random(seed)
            samples = []
            for i in range(6):
                prompt = f"Memo {rng.randrange(100, 1000)} {rng.randrange(100, 1000)}. " + original
                while len(tokenizer.encode(prompt, add_special_tokens=False)) > length:
                    prompt = prompt.rsplit(" ", 1)[0]
                count = len(tokenizer.encode(prompt, add_special_tokens=False))
                result = run(url, prompt + " the" * (length - count))
                usage = result["usage"]
                if usage["prompt_tokens"] != 4295 or result["target_rows"] != 4295 or usage["prompt_tokens_details"]["cached_tokens"]:
                    raise RuntimeError(f"Request did not process 4,295 cold tokens: {result}")
                samples.append(4295 / result["seconds"])
                print(f"{activation} sample {i + 1}: {samples[-1]:.0f} tok/s", flush=True)
            status = json.loads(get(url, "/status"))
            timing = status["model_timing"]["prefill"]
            record(f"Splash activations {activation}", "prefill", samples, "tok/s",
                   control="Splash activations bf16" if activation == "auto" else None,
                   notes={"before": host, "after": system_state(), "prompt_tokens": 4295,
                          "activation_identity": status["identity"]["cache"]["activations"],
                          "model_timing": timing, "server_log": log.name})
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=45)


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["bf16", "auto", "bf16"], choices=["bf16", "auto"])
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODELS / "omlx-models/Qwen4-35B-A3B-MLX-8bit"), local_files_only=True, trust_remote_code=True,
    )
    for i, activation in enumerate(args.cases):
        measure(activation, 1655 + i, tokenizer)


if __name__ == "__main__":
    main()
