#!/usr/bin/env python3
"""Benchmark one OpenAI-compatible local LLM server (ERN-627).

Same prompts, greedy sampling, streaming. Per prompt it records time to
first token (TTFT), decode tok/s, prefill tok/s and the full output text, so
speculative runs can be checked for output parity against a plain run.

Usage:
  bench.py --url http://127.0.0.1:8000 --model NAME --label splash-dflash \
           [--pid SERVER_PID] [--runs 2] [--max-tokens 512] [--out results/]
"""
import argparse, json, os, pathlib, subprocess, threading, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
# Optional bearer key, for servers like oMLX that need one: set LLM_API_KEY.
HEADERS = {"Content-Type": "application/json",
           **({"Authorization": "Bearer " + os.environ["LLM_API_KEY"]} if os.environ.get("LLM_API_KEY") else {})}

PROMPTS = {
    "code": "Write a Python function `merge_intervals(intervals)` that merges overlapping "
            "closed intervals and returns them sorted. Include type hints, a docstring and "
            "five pytest tests that cover edge cases. Output only the code.",
    "math": "A tank holds 1200 litres. Pipe A fills it in 40 minutes, pipe B fills it in 60 "
            "minutes, and drain C empties a full tank in 90 minutes. All three open at once on "
            "an empty tank. Work out step by step how long it takes to fill, then check the result.",
    "prose": "Explain to a new engineer how speculative decoding speeds up large language model "
             "inference, why the output stays the same under greedy sampling, and when it does "
             "not help. Use plain language and about 400 words.",
}


def long_prompt() -> str:
    # About 4k tokens of real text: a fixed source file, so every run reads the same bytes.
    src = HERE / "long_context.txt"
    text = src.read_text()[:16000]
    return "Read this document, then list its five most important points in one line each.\n\n" + text


class MemSampler(threading.Thread):
    """Samples system wired memory and the server's resident size every 0.25 s."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop, self.peak_wired, self.peak_rss = pid, threading.Event(), 0, 0
        self.page = int(subprocess.check_output(["pagesize"]).strip())

    def run(self):
        while not self.stop.is_set():
            vm = subprocess.check_output(["vm_stat"], text=True)
            for line in vm.splitlines():
                if line.startswith("Pages wired down"):
                    self.peak_wired = max(self.peak_wired, int(line.split()[-1].rstrip(".")) * self.page)
            if self.pid:
                try:
                    rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(self.pid)]).strip()) * 1024
                    self.peak_rss = max(self.peak_rss, rss)
                except subprocess.CalledProcessError:
                    pass
            time.sleep(0.25)


def run_one(url, model, prompt, max_tokens, extra):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=HEADERS)
    t0 = time.perf_counter()
    t_first, text, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    text.append(piece)
    t_end = time.perf_counter()
    out_tok = usage.get("completion_tokens") or 0
    in_tok = usage.get("prompt_tokens") or 0
    ttft = (t_first or t_end) - t0
    decode_s = max(t_end - (t_first or t_end), 1e-9)
    return {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round(in_tok / ttft, 1) if in_tok and ttft else None,
        # First token comes from prefill, so decode rate counts the tokens after it.
        "decode_tok_s": round((out_tok - 1) / decode_s, 1) if out_tok > 1 else None,
        "text": "".join(text),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--extra", default='{"chat_template_kwargs": {"enable_thinking": false}}',
                    help="JSON merged into each request body")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()

    extra = json.loads(a.extra)
    prompts = dict(PROMPTS, long4k=long_prompt())
    run_one(a.url, a.model, "Say hi.", 8, extra)  # warm-up: load, compile kernels

    mem = MemSampler(a.pid)
    mem.start()
    results = {}
    for name, p in prompts.items():
        runs = [run_one(a.url, a.model, p, a.max_tokens, extra) for _ in range(a.runs)]
        best = dict(max(runs, key=lambda r: r["decode_tok_s"] or 0))
        # Later runs can hit a prompt cache, so prefill and TTFT come from the cold first run.
        best["ttft_s"], best["prefill_tok_s"] = runs[0]["ttft_s"], runs[0]["prefill_tok_s"]
        best["decode_tok_s_runs"] = [r["decode_tok_s"] for r in runs]
        texts = [r["text"] for r in runs]
        best["same_text_across_runs"] = len(set(texts)) == 1
        # Character index where the runs first differ (None when identical).
        best["first_divergence_char"] = next(
            (i for i, chars in enumerate(zip(*texts)) if len(set(chars)) > 1),
            None if len(set(texts)) == 1 else min(map(len, texts)))
        results[name] = best
        print(f"{a.label:24s} {name:7s} in={best['prompt_tokens']:5d} out={best['completion_tokens']:4d} "
              f"ttft={best['ttft_s']:6.2f}s prefill={best['prefill_tok_s']} tok/s decode={best['decode_tok_s']} tok/s",
              flush=True)
    mem.stop.set()
    mem.join()

    summary = {"label": a.label, "model": a.model, "url": a.url, "max_tokens": a.max_tokens,
               "peak_wired_gb": round(mem.peak_wired / 1e9, 1),
               "peak_server_rss_gb": round(mem.peak_rss / 1e9, 1) if a.pid else None,
               "results": results}
    os.makedirs(a.out, exist_ok=True)
    path = pathlib.Path(a.out) / f"{a.label}.json"
    path.write_text(json.dumps(summary, indent=2))
    print(f"peak wired {summary['peak_wired_gb']} GB, server rss {summary['peak_server_rss_gb']} GB -> {path}")


if __name__ == "__main__":
    main()
