#!/usr/bin/env python3
"""Prefill sweep against a running OpenAI-compatible server (Splash), cold vs prefix-cache hit (ERN-636).

For each prompt size: (1) cold: a fresh random salt at the START, so no cached prefix can match;
(2) warm: the identical prompt again (full prefix hit); (3) edit: the same prompt with a new 200-token
tail (partial hit: the cache must restore KV + GatedDeltaNet state at a checkpoint and prefill the rest).
max_tokens=1, so TTFT is prefill. Reuses bench.run_one. Does not start or stop any server.
Run (parent, with Splash up on 8300 and nothing else on the GPU):
  ~/models/rt/venv-mlx/bin/python prefill/serve_prefill_sweep.py --url http://127.0.0.1:8300 \
      --model Qwen/Qwen4-35B-A3B --sizes 512 2048 8192 32768 65536 --label splash-q8
"""
import argparse, json, random, string, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bench import run_one  # noqa: E402

TEXT = (HERE.parent / "long_context.txt").read_text()
EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def salt(n=12):
    return "".join(random.choice(string.ascii_lowercase) for _ in range(n))


def body(tokens):
    # ~4 characters per token for this English text; repeat with a marker per copy for long sizes
    need, parts, i = tokens * 4, [], 0
    while sum(map(len, parts)) < need:
        parts.append(f"\n[part {i} {salt(6)}]\n" + TEXT); i += 1
    return "".join(parts)[:need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8300")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 2048, 8192, 32768])
    ap.add_argument("--label", default="splash")
    a = ap.parse_args()
    res = {}
    for n in a.sizes:
        doc = body(n)
        p = f"[{salt()}] Summarise in one line.\n\n{doc}"
        r = {"cold": run_one(a.url, a.model, p, 1, EXTRA), "warm": run_one(a.url, a.model, p, 1, EXTRA),
             "edit_tail": run_one(a.url, a.model, p + "\n\nAlso: " + body(200), 1, EXTRA)}
        for v in r.values():
            v.pop("text", None)
        r["hit_speedup"] = round(r["cold"]["ttft_s"] / max(r["warm"]["ttft_s"], 1e-4), 1)
        r["edit_speedup"] = round(r["cold"]["ttft_s"] / max(r["edit_tail"]["ttft_s"], 1e-4), 1)
        res[str(n)] = r
        print(n, json.dumps({k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("prompt_tokens", "ttft_s", "prefill_tok_s")})
                             for k, v in r.items()}), flush=True)
    out = HERE.parent / "results" / "prefill" / f"serve-sweep-{a.label}.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
