#!/usr/bin/env python3
"""Small accuracy check for one OpenAI-compatible server (ERN-627).

Speed tricks must not cost answers. This runs N generated problems with known
answers (multi-step arithmetic word problems and Python output prediction),
greedy, and reports accuracy. The problem set is seeded, so every engine sees
the same questions. No dataset download.

Usage: evalset.py --url URL --model NAME --label LABEL [--n 40] [--extra JSON]
"""
import argparse, json, os, pathlib, random, re, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent
# Optional bearer key, for servers like oMLX that need one: set LLM_API_KEY.
HEADERS = {"Content-Type": "application/json",
           **({"Authorization": "Bearer " + os.environ["LLM_API_KEY"]} if os.environ.get("LLM_API_KEY") else {})}


def make_problems(n, seed=627):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        if i % 2 == 0:
            a, b, c, d = rng.randint(12, 90), rng.randint(3, 9), rng.randint(5, 40), rng.randint(2, 6)
            ans = (a * b - c) // d if (a * b - c) % d == 0 else None
            while ans is None:
                c += 1
                ans = (a * b - c) // d if (a * b - c) % d == 0 else None
            q = (f"A shop has {b} boxes with {a} apples in each box. It sells {c} apples, then packs "
                 f"the rest equally into {d} crates. How many apples go into each crate?")
        else:
            xs = [rng.randint(-20, 20) for _ in range(6)]
            k = rng.randint(2, 5)
            ans = sum(x * x for x in xs if x % k != 0) - max(xs)
            q = (f"What does this Python code print?\n\nxs = {xs}\n"
                 f"print(sum(x * x for x in xs if x % {k} != 0) - max(xs))")
        out.append({"q": q + "\n\nThink step by step, then give the final answer on the last line as 'ANSWER: <integer>'.",
                    "a": ans})
    return out


def ask(url, model, q, extra):
    body = {"model": model, "messages": [{"role": "user", "content": q}], "max_tokens": 1024,
            "temperature": 0, **extra}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=HEADERS)
    r = json.load(urllib.request.urlopen(req, timeout=900))
    text = r["choices"][0]["message"].get("content") or ""
    m = re.findall(r"ANSWER:\s*(-?\d+)", text)
    return (int(m[-1]) if m else None), r.get("usage", {}).get("completion_tokens", 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--extra", default='{"chat_template_kwargs": {"enable_thinking": false}}')
    a = ap.parse_args()
    probs, extra = make_problems(a.n), json.loads(a.extra)
    t0 = time.perf_counter()
    # One request at a time: concurrency would change the speculative paths we test.
    rows = [ask(a.url, a.model, p["q"], extra) for p in probs]
    dt = time.perf_counter() - t0
    correct = sum(got == p["a"] for (got, _), p in zip(rows, probs))
    toks = sum(t for _, t in rows)
    res = {"label": a.label, "n": a.n, "correct": correct, "accuracy": round(correct / a.n, 3),
           "wall_s": round(dt, 1), "completion_tokens": toks,
           "answers": [{"want": p["a"], "got": g} for (g, _), p in zip(rows, probs)]}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"eval-{a.label}.json").write_text(json.dumps(res, indent=2))
    print(f"{a.label}: {correct}/{a.n} correct ({res['accuracy']:.0%}), {toks} tokens in {dt:.0f} s")


if __name__ == "__main__":
    main()
