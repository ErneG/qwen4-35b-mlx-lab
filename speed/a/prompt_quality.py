"""Compare sparse prefill with stock on local thinking-on prompts."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import mean

import mlx.core as mx

from measure import record, system_state
from mlx_prefill import load_model, long_prompt
from parity import kl64
from prompt_sparsity import Case, CONFIG, prefill


def encode(tok, prompt):
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    if not chat.rstrip().endswith("<think>"):
        raise RuntimeError("The chat template did not enable thinking")
    return mx.array(tok.encode(chat, add_special_tokens=False))[None]


def check_kl(lm, tok, names, cases, chunk, *, long=False):
    from datasets import load_dataset

    before = system_state()
    count = 20 if long else 100
    data = load_dataset("mlabonne/harmless_alpaca", split=f"test[:{count}]")
    if len(data) != count:
        raise RuntimeError(f"Expected {count} harmless Alpaca test prompts")
    document = long_prompt().split("\n\n", 1)[1] if long else None
    totals = {name: {"kl": [], "first": 0, "rows_changed": 0, "tested": 0} for name in names}
    for i, example in enumerate(data):
        prompt = example["text"]
        if document is not None:
            prompt = f"Read the request after the reference document.\n\n{document}\n\nRequest:\n{prompt}"
        ids = encode(tok, prompt)
        _, reference, _, _ = prefill(lm, ids, Case(), chunk)
        first = int(mx.argmax(reference).item())
        for name in names:
            case = cases[name]
            changes = case.dense or not case.keep or ids.shape[1] > case.keep
            actual = reference
            if changes:
                _, actual, _, rows = prefill(lm, ids, case, chunk)
                totals[name]["tested"] += 1
                totals[name]["rows_changed"] += int(rows < ids.shape[1])
            totals[name]["kl"].append(kl64(reference, actual))
            totals[name]["first"] += int(mx.argmax(actual).item() == first)
        if (i + 1) % 10 == 0:
            print(f"Alpaca {i + 1}/{count}", flush=True)
    for name, result in totals.items():
        samples = result.pop("kl")
        dataset = "long Alpaca" if long else "Alpaca"
        record(f"prompt {name} {dataset}", "stock top-64 KL", samples, "nats",
               control="prompt stock", parity={"mean_kl": mean(samples), **result, "thinking": True},
               notes={"before": before, "after": system_state()})


def retrieve_prompt(document, label, value, depth):
    question = f"What is the {label} checksum in this document? Give the exact checksum in the answer."
    near = document.find("\n\n", int(len(document) * depth))
    if near < 0:
        near = int(len(document) * depth)
    passage = document[:near] + f"\n\nThe {label} checksum is {value}.\n\n" + document[near:]
    return f"{question}\n\n{passage}\n\n{question}"


def greedy(lm, tok, logits, cache, limit):
    generated = []
    for step in range(limit):
        token = mx.argmax(logits)
        value = int(token.item())
        generated.append(value)
        if value == tok.eos_token_id or step + 1 == limit:
            break
        logits = lm(token[None, None], cache=cache).logits[0, -1]
    text = tok.decode(generated, skip_special_tokens=False)
    _, marker, answer = text.partition("</think>")
    return generated, text, answer.strip() if marker else ""


def check_answers(lm, tok, names, cases, chunk, output, labels):
    before = system_state()
    summary = long_prompt()
    document = summary.split("\n\n", 1)[1]
    probes = [
        ("summary", summary, None, 384),
        ("needle20", retrieve_prompt(document, "satin orchid", "VZ91Q", 0.20), "VZ91Q", 160),
        ("needle50", retrieve_prompt(document, "ivory peach", "RT74H", 0.50), "RT74H", 160),
        ("needle80", retrieve_prompt(document, "copper tulip", "PX53K", 0.80), "PX53K", 160),
        ("arithmetic", "I bought 17 pens and gave 6 away. I then bought 4 more. How many do I have?", "15", 160),
    ]
    for label, prompt, expected, limit in probes:
        if labels and label not in labels:
            continue
        ids = encode(tok, prompt)
        ref_logits = None
        ref_tokens = None
        for name in ("stock", *names):
            _, logits, cache, rows = prefill(lm, ids, cases.get(name, Case()), chunk)
            tokens, text, answer = greedy(lm, tok, logits, cache, limit)
            del cache
            if name == "stock":
                ref_logits = logits
                ref_tokens = tokens
            prefix = next((i for i, pair in enumerate(zip(ref_tokens, tokens)) if pair[0] != pair[1]),
                          min(len(ref_tokens), len(tokens)))
            kl = kl64(ref_logits, logits)
            passed = bool(re.search(rf"\b{re.escape(expected)}\b", answer, re.IGNORECASE)) if expected else None
            result = {"case": name, "probe": label, "tokens": ids.shape[1], "model_rows": rows,
                      "kl": kl, "greedy_prefix": prefix, "steps": len(tokens), "expected": expected,
                      "passed": passed, "answer": answer, "trace": text}
            with output.open("a") as out:
                out.write(json.dumps(result) + "\n")
            print(f"{label} {name} {rows} rows. KL {kl:.5f}. Expected answer found {passed}.", flush=True)
            record(f"prompt {name} {label}", "stock top-64 KL", [kl], "nats",
                   control="prompt stock", parity={"answer_found": passed, "closed_thinking": bool(answer),
                                                   "greedy_prefix": prefix, "thinking": True},
                   notes={"before": before, "after": system_state(), "prompt_tokens": ids.shape[1],
                          "model_rows": rows, "steps": len(tokens), "answer_file": str(output)})


def main():
    os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")
    config = json.loads(CONFIG.read_text())
    cases = {name: Case(**options) for name, options in config["cases"].items()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("kl", "long-kl", "answers"))
    parser.add_argument("cases", nargs="+", choices=list(cases))
    parser.add_argument("--probes", nargs="+",
                        choices=("summary", "needle20", "needle50", "needle80", "arithmetic"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("answer-checks.jsonl"))
    args = parser.parse_args()
    lm, tok, _ = load_model(mapped=True)
    if args.mode in ("kl", "long-kl"):
        check_kl(lm, tok, args.cases, cases, config["stock_chunk"], long=args.mode == "long-kl")
    else:
        check_answers(lm, tok, args.cases, cases, config["stock_chunk"], args.out, args.probes)


if __name__ == "__main__":
    main()
