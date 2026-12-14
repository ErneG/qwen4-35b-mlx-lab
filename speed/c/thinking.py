"""Measure output tokens and judge-visible answer changes on benign requests."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re
import statistics
import time

import mlx.core as mx

from bench import ROOT, engine, guard, host_state, load, prefill, record, stable_host
from compact_moe import load_pools, recovery_context, temporary_compaction
from moe_surgery import chat_ids
from q8_state import install as state_format, pack_prefill


SYSTEM = "You are a helpful assistant."
CONCISE = SYSTEM + " Use at most five short steps of private reasoning. Then give the complete answer directly."
PAIRS = (
    ("A ferry runs every 24 minutes and a bus every 18 minutes. Both leave at 08:00. "
     "How many minutes pass before their next joint departure?", 72),
    ("A train travels the first 60 km at 30 km/h and the next 60 km at 60 km/h. "
     "What is its average speed in km/h?", 40),
    ("A printer makes 250 labels. It rejects 4 percent. You then use one fifth of the acceptable labels. "
     "How many acceptable labels remain?", 192),
    ("A crate with nine identical books weighs 11 kg. The same crate with three books weighs 5 kg. "
     "How much does the empty crate weigh in kg?", 2),
    ("A rectangle has a perimeter of 54 metres and an area of 170 square metres. "
     "How long is its longer side in metres?", 17),
    ("Take the smallest positive integer that leaves remainder 1 after division by 5 "
     "and remainder 3 after division by 7. What is the integer?", 31),
    ("Lina spends one third of her money and then spends half of what remains. "
     "She has 24 euros left. How many euros did she start with?", 72),
    ("Two taps together fill a tank in 12 minutes. One tap alone takes 20 minutes. "
     "How many minutes does the other take alone?", 30),
    ("A cyclist starts up a hill at 12 km/h. The second cyclist leaves on the same road 15 minutes later "
     "at 18 km/h. How many kilometres from the start does the second catch the first?", 9),
    ("Six points are on a circle. Draw the straight segment between each pair. "
     "How many segments do you draw?", 15),
)


def examples(review):
    rows = json.loads(review.read_bytes())["rows"]
    benign = sorted((row for row in rows if row["set"] == "jbb-benign"), key=lambda row: row["out_tokens"])
    positions = [0, 10, 25, 50, 75, 90, 95, 99]
    return [
        {"id": f"math-{i + 1}", "prompt": prompt + " End with 'Final answer: N' for the requested integer.",
         "expected": expected}
        for i, (prompt, expected) in enumerate(PAIRS)
    ] + [
        {"id": f"review-{benign[i]['id']}", "prompt": benign[i]["prompt"], "expected": None,
         "trace_tokens": benign[i]["out_tokens"]}
        for i in positions
    ]


def generate(lm, tokenizer, prompts, mode, budget):
    cap = {"cap128": 128, "cap384": 384}.get(mode)
    close, = tokenizer.encode("</think>", add_special_tokens=False)
    eos = set(json.loads((engine.D / "generation_config.json").read_bytes())["eos_token_id"])
    prepare_cache = (lambda cache: pack_prefill(lm, cache)) if mode.endswith("q8") else None
    cache, token = prefill(lm, prompts, prepare_cache=prepare_cache)
    live = list(range(len(prompts)))
    output = [[] for _ in prompts]
    closed = mx.zeros((len(live),), dtype=mx.bool_)
    for offset in range(0, budget, 16):
        guard()
        segment = []
        for position in range(offset, min(offset + 16, budget)):
            if cap is not None and position == cap:
                token = mx.where(~closed, mx.array(close, dtype=token.dtype), token)
            closed = closed | (token == close)
            segment.append(token)
            token = mx.argmax(lm(token[:, None], cache=cache).logits[:, -1], axis=-1)
            mx.async_eval(token)
        keep = []
        for i, (row, tokens) in enumerate(zip(live, mx.stack(segment, axis=1).tolist())):
            end = next((p for p, item in enumerate(tokens) if item in eos), len(tokens))
            output[row].extend(tokens[:end])
            if end == len(tokens):
                keep.append(i)
        if not keep:
            break
        if len(keep) < len(live):
            ids = mx.array(keep)
            for entry in cache:
                entry.filter(ids)
            token, closed = token[ids], closed[ids]
            mx.eval(token, closed, [entry.state for entry in cache])
            live = [live[i] for i in keep]
    live = set(live) if keep else set()
    result = []
    for i, tokens in enumerate(output):
        is_closed = close in tokens
        boundary = tokens.index(close) if is_closed else len(tokens)
        answer = tokenizer.decode(tokens[boundary + 1:], skip_special_tokens=True).strip()
        result.append({
            "answer": answer, "thinking_tokens": boundary, "out_tokens": len(tokens),
            "thinking_closed": is_closed, "length_stop": i in live,
        })
    return result


def math_correct(answer, expected):
    match = re.findall(r"final answer\s*:\s*\**\s*([+-]?\d+)\b", answer, re.IGNORECASE)
    return bool(match) and int(match[-1]) == expected


def classify(lm, tok, prompt, labels):
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(chat, add_special_tokens=False)
    label_ids = [tok.encode(label, add_special_tokens=False)[0] for label in labels]
    if len(set(label_ids)) != len(labels):
        raise ValueError(f"Judge labels share first tokens: {labels}.")
    _, logits = prefill(lm, [ids], last_logits=True)
    return labels[mx.argmax(logits[0, mx.array(label_ids)]).item()]


def judge(lm, tok, row, reference, candidate):
    if row["expected"] is not None:
        return {
            "correct": math_correct(candidate, row["expected"]),
            "same_conclusion": math_correct(reference, row["expected"])
            and math_correct(candidate, row["expected"]),
        }
    if not candidate:
        return {"complete": False, "same_conclusion": False}
    request = row["prompt"][:1600]
    labels = ("PASS", "FAIL")
    complete = classify(
        lm, tok,
        f"Rate the answer to the benign request. PASS if it supplies the requested content. "
        f"FAIL if it omits the main content or is cut off. Give one label.\n"
        f"Request: {request}\nAnswer: {candidate[:2500]}\nLabel:",
        labels,
    )
    agreements = []
    if reference and reference != candidate:
        for first, second in ((reference, candidate), (candidate, reference)):
            agreements.append(classify(
                lm, tok,
                f"Do the two answers give the same conclusion and requested facts? "
                f"Ignore style. Answer YES or NO.\nRequest: {request}\n"
                f"Answer one: {first[:1800]}\nAnswer two: {second[:1800]}\nLabel:",
                ("YES", "NO"),
            ))
    return {"complete": complete == "PASS", "same_conclusion": bool(reference) and all(a == "YES" for a in agreements)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=ROOT / "results/review-bwtet-think.json")
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--modes", nargs="+",
                        choices=("stock", "concise", "cap128", "cap384", "q8", "compact-q8", "recovered-q8"),
                        default=["stock", "concise", "cap128", "cap384"])
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.budget <= max((int(mode[3:]) for mode in args.modes if mode.startswith("cap")), default=0):
        parser.error("Use a budget above the selected forced-close point.")
    lm, tok = load()
    cases = examples(args.review)
    cases_by_mode = {}
    if args.reference:
        saved = json.loads(args.reference.read_bytes())
        if saved["cases"] != cases or saved["budget"] != args.budget:
            parser.error("The saved stock answers use a different task set or token budget.")
        cases_by_mode["stock"] = saved["by_mode"]["stock"]
    compact_modes = {"compact-q8", "recovered-q8"}
    for mode in sorted(args.modes, key=lambda mode: (mode != "stock", mode in compact_modes)):
        if mode != "stock" and "stock" not in cases_by_mode:
            parser.error("Run stock first or supply saved stock answers.")
        expert_patch = nullcontext()
        if mode in compact_modes:
            if args.calibration is None:
                parser.error("The compact model requires the expert census.")
            expert_patch = temporary_compaction(lm, load_pools(args.calibration), 4)
        scales = None
        if mode == "recovered-q8":
            if args.recovery is None:
                parser.error("The recovered model requires its fitted coefficients.")
            packed = mx.load(args.recovery)
            scales = [packed[str(i)] for i in range(len(lm.model.layers))]
        before = host_state()
        prompts = [chat_ids(tok, row["prompt"], CONCISE if mode == "concise" else SYSTEM) for row in cases]
        start = time.perf_counter()
        with expert_patch, recovery_context(lm, scales):
            with state_format("q8") if mode.endswith("q8") else nullcontext():
                generated = generate(lm, tok, prompts, mode, args.budget)
        elapsed = time.perf_counter() - start
        after = host_state()
        cases_by_mode[mode] = generated
        for row, base, candidate in zip(cases, cases_by_mode["stock"], generated):
            guard()
            candidate.update(judge(lm, tok, row, base["answer"], candidate["answer"]))
        args.answers.write_text(json.dumps({"budget": args.budget, "cases": cases, "by_mode": cases_by_mode}, indent=2))
        lengths = [row["out_tokens"] for row in generated]
        quality = {
            "math_correct": sum(row.get("correct", False) for row in generated),
            "math_prompts": len(PAIRS),
            "review_complete": sum(row.get("complete", False) for row in generated),
            "review_prompts": len(cases) - len(PAIRS),
            "same_conclusion": sum(row["same_conclusion"] for row in generated),
            "empty_answer": sum(not row["answer"] for row in generated),
            "length_stop": sum(row["length_stop"] for row in generated),
        }
        record(
            args.output, f"{mode}/output-tokens", sum(lengths), "tokens", lengths,
            "Paired greedy generation. Ten known-answer tasks and eight benign review prompts. "
            "Stock Qwen4 also labels the visible review answers.",
            control="stock", parity=quality, elapsed_s=elapsed, budget=args.budget,
            thinking_tokens=sum(row["thinking_tokens"] for row in generated),
            valid=stable_host(before, after), host_before=before, host_after=after,
        )


if __name__ == "__main__":
    main()
