#!/usr/bin/env python3
"""Score the fixed arithmetic and Python questions after the thinking block."""

import argparse
import json
import re
import struct
import statistics

from bench_splash import append_measurement
from evalset import make_problems
from native import RUNS, thinking_tokenizer

THINK_END = 248069


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    tokenizer, _ = thinking_tokenizer()
    problems = make_problems(16, 656)
    for name in args.runs:
        run = RUNS / name
        prompt_names = json.loads((run / "prompt-names.json").read_text())
        rows = []
        for index, problem in enumerate(problems):
            position = prompt_names.index(f"reason-{index:02}")
            tokens = [token for token, in struct.iter_unpack("<I", (run / f"{position}.tokens").read_bytes())]
            close = tokens.index(THINK_END) + 1 if THINK_END in tokens else len(tokens)
            answer = tokenizer.decode(tokens[close:], skip_special_tokens=True)
            matches = re.findall(r"ANSWER:\s*(-?\d+)\b", answer, re.IGNORECASE)
            prediction = int(matches[-1]) if matches else None
            rows.append({"correct": prediction == problem["a"], "expected": problem["a"],
                         "prediction": prediction, "closed_thinking": THINK_END in tokens,
                         "length": len(tokens), "answer": answer})
        correct = [int(row["correct"]) for row in rows]
        result = {"correct": sum(correct), "count": len(rows),
                  "thinking_closed": sum(row["closed_thinking"] for row in rows), "rows": rows}
        (run / "answers.json").write_text(json.dumps(result, indent=2) + "\n")
        append_measurement(name, "thinking answer accuracy", correct, "fraction", "radical-stock-a",
                           None, "Fixed 16 arithmetic and Python questions after </think>.",
                           value=statistics.mean(correct))
        print(f"{name} {result['correct']}/{result['count']} correct, "
              f"{result['thinking_closed']}/{result['count']} closed the thinking block")


if __name__ == "__main__":
    main()
