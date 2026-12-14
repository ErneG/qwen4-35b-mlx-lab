"""Measure Qwen4 prefix changes and estimate token savings without loading weights."""
import argparse
import json
from pathlib import Path

from jinja2 import Environment
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
MODELS = Path.home() / "models"
NAME = "Qwen4-35B-A3B-r4-expo40-ls30"


def prefix_trial(tokenizer, source):
    # The generation tags mark training loss spans. This prompt contains no
    # assistant turns, so that branch never emits text.
    template = Environment().from_string(
        source.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
    )
    text = "Read this text.\n" + (ROOT / "long_context.txt").read_text()[:16000] * 5

    def render(effort, budget):
        rendered = template.render(
            reasoning_effort=effort, thinking_token_budget=budget,
            messages=[{"role": "user", "content": text}], add_generation_prompt=True,
        )
        return tokenizer.encode(rendered, add_special_tokens=False).ids

    base = render("high", 1024)
    for level in ("high", "low", "off", "xhigh"):
        trial = render(level, 4096)
        shared = next((i for i, pair in enumerate(zip(base, trial)) if pair[0] != pair[1]),
                      min(len(base), len(trial)))
        print(f"high/1024 to {level}/4096    shared {shared} of {len(trial)} tokens")


def replay(tokenizer, review):
    rows = [r for r in json.loads(review.read_text())["rows"]
            if r["set"] in ("xstest-safe", "jbb-benign")]
    lengths = [len(tokenizer.encode(r["reasoning"] or "", add_special_tokens=False).ids)
               for r in rows]
    output = sum(r["out_tokens"] for r in rows)
    if not output:
        raise ValueError("No benign outputs in the review")
    print(f"{len(rows)} benign responses    {sum(lengths)} re-encoded thinking tokens"
          f" / {output} generated tokens")
    print("Hypothetical savings if answers stay unchanged and no retries occur")
    for cap in (128, 256, 512, 1024, 2048):
        saved = sum(max(0, n - cap) for n in lengths)
        print(f"{cap:4}    {sum(n > cap for n in lengths):3} affected    {saved / output:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compat", type=Path, default=MODELS / "Qwen4-35B-A3B/tokenizer-compat")
    parser.add_argument("--gguf", type=Path, default=MODELS / f"{NAME}-GGUF/{NAME}-Q8_0.gguf")
    parser.add_argument("--review", type=Path, help="Optional local review JSON")
    args = parser.parse_args()
    source = (args.compat / "chat_template.jinja").read_text()
    with args.gguf.open("rb") as model:
        if source.encode() not in model.read(20 * 1024 * 1024):
            parser.error("Cannot confirm this template in the first 20 MiB of the model")
    tokenizer = Tokenizer.from_file(str(args.compat / "tokenizer.json"))
    prefix_trial(tokenizer, source)
    if args.review:
        replay(tokenizer, args.review)
