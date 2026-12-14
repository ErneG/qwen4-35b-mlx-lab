"""Compare stock Splash with fused W8A8 Q8_0 experts on the 4,295-token prompt."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
from scipy.special import logsumexp
from transformers import AutoTokenizer

from measure import record, system_state
from prompt_spans import select_spans
from splash_baseline import MODEL, long_prompt

MODELS = Path.home() / "models"


def model_root():
    layout = {
        "target": str(MODELS / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"),
        "draft": str(MODELS / "Qwen4-35B-A3B-Dflash2"),
        "mmproj": None,
        "language_only": True,
    }
    digest = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()
    root = Path.home() / "Library/Application Support/Splash/models/.selections" / digest
    if not root.is_dir():
        raise FileNotFoundError(f"Expected a local prepared Splash model for {MODEL}")
    return root


def compare(reference, candidate):
    top = np.argpartition(reference, -64)[-64:]

    def bucket(vector):
        vector = vector.astype(np.float64)
        z = logsumexp(vector)
        head = vector[top] - z
        vector[top] = -np.inf
        return np.append(head, logsumexp(vector) - z)

    p, q = bucket(reference), bucket(candidate)
    return {"last_logit_top64_kl": max(0.0, float(np.sum(np.exp(p) * (p - q)))),
            "first_token_equal": bool(reference.argmax() == candidate.argmax()),
            "reference_token": int(reference.argmax()), "candidate_token": int(candidate.argmax())}


def measure(mode, activation, args, prompt, root, reference, *, model_rows, source_tokens,
            full_reference=None, select_seconds=None, tokenizer=None):
    state = system_state()
    if "AC Power" not in state["power"] or int(state["memory"].split()[-1].rstrip("%")) < 45:
        raise RuntimeError(f"Need AC power and room for the Splash model: {state}")
    shader = args.stock_lib if mode == "stock" else args.build / "splash.metallib"
    command = [str(args.build / f"prefill-{mode}"), str(shader), str(root), "--widths", "1",
               "--prompt-tokens", str(model_rows), "--prompt", str(prompt), "--answer-tokens",
               "768" if args.answer else "8",
               "--verify-rows", "all", "--activations", activation, "--attribute",
               "on" if mode == "w8a8" else "off",
               "--ple-memory", "336M"]
    with tempfile.NamedTemporaryFile(prefix="ern655-native-", suffix=".log", delete=False) as log:
        logits_file = Path(log.name).with_suffix(".logits")
        answer_file = Path(log.name).with_suffix(".answer")
        env = {**os.environ, "SPLASH_PREFILL_LOGITS": str(logits_file)}
        if args.answer:
            env["SPLASH_PREFILL_ANSWER"] = str(answer_file)
        try:
            subprocess.run(command, env=env, stdout=log, stderr=log, check=True, timeout=160)
            output = Path(log.name).read_text()
            rows = re.findall(r"^prefill sample (\d+) (\d+\.\d+) (\d+\.\d+)$", output, re.MULTILINE)
            if len(rows) != 5 or any(int(row[0]) != model_rows for row in rows):
                raise RuntimeError(f"Missing cold prefill samples. See {log.name}")
            logits = np.fromfile(logits_file, dtype="<f4")
            if logits.shape != (248320,) or not np.isfinite(logits).all():
                raise RuntimeError(f"Invalid prefill logits. See {log.name}")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"Native Splash failed. See {log.name}") from error
    w8a8_dispatch = "moe_expert_int8_q80" in output
    parity = compare(reference, logits) if reference is not None else {"first_token": int(logits.argmax())}
    if full_reference is not None:
        parity["versus_full_prompt"] = compare(full_reference, logits)
    name = f"Splash native {mode} {activation}"
    control = "Splash native stock auto" if mode == "w8a8" else None
    if model_rows != source_tokens:
        name += f" {model_rows} rows"
        if control is not None:
            control += f" {model_rows} rows"
    if args.answer:
        generated = list(map(int, answer_file.read_text().split()))
        if not generated:
            raise RuntimeError(f"No native answer tokens. See {log.name}")
        decoded = tokenizer.decode(generated, skip_special_tokens=False)
        answer_file.write_text(decoded + "\n")
        with args.answer.open("a") as out:
            out.write(json.dumps({"case": name, "model_rows": model_rows, "thinking": True,
                                  "steps": len(generated), "text": decoded}) + "\n")
        parity["closed_thinking"] = "</think>" in decoded
        comparison = parity.get("versus_full_prompt", parity)
        record(f"{name} thinking summary", "stock top-64 KL",
               [comparison.get("last_logit_top64_kl", 0.0)], "nats",
               control="Splash full stock", parity=parity,
               notes={"prompt_tokens": source_tokens, "model_rows": model_rows,
                      "before": state, "after": system_state(), "steps": len(generated),
                      "answer_file": str(args.answer), "thinking": True})
        return logits
    selection = select_seconds if select_seconds is not None else [0.0] * len(rows)
    after = system_state()
    model_rate = [model_rows / float(row[1]) for row in rows]
    for i, clock in ((1, "wall"), (2, "GPU")):
        samples = [source_tokens / (float(row[i]) + overhead) for row, overhead in zip(rows, selection)]
        if clock == "GPU":
            samples = [model_rows / float(row[i]) for row in rows]
        record(name, f"prefill {clock}", samples, "tok/s", control=control, parity=parity,
               notes={"prompt_tokens": source_tokens, "source_tokens": source_tokens, "model_rows": model_rows,
                      "before": state, "after": after, "log": log.name, "raw_row_rate": model_rate,
                      "selection_seconds": selection, "q80_expert_dispatch_seen": w8a8_dispatch})
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--stock-lib", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["stock:auto", "w8a8:auto", "stock:auto"])
    parser.add_argument("--retained", type=int)
    parser.add_argument("--answer", type=Path, help="Record a thinking-on continuation outside timing")
    args = parser.parse_args()
    root = model_root()
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODELS / "omlx-models/Qwen4-35B-A3B-MLX-8bit"), local_files_only=True, trust_remote_code=True,
    )
    text = tokenizer.apply_chat_template([{"role": "user", "content": long_prompt()}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=bool(args.answer))
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not args.answer and len(tokens) != 4295:
        raise ValueError(f"Expected 4,295 tokens, got {len(tokens)}")
    with tempfile.NamedTemporaryFile(prefix="ern655-prompt-", suffix=".txt", mode="w") as prompt:
        def write_prompt(values):
            prompt.seek(0)
            prompt.truncate()
            prompt.write(" ".join(map(str, values)) + "\n")
            prompt.flush()

        count = len(tokens)
        write_prompt(tokens)
        full_reference = None
        overhead = None
        active = count
        if args.retained is not None:
            if not 120 <= args.retained < count or (args.retained - 96) % 24:
                parser.error("--retained must fit whole 24-token spans between the two 48-token ends")
            full_reference = measure("stock", "auto", args, Path(prompt.name), root, None,
                                     model_rows=count, source_tokens=count, tokenizer=tokenizer)
            all_tokens = np.asarray(tokens)
            overhead = []
            for _ in range(5):
                start = time.perf_counter()
                selected = all_tokens[select_spans(all_tokens, args.retained)]
                overhead.append(time.perf_counter() - start)
            active = len(selected)
            write_prompt(selected)
        reference = None
        for case in args.cases:
            mode, activation = case.split(":")
            logits = measure(mode, activation, args, Path(prompt.name), root, reference,
                             model_rows=active, source_tokens=count, full_reference=full_reference,
                             select_seconds=overhead, tokenizer=tokenizer)
            if mode == "stock" and activation == "auto":
                reference = logits


if __name__ == "__main__":
    main()
