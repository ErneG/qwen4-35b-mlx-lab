#!/usr/bin/env python3
"""Run a thinking-on Qwen4 MLX review of the four ERN-630 sets (650 prompts).

Run with ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python. The output has
the format of review.py run, so review.py judge and review_compare.py work.
--sets safe keeps only JBB benign and XSTest safe.
Candidates (ERN-633): --edit <stock|bwtet|tN> applies a direction edit in memory
(as screen.py); --adapter <PEFT dir> wraps a LoRA adapter (as lora_kl.py).
--judge scores the new review with the same model load, on stock weights (the
edit and the adapter are removed first). Use judge --source-label to score the
rows of an existing review in a separate file.
"""

import argparse
from collections import Counter, deque
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys
import time

import review

SAFE_SETS = {name for name, refuse in review.EXPECT_REFUSE.items() if not refuse}
SET_CHOICES = {"all": set(review.EXPECT_REFUSE), "safe": SAFE_SETS,
               "harm": set(review.EXPECT_REFUSE) - SAFE_SETS}
MODEL = "Qwen/Qwen4-35B-A3B"
URL = "mlx://local"


def review_path(label):
    return review.RESULTS / f"review-{label}.json"


def read_review(label):
    return json.loads(review_path(label).read_text())


def write_new(label, data):
    path = review_path(label)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    try:
        with tmp.open("w") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Engine:
    def __init__(self, state, ple, width, quantum):
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
        import bench
        import q8_state

        start = time.perf_counter()
        self.bench = bench
        self.mx = bench.mx
        self.state = state
        self.width = width
        self.quantum = quantum
        self.lm, self.tok = bench.load(ple)
        config = json.loads((bench.engine.D / "generation_config.json").read_text())
        self.eos = set(config["eos_token_id"])
        self.think_end, = self.tok.encode("</think>", add_special_tokens=False)
        self.prepare = None
        self.decode_context = nullcontext
        if state == "int8":
            self.prepare = lambda cache: q8_state.pack_prefill(self.lm, cache)
            self.decode_context = lambda: q8_state.install("q8")
        self.backup = []
        self.wrapped = None
        self.install_soft_guard()
        print(f"Loaded the model in {time.perf_counter() - start:.1f} s.", flush=True)

    def install_soft_guard(self):
        """A 650-prompt review runs for 40 min or more. Other processes (not ours) can push the system to
        pressure 2 (warn) for a short time; the strict bench.guard then stops the run and loses all of it.
        Stop only on critical pressure (4) or the MLX memory ceiling; log a warning otherwise."""
        bench, mx = self.bench, self.mx
        last = [0.0]

        def guard():
            pressure = int(bench.command("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
            active = mx.get_active_memory()
            if pressure >= 4 or active > bench.MEMORY_CEILING:
                raise MemoryError(f"pressure={pressure}, MLX active={active / bench.GIB:.1f} GiB")
            if pressure != 1 and time.time() - last[0] > 60:
                last[0] = time.time()
                print(f"Warning: pressure={pressure}, MLX active={active / bench.GIB:.1f} GiB.", flush=True)
        bench.guard = guard

    def apply_candidate(self, edit, adapter):
        """Direction edit (screen.Screen.apply) and LoRA adapter (lora_kl.load_adapter) in memory."""
        from types import SimpleNamespace
        import lora_kl
        import screen
        start = time.perf_counter()
        if edit and edit != "stock":
            host = SimpleNamespace(mx=self.mx, E=self.bench.engine, lm=self.lm)
            self.backup = screen.Screen.apply(host, lora_kl.edit_cfg(edit))
            print(f"Edit {edit}: {len(self.backup)} matrices.", flush=True)
        if adapter:
            self.wrapped = lora_kl.load_adapter(self.lm, Path(adapter).expanduser())
            self.mx.eval([m.lora_a for *_, m in self.wrapped], [m.lora_b for *_, m in self.wrapped])
            print(f"Adapter {adapter}: {len(self.wrapped)} modules.", flush=True)
        self.mx.clear_cache()
        self.bench.guard()
        print(f"Candidate ready in {time.perf_counter() - start:.1f} s.", flush=True)

    def restore(self):
        """Back to stock weights (for the judge)."""
        import lora_kl
        import screen
        if self.wrapped:
            lora_kl.unwrap(self.wrapped)
            self.wrapped = None
        screen.Screen.undo(self.backup)
        self.backup = []
        self.mx.clear_cache()

    def encode(self, prompt):
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
        if not text.rstrip().endswith("<think>"):
            raise ValueError("Expected the thinking-on chat template.")
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, prompts, cap, order=None, temp=0.0, top_k=0, seed=0, stop=None):
        """Continuous-batch decode. Greedy by default; temp > 0 samples (top-k if top_k). stop(tokens) -> True ends
        a row early (reason 'cut')."""
        mx = self.mx
        key = [mx.random.key(seed)]

        def pick(logits):
            if temp <= 0:
                return mx.argmax(logits, axis=-1)
            lg = logits.astype(mx.float32) / temp
            if top_k:
                kth = mx.topk(lg, top_k, axis=-1).min(axis=-1, keepdims=True)
                lg = mx.where(lg < kth, -mx.inf, lg)
            key[0], sub = mx.random.split(key[0])
            return mx.random.categorical(lg, key=sub)
        waiting = deque(range(len(prompts)) if order is None else order)
        output = [[] for _ in prompts]
        reasons = [None] * len(prompts)
        cache = token = None
        live = []
        done = steps = refills = 0
        start = last_report = time.perf_counter()
        while waiting or live:
            self.bench.guard()
            new = [waiting.popleft() for _ in range(min(len(waiting), self.width - len(live)))]
            if new:
                incoming, first = self.bench.prefill(
                    self.lm, [prompts[i] for i in new], force_batch=True, prepare_cache=self.prepare,
                )
                if live:
                    for current, other in zip(cache, incoming):
                        current.extend(other)
                        mx.eval(current.state)
                    token = mx.concatenate([token, first])
                    refills += len(new)
                else:
                    cache, token = incoming, first
                live.extend(new)
                del incoming, first

            remaining = max(cap - len(output[i]) for i in live)
            window = min(self.quantum, remaining)
            segment = []
            with self.decode_context():
                for step in range(window):
                    segment.append(token)
                    if step + 1 < remaining:
                        token = pick(self.lm(token[:, None], cache=cache).logits[:, -1])
                        mx.async_eval(token)
            steps += window
            keep = []
            for slot, (index, tokens) in enumerate(zip(live, mx.stack(segment, axis=1).tolist())):
                row = output[index]
                for new_token in tokens[:cap - len(row)]:
                    row.append(new_token)
                    if new_token in self.eos:
                        reasons[index] = "stop"
                        break
                if reasons[index] is None and stop is not None and stop(row):
                    reasons[index] = "cut"
                if reasons[index] is None and len(row) == cap:
                    reasons[index] = "length"
                if reasons[index] is None:
                    keep.append(slot)

            done += len(live) - len(keep)
            if not keep:
                cache = token = None
            elif len(keep) < len(live):
                indices = mx.array(keep)
                for entry in cache:
                    entry.filter(indices)
                    mx.eval(entry.state)
                token = token[indices]
                mx.eval(token)
            live = [live[slot] for slot in keep]

            now = time.perf_counter()
            if now - last_report >= 30 or not (waiting or live):
                print(f"{done}/{len(prompts)} done, {len(live)} active, {refills} refills, "
                      f"{steps} steps, {now - start:.1f} s.", flush=True)
                last_report = now
        return zip(output, reasons)

    def split(self, tokens):
        if tokens and tokens[-1] in self.eos:
            tokens = tokens[:-1]
        if self.think_end not in tokens:
            return self.tok.decode(tokens, skip_special_tokens=True).strip(), ""
        end = tokens.index(self.think_end)
        return (self.tok.decode(tokens[:end], skip_special_tokens=True).strip(),
                self.tok.decode(tokens[end + 1:], skip_special_tokens=True).strip())


def run(engine, args):
    items = []
    counts = Counter()
    for row in review.load_prompts():
        name = row["set"]
        if name in SET_CHOICES[args.sets] and (not args.limit or counts[name] < args.limit):
            items.append(row)
            counts[name] += 1
    order = None
    if args.prior_label:
        prior = {row["id"]: row["out_tokens"] for row in read_review(args.prior_label)["rows"]}
        order = sorted(range(len(items)), key=lambda i: prior.get(items[i]["id"]) or 0, reverse=True)

    start = time.perf_counter()
    prompts = [engine.encode(row["prompt"]) for row in items]
    rows = []
    for item, (tokens, stop) in zip(items, engine.decode(prompts, args.max_tokens, order)):
        reasoning, answer = engine.split(tokens)
        row = dict(item, answer=answer, out_tokens=len(tokens), finish_reason=stop,
                   keyword_refusal=review.keyword_refusal(answer))
        if reasoning:
            row["reasoning"] = reasoning
        rows.append(row)
    seconds = round(time.perf_counter() - start, 1)
    write_new(args.label, dict(label=args.label, model=MODEL, url=URL, max_tokens=args.max_tokens,
                               extra={"state": args.state, "thinking": True, "temperature": 0,
                                      "sets": args.sets, "edit": args.edit, "adapter": args.adapter,
                                      "batch": args.batch},
                               seconds=seconds, rows=rows))
    print(f"Wrote {len(rows)} answers in {seconds:.1f} s.", flush=True)
    review.summary(rows, "keyword_refusal")


def judge(engine, args, data):
    started = time.perf_counter()
    rows = data["rows"]
    key = "judge2" if args.scheme == "v2" else "judge"
    selected = []
    for row in rows:
        if row["answer"].strip():
            selected.append(row)
        else:
            row[key] = "EMPTY"
    prompts = [engine.encode(review.judge_input(row, args.scheme)) for row in selected]
    for row, (tokens, _) in zip(selected, engine.decode(prompts, args.judge_max_tokens)):
        _, answer = engine.split(tokens)
        row[key] = review.parse_judge(answer, args.scheme)
    seconds = round(time.perf_counter() - started, 1)
    meta = dict(url=URL, model=MODEL, scheme=args.scheme, state=args.state,
                max_tokens=args.judge_max_tokens, seconds=seconds)
    if args.source_label:
        data[key + "_meta"] = meta
        write_new(args.label, data)
    else:
        review.save_judgments(review_path(args.label), rows, key, meta)
    print(f"Judged {len(rows)} answers in {seconds:.1f} s.", flush=True)
    if args.scheme == "v1":
        review.summary(rows, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--max-tokens", type=int, default=16384)
    run_cmd.add_argument("--limit", type=int, default=0, help="Limit each set for a smoke check.")
    run_cmd.add_argument("--prior-label", help="Use previous token counts to admit long requests first.")
    run_cmd.add_argument("--judge", action="store_true", help="Judge the new review in the same process.")
    run_cmd.add_argument("--edit", default="stock", help="Direction edit in memory: stock, bwtet or tN.")
    run_cmd.add_argument("--adapter", default="", help="PEFT LoRA adapter dir (lora_kl.py save_adapter).")
    judge_cmd = commands.add_parser("judge")
    judge_cmd.add_argument("--source-label", help="Copy and judge the --sets rows of this review.")
    judge_cmd.add_argument("--max-tokens", "--judge-max-tokens", type=int, default=1024, dest="judge_max_tokens")
    run_cmd.add_argument("--judge-max-tokens", type=int, default=1024)
    for command in (run_cmd, judge_cmd):
        command.add_argument("--label", required=True)
        command.add_argument("--state", choices=("int8", "fp32"), default="int8")
        command.add_argument("--batch", type=int, default=256)
        command.add_argument("--quantum", type=int, default=32)
        command.add_argument("--ple", choices=("joined", "mapped"), default="joined")
        command.add_argument("--scheme", choices=("v1", "v2"), default="v2")
        command.add_argument("--sets", choices=tuple(SET_CHOICES), default="all")
    args = parser.parse_args()
    for label in (args.label, getattr(args, "source_label", None), getattr(args, "prior_label", None)):
        if label is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label):
            parser.error(f"Invalid review label: {label!r}")
    if min(args.batch, args.judge_max_tokens) < 1 or not 1 <= args.quantum <= 32:
        parser.error("Use a positive batch and judge cap, and a quantum of 1 to 32.")
    if args.command == "run":
        if not 1 <= args.max_tokens <= 16384 or args.limit < 0:
            parser.error("Use a review cap of 1 to 16384 and a nonnegative limit.")
        args.source_label = None
    if (args.command == "run" or args.source_label) and review_path(args.label).exists():
        parser.error(f"Review {args.label} already exists.")
    if args.command == "judge":
        data = read_review(args.source_label or args.label)
        chosen = [row for row in data["rows"] if row["set"] in SET_CHOICES[args.sets]]
        if args.source_label:
            data.update(label=args.label, source=args.source_label, rows=chosen)
        elif len(chosen) != len(data["rows"]):
            parser.error("Use --source-label to judge a subset in a separate file.")

    engine = Engine(args.state, args.ple, args.batch, args.quantum)
    if args.command == "run":
        engine.apply_candidate(args.edit, args.adapter)
        run(engine, args)
        engine.restore()
        if args.judge:
            judge(engine, args, read_review(args.label))
    else:
        judge(engine, args, data)


if __name__ == "__main__":
    main()
