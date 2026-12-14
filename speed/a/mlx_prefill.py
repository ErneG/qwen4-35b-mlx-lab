"""Measure fresh Qwen4 MLX caches, with controls on both sides of each change."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
import time
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm import load
from mlx_vlm.models.qwen4_exp import language as lg

from measure import ROOT, record, system_state

sys.path[:0] = [str(ROOT), str(ROOT / "prefill")]
from bench import long_prompt
import mlx_fast_gdn
import mlx_qsa_fastpath
import prefill_patches
import mapped_ple

MODEL = Path.home() / "models/omlx-models/Qwen4-35B-A3B-MLX-8bit"
PROMPT_TOKENS = 4295


def load_model(*, mapped=False):
    start = system_state()
    print(start, flush=True)
    if "AC Power" not in start["power"] or int(start["memory"].split()[-1].rstrip("%")) < 45:
        raise RuntimeError("The model needs AC power and room for 59 GB of weights")
    mx.set_cache_limit(2 * 1024**3)
    mx.set_memory_limit(78 * 1024**3)
    model, processor = load(str(MODEL), lazy=mapped)
    lm = model.language_model
    if mapped:
        mapped_ple.install(lm, MODEL)
        mx.eval(lm.parameters())
    tokenizer = getattr(processor, "tokenizer", processor)
    print("model active bytes", mx.get_active_memory(), flush=True)
    return lm, tokenizer, start


def ids_for(tokenizer):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": long_prompt()}],
        add_generation_prompt=True, tokenize=True, enable_thinking=False,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    if len(ids) != PROMPT_TOKENS:
        raise RuntimeError(f"MLX tokenizer counted {len(ids)} tokens. Expected {PROMPT_TOKENS}.")
    return mx.array(ids)[None]


def prefill(lm, ids, chunk):
    cache = lm.make_cache()
    lm._position_ids = lm._rope_deltas = None
    n = ids.shape[1]
    t0 = time.perf_counter()
    for start in range(0, n - 1, chunk):
        lm(ids[:, start:min(start + chunk, n - 1)], cache=cache, skip_logits=True)
        mx.eval([entry.state for entry in cache])
    logits = lm(ids[:, -1:], cache=cache).logits[0, -1]
    mx.eval(logits, [entry.state for entry in cache])
    return time.perf_counter() - t0, logits, cache


@contextmanager
def instrument(lm, elapsed):
    def wrapper(original, name):
        def measure(self, *args, **kwargs):
            mx.eval(args[0])
            start = time.perf_counter()
            out = original(self, *args, **kwargs)
            mx.eval(out)
            elapsed[name] += time.perf_counter() - start
            return out
        return measure

    moe = lm.model.layers[0].mlp
    groups = {
        type(moe.switch_mlp): "routed experts",
        type(moe.shared_expert): "shared expert",
        lg.Qwen4ExpGatedDeltaNet: "GDN",
        lg.Qwen4ExpAttention: "attention",
        lg.Qwen4ExpPLELayer: "PLE",
        lg.Qwen4ExpGatedResidual: "hyper-connections",
    }
    with ExitStack() as stack:
        for cls, name in groups.items():
            stack.enter_context(patch.object(cls, "__call__", wrapper(cls.__call__, name)))
        yield


def profile(lm, ids, chunk):
    samples = defaultdict(list)
    elapsed = defaultdict(float)
    with instrument(lm, elapsed):
        for _ in range(5):
            elapsed.clear()
            total, logits, _ = prefill(lm, ids, chunk)
            if not mx.all(mx.isfinite(logits)).item():
                raise RuntimeError("Non-finite stock logits")
            elapsed["other"] = total - sum(elapsed.values())
            for name, dt in elapsed.items():
                samples[name].append(dt * 1000)
            samples["barrier total"].append(total * 1000)
    for name, values in samples.items():
        record(f"MLX component {name}", "instrumented prefill", values, "ms",
               control="MLX stock", notes={"chunk": chunk, "prompt_tokens": ids.shape[1]})


def set_patches(name):
    mlx_fast_gdn.uninstall()
    mlx_qsa_fastpath.uninstall()
    prefill_patches.configure(masked=name in ("masked-qsa", "combined-masked", "combined-full", "quality-full"),
                             ple=name in ("ple", "combined-masked", "combined-full", "quality-full"))
    if name in ("gdn", "combined", "combined-masked", "combined-full"):
        mlx_fast_gdn.install()
    if name in ("dense-qsa", "combined"):
        mlx_qsa_fastpath.install()


def time_case(lm, ids, name, chunk, start, reference=None, *, mapped=False):
    set_patches(name)
    prefill(lm, ids, chunk)
    samples = []
    for i in range(5):
        seconds, logits, _ = prefill(lm, ids, chunk)
        samples.append(ids.shape[1] / seconds)
        print(f"{name} chunk {chunk} sample {i + 1}: {samples[-1]:.0f} tok/s", flush=True)
    if not mx.all(mx.isfinite(logits)).item():
        raise RuntimeError(f"Non-finite logits: {name}")
    parity = {"greedy_token": int(mx.argmax(logits).item())}
    if reference is not None:
        logp = nn.log_softmax(reference.astype(mx.float32))
        logq = nn.log_softmax(logits.astype(mx.float32))
        parity["last_token_kl_full_vocab"] = mx.sum(mx.exp(logp) * (logp - logq)).item()
        parity["single_prompt_first_token_equal"] = parity["greedy_token"] == int(mx.argmax(reference).item())
    record(f"mapped PLE {name}" if mapped else name, "prefill", samples, "tok/s", control="MLX stock" if name != "stock" else None,
           parity=parity, notes={"chunk": chunk, "prompt_tokens": ids.shape[1], "before": start,
                                 "after": system_state(), "peak_bytes": mx.get_peak_memory()})
    return logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--cases", nargs="*", choices=("gdn", "dense-qsa", "masked-qsa", "ple", "combined", "combined-masked", "combined-full", "quality-full", "chunk"), default=[])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--mapped", action="store_true")
    args = parser.parse_args()
    lm, tokenizer, start = load_model(mapped=args.mapped)
    ids = ids_for(tokenizer)
    reference = time_case(lm, ids, "stock", args.chunk, start, mapped=args.mapped)
    if args.profile:
        profile(lm, ids, args.chunk)
    for case in args.cases:
        if case == "chunk":
            time_case(lm, ids, "stock", PROMPT_TOKENS, start, reference, mapped=args.mapped)
        else:
            case_chunk = PROMPT_TOKENS if case in ("combined-full", "quality-full") else args.chunk
            time_case(lm, ids, case, case_chunk, start, reference, mapped=args.mapped)
        reference = time_case(lm, ids, "stock", args.chunk, start, mapped=args.mapped)


if __name__ == "__main__":
    main()
