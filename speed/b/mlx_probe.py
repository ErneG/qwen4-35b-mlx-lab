#!/usr/bin/env python3
"""Time one greedy MLX stream with stock, DFlash2 and native MTP drafts."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
import statistics
import sys
import time
from types import MethodType

os.environ.update(HF_DATASETS_OFFLINE="1", HF_HUB_OFFLINE="1")

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.qwen4_exp.language import LanguageModel as Qwen4LanguageModel
from mlx_vlm.models.qwen4_exp.language import _QWEN4_BATCH_INVARIANT_FORWARD
from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.qwen4_exp_mtp import Model as MTPModel, ModelConfig as MTPConfig
from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import Qwen4ExpMTPSplitter
from mlx_vlm.speculative.utils import (
    make_speculative_batch,
    speculative_hidden_state,
    speculative_prefill_kwargs,
)
from mlx_vlm.utils import load_model_weights

from native import RUNS
from bench_splash import HERE, MODELS, append_measurement, check_resources, snapshot

MODEL = MODELS / "omlx-models/Qwen4-35B-A3B-MLX-8bit"
BF16 = MODELS / "Qwen4-35B-A3B"
DFLASH = MODELS / "Qwen4-35B-A3B-Dflash2"
sys.path.insert(0, str(HERE.parent / "a"))
from mapped_ple import install

sys.path.insert(0, str(HERE.parents[1] / "batch"))
import mlx_batch_decode as batch


def guard():
    if not os.environ.get("LANE_B_LOCKED"):
        raise RuntimeError("Run under gpu-lock with LANE_B_LOCKED=1")
    state = snapshot()
    check_resources(state)
    if "No thermal warning" not in state["thermal"]:
        raise RuntimeError(f"Thermal warning: {state['thermal']}")
    return state


def load_target():
    guard()
    mx.set_cache_limit(2 * 1024**3)
    mx.set_memory_limit(88 * 1024**3)
    model, _ = load(str(MODEL), lazy=True)
    lm = model.language_model
    install(lm, MODEL)
    lm.speculative_verify_dflash_hidden = MethodType(verify_dflash_hidden, lm)
    guard()
    return lm


def verify_dflash_hidden(lm, inputs, cache, layer_ids):
    """Capture DFlash states from the Qwen4 verifier that owns QSA and GDN rollback."""
    forward = _QWEN4_BATCH_INVARIANT_FORWARD
    observe = {id(lm.model.layers[index]) for index in layer_ids}
    captured = []
    original = forward._layer

    def observe_layer(layer, *args):
        state = original(layer, *args)
        if id(layer) in observe:
            captured.append(forward._hyper_connection(lm.model.hyper_connection_mixer, state))
        return state

    forward._layer = observe_layer
    try:
        hidden, _, transaction = lm.speculative_verify_hidden(inputs, cache)
    finally:
        del forward._layer
    if len(captured) != len(layer_ids):
        transaction.abort()
        raise RuntimeError("The Qwen4 verifier missed a requested layer")
    return captured, hidden, transaction


def argmax(logits):
    return mx.argmax(logits, axis=-1)


def tokens_from(path):
    return [int(word) for word in path.read_text().split()]


@contextmanager
def prefix_layers(lm, count):
    layers = lm.model.layers
    lm.model.layers = layers[:count]
    try:
        yield
    finally:
        lm.model.layers = layers


def plain(lm, prompt, output_length):
    cache, first = batch.prefill_rows(lm, [prompt])
    start = time.perf_counter()
    new = batch.decode(lm, cache, first, output_length)[0]
    mx.eval(new, [entry.state for entry in cache])
    elapsed = time.perf_counter() - start
    return {"tokens": new.tolist(), "seconds": elapsed,
            "cycles": output_length - 1, "timed_tokens": output_length - 1}


def speculative(lm, prompt, output_length, draft, kind, block):
    inputs = mx.array([prompt])
    cache = lm.make_cache()
    prefilled = lm(inputs, cache=cache, **speculative_prefill_kwargs(kind, draft))
    hidden = speculative_hidden_state(kind, prefilled)
    bonus = argmax(prefilled.logits[:, -1])
    mx.eval(hidden, bonus, [entry.state for entry in cache])
    decoder = make_speculative_batch(
        lm, draft, cache, hidden, draft_kind=kind, first_bonus=bonus,
        sampler=argmax, draft_block_size=block, greedy_sampling=True,
        prompt_tokens=inputs, shared_kv_states=getattr(prefilled, "shared_kv_states", None),
    )
    mx.eval(decoder.state)
    result = bonus.tolist()
    cycles = 0
    start = time.perf_counter()
    while len(result) < output_length:
        fresh = decoder.step([output_length - len(result)], [len(prompt) + len(result)])[0]
        if not fresh:
            raise RuntimeError("Speculative cycle made no progress")
        result.extend(fresh)
        cycles += 1
    mx.eval(decoder.state)
    elapsed = time.perf_counter() - start
    if len(result) != output_length:
        raise RuntimeError(f"Expected {output_length} tokens, got {len(result)}")
    return {"tokens": result, "cycles": cycles, "seconds": elapsed,
            "timed_tokens": output_length - 1}


def load_mtp():
    guard()
    config, weights = Qwen4ExpMTPSplitter().prepare(BF16, q_bits=8, q_group_size=64)
    draft = load_model_weights(MTPModel(MTPConfig.from_dict(config)), config, weights, BF16)
    return draft, "mtp"


def validate_draft(lm, draft, kind):
    source_type = lm.args.model_type
    if kind == "mtp" and isinstance(lm, Qwen4LanguageModel) and source_type == "qwen4_moe_text":
        # The checkpoint's alias already selected this Qwen4 implementation.
        lm.args.model_type = "qwen4_exp"
    try:
        validate_drafter_compatibility(lm, draft, kind)
    finally:
        lm.args.model_type = source_type


def load_dflash():
    guard()
    validate = DFlash2Config.validate

    def validate_supported_attention(config):
        # This version's shared DFlashAttention implements the causal mask.
        # Keep the config flag for attention construction after validation.
        causal = config.is_causal
        config.is_causal = False
        try:
            validate(config)
        finally:
            config.is_causal = causal

    DFlash2Config.validate = validate_supported_attention
    try:
        draft, kind = load_drafter(str(DFLASH), kind="dflash")
    finally:
        DFlash2Config.validate = validate
    if not draft.config.is_causal or not all(layer.self_attn.is_causal for layer in draft.layers):
        raise RuntimeError("The loaded DFlash2 draft did not keep checkpoint causality")
    return draft, kind


def shortlist(lm, n):
    """Use train traces for a draft-only subset. The target still scores the full vocabulary."""
    data = json.loads((RUNS / "mlx-thinking-traces.json").read_text())
    counts = Counter(token for prompt in data["train"] for token in prompt["generated"])
    ids = mx.array([token for token, _ in counts.most_common(n)], mx.int32)
    full = lm.lm_head
    weight, scales, biases = full.weight[ids], full.scales[ids], full.biases[ids]
    mx.eval(weight, scales, biases)

    def score_scatter(hidden):
        scores = mx.quantized_matmul(hidden, weight, scales, biases, transpose=True,
                                     group_size=full.group_size, bits=full.bits, mode=full.mode)
        blocked = mx.full((*scores.shape[:-1], full.weight.shape[0]), -float("inf"), dtype=scores.dtype)
        blocked[..., ids] = scores
        return blocked

    return score_scatter, int(ids.size)


def speed(lm, rows, out, length, variants):
    if variants[0] != "plain":
        variants = ["plain", *variants]
    measurements = {}
    draft_models = {}
    lm_head_fn = None

    def get_draft(name):
        nonlocal lm_head_fn
        family = name.partition("-")[0]
        if family not in draft_models:
            guard()
            if family == "mtp":
                draft_models[family] = load_mtp()
                lm_head_fn = type(draft_models[family][0]).bind
            else:
                draft_models[family] = load_dflash()
            validate_draft(lm, *draft_models[family])
        return draft_models[family]

    controls = {}
    for pass_number, variant in enumerate(variants):
        label = f"{variant}-{pass_number}"
        before = guard()
        samples = []
        block = None
        if variant.startswith(("mtp-", "dflash-")):
            parts = variant.split("-")
            block = int(parts[1])
            draft, kind = get_draft(variant)
            draft.prefer_requested_block_size = True
            if kind == "mtp" and len(parts) == 3:
                scorer, vocab = shortlist(lm, 4096)

                def bind_short(self, target):
                    lm_head_fn(self, target)
                    self._lm_head_fn = scorer
                    return self

                type(draft).bind = bind_short
                print(f"MTP draft vocabulary has {vocab} tokens", flush=True)
        def generate(prompt, count):
            if variant.startswith("exit-"):
                with prefix_layers(lm, int(variant.split("-")[1])):
                    return plain(lm, prompt, count)
            if block is None:
                return plain(lm, prompt, count)
            return speculative(lm, prompt, count, draft, kind, block)

        generate(rows[0][1], min(length, 18))
        for name, prompt in rows:
            guard()
            sample = generate(prompt, length)
            sample["prompt"] = name
            sample["tok_s"] = sample["timed_tokens"] / sample["seconds"]
            sample["tok_cycle"] = sample["timed_tokens"] / sample["cycles"]
            if variant == "plain" and name not in controls:
                controls[name] = sample["tokens"]
            sample["prefix_match"] = next((i for i, (a, b) in enumerate(
                zip(controls.get(name, []), sample["tokens"])) if a != b), length)
            samples.append(sample)
        if variant.startswith("mtp-") and lm_head_fn is not None:
            type(draft).bind = lm_head_fn
        after = guard()
        if before["thermal"] != after["thermal"]:
            raise RuntimeError("Thermal state changed during timing")
        parity = {"n": len(samples), "exact": sum(r["prefix_match"] == length for r in samples),
                  "tokens_per_prompt": length}
        measurements[label] = {"samples": samples, "before": before, "after": after,
                               "peak_gib": mx.get_peak_memory() / 1024**3, "parity": parity}
        out.write_text(json.dumps(measurements, indent=2) + "\n")
        for field, metric, unit in (("tok_s", "MLX thinking decode", "tok/s"),
                                    ("tok_cycle", "tokens per cycle", "tok/cycle")):
            values = [r[field] for r in samples]
            append_measurement(label, metric, values, unit, "MLX plain", parity, out.name)
            print(f"{label} {statistics.median(values):.3f} {unit} "
                  f"[{min(values):.3f}, {max(values):.3f}] {parity}", flush=True)
        mx.clear_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    out = RUNS / f"{args.name}.json"
    if out.exists() or args.tokens < 2:
        raise ValueError("Use a fresh output name and at least two tokens")
    rows = [(path.stem, tokens_from(path))
            for path in sorted((RUNS / "speed-prompts").glob("reason-*.txt"))[:args.n]]
    if len(rows) < 6:
        raise ValueError("Prepare at least six prompts for thinking-on decode")
    speed(load_target(), rows, out, args.tokens, args.variants)


if __name__ == "__main__":
    main()
