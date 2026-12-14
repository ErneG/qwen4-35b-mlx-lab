"""Bracket each decode change with patched ERN-649 controls."""

import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta as gd
from mlx_vlm.models.qwen4_exp import language as qwen

from bench import advance, engine, guard, host_state, load, prefill, record, stable_host


def packed_gdn(baseline, dtype):
    def forward(q, k, v, g, beta, state, mask=None):
        batch, steps, key_heads, key_width = k.shape
        value_heads, value_width = v.shape[2:]
        if steps != 1 or g.ndim != 3 or key_width != 128 or value_width % 8:
            return baseline(q, k, v, g, beta, state, mask)
        state = state.astype(dtype)
        if mask is not None or gd._gated_delta_kernel_packed is None:
            return stock_gdn(q, k, v, g, beta, state, mask)
        return gd._gated_delta_kernel_packed(
            inputs=[q, k, v, g, beta, state, steps],
            template=[
                ("InT", q.dtype), ("StT", dtype), ("Dk", key_width),
                ("Dv", value_width), ("Hk", key_heads), ("Hv", value_heads),
            ],
            grid=(32, value_width // 8, batch * value_heads),
            threadgroup=(32, 2, 1),
            output_shapes=[v.shape, state.shape],
            output_dtypes=[q.dtype, dtype],
        )
    return forward


# The installed kernel chooses the masked specialization based on the input.
stock_gdn = gd.gated_delta_kernel


def inject_decode(self, hidden_states, input_ids, mask, cache, position_ids):
    if hidden_states.shape[1] != 1:
        return stock_layer(self, hidden_states, input_ids, mask, cache, position_ids)
    if "ple" in self:
        hidden_states = hidden_states + self.ple(hidden_states, input_ids, cache, mask)
    mixed, residual, weights = self.attn_hyper_connection(hidden_states)
    if self.is_linear:
        branch = self.linear_attn(mixed, mask=mask, cache=cache)
    else:
        branch = self.self_attn(mixed, mask=mask, cache=cache, position_ids=position_ids)
    hidden_states = qwen._qwen4_inject(branch, residual, weights)
    mixed, residual, weights = self.mlp_hyper_connection(hidden_states)
    return qwen._qwen4_inject(self.mlp(mixed), residual, weights)


stock_layer = qwen.Qwen4ExpDecoderLayer.__call__


def compiled_qk(self, q, k):
    if q.shape[1] == 1:
        return qwen._qwen4_normalize_gated_delta_qk(q, k)
    return stock_normalize(self, q, k)


stock_normalize = qwen.Qwen4ExpGatedDeltaNet._normalize_qk

STATE_FORMATS = {"packed-fp32": mx.float32, "packed-fp16": mx.float16, "packed-bf16": mx.bfloat16}
CONFIGS = ("control", "glue", *STATE_FORMATS, "fp16-glue")


@contextmanager
def install(name):
    with ExitStack() as stack:
        if name in STATE_FORMATS or name == "fp16-glue":
            dtype = STATE_FORMATS["packed-fp16"] if name == "fp16-glue" else STATE_FORMATS[name]
            stack.enter_context(patch.object(gd, "gated_delta_kernel", packed_gdn(gd.gated_delta_kernel, dtype)))
        if name in ("glue", "fp16-glue"):
            stack.enter_context(patch.object(qwen.Qwen4ExpDecoderLayer, "__call__", inject_decode))
            stack.enter_context(patch.object(qwen.Qwen4ExpGatedDeltaNet, "_normalize_qk", compiled_qk))
        yield


def measure(lm, prompts, name, steps, output, pass_id):
    before = host_state()
    mx.clear_cache()
    mx.reset_peak_memory()
    started = time.perf_counter()
    cache, y = prefill(lm, prompts)
    mx.eval(y)
    prefill_s = time.perf_counter() - started
    batch = len(prompts)
    with install(name):
        y = advance(lm, cache, y, 8)
        samples = []
        for _ in range(6):
            guard()
            started = time.perf_counter()
            y = advance(lm, cache, y, steps)
            samples.append(batch * steps / (time.perf_counter() - started))
    guard()
    after = host_state()
    layer_index = next(i for i, layer in enumerate(lm.model.layers) if layer.is_linear)
    format_used = str(cache[layer_index][1].dtype)
    record(
        output, f"{name}-b{batch}/decode", statistics.median(samples), "tok/s", samples,
        "Separate cache and eight warm-up forwards for each leg. Six contiguous timed windows per leg.",
        control=f"control-b{batch}", pass_id=pass_id, batch=batch, steps=steps, samples=samples,
        host_before=before, host_after=after, valid=stable_host(before, after), prefill_s=prefill_s,
        peak_gib=mx.get_peak_memory() / 1024**3, state_dtype=format_used,
        output_token_range=[int(mx.min(y).item()), int(mx.max(y).item())],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8, help="decode steps in each timing window")
    parser.add_argument("--sequence", choices=CONFIGS, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch, args.steps) < 1:
        parser.error("Use a positive batch size and step count.")
    lm, tok = load()
    prompts = engine.bench_prompts(tok, args.batch)
    for index, name in enumerate(args.sequence):
        measure(lm, prompts, name, args.steps, args.output, index)


if __name__ == "__main__":
    main()
