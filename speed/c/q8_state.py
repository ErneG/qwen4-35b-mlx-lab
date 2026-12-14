"""Use row-wise int8 storage for one-token gated delta recurrence."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import mlx.core as mx

from bench import GIB, advance, engine, guard, host_state, load, prefill, record, stable_host
from levers import gd, packed_gdn


SOURCE = r"""
    constexpr uint Words = 33;
    constexpr uint Keys = 128;
    uint lane = thread_index_in_simdgroup;
    uint value_row = thread_position_in_grid.y;
    uint head_index = thread_position_in_grid.z;
    uint batch_index = head_index / Hv;
    uint head = head_index % Hv;
    uint key_head = head / (Hv / Hk);
    uint key_offset = (batch_index * Hk + key_head) * Keys + lane * 4;
    uint row = head_index * Dv + value_row;
    uint packed_row = row * Words;
    float states[4];
    if (Packed) {
        uint word = uint(previous[packed_row + lane]);
        uint scale_bits = lane == 0 ? uint(previous[packed_row + 32]) : 0;
        float scale = as_type<float>(simd_broadcast(scale_bits, 0));
        for (uint j = 0; j < 4; ++j) {
            states[j] = float(as_type<char>(uchar(word >> (j * 8)))) * scale;
        }
    } else {
        for (uint j = 0; j < 4; ++j) {
            states[j] = float(previous[row * Keys + lane * 4 + j]);
        }
    }

    bool active = !Masked || row_mask[batch_index];
    float decay = active ? float(gate[head_index]) : 1.0f;
    float memory = 0.0f;
    float keys[4];
    for (uint j = 0; j < 4; ++j) {
        keys[j] = float(k[key_offset + j]);
        states[j] *= decay;
        memory += states[j] * keys[j];
    }
    memory = simd_sum(memory);
    float delta = active ? (float(v[row]) - memory) * float(beta[head_index]) : 0.0f;
    float output = 0.0f;
    float largest = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        states[j] += keys[j] * delta;
        output += states[j] * float(q[key_offset + j]);
        largest = max(largest, abs(states[j]));
    }
    output = simd_sum(output);
    largest = simd_max(largest);
    float scale = largest * (1.0f / 127.0f);
    float inv = largest == 0.0f ? 0.0f : 127.0f / largest;
    uint word = 0;
    for (uint j = 0; j < 4; ++j) {
        char quantized = char(clamp(rint(states[j] * inv), -127.0f, 127.0f));
        word |= uint(as_type<uchar>(quantized)) << (j * 8);
    }
    stored[packed_row + lane] = word;
    if (lane == 0) {
        y[row] = InT(active ? output : 0.0f);
        stored[packed_row + 32] = as_type<uint>(scale);
    }
"""

KERNEL = mx.fast.metal_kernel(
    name="qwen4_delta_int8_rows",
    input_names=["q", "k", "v", "gate", "beta", "previous", "row_mask"],
    output_names=["y", "stored"],
    source=SOURCE,
)


def quantized_gdn(baseline):
    def update(q, k, v, g, beta, state, mask=None):
        batch, steps, key_heads, key_width = k.shape
        value_heads, value_width = v.shape[2:]
        packed = state.dtype == mx.uint32
        if steps != 1 or key_width != 128 or g.ndim != 3:
            if packed:
                raise ValueError("The compressed cache needs a scalar gate and one token per step.")
            return baseline(q, k, v, g, beta, state, mask)
        if mask is None:
            row_mask = mx.array([True])
        else:
            row_mask = mask.reshape(batch).astype(mx.bool_)
        return KERNEL(
            inputs=[q, k, v, g, beta, state, row_mask],
            template=[
                ("InT", q.dtype), ("Packed", packed), ("Masked", mask is not None),
                ("Hk", key_heads), ("Hv", value_heads), ("Dv", value_width),
            ],
            grid=(32, value_width, batch * value_heads),
            threadgroup=(32, 4, 1),
            output_shapes=[v.shape, (batch, value_heads, value_width, 33)],
            output_dtypes=[q.dtype, mx.uint32],
        )
    return update


@mx.compile
def pack_state(state):
    amax = mx.max(mx.abs(state), axis=-1, keepdims=True)
    inverse = 127.0 / mx.maximum(amax, 1e-30)
    values = mx.clip(mx.round(state * inverse), -127, 127).astype(mx.int8).view(mx.uint8)
    values = values.reshape(*state.shape[:-1], 32, 4).astype(mx.uint32)
    words = values[..., 0] | (values[..., 1] << 8) | (values[..., 2] << 16) | (values[..., 3] << 24)
    return mx.concatenate([words, (amax / 127.0).view(mx.uint32)], axis=-1)


def pack_prefill(lm, cache):
    for layer, entry in zip(lm.model.layers, cache):
        if layer.is_linear:
            entry[1] = pack_state(entry[1].astype(mx.float32))
    mx.eval([entry.state for entry in cache])


@contextmanager
def install(name):
    current = gd.gated_delta_kernel
    update = {
        "fp32": current,
        "fp16": packed_gdn(current, mx.float16),
        "q8": quantized_gdn(current),
    }[name]
    with patch.object(gd, "gated_delta_kernel", update):
        yield


def micro(batch, output):
    mx.random.seed(657)

    def fp32(q, k, v, g, beta, state):
        y, updated = mx.fast.gated_delta_update(q, k, v, g, beta, initial_state=state)
        return y.astype(q.dtype), updated

    updates = {"fp32": fp32, "fp16": packed_gdn(fp32, mx.float16), "q8": quantized_gdn(fp32)}
    shape = (batch, 1, 16, 128)
    examples = []
    for _ in range(12):
        q, k = (mx.random.normal(shape).astype(mx.bfloat16) / 128**0.5 for _ in range(2))
        v = mx.random.normal((batch, 1, 32, 128)).astype(mx.bfloat16)
        g = mx.random.uniform(0.85, 1.0, (batch, 1, 32))
        beta = mx.random.uniform(0.3, 0.7, (batch, 1, 32)).astype(mx.bfloat16)
        examples.append((q, k, v, g, beta))
    start_state = mx.zeros((batch, 32, 128, 128), mx.float32)
    mx.eval(start_state, examples)
    golden = None
    for name in ("fp32", "fp16", "fp32", "q8", "fp32"):
        update = updates[name]
        before = host_state()
        y, warm = update(*examples[0], start_state)
        mx.eval(y, warm)
        samples = []
        for _ in range(6):
            guard()
            state = warm
            start = time.perf_counter()
            for inputs in examples:
                y, state = update(*inputs, state)
                mx.async_eval(y, state)
            mx.eval(y, state)
            samples.append(1000 * (time.perf_counter() - start) / len(examples))
        if golden is None:
            golden = y
        diff = y.astype(mx.float32) - golden.astype(mx.float32)
        error = float((mx.linalg.norm(diff) / mx.linalg.norm(golden.astype(mx.float32))).item())
        after = host_state()
        record(
            output, f"{name}-b{batch}/recurrent-ms", statistics.median(samples), "ms", samples,
            "One recurrent layer. Twelve distinct synthetic recurrence inputs per sample.",
            batch=batch, control="fp32", samples=samples, state_bytes=state.nbytes,
            parity={"relative_output_l2_after_13_steps": error}, host_before=before, host_after=after,
            valid=stable_host(before, after),
        )


def live(batch, names, output):
    lm, tok = load()
    ids = engine.bench_prompts(tok, batch)
    for name in names:
        before = host_state()
        mx.clear_cache()
        mx.reset_peak_memory()
        cache, token = prefill(lm, ids)
        samples = []
        with install(name):
            token = advance(lm, cache, token, 8)
            for _ in range(6):
                guard()
                start = time.perf_counter()
                token = advance(lm, cache, token, 4)
                samples.append(batch * 4 / (time.perf_counter() - start))
        after = host_state()
        layer = next(i for i, layer in enumerate(lm.model.layers) if layer.is_linear)
        record(
            output, f"{name}-b{batch}/decode", statistics.median(samples), "tok/s", samples,
            "Eight warm-up forwards. Four more forwards per timing window. Stock prefill.",
            control=f"fp32-b{batch}", batch=batch, samples=samples, host_before=before, host_after=after,
            valid=stable_host(before, after), peak_gib=mx.get_peak_memory() / GIB,
            state_bytes=cache[layer][1].nbytes, token_range=[int(mx.min(token).item()), int(mx.max(token).item())],
        )
        del cache, token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", nargs="+", choices=("fp32", "fp16", "q8"))
    args = parser.parse_args()
    if args.sequence:
        live(args.batch, args.sequence, args.output)
    else:
        micro(args.batch, args.output)


if __name__ == "__main__":
    main()
