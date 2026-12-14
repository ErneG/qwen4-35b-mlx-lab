#!/usr/bin/env python3
"""Compare Q8_0 expert reads with a fused Huffman decoder on Metal."""

import argparse
import heapq
import json
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

from bench_splash import MODELS, append_measurement
from mlx_probe import RUNS, guard

TILE = 512
WEIGHTS = MODELS / "Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"


def build_table(histogram):
    queue = [(int(count) + 1, (symbol,)) for symbol, count in enumerate(histogram)]
    heapq.heapify(queue)
    depths = np.zeros(256, dtype=np.uint32)
    while len(queue) > 1:
        left, right = heapq.heappop(queue), heapq.heappop(queue)
        combined = left[1] + right[1]
        depths[list(combined)] += 1
        heapq.heappush(queue, (left[0] + right[0], combined))
    width = int(depths.max())
    if width > 16:
        raise ValueError(f"Code lengths up to {width} bits are too wide")
    values = np.zeros(256, dtype=np.uint32)
    decoder = np.zeros(1 << width, dtype=np.uint16)
    offset, previous = 0, 0
    for symbol in np.argsort(depths, kind="stable"):
        length = int(depths[symbol])
        offset <<= length - previous
        lsb = int(f"{offset:0{length}b}"[::-1], 2)
        values[symbol] = lsb
        decoder[lsb::1 << length] = (length << 8) | int(symbol)
        offset += 1
        previous = length
    if (decoder == 0).any():
        raise RuntimeError("The lookup table has unassigned bit patterns")
    return values, depths, decoder, width


def pack(values, codes, lengths):
    bits = int(lengths[values].sum(dtype=np.uint64))
    output = np.zeros((bits + 31) // 32 + 1, dtype=np.uint32)
    starts = np.empty(len(values) // TILE, dtype=np.uint32)
    first_bit = 0
    for offset in range(0, len(values), 1 << 20):
        run = values[offset:offset + (1 << 20)]
        width = lengths[run]
        code = codes[run]
        end = np.cumsum(width, dtype=np.uint32) + first_bit
        position = end - width
        segment = offset // TILE
        starts[segment:segment + len(run) // TILE] = position[::TILE]
        word = position >> 5
        shift = position & 31
        np.bitwise_or.at(output, word, code << shift)
        cross = shift + width > 32
        np.bitwise_or.at(output, word[cross] + 1, code[cross] >> (32 - shift[cross]))
        first_bit = int(end[-1])
    return output, starts


HUFFMAN = """
uint tile = thread_position_in_grid.x;
uint base = tile * 512u;
uint first = base % Width;
uint bit = starts[tile];
float total = 0.0f;
uint errors = 0;
for (uint group = 0; group < 16; ++group) {
    float sum = 0.0f;
    for (uint j = 0; j < 32; ++j) {
        uint word = bit >> 5;
        uint shift = bit & 31;
        uint peek = src[word] >> shift;
        if (shift) peek |= src[word + 1] << (32 - shift);
        ushort entry = table[peek & ((1u << Lookup) - 1u)];
        bit += entry >> 8;
        uchar encoded = uchar(entry);
        if (Verify) errors += uint(encoded != reference[base + 32u * group + j]);
        sum = fma(float(as_type<char>(encoded)), activations[first + 32u * group + j], sum);
    }
    total = fma(float(scales[(base >> 5) + group]), sum, total);
}
result[tile] = total;
if (Verify) mismatches[tile] = errors;
"""

RAW = """
uint tile = thread_position_in_grid.x;
uint base = tile * 512u;
uint first = base % Width;
float total = 0.0f;
for (uint group = 0; group < 16; ++group) {
    float sum = 0.0f;
    for (uint j = 0; j < 32; ++j)
        sum = fma(float(as_type<char>(src[base + 32u * group + j])),
                  activations[first + 32u * group + j], sum);
    total = fma(float(scales[(base >> 5) + group]), sum, total);
}
result[tile] = total;
"""


def benchmark(raw, scale, packed, starts, table, width, lookup):
    value, d, coded, pos, lut = (mx.array(x) for x in (raw, scale, packed, starts, table))
    x = mx.random.normal((width,))
    mx.eval(value, d, coded, pos, lut, x)
    tiles = len(raw) // TILE
    base = mx.fast.metal_kernel(
        name="q8_expert_dot", input_names=["src", "scales", "activations"],
        output_names=["result"], source=RAW,
    )
    compressed = mx.fast.metal_kernel(
        name="huffman_expert_dot", input_names=["src", "scales", "activations", "starts", "table", "reference"],
        output_names=["result", "mismatches"], source=HUFFMAN,
    )

    def control():
        return base(inputs=[value, d, x], template=[("Width", width)],
                    grid=(tiles, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(tiles,)], output_dtypes=[mx.float32])[0]

    def candidate(verify=False):
        return compressed(inputs=[coded, d, x, pos, lut, value],
                          template=[("Width", width), ("Lookup", lookup), ("Verify", verify)],
                          grid=(tiles, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(tiles,), (tiles if verify else 1,)],
                          output_dtypes=[mx.float32, mx.uint32])

    ref = control()
    decoded, errors = candidate(True)
    if mx.sum(errors).item() or not mx.array_equal(ref, decoded).item():
        raise RuntimeError("The coded kernel changed a weight or a dot product")
    if not mx.array_equal(ref, candidate()[0]).item():
        raise RuntimeError("The timed kernel changed a dot product")

    measurements = {"control-a": [], "huffman": [], "control-b": []}
    for _ in range(9):
        guard()
        for name, run in (("control-a", control), ("huffman", candidate), ("control-b", control)):
            start = time.perf_counter()
            mx.eval(run())
            measurements[name].append((time.perf_counter() - start) * 1000)
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=64)
    args = parser.parse_args()
    before = guard()
    sys.path.append(str(MODELS / "rt/venv-gguf/lib/python3.12/site-packages"))
    from gguf import GGUFReader

    tensors = GGUFReader(WEIGHTS).tensors
    experts = [tensor for tensor in tensors if "_exps." in tensor.name]
    rng = np.random.default_rng(656)
    global_hist = np.zeros(256, dtype=np.int64)
    entropy = []
    for tensor in experts:
        blocks = tensor.data.reshape(-1, 34)
        sample = blocks[rng.integers(len(blocks), size=1024), 2:]
        histogram = np.bincount(sample.reshape(-1), minlength=256)
        global_hist += histogram
        p = histogram[histogram > 0] / sample.size
        entropy.append(float(-np.dot(p, np.log2(p))))
    pooled = global_hist[global_hist > 0] / global_hist.sum()
    tensor = next(t for t in experts if t.name == "blk.10.ffn_gate_exps.weight")
    width, rows, available = map(int, tensor.shape)
    if tensor.n_elements * 34 // 32 != tensor.n_bytes or width % TILE or not 1 <= args.experts <= available:
        raise ValueError("Expected Q8_0, a whole number of tiles and valid experts")
    blocks = tensor.data.reshape(available, rows, width // 32, 34)[:args.experts]
    scales = np.ascontiguousarray(blocks[..., :2]).view(np.float16).reshape(-1)
    values = np.ascontiguousarray(blocks[..., 2:]).reshape(-1)
    huffman = build_table(np.bincount(values, minlength=256))
    packed, starts = pack(values, *huffman[:2])
    raw_bytes = values.nbytes + scales.nbytes
    coded_bytes = packed.nbytes + starts.nbytes + scales.nbytes + huffman[2].nbytes
    timing = benchmark(values, scales, packed, starts, huffman[2], width, huffman[3])
    after = guard()
    if after["thermal"] != before["thermal"]:
        raise RuntimeError("Thermal state changed")
    result = {"tensor": tensor.name, "experts": args.experts, "weights": int(values.size),
              "raw_bytes": raw_bytes, "coded_bytes": coded_bytes, "max_code_bits": huffman[3],
              "entropy_bits": entropy, "pooled_entropy_bits": float(-np.dot(pooled, np.log2(pooled))),
              "times_ms": timing, "before": before, "after": after,
              "mismatches": 0}
    filename = "huffman-expert-metal.json"
    (RUNS / filename).write_text(json.dumps(result, indent=2) + "\n")
    append_measurement("expert Huffman", "sample entropy by tensor", entropy, "bits/weight",
                       "Q8_0", None, filename)
    append_measurement("expert Huffman", "packed weight bytes", [coded_bytes / raw_bytes],
                       "fraction of Q8_0", "Q8_0", {"weight_mismatches": 0}, filename)
    for name, values in timing.items():
        append_measurement(f"expert Huffman {name}", "fused dot", values, "ms",
                           "same Q8_0 tile", {"weight_mismatches": 0}, filename)
        print(f"{name} {statistics.median(values):.3f} ms [{min(values):.3f}, {max(values):.3f}]")
    print(f"{coded_bytes}/{raw_bytes} bytes. Median tensor entropy {statistics.median(entropy):.3f}.")


if __name__ == "__main__":
    main()
