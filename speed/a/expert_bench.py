"""Compare one real Qwen4 routed expert layer with packed gate/up projections."""

import argparse
import json
from statistics import median
import sys
import time

import mlx.core as mx
from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

from measure import ROOT, record, system_state

sys.path.insert(0, str(ROOT / "prefill"))
from mlx_layer_bench import D, TextConfig, load_layer


def time_case(call, n=5):
    mx.eval(call())
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        mx.eval(call())
        samples.append((time.perf_counter() - start) * 1000)
    return samples


def gather(values, packed, indices):
    return mx.gather_qmm(values, packed[0], packed[1], packed[2], rhs_indices=indices,
                         transpose=True, group_size=64, bits=8, sorted_indices=True)


def pack_pair(up, gate):
    return tuple(mx.concatenate([getattr(layer, name) for layer in (up, gate)], axis=1)
                 for name in ("weight", "scales", "biases"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[2048, 4294])
    args = parser.parse_args()
    before = system_state()
    if "AC Power" not in before["power"] or int(before["memory"].split()[-1].rstrip("%")) < 15:
        raise RuntimeError("Run on AC power with normal memory pressure")
    cfg = json.loads((D / "config.json").read_text())
    layer = load_layer(TextConfig.from_dict(cfg["text_config"]), 4, cfg["quantization"])
    layer.eval()
    block = layer.mlp
    experts = block.switch_mlp
    pair = pack_pair(experts.up_proj, experts.gate_proj)
    mx.eval(pair)
    mx.random.seed(655)
    for length in args.tokens:
        x = (mx.random.normal((1, length, cfg["text_config"]["hidden_size"])) * 0.5).astype(mx.bfloat16)
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        idx = mx.argpartition(gates, kth=-block.top_k, axis=-1)[..., -block.top_k:]
        mx.eval(x, idx)

        def stock():
            return experts(x, idx)

        def packed():
            values, sorted_idx, unsort = _gather_sort(mx.expand_dims(x, (-2, -3)), idx)
            up, gate = mx.split(gather(values, pair, sorted_idx), 2, axis=-1)
            mixed = experts.activation(up, gate)
            result = experts.down_proj(mixed, sorted_idx, sorted_indices=True)
            return _scatter_unsort(result, unsort, idx.shape).squeeze(-2)

        a = time_case(stock)
        b = time_case(packed)
        c = time_case(stock)
        reference = stock()
        test = packed()
        diff = test.astype(mx.float32) - reference.astype(mx.float32)
        parity = {"exact": bool(mx.array_equal(reference, test).item()),
                  "max_abs": mx.max(mx.abs(diff)).item(),
                  "relative_l2": (mx.linalg.norm(diff) / mx.linalg.norm(reference.astype(mx.float32))).item()}
        notes = {"length": length, "before": before, "after": system_state(),
                 "control_before_ms": median(a), "control_after_ms": median(c)}
        record("stock routed experts", "layer time", a, "ms", notes=notes)
        record("packed gate/up routed experts", "layer time", b, "ms", control="stock routed experts", parity=parity, notes=notes)
        record("stock routed experts", "layer time", c, "ms", notes=notes)


if __name__ == "__main__":
    main()
