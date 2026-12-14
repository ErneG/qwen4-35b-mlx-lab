"""Test prompt-only work cuts on fresh Qwen4 caches."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import time
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.qwen4_exp import language as lg

from measure import ROOT, record, system_state
from mlx_prefill import ids_for, load_model
from mlx_qsa_fastpath import fast_call
from parity import kl64
from prompt_spans import select_spans

CONFIG = Path(__file__).with_name("configs") / "prompt-sparsity.json"


@dataclass(frozen=True)
class Case:
    routes: int = 0
    bypass: int = 0
    keep: int = 0
    window: int = 0
    global_keys: int = 0
    select_after: int = 0
    embed: bool = False
    dense: bool = False


def select_hidden_rows(lm, ids, cache, case):
    """Keep the original positions and the full shallow attention cache."""
    model = lm.model
    inputs = ids[:, :-1]
    hidden = mx.tile(model.embed_tokens(inputs), (1, 1, model.args.hc_count))
    indices = mx.arange(inputs.shape[1], dtype=mx.int32)
    positions = mx.broadcast_to(indices[None, None], (3, 1, indices.size))
    for i, (layer, entry) in enumerate(zip(model.layers, cache)):
        if layer.is_linear:
            mask = lg._create_qwen3_5_ssm_mask(hidden, entry)
        else:
            mask = lg._create_qwen4_exp_attention_mask(hidden, entry)
        hidden = layer(hidden, inputs, mask=mask, cache=entry, position_ids=positions)
        if i + 1 == case.select_after:
            mixed = model.hyper_connection_mixer(hidden)[0].astype(mx.float32)
            query = mx.mean(mixed[-16:], axis=0)
            score = mixed @ query / mx.maximum(mx.linalg.norm(mixed, axis=-1), 1e-6)
            scaled = (score - mx.mean(score)) / mx.maximum(mx.std(score), 1e-6)
            signals = np.append(np.asarray(mx.clip(scaled, -3, 3)), 0.0)
            kept = select_spans(np.asarray(ids[0]), case.keep, signals)
            retained = mx.array(kept[:-1], dtype=mx.int32)
            hidden = hidden[:, retained]
            inputs = inputs[:, retained]
            positions = positions[..., retained]
    lm._rope_deltas = mx.zeros((1, 1), dtype=mx.int32)
    return inputs.shape[1] + 1


def embedding_scores(lm, ids, tokens):
    features = lm.model.embed_tokens(ids)[0].astype(mx.float32)
    features = features - mx.mean(features, axis=0)
    features = features / mx.maximum(mx.linalg.norm(features, axis=-1, keepdims=True), 1e-6)
    ends = np.r_[0:48, len(tokens) - 48:len(tokens)]
    _, first = np.unique(tokens[ends], return_index=True)
    query = features[mx.array(ends[first], dtype=mx.int32)]
    similar = features @ query.T
    counts = np.sum(tokens[:, None] == tokens[ends[first]][None], axis=0)
    scores = mx.max(similar / mx.array(np.sqrt(counts), dtype=mx.float32), axis=1)
    standardized = (scores - mx.mean(scores)) / mx.maximum(mx.std(scores), 1e-6)
    return np.asarray(mx.clip(standardized, -3, 3))


def bypass_layers(lm, count):
    eligible = [layer for layer in lm.model.layers[4:-4] if layer.is_linear]
    return {id(eligible[i]) for i in np.linspace(0, len(eligible) - 1, count, dtype=int)}


def score_global_blocks(indexer, x, raw_keys, key_positions, query_positions):
    """Score each complete block for the first query of each 256-row tile."""
    b, _, _ = x.shape
    ratio = indexer.compress_ratio
    d = indexer.head_dim
    usable = raw_keys.shape[1] // ratio * ratio
    pooled = raw_keys[:, :usable].reshape(b, usable // ratio, ratio, d)
    pooled = mx.mean(pooled.astype(mx.float32), axis=2).astype(raw_keys.dtype)
    keys = indexer.k_layernorm(pooled)[:, None]
    keys = indexer._apply_rope(keys, key_positions[..., :usable:ratio])
    q_heads = indexer.n_heads
    projected = indexer.index_qk_proj(x[:, ::256])[..., :q_heads * d]
    queries = indexer.q_layernorm(projected.reshape(b, -1, q_heads, d)).transpose(0, 2, 1, 3)
    queries = indexer._apply_rope(queries, query_positions[..., ::256])
    products = queries.astype(mx.float32) @ keys.astype(mx.float32).transpose(0, 1, 3, 2)
    scores = mx.sum(mx.maximum(products, 0), axis=1)
    return scores[0], keys


def recent_attention(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None,
                     *, window, global_keys):
    """Use tiled recent-key attention with 32 start keys and keep the stock KV state."""
    batch, length, _ = x.shape
    if position_ids is None:
        positions = self.indexer._default_position_ids(batch, cache.offset, length)
        position_ids = mx.broadcast_to(positions[None], (3, batch, length))
    indexer = self.indexer
    project = indexer.index_qk_proj
    size = indexer.head_dim
    if isinstance(project, nn.QuantizedLinear):
        raw_keys = mx.quantized_matmul(
            x, project.weight[-size:], project.scales[-size:], project.biases[-size:],
            transpose=True, group_size=project.group_size, bits=project.bits, mode=project.mode,
        )
    else:
        raw_keys = x @ project.weight[-size:].T
    history, positions = cache.update_indexer(raw_keys, position_ids)
    ratio = indexer.compress_ratio
    scores = None
    if global_keys and history.shape[1] > window + 32:
        scores, cache.index_block_keys = score_global_blocks(indexer, x, history, positions, position_ids)
        cache.index_block_ratio = ratio
    queries, keys, values, gate, _ = self._prepare_projected_qkv(
        self.q_proj(x), self.k_proj(x), self.v_proj(x), cache, position_ids,
        position_embeddings, None,
    )
    start = keys.shape[2] - length
    parts = []
    for first in range(0, length, 256):
        end = min(first + 256, length)
        right = start + end
        sink = min(32, right)
        left = max(sink, start + first - window + 1)
        key_positions = [mx.arange(sink)]
        if scores is not None:
            min_block = (sink + ratio - 1) // ratio
            max_block = left // ratio
            picks = min(global_keys // ratio, max_block - min_block)
            if picks > 0:
                scope = scores[first // 256, min_block:max_block]
                blocks = mx.argpartition(scope, kth=-picks)[-picks:] + min_block
                global_positions = ((mx.sort(blocks) * ratio)[:, None] + mx.arange(ratio)).reshape(-1)
                key_positions.append(global_positions)
        key_positions.append(mx.arange(left, right))
        global_prefix = sum(segment.size for segment in key_positions[:-1])
        key_positions = mx.concatenate(key_positions)
        query_positions = mx.arange(start + first, right)[:, None]
        visible = (key_positions <= query_positions) & (
            (mx.arange(key_positions.size) < global_prefix) | (key_positions > query_positions - window)
        )
        if global_prefix == sink:
            key_tile = mx.concatenate((keys[:, :, :sink], keys[:, :, left:right]), axis=2)
            value_tile = mx.concatenate((values[:, :, :sink], values[:, :, left:right]), axis=2)
        else:
            key_tile = keys[:, :, key_positions]
            value_tile = values[:, :, key_positions]
        parts.append(mx.fast.scaled_dot_product_attention(
            queries[:, :, first:end], key_tile, value_tile, scale=self.scale, mask=visible,
        ))
    output = mx.concatenate(parts, axis=2).transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return self.o_proj(output * mx.sigmoid(gate))


@contextmanager
def prompt_patches(lm, case, early_rows):
    with ExitStack() as stack:
        if case.routes:
            original_moe = lg.Qwen4ExpSparseMoeBlock.__call__

            def fewer_routes(block, x):
                if early_rows[0] == 0:
                    return original_moe(block, x)
                old_k = block.top_k
                block.top_k = case.routes
                try:
                    old = original_moe(block, x[:, :early_rows[0]])
                finally:
                    block.top_k = old_k
                if early_rows[0] == x.shape[1]:
                    return old
                recent = original_moe(block, x[:, early_rows[0]:])
                return mx.concatenate((old, recent), axis=1)

            stack.enter_context(patch.object(lg.Qwen4ExpSparseMoeBlock, "__call__", fewer_routes))
        if case.bypass:
            skipped = bypass_layers(lm, case.bypass)
            original_layer = lg.Qwen4ExpDecoderLayer.__call__

            def fewer_layers(layer, hidden, inputs, mask, cache, position_ids):
                cut = early_rows[0] if id(layer) in skipped else 0
                if cut == hidden.shape[1]:
                    return hidden
                if not cut:
                    return original_layer(layer, hidden, inputs, mask, cache, position_ids)
                tail = original_layer(
                    layer, hidden[:, cut:], inputs[:, cut:],
                    None if mask is None else mask[..., cut:], cache,
                    None if position_ids is None else position_ids[..., cut:],
                )
                return mx.concatenate((hidden[:, :cut], tail), axis=1)

            stack.enter_context(patch.object(lg.Qwen4ExpDecoderLayer, "__call__", fewer_layers))
        if case.window:
            def windowed(attn, *args, **kwargs):
                return recent_attention(attn, *args, **kwargs, window=case.window, global_keys=case.global_keys)

            stack.enter_context(patch.object(lg.Qwen4ExpAttention, "__call__", windowed))
        if case.dense:
            stack.enter_context(patch.object(lg.Qwen4ExpAttention, "__call__", fast_call))
        yield


def prefill(lm, ids, case, chunk):
    original_rows = ids.shape[1]
    start = time.perf_counter()
    select_hidden = case.select_after and original_rows > case.keep
    if case.keep and original_rows > case.keep and not select_hidden:
        tokens = np.asarray(ids[0])
        signals = embedding_scores(lm, ids, tokens) if case.embed else None
        rows = select_spans(tokens, case.keep, signals)
        ids = ids[:, mx.array(rows, dtype=mx.int32)]
    lm._position_ids = lm._rope_deltas = None
    cache = lm.make_cache()
    length = ids.shape[1]
    protected = min(64, max(2, length // 8))
    early_rows = [0]
    if select_hidden:
        length = select_hidden_rows(lm, ids, cache, case)
    elif length > 1:
        with prompt_patches(lm, case, early_rows):
            for first in range(0, length - 1, chunk):
                end = min(first + chunk, length - 1)
                early_rows[0] = max(0, min(end, length - protected) - first)
                lm(ids[:, first:end], cache=cache, skip_logits=True)
                mx.eval([entry.state for entry in cache])
    logits = lm(ids[:, -1:], cache=cache).logits[0, -1]
    mx.eval(logits, [entry.state for entry in cache])
    elapsed = time.perf_counter() - start
    row_counts = {
        i: cache[i].offset for i, layer in enumerate(lm.model.layers) if not layer.is_linear
    }
    for i, rows in row_counts.items():
        expected = original_rows if select_hidden and i < case.select_after else length
        if rows != expected:
            raise RuntimeError(f"Expected {expected} KV rows in layer {i}. Got {rows}.")
    return elapsed, logits, cache, length


def full_kl(stock, actual):
    p = nn.log_softmax(stock.astype(mx.float32))
    q = nn.log_softmax(actual.astype(mx.float32))
    return max(0.0, mx.sum(mx.exp(p) * (p - q)).item())


def time_case(lm, ids, name, case, chunk, count, reference=None):
    before = system_state()
    prefill(lm, ids, case, chunk)
    samples = []
    for _ in range(count):
        elapsed, logits, _, rows = prefill(lm, ids, case, chunk)
        if not mx.all(mx.isfinite(logits)).item():
            raise RuntimeError(f"{name} produced non-finite logits")
        samples.append(ids.shape[1] / elapsed)
        print(f"{name} {samples[-1]:.0f} tok/s ({rows} rows)", flush=True)
    parity = {"greedy_token": int(mx.argmax(logits).item())}
    if reference is not None:
        parity.update(top64_kl=kl64(reference, logits), full_kl=full_kl(reference, logits),
                      first_token_equal=parity["greedy_token"] == mx.argmax(reference).item())
    total_layers = len(lm.model.layers)
    full_depth_rows = min(64, max(2, rows // 8)) if case.bypass else rows
    raw_rows = rows + case.select_after / total_layers * (ids.shape[1] - rows)
    raw_rows -= (rows - full_depth_rows) * case.bypass / total_layers
    record(f"prompt {name}", "prefill", samples, "tok/s",
           control="prompt stock" if name != "stock" else None,
           parity=parity, notes={"before": before, "after": system_state(), "chunk": chunk,
                                 "model_rows": rows, "source_tokens": ids.shape[1],
                                 "rows_at_full_depth": full_depth_rows,
                                 "layer_weighted_rows": raw_rows,
                                 "raw_row_rate": [v * raw_rows / ids.shape[1] for v in samples],
                                 "peak_bytes": mx.get_peak_memory()})
    return logits


def main():
    config = json.loads(CONFIG.read_text())
    cases = {name: Case(**options) for name, options in config["cases"].items()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=list(cases))
    parser.add_argument("--chunk", type=int, default=config["stock_chunk"])
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    lm, tok, _ = load_model(mapped=True)
    if args.extended:
        passage = (ROOT / "long_context.txt").read_text()[:32000]
        messages = [{"role": "user", "content": "List five points from this document.\n\n" + passage}]
        rendered = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = mx.array(tok.encode(rendered, add_special_tokens=False))[None]
    else:
        ids = ids_for(tok)
    count = config["samples_per_case"]
    reference = time_case(lm, ids, "stock", Case(), args.chunk, count)
    for name in args.cases:
        time_case(lm, ids, name, cases[name], args.chunk, count, reference)
        reference = time_case(lm, ids, "stock", Case(), args.chunk, count)


if __name__ == "__main__":
    main()
