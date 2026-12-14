"""Private greedy batch experiment. Never install a patch in a running server."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from block_state import guard, make_verifier, require
from draft_trace import digest
from paired import MODELS

ADAPTER = MODELS / "heretic-runs/r4/ad/expo40-ls30"
SHA = "cf54663e99215d5a44b27917c1dae16e7fb2959b015bf0af3373cdb5841220dc"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def load_model(stock):
    from bench import ROOT, engine, load
    lm, tok = load("mapped")
    identity = {"model": engine.D.name, "adapter": None, "embedding": "mapped"}
    if not stock:
        sys.path.insert(0, str(ROOT / "heretic"))
        from lora_kl import load_adapter
        require(digest(ADAPTER / "adapter_model.safetensors") == SHA, "Adapter mismatch")
        wrapped = load_adapter(lm, ADAPTER)
        require(len(wrapped) == 170, "Incomplete adapter")
        identity.update(adapter=ADAPTER.name, sha256=SHA, modules=len(wrapped))
    lm.eval()
    print(identity, flush=True)
    return lm, tok, identity


class Delayed:
    """One owner per fixed batch. The last accepted prefix stays pending until flush."""

    def __init__(self, mx, batch, *, nax=False, bounded_state=False):
        require(not bounded_state or nax, "Bounded state needs NAX")
        self.output_only = None
        if nax:
            from nax_decode import make_delayed, make_output_only
            self.kernel = make_delayed(mx)
            if bounded_state:
                self.output_only = make_output_only(mx)
                self.stats = dict(group_size=2, flushes=0, groups=0, output_calls=0,
                                  midstream_abort_after=0)
        else:
            self.kernel = make_verifier(mx)
        self.mx = mx
        self.pending = {}
        self.keep = mx.zeros((batch,), dtype=mx.int32)

    def update(self, q, k, v, a, b, A_log, dt_bias, *, mask, use_kernel, cache):
        from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta
        require(mask is None and use_kernel and cache.history_capacity == q.shape[1] == 2,
                "Expected two unmasked verification inputs")
        key = id(cache)
        require(key not in self.staged, "Repeated recurrent update")
        g, beta = _compute_g_beta(A_log, a, b, dt_bias)
        block = (k, v, g, beta)
        if self.output_only is not None:
            require(not self.pending, "Pending prefix during bounded verification")
            committed = cache[1]
            out = self.output_only(q, *block, committed)
            self.stats["output_calls"] += 1
        else:
            previous = self.pending[key][1] if self.pending else block
            out, committed = self.kernel((q, *block), previous, cache[1], self.keep)
        self.staged[key] = (cache, block, committed)
        return out, committed

    def begin(self):
        # A transaction pins the state of all layers. Finish the last accepted
        # prefix in small groups before the next transaction can take a snapshot.
        if self.output_only is not None and self.pending:
            self.flush()
        self.staged = {}

    def prepare(self, lengths):
        require(len(self.staged) == 30 and len(lengths) == self.keep.size and
                all(0 <= n <= 2 for n in lengths), "Incomplete verification")
        self.next_keep = self.mx.array(lengths, dtype=self.mx.int32)

    def publish(self):
        if self.output_only is None:
            for cache, _, state in self.staged.values():
                cache[1] = state
        self.keep = self.next_keep
        self.pending = {key: (cache, block) for key, (cache, block, _) in self.staged.items()}
        self.staged.clear()

    def flush(self):
        # The flush kernel does not dereference q. Use k as a shape-compatible input.
        if self.output_only is not None:
            if not self.pending:
                return
            keys = list(self.pending)
            size = self.stats["group_size"]
            for start in range(0, len(keys), size):
                group = keys[start:start+size]
                states = []
                for key in group:
                    cache, block = self.pending[key]
                    _, state = self.kernel((block[0], *block), block, cache[1], self.keep, flush=True)
                    states.append(state)
                self.mx.eval(states)
                for key, state in zip(group, states, strict=True):
                    cache, _ = self.pending.pop(key)
                    cache[1] = state
                self.stats["groups"] += 1
            self.stats["flushes"] += 1
        else:
            for cache, block in self.pending.values():
                _, cache[1] = self.kernel((block[0], *block), block, cache[1], self.keep, flush=True)
            self.pending.clear()
        self.keep = self.mx.zeros_like(self.keep)


def split_projection(linear, x):
    import mlx.core as mx
    if x.ndim != 3 or x.shape[1] == 1:
        return linear(x)
    return mx.concatenate([linear(mx.contiguous(x[:, i:i+1])) for i in range(x.shape[1])], axis=1)


def trim_right(cache, padding):
    cache.prepare(right_padding=padding)
    cache.finalize()


class InjectedAbort(InterruptedError):
    pass


def invalidate_decode_padding(cache):
    """Drop the temporary per-layer mask after a speculative append or rollback."""
    # Split attention computed its own mask for each layer before the transaction
    # rolled back unused positions. Ordinary Qwen4 refreshes only the first layer.
    for entry in cache:
        if hasattr(entry, "_qwen3_5_decode_left_padding"):
            del entry._qwen3_5_decode_left_padding


def verify(lm, cache, bonus, proposal, remaining, delayed, abort=False, *, choose=None):
    import mlx.core as mx
    from mlx_vlm.models.qwen3_5 import language
    from mlx_vlm.speculative.cache_state import start_speculative_cache
    inputs = mx.concatenate((bonus, proposal), axis=1)
    position = cache[lm.model.fa_idx].offset[:, None] + mx.arange(2)[None, :]
    scope = nullcontext()
    if delayed:
        delayed.begin()
        scope = patch.object(language, "gated_delta_update", delayed.update)
    try:
        with start_speculative_cache(cache, 2) as transaction, scope:
            target = lm(inputs, cache=cache, return_hidden=True, position_ids=position)
            tokens = (mx.argmax(target.logits, axis=-1) if choose is None
                      else choose(target.logits, proposal, remaining))
            accepted = (tokens[:, 0] == proposal[:, 0]).astype(mx.int32)
            lengths = [min(n, a + 1) for n, a in zip(remaining, accepted.tolist(), strict=True)]
            if delayed:
                delayed.prepare(lengths)
            if abort:
                raise InjectedAbort("Injected abort")
            transaction.commit(lengths)
    except BaseException:
        if delayed:
            delayed.staged.clear()
        raise
    finally:
        invalidate_decode_padding(cache)
    if delayed:
        delayed.publish()
    idx = mx.array([max(n-1, 0) for n in lengths], dtype=mx.int32)[:, None]
    next_token = mx.take_along_axis(tokens, idx, axis=1)
    hidden = mx.take_along_axis(target.hidden_states[0], idx[..., None], axis=1)
    return mx.where(mx.array(lengths)[:, None] > 0, next_token, bonus), hidden, tokens, lengths


def prompts(tok, batch):
    from bench import engine
    from draft_terminal import fixtures
    from moe_surgery import chat_ids
    from work_quality import panel
    rows = [("terminal/" + name, prompt) for name, prompt, *_ in fixtures()]
    rows += [(name, prompt) for name, prompt, _ in panel(6) if name not in ("cold", "warm")]
    rows = rows[:batch]
    return ([name for name, _ in rows] + [f"text/{i}" for i in range(batch-len(rows))],
            [chat_ids(tok, prompt) for _, prompt in rows] + engine.bench_prompts(tok, batch-len(rows)))


def state_hashes(lm, cache):
    import numpy as np
    return [hashlib.sha256(np.asarray(c[1])).hexdigest()
            for layer, c in zip(lm.model.layers, cache) if layer.is_linear]


def check_abort(lm, cache, delayed, checked, proposal, *, partial=False):
    """Compare the committed prefix before and after a speculative interruption."""
    def offsets():
        return [c.offset.tolist() for layer, c in zip(lm.model.layers, cache, strict=True)
                if not layer.is_linear]
    scope = nullcontext()
    if partial:
        from fused_bounded import pending_hashes
        from prefill_grouped import digest as history_digest
        require(all(layer.is_linear for layer in lm.model.layers[:2]), "Expected two recurrent layers")
        old = pending_hashes(lm, cache, delayed)
        def history():
            return history_digest([(c[0], c.left_padding, c.lengths)
                                   for layer, c in zip(lm.model.layers,cache,strict=True) if layer.is_linear])
        windows = history()
        update = delayed.update
        count = 0
        def interrupt(*args, **kwargs):
            nonlocal count
            result = update(*args, **kwargs)
            count += 1
            if count == 2:
                if delayed.queued:
                    delayed.retire()
                require(len(delayed.pending) == 28, "Expected one completed layer pair")
                raise InjectedAbort("Interrupted during fused verification")
            return result
        scope = patch.object(delayed, "update", interrupt)
    else:
        require(not delayed.pending, "Materialize the accepted prefix before an abort check")
        old = state_hashes(lm, cache)
    positions = offsets()
    try:
        with scope:
            checked(proposal, abort=True)
    except InjectedAbort:
        pass
    else:
        raise RuntimeError("Missed abort")
    # Release the exception traceback and its forward pass before reading the states.
    require(not delayed.staged and not delayed.pending and positions == offsets()
            and old == state_hashes(lm, cache), "Abort changed state")
    if partial:
        require(count == 2 and windows == history(), "Partial abort changed recurrent history")


def pipeline(lm, ids, host, overlap=True, *, rest=0):
    """Queue up to four independent singleton forwards. Preserve row and reduction order."""
    import mlx.core as mx
    from bench import merge_rows, guard as memory_check
    caches, tokens, hidden = [], [], []
    for i, row in enumerate(ids):
        cache = lm.make_cache()
        out = lm(mx.array([row]), cache=cache, return_hidden=True, logits_to_keep=1)
        tokens.append(mx.argmax(out.logits[:, -1:], axis=-1))
        hidden.append(out.hidden_states[0][:, -1:])
        caches.append(cache)
        submit = mx.async_eval if overlap else mx.eval
        submit(tokens[-1], hidden[-1], [c.state for c in cache])
        if (i+1) % 4 == 0 or i+1 == len(ids):
            mx.eval(tokens, hidden, [c.state for row_cache in caches[-4:] for c in row_cache])
            guard(host)
            memory_check()
            if rest:
                time.sleep(rest)
                guard(host)
                memory_check()
    return merge_rows(caches), mx.concatenate(tokens), mx.concatenate(hidden)


def align_for_continuation(lm, cache, offsets, host, *, rebuild=False):
    """Drop only padding shared by every row. Hash the valid cache before reuse."""
    import mlx.core as mx
    from bench import guard as memory_check
    from prefill_grouped import digest
    order = mx.arange(len(offsets))
    width = max(offsets)
    padding = [width-n for n in offsets]
    valid = mx.arange(width)[None, :] >= mx.array(padding)[:, None]
    removed, attention, history = [], [], []
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if layer.is_linear:
            history.append(digest([entry[0], *entry.state[2:]]))
            continue
        extra = entry._idx - width
        require(extra >= 0 and entry.left_padding.tolist() == [p+extra for p in padding]
                and entry.offset.tolist() == offsets, "Inconsistent physical padding")
        removed.append(extra)
        if extra:
            entry.filter(order)
            mx.eval(entry.state)
        require(entry._idx == entry.index_offset == width and entry.offset.tolist() == offsets
                and entry.left_padding.tolist() == padding, "Attention alignment lost valid rows")
        (keys, values, _, _), index, positions, *_ = entry.state
        mask = valid[:, None, :, None]
        clean = [mx.where(mask, keys, 0), mx.where(mask, values, 0),
                 mx.where(valid[..., None], index, 0), mx.where(valid, positions, 0)]
        if rebuild:
            # Rejected entries may still occupy masked storage after a roll.
            # Recreate the same dense layout for both paths, including zero padding.
            k, v, idx, pos = clean
            entry.state = ((k, v, entry.offset, entry.left_padding), idx, pos)
            mx.eval(entry.state)
        attention.append(digest(clean))
        memory_check()
    guard(host)
    require(len(removed) == 10 and len(set(removed)) == 1 and len(history) == 30, "Missing cache layers")
    return dict(trimmed=removed[0], attention=attention, history=history)


def trace_continuation(lm, cache, bonus):
    """Keep only digests of the first ordinary forward after a verification window."""
    import mlx.core as mx
    from contextlib import ExitStack
    from prefill_grouped import digest
    layers = lm.model.layers
    cls = type(layers[0])
    original = cls.__call__
    observed = {}
    def observe(layer, x, *args, **kwargs):
        i = len(observed)
        require(layer is layers[i], "Unexpected decoder order")
        y = original(layer, x, *args, **kwargs)
        observed[i] = (x, y)
        return y
    info = dict(seed=digest(bonus), dtype=str(bonus.dtype),
                positions=digest([lm._position_ids, lm._rope_deltas]),
                metadata=digest([(entry.left_padding, getattr(entry,"lengths",None)) for entry in cache]))
    # The first full trace diverged at the second attention layer.
    block = layers[7]
    points = {"attention":block.self_attn, "experts":block.mlp.switch_mlp,
              "mixer":block.mlp_hyper_connection, "moe":block.mlp, "router":block.mlp.gate}
    probes = {}
    def capture(call):
        def watch(op, *args, **kwargs):
            output = call(op, *args, **kwargs)
            for name, point in points.items():
                if op is point:
                    probes[name] = output
                    if name == "experts":
                        probes["routes"] = args[1]
                    if name == "attention":
                        probes["input"] = args[0]
                        probes["positions"] = kwargs.get("position_ids")
                        probes["mask"] = kwargs.get("mask")
            return output
        return watch
    with ExitStack() as stack:
        stack.enter_context(patch.object(cls, "__call__", observe))
        for kind in {type(p) for p in points.values()}:
            stack.enter_context(patch.object(kind, "__call__", capture(kind.__call__)))
        logits = lm(bonus, cache=cache).logits
        token = mx.argmax(logits, axis=-1)
        mx.eval(token, logits)
    require(len(observed) == 40, "Incomplete continuation trace")
    info.update(embedding=digest(observed[0][0]), layers=[digest(y) for _, y in observed.values()],
                logits=digest(logits), block7={k:digest(x) for k,x in probes.items()})
    return token, info


def leg(lm, draft, ids, mode, steps, host, rollback=False, *, paced=False, short_tail=False,
        live_stats=None, live_positions=False, bounded_state=False, fused_bounded=False, split_all=False,
        align_cache=False, rebuild_cache=False, queue_state=False, live_state=False, restore=None):
    require(restore is None or (not paced and len(ids) in (8,32) and steps == 16 and
            (mode == "greedy" or (mode == "nax" and fused_bounded))), "Unexpected cached benchmark")
    require(not bounded_state or (mode == "nax" and (rollback or restore is not None)
            and (live_stats is None or split_all)),
            "Bounded state needs a NAX rollback check and split-all for live experts")
    require(not live_positions or (bounded_state and live_stats is not None),
            "Live positions need bounded state and live experts")
    require(not fused_bounded or (bounded_state and split_all), "Fused bounded needs bounded state and split-all")
    require(not (queue_state or live_state) or fused_bounded, "State options require fused bounded verification")
    import mlx.core as mx
    from native_mtp import propose
    from bench import GIB, guard as memory_check
    guard(host)
    mx.clear_cache()
    mx.reset_peak_memory()
    batch = len(ids)
    started = time.perf_counter()
    prefill = pipeline
    if hasattr(lm.model.layers[0].mlp.switch_mlp, "scratch"):
        from prefill_grouped import grouped_pipeline as prefill
    if restore is not None:
        cache, bonus, hidden = restore()
    elif paced:
        require(prefill is pipeline and mode in ("nax","greedy"), "Invalid paced mode")
        cache, bonus, hidden = pipeline(lm, ids, host, False, rest=0.6)
    else:
        cache, bonus, hidden = prefill(lm, ids, host, overlap=mode=="pipeline")
    # This runtime checks for .keys before invoking prepare and finalize.
    # BatchQSAKVCache stores its keys on .kv_cache. Expose the explicit hook.
    from functools import partial
    import weakref
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache
    for c in cache:
        if isinstance(c, BatchQSAKVCache) and not hasattr(c, "trim_right"):
            c.trim_right = partial(trim_right, weakref.proxy(c))
    def sync():
        mx.eval(bonus, hidden, [c.state for c in cache])
    sync()
    prefill_s = time.perf_counter() - started
    guard(host)
    if fused_bounded:
        from fused_bounded import FusedBounded, expected_fused_stats
        delayed = FusedBounded(mx, batch, queued=queue_state, live=live_state)
    else:
        delayed = (Delayed(mx, batch, nax=mode=="nax", bounded_state=bounded_state)
                   if mode in ("delayed","consistent","nax") else None)
    remaining = [steps]*batch
    def checked(proposal, abort=False):
        from consistent import arithmetic
        scope = (arithmetic(lm, batch, full=split_all, serial=mode=="serial")
                 if mode in ("consistent","serial","nax") else nullcontext())
        live = nullcontext()
        if live_stats is not None:
            from live_experts import live_experts
            # Run the same projections on abort, but count only committed
            # rounds in live_stats. The paired and state counters include probes.
            live = live_experts(remaining, {} if abort else live_stats, positions=live_positions)
        # Keep rollback probes on the full recurrent path. Only real rounds
        # count toward the saved position totals.
        widths = remaining if live_state and not abort else None
        with scope, live, (delayed.detached(widths) if fused_bounded else nullcontext()):
            return verify(lm, cache, bonus, proposal, remaining, delayed, abort=abort)
    emitted = [[t] for t in bonus[:, 0].tolist()]
    rounds, results = [], []
    if rollback:
        check_abort(lm, cache, delayed, checked, propose(lm, draft, bonus, hidden))
    elapsed = 0.
    started = time.perf_counter()
    saturated_s = None
    trimmed = False
    while max(remaining):
        if mode in ("greedy", "pipeline"):
            bonus = mx.argmax(lm(bonus, cache=cache).logits, axis=-1)
            mx.async_eval(bonus)
            tokens, lengths = bonus, [1]*batch
        else:
            # One remaining position cannot accept a draft. Keep the two-position
            # target arithmetic and discard the extra output through the usual commit.
            trimmed = short_tail and max(remaining) == 1
            proposal = bonus if trimmed else propose(lm, draft, bonus, hidden)
            bonus, hidden, tokens, lengths = checked(proposal)
        remaining = [n-k for n,k in zip(remaining, lengths)]
        results.append(tokens)
        rounds.append(lengths)
        if bounded_state and rollback and not delayed.stats["midstream_abort_after"] and len(set(lengths)) > 1:
            require(any(remaining), "No work left for the midstream abort check")
            if not fused_bounded:
                delayed.flush()
            sync()
            elapsed += time.perf_counter() - started
            guard(host)
            memory_check()
            if fused_bounded:
                check_abort(lm, cache, delayed, checked, propose(lm, draft, bonus, hidden), partial=True)
                guard(host)
                memory_check()
            check_abort(lm, cache, delayed, checked, propose(lm, draft, bonus, hidden))
            delayed.stats["midstream_abort_after"] = len(rounds)
            guard(host)
            memory_check()
            started = time.perf_counter()
        if min(remaining) == 0 and saturated_s is None:
            sync()
            saturated_s = elapsed + time.perf_counter() - started
            saturated_n = steps*batch - sum(remaining)
        if len(rounds) % 4 == 0:
            sync()
            elapsed += time.perf_counter() - started
            guard(host)
            memory_check()
            if paced:
                time.sleep(1)
                guard(host)
                memory_check()
            started = time.perf_counter()
    if delayed:
        delayed.flush()
    if bounded_state:
        stats = delayed.stats
        if fused_bounded:
            expected = expected_fused_stats(len(rounds), stats["midstream_abort_after"], queued=queue_state,
                                            live_lengths=rounds if live_state else None, steps=steps,
                                            timed=not rollback)
            require(stats == expected,
                    f"Incomplete fused verification {stats}")
        else:
            require(0 < stats["midstream_abort_after"] < len(rounds) and
                    stats["flushes"] == len(rounds) and stats["groups"] == 15*len(rounds) and
                    stats["output_calls"] == 30*(len(rounds)+2), f"Incomplete bounded verification {stats}")
    sync()
    elapsed += time.perf_counter() - started
    peak = mx.get_peak_memory()/GIB
    guard(host)
    for result, lengths in zip(results, rounds):
        for row, tokens, n in zip(emitted, result.tolist(), lengths):
            row.extend(tokens[:n])
    require(all(len(row) == steps+1 for row in emitted), "Short output")
    for layer, c in zip(lm.model.layers, cache):
        if not layer.is_linear:
            offsets = c.offset.tolist()
            require(offsets == [len(row)+steps for row in ids], f"Offset mismatch {offsets}")
    hashes = state_hashes(lm, cache)
    require(len(hashes) == 30, "Missing states")
    if align_cache:
        require(bonus[:,0].tolist() == [row[-1] for row in emitted], "Wrong continuation seed")
        layout = align_for_continuation(lm, cache, [len(row)+steps for row in ids], host,
                                        rebuild=rebuild_cache)
        require(not any(hasattr(c,"_qwen3_5_decode_left_padding") for c in cache) or mode == "greedy",
                "Stale attention padding after the final transaction")
    for step in range(3):
        if step == 0 and rebuild_cache:
            bonus, layout["trace"] = trace_continuation(lm, cache, bonus)
        else:
            bonus = mx.argmax(lm(bonus, cache=cache).logits, axis=-1)
        for row, token in zip(emitted, bonus[:,0].tolist()):
            row.append(token)
    guard(host)
    run = dict(mode=mode, prefill_s=prefill_s, seconds=elapsed, tps=batch*steps/elapsed,
               saturated_tps=saturated_n/saturated_s, peak_gib=peak, cycles=len(rounds),
               retained=fingerprint(rounds), ragged=sum(len(set(x))>1 for x in rounds),
               state=fingerprint(hashes), output=fingerprint(emitted), abort_checked=rollback)
    if align_cache:
        run["layout"] = layout
    if mode == "nax":
        run["lengths_by_round"] = rounds
        if bounded_state:
            run["bounded_stats"] = delayed.stats
        if short_tail:
            run["skipped_last_draft"] = trimmed
    return run, emitted, hashes


def compare(run, tokens, hashes, ref, names):
    first_diff = {}
    for name, a, b in zip(names, ref[0], tokens, strict=True):
        if a != b:
            first_diff[name] = next(i for i, (x,y) in enumerate(zip(a,b,strict=True)) if x != y)
    run.update(first_diff=first_diff, matched=len(names)-len(first_diff),
               continuation_matches=sum(x[-3:] == y[-3:] for x,y in zip(tokens,ref[0])),
               state_matches=sum(x == y for x,y in zip(hashes,ref[1],strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--split-all", action="store_true",
                        help="Split all dense projections and adapter calls in the bounded check.")
    parser.add_argument("--align-cache", action="store_true",
                        help="Remove shared attention padding before testing the ordinary continuation.")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="Zero inactive slots and restore contiguous attention state on both sides.")
    parser.add_argument("--short-tail",action="store_true",help="Skip the draft for a final single position.")
    parser.add_argument("--live-experts", action="store_true",
                        help="Omit expert projections for rows that have finished decoding.")
    parser.add_argument("--live-positions", action="store_true",
                        help="Also omit second expert positions when only one token remains.")
    parser.add_argument("--paced",action="store_true",
                        help="Allow cooling between windows. For correctness only.")
    parser.add_argument("--file-experts", action="store_true",
                        help="Stage selected expert rows in a single full-size scratch buffer.")
    parser.add_argument("--paired-experts", action="store_true",
                        help="Group both NAX verification positions in each expert projection.")
    parser.add_argument("--bounded-state", action="store_true",
                        help="Flush accepted states two layers at a time for one NAX correctness pair.")
    parser.add_argument("--fused-bounded", action="store_true",
                        help="Apply a pending prefix inside each pair of recurrent layers.")
    parser.add_argument("--queue-state", action="store_true",
                        help="Submit fused pairs in advance. Wait after each six recurrent layers.")
    parser.add_argument("--live-state", action="store_true",
                        help="Skip tentative recurrent math beyond each output limit.")
    parser.add_argument("--mapped-experts", type=int, default=0,
                        help="Read selected experts on demand for a correctness run only.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pipeline", action="store_true")
    group.add_argument("--nax", action="store_true",
                       help="M5 probe. Keep greedy projection shapes and fuse two chunk-16 steps.")
    group.add_argument("--split-delayed", "--consistent", dest="consistent", action="store_true",
                       help="Diagnostic only. Split projections with the delayed Metal kernel.")
    group.add_argument("--serial", action="store_true",
                       help="Reference. Split projections and use two ordinary recurrent calls.")
    args = parser.parse_args()
    require(not args.split_all or args.bounded_state, "Split-all needs bounded verification")
    require(not args.fused_bounded or (args.bounded_state and args.split_all),
            "Fused bounded needs bounded state and split-all")
    require(not (args.queue_state or args.live_state) or args.fused_bounded,
            "State options require fused bounded verification")
    require(not args.align_cache or args.split_all, "Cache alignment needs split-all")
    require(not args.rebuild_cache or args.align_cache, "Cache rebuild needs alignment")
    require(not args.bounded_state or (args.nax and args.paired_experts and args.pairs == 1
            and not args.mapped_experts and not args.file_experts and (not args.live_experts or args.split_all)),
            "Bounded state requires one resident paired NAX run and split-all for live experts")
    require(not args.live_positions or (args.bounded_state and args.live_experts),
            "Live positions need bounded state and live experts")
    require(not args.short_tail or args.paired_experts, "Short tail needs paired verification")
    require(not args.live_experts or args.paired_experts, "Live experts need paired verification")
    require(not args.paced or (args.nax and args.pairs == 1 and not args.file_experts
            and not args.mapped_experts), "Paced mode is for one resident correctness pair")
    require(not args.file_experts or (args.nax and args.pairs == 1 and not args.mapped_experts),
            "Streamed experts are for single-pair NAX checks only")
    require(not args.paired_experts or (args.nax and args.batch >= 8 and not args.mapped_experts),
            "Paired experts require a full expert table and NAX with batch >= 8")
    require(not args.mapped_experts or (args.nax and args.pairs == 1 and 1 <= args.mapped_experts <= 40),
            "Mapped experts are for single-pair NAX checks only")
    require(2 <= args.batch <= 128 and 2 <= args.steps <= 128 and 1 <= args.pairs <= 10, "Invalid size")
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from native_mtp import BF16, Qwen4ExpMTPSplitter
    import mlx.core as mx
    from bench import guard as memory_check
    data = dict(batch=args.batch, steps=args.steps, pairs=args.pairs, runs=[], deploy=False)
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(args.stock)
            if args.short_tail:
                data["short_tail"] = True
            if args.paced:
                data.update(paced=True,correctness_only=True)
            if args.bounded_state:
                data.update(bounded_state=True,correctness_only=True)
            if args.fused_bounded:
                data["fused_bounded"] = True
            if args.queue_state:
                data["queue_state"] = True
            if args.live_state:
                data["live_state"] = True
            if args.nax:
                data["invalidate_decode_padding"] = True
            if args.split_all:
                data["split_all"] = True
            if args.align_cache:
                data["align_cache"] = True
            if args.rebuild_cache:
                data["rebuild_cache"] = True
            if args.file_experts:
                from bench import engine
                from file_experts import install
                data["file_experts"] = install(lm,engine.D,host)
                data.update(correctness_only=True, grouped_prefill=True, expert_staging='scratch')
                print("Streamed",data["file_experts"],flush=True)
            data["paired_experts"] = args.paired_experts
            if args.live_experts:
                data["live_experts"] = True
            if args.live_positions:
                data["live_positions"] = True
            if args.mapped_experts:
                from bench import engine
                from mapped_experts import install
                install(lm, engine.D, args.mapped_experts, host)
                data.update(mapped_experts=args.mapped_experts, correctness_only=True)
            if args.serial or args.consistent or args.nax:
                data["cache_limit_mib"] = 128
                mx.set_cache_limit(data["cache_limit_mib"] * 1024**2)
                mx.clear_cache()
            guard(host)
            memory_check()
            draft = None
            modes = ("greedy", "pipeline")
            if not args.pipeline:
                modes = ("greedy", "consistent") if args.consistent else ("greedy", "history", "delayed")
                if args.serial:
                    modes = ("greedy", "serial")
                if args.nax:
                    import os
                    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
                    modes = ("greedy", "nax")
                draft = Qwen4ExpMTPSplitter().load(BF16, lazy=True)
                draft.eval()
            names, ids = prompts(tok, args.batch)
            data.update(names=names, inputs=fingerprint(ids), lengths=list(map(len, ids)))
            data["first_prefill_length"] = len(ids[0])
            data["modes"] = modes
            def measure(mode, steps, rollback):
                if mode != "nax" or not args.paired_experts:
                    return leg(lm,draft,ids,mode,steps,host,rollback=rollback,paced=args.paced,
                               align_cache=args.align_cache,rebuild_cache=args.rebuild_cache)
                from expert_pair import paired_experts
                live_stats = {} if args.live_experts else None
                with paired_experts(lm) as stats:
                    run, tokens, states = leg(lm,draft,ids,mode,steps,host,rollback=rollback,
                                              paced=args.paced,short_tail=args.short_tail,live_stats=live_stats,
                                              live_positions=args.live_positions,
                                              fused_bounded=args.fused_bounded,
                                              queue_state=args.queue_state,live_state=args.live_state,
                                              bounded_state=args.bounded_state,split_all=args.split_all,
                                              align_cache=args.align_cache,rebuild_cache=args.rebuild_cache)
                if live_stats is not None:
                    from live_experts import expected_stats
                    run["live_stats"] = live_stats
                    require(live_stats == expected_stats(run["lengths_by_round"],len(ids),steps,
                                                         positions=args.live_positions),
                            "Wrong live expert count")
                calls = run["cycles"]+int(rollback)+int(args.bounded_state)
                # The partial rollback check reaches the first expert layer only.
                require(stats["eligible"] == 40 and stats["calls"] == 40*calls + int(args.fused_bounded),
                        f"Missed expert calls {stats}")
                run["expert_stats"] = stats
                return run,tokens,states

            data["warmup"] = []
            if args.pairs > 1:
                for mode in modes:
                    warm, _, _ = measure(mode, 2, rollback=mode in ("consistent","delayed","nax"))
                    data["warmup"].append(warm)
            for index in range(args.pairs):
                for mode in (modes if index % 2 == 0 else modes[::-1]):
                    run, tokens, states = measure(mode, args.steps,
                                               rollback=mode in ("consistent","delayed","nax") and args.pairs==1)
                    if not data["runs"]:
                        reference = tokens, states
                    compare(run, tokens, states, reference, names)
                    run["pair"] = index
                    data["runs"].append(run)
                    print(mode, run, flush=True)
            guard(host)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)
    if any(r["first_diff"] or r["state_matches"] != 30 for r in data["runs"]):
        raise SystemExit(2)
    if args.align_cache:
        old, new = (r["layout"] for r in data["runs"])
        if any(old.get(k) != new.get(k) for k in ("attention", "history", "trace")):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
