"""Skip sparse ranking on disposable terminal turns where all visible blocks fit."""
from contextlib import ExitStack
import re
from types import SimpleNamespace
from unittest.mock import patch

from batch_verify import require
import terminal_finish
import terminal_pairs

MODES = ("finish", "short")
LAYERS = 10
BLOCK = 4
WIDTH = 512


def selector(mx, language, work):
    """Keep the original prompt length and indexed reduction width. Never reuse this cache."""
    def select(indexer, hidden_states, cache, position_ids):
        batch, size, _ = hidden_states.shape
        require(indexer.compress_ratio == BLOCK and indexer.block_topk == WIDTH,
                "Unexpected sparse attention budget")
        if type(cache) is language.BatchQSAKVCache:
            # The normal indexer returns None after appending the unused index.
            # _idx includes left padding. The omitted index_offset stays at zero.
            require(size == 1 and 1 <= batch <= 4 and 0 < cache._idx < BLOCK * WIDTH
                    and cache.index_offset == 0 and cache.index_keys is None,
                    "Decode outside disposable short context")
            work["decode"] += 1
            return None

        require(type(cache) is language.QSAKVCache and cache.offset == 0
                and cache.index_keys is None and batch == 1 and 1 < size <= BLOCK * WIDTH,
                "Expected fresh short singleton prompt")
        # Indexed attention sorts its block IDs. All complete causal blocks fit,
        # so their scores cannot change the set. Keep every unused slot at -1.
        ends = mx.arange(1, size + 1, dtype=mx.int32)[None]
        counts = ends // BLOCK
        ids = mx.arange(WIDTH, dtype=mx.int32)
        blocks = mx.where(ids < counts[..., None], ids, -1)
        work["prefill"] += 1
        return SimpleNamespace(selected_blocks=blocks, query_ends=ends, complete_counts=counts,
                               left_padding=mx.zeros((1,), dtype=mx.int32), key_len=size,
                               zero_padding=True)
    return select


def measure(lm, tok, host, mode, data, group):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language
    from prefill_grouped import digest

    work = dict(prefill=0, decode=0)
    hashes = []
    original = terminal_finish.state_hashes

    def capture(lm, cache):
        # Include ordinary attention keys, values, offsets and left padding.
        # The omitted sparse index is never read again after this turn.
        states = [entry.kv_cache.state for entry in cache if type(entry) is language.BatchQSAKVCache]
        require(len(states) == LAYERS, "Missing attention cache")
        hashes.append(digest(states))
        return original(lm, cache)

    with ExitStack() as stack:
        if mode == "short":
            stack.enter_context(patch.object(language.Qwen4ExpQSAIndexer, "select",
                                             selector(mx, language, work)))
        if data["pairs"] == 1 or group == "warmup":
            stack.enter_context(patch.object(terminal_finish, "state_hashes", capture))
        trial = terminal_finish.measure(lm, tok, host, "finish")
    return dict(trial, mode=mode, skipped=work, attention=hashes)


def check_run(trial, saved, data, group):
    mode = trial["mode"]
    require(mode in MODES and trial["work"] == saved["runs"][0]["work"], "Changed queue work")
    greedy = saved["greedy"]
    calls = terminal_finish.check_exact(dict(trial, mode="finish"), greedy["result"], greedy)
    turns = trial["result"]["turns"]
    expected = dict(prefill=0, decode=0)
    if mode == "short":
        require(all(max(t["lengths"]) + t["steps"] - 1 <= BLOCK * WIDTH for t in turns),
                "Turn exceeded short context")
        expected = dict(prefill=LAYERS * sum(t["rows"] for t in turns), decode=LAYERS * calls)
    require(trial["skipped"] == expected and all(type(v) is int for v in trial["skipped"].values()),
            "Wrong skipped index count")
    hashes = trial["attention"]
    if data["pairs"] == 1 or group == "warmup":
        require(len(hashes) == len(turns) and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
                and hashes == data[group][0]["attention"], "Changed final attention state")
    else:
        require(hashes == [], "Unexpected attention hashing during timed trials")
    return expected


def audit(data):
    pairs = data["pairs"]
    require("invalid" not in data and data["deploy"] is False and type(data["stock"]) is bool
            and type(pairs) is int and pairs in (1, 5)
            and type(data["rest_s"]) is int and 0 <= data["rest_s"] <= 60, "Invalid experiment")
    saved = terminal_pairs.reference(data["stock"])
    trials = [(group, trial) for group in ("warmup", "runs") for trial in data[group]]
    require(data["identity"] == saved["identity"] and
            [(group, trial["mode"]) for group, trial in trials] == list(terminal_pairs.schedule(MODES, pairs)),
            "Wrong model or trial order")
    for group, trial in trials:
        counters = check_run(trial, saved, data, group)
        if trial["mode"] == "short":
            skipped = counters
    return dict(exact_tokens=True, exact_recurrent=True, attention_checked_on=trials[0][0],
                reusable_cache=False, solved=saved["greedy"]["result"]["passed"],
                skipped=skipped, deploy=False, timing=terminal_pairs.paired_timing(data, MODES))


if __name__ == "__main__":
    terminal_pairs.run(__doc__, MODES, audit, measure, check_run)
