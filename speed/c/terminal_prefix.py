"""Reuse an aligned input prefix within one terminal session. Keep the final stop rule."""
from functools import partial
from unittest.mock import patch

from batch_verify import fingerprint, guard, require
import terminal_finish
import terminal_pairs
from terminal_pairs import reference

TILE = 128
MODES = ("finish", "prefix")


def cut(length, minimum):
    """Leave a full matrix operation in both parts of the input."""
    n = (length // TILE - 1) * TILE
    return n if n >= minimum else 0


def snapshot(cache, n):
    # The recurrent layer assigns new values to the slots of its state list.
    # Retain a separate slot list on both capture and restore.
    states = []
    for entry in cache:
        if hasattr(entry, "index_keys"):
            require(entry.offset == n and entry.index_keys.shape[1] == n
                    and entry.index_block_keys.shape[2] == n // 4, "Incomplete attention prefix")
        else:
            require(entry.left_padding is None and entry.lengths is None,
                    "Only unpadded singleton prompts are supported")
        states.append(tuple(entry.state))
    return states


class Prefixes:
    """One snapshot per session. Discard all snapshots at the end of one trial."""

    def __init__(self, minimum):
        require(minimum in (256,512), "Unexpected prefix threshold")
        self.minimum = minimum
        self.saved = {}
        self.work = []

    def advance(self, mx, lm, salt, row, cache):
        saved = self.saved.get(salt)
        hit = created = 0
        key = None
        if saved is not None:
            prefix, states = saved
            if len(row) >= len(prefix)+TILE and row[:len(prefix)] == prefix:
                for entry, state in zip(cache, states, strict=True):
                    entry.state = list(state)
                hit = len(prefix)
            else:
                del self.saved[salt]
        if not hit:
            created = cut(len(row), self.minimum)
            if created:
                prefix = row[:created]
                lm(mx.array([prefix]), cache=cache, skip_logits=True)
                self.saved[salt] = (prefix, snapshot(cache, created))
        if hit or created:
            key = fingerprint(row[:hit or created])
        self.work[-1].append(dict(created=created, reused=hit, key=key))
        # The checkpoint contains only user and tool input tokens. It never
        # includes any output of the current turn or a padded decode state.
        return lm(mx.array([row[hit or created:]]), cache=cache, return_hidden=True, logits_to_keep=1)

    def pipeline(self, salts, lm, ids, host, overlap):
        import mlx.core as mx
        from bench import guard as memory_check, merge_rows
        require(not overlap and 1 <= len(ids) <= 4 and len(set(salts)) == len(ids)
                and all(isinstance(s,str) and s for s in salts), "Invalid session batch")
        self.work.append([])
        caches, tokens, hidden = [], [], []
        for salt, row in zip(salts, ids, strict=True):
            cache = lm.make_cache()
            out = self.advance(mx, lm, salt, row, cache)
            tokens.append(mx.argmax(out.logits[:, -1:], axis=-1))
            hidden.append(out.hidden_states[0][:, -1:])
            caches.append(cache)
            mx.eval(tokens[-1], hidden[-1], [c.state for c in cache])
        mx.eval(tokens, hidden, [c.state for cache in caches for c in cache])
        guard(host)
        memory_check()
        return merge_rows(caches), mx.concatenate(tokens), mx.concatenate(hidden)


def measure(lm, tok, host, mode, minimum):
    if mode == "finish":
        return terminal_finish.measure(lm, tok, host, mode)
    prefixes = Prefixes(minimum)
    original = terminal_finish.generate

    def generate(lm, tok, requests, *args, **kwargs):
        prefill = partial(prefixes.pipeline, [r["cache_salt"] for r in requests])
        with patch.object(terminal_finish, "pipeline", prefill):
            return original(lm, tok, requests, *args, **kwargs)

    with patch.object(terminal_finish, "generate", generate):
        run = terminal_finish.measure(lm, tok, host, "finish")
    return dict(run, mode="prefix", prefixes=prefixes.work)


def check_work(turns, work, minimum):
    # A serial tool call retains its session. Text and invalid calls end it.
    sessions = list(range(turns[0]["rows"]))
    history = {}
    total = reused = writes = hits = 0
    for turn, records in zip(turns,work,strict=True):
        next_sessions = []
        for session,n,fmt,row in zip(sessions,turn["lengths"],turn["formats"],records,strict=True):
            total += n
            prev = history.get(session)
            use = prev["created"] if prev else 0
            create = 0 if use else cut(n,minimum)
            require(type(row["created"]) is int and type(row["reused"]) is int and
                    (row["created"],row["reused"]) == (create,use), "Unexpected prefix lengths")
            if use:
                require(row["key"] == prev["key"] and n >= use + TILE, "Wrong session prefix")
                hits += 1
                reused += use
            elif create:
                require(isinstance(row["key"],str) and len(row["key"])==64
                        and all(x in "0123456789abcdef" for x in row["key"]), "Missing prefix key")
                writes += 1
                history[session] = row
            else:
                require(row["key"] is None, "Unexpected prefix key")
            if fmt["boundary"]:
                next_sessions.append(session)
        sessions = next_sessions
    require(not sessions and 0 < reused < total, "No completed prefix reuse")
    return dict(input_tokens=total, reused=reused, computed=total-reused, writes=writes, hits=hits)


def check_run(trial, saved, minimum):
    mode = trial["mode"]
    require(mode in MODES and trial["work"] == saved["runs"][0]["work"],
            "Unexpected decode work")
    terminal_finish.check_exact(dict(trial,mode="finish"), saved["greedy"]["result"], saved["greedy"])
    if mode == "prefix":
        return check_work(trial["result"]["turns"], trial["prefixes"], minimum)
    require("prefixes" not in trial, "Control reused a prefix")


def schedule(pairs):
    return terminal_pairs.schedule(MODES, pairs)


def audit(data):
    pairs,minimum = data["pairs"],data["minimum"]
    require("invalid" not in data and data["deploy"] is False and type(data["stock"]) is bool
            and type(pairs) is int and pairs in (1,5) and minimum in (256,512)
            and type(data["rest_s"]) is int and 0 <= data["rest_s"] <= 60, "Invalid experiment")
    saved = reference(data["stock"])
    trials = [(group,t) for group in ("warmup","runs") for t in data[group]]
    require(data["identity"] == saved["identity"] and
            [(group,t["mode"]) for group,t in trials] == list(schedule(pairs)),
            "Wrong model or trial order")
    for group,trial in trials:
        counters = check_run(trial, saved, minimum)
        if trial["mode"] == "prefix":
            require(trial["prefixes"]==data["runs"][1]["prefixes"], "Unstable prefix work")
            work = counters
    result = dict(exact=True, solved=saved["greedy"]["result"]["passed"], work=work,
                  deploy=False, timing=None)
    result["timing"] = terminal_pairs.paired_timing(data, MODES)
    return result


if __name__ == "__main__":
    terminal_pairs.run(__doc__, MODES, audit,
                       lambda lm,tok,host,mode,data,group: measure(lm,tok,host,mode,data["minimum"]),
                       lambda trial,saved,data,group: check_run(trial,saved,data["minimum"]),
                       prefix=True)
