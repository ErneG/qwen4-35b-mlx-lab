"""Compare complete local tasks under fresh greedy and two-position NAX decode."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
import weakref

import batch_tasks
from batch_gate import RESULTS
from batch_verify import (SHA, Delayed, fingerprint, guard, load_model, pipeline, require,
                          state_hashes, trim_right, verify)
from draft_trace import TARGET_DIGEST
from work_quality import panel

BUDGET = 3072
WINDOW = 16
TERMINAL = ("port", "rename", "sort")


def consume(outputs, stops, i, tokens, eos):
    """Discard padding after the first stop. Count the stop in the generation length."""
    if stops[i]:
        return
    for token in tokens:
        if token in eos:
            stops[i] = len(outputs[i]) + 1
            return token
        outputs[i].append(token)


def cool(host, memory_check, started):
    """Rest for one window of decode work. Stop on any host warning."""
    seconds = min(2.0, time.monotonic() - started)
    guard(host)
    memory_check()
    time.sleep(seconds)
    guard(host)
    memory_check()


def select_tokens(mx, logits, choices):
    """Keep normal sampling outside the tool grammar."""
    tokens = mx.argmax(logits, axis=-1)
    if not choices:
        return tokens
    parts = []
    for i in range(len(tokens)):
        if i not in choices:
            parts.append(tokens[i:i+1])
            continue
        options = mx.array(choices[i], dtype=tokens.dtype)
        best = mx.argmax(logits[i, 0, options], axis=-1)
        parts.append(options[best].reshape(1, 1))
    return mx.concatenate(parts)


def constrained_pair(mx, logits, proposal, remaining, outputs, stops, constrain, ends):
    """Only accepted proposals can advance the temporary grammar prefix."""
    first = select_tokens(mx, logits[:, :1], constrain(outputs, stops))
    shadow = list(outputs)
    skip = [True]*len(stops)
    for i, (chosen, offered) in enumerate(zip(first[:, 0].tolist(), proposal[:, 0].tolist(), strict=True)):
        if not stops[i] and remaining[i] >= 2 and chosen == offered and chosen not in ends:
            shadow[i] = outputs[i]+[chosen]
            skip[i] = False
    second = select_tokens(mx, logits[:, 1:], constrain(shadow, skip))
    return mx.concatenate((first, second), axis=1)


def generate(lm, tok, requests, host, overlap, *, draft, paced=False, constrain=None, greedy_step=None):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache
    from bench import engine, guard as memory_check
    from consistent import arithmetic
    from native_mtp import propose

    limit = requests[0]["max_tokens"]
    require(constrain is None or limit == 1024, "Constraints apply only to unpruned terminal tasks")
    require(greedy_step is None or (draft is None and constrain is not None),
            "The queued step needs greedy terminal decoding")
    require(not overlap and limit in (1024, 4096) and
            all(r["max_tokens"] == limit and r.get("thinking_token_budget") in (None, BUDGET)
                for r in requests), "Unexpected generation settings")
    ids = [batch_tasks.encode(tok, body) for body in requests]
    require(len(ids[0]) > 8, "Short prefill can change recurrent arithmetic")
    eos = set(json.loads((engine.D/"generation_config.json").read_text())["eos_token_id"])
    close, = tok.encode("</think>", add_special_tokens=False)
    guard(host)
    memory_check()
    mode = "greedy" if draft is None else "nax"
    print("prefill", mode, "rows", len(ids), "tokens", sum(map(len, ids)), flush=True)
    cache, bonus, hidden = pipeline(lm, ids, host, False, rest=0.6 if paced else 0)
    for entry in cache:
        if isinstance(entry, BatchQSAKVCache) and not hasattr(entry, "trim_right"):
            entry.trim_right = partial(trim_right, weakref.proxy(entry))
    live = list(range(len(ids)))
    outputs = [[] for _ in ids]
    stops = [0]*len(ids)
    ends = [None]*len(ids)
    choose = None
    if constrain is not None:
        delimiter, = tok.encode("</tool_call>", add_special_tokens=False)
        choose = partial(constrained_pair, mx, outputs=outputs, stops=stops, constrain=constrain,
                         ends=eos | {delimiter})
    def append(i, tokens):
        stop = consume(outputs, stops, i, tokens, eos)
        if stop is not None:
            ends[i] = stop

    checkpoints, forced = [], []
    # A singleton produced different recurrent state after a tool call.
    # A row count change happens only after a flush and cache compaction.
    def verifier():
        return Delayed(mx, len(live), nax=True) if draft is not None and len(live) > 1 else None
    delayed = verifier()
    for i, t in enumerate(bonus[:, 0].tolist()):
        append(i, [t])

    # Align rows at fixed boundaries independent of the other run. Never use its
    # tokens, lengths or stop decisions. The thinking cap needs its own step.
    step = 1
    pair_cycles = 0
    while step < limit:
        guard(host)
        memory_check()
        started = time.monotonic() if paced else None
        end = min(limit, (step//WINDOW + 1)*WINDOW)
        if step == BUDGET:
            end = step + 1
        remaining = [end-step]*len(live)
        while max(remaining):
            if greedy_step is not None:
                bonus = greedy_step(mx, lm, cache, bonus, constrain(outputs, stops), remaining[0])
                tokens, lengths = bonus, [1]*len(live)
            elif delayed is None:
                logits = lm(bonus, cache=cache).logits
                bonus = select_tokens(mx, logits, constrain(outputs, stops) if constrain else None)
                del logits
                tokens, lengths = bonus, [1]*len(live)
            else:
                pair_cycles += int(len(live) >= 8)
                proposal = propose(lm, draft, bonus, hidden)
                with arithmetic(lm, len(live)):
                    bonus, new_hidden, tokens, lengths = verify(
                        lm, cache, bonus, proposal, remaining, delayed, choose=choose)
                # A row waiting at the boundary retains its previous hidden vector.
                hidden = mx.where(mx.array(lengths)[:, None, None] > 0, new_hidden, hidden)
            if step == BUDGET:
                force = [requests[i].get("thinking_token_budget") == BUDGET and close not in outputs[i]
                         for i in live]
                forced = [i for i, flag in zip(live, force) if flag]
                bonus = mx.where(mx.array(force)[:, None], mx.array(close, dtype=bonus.dtype), bonus)
                tokens = bonus
            for j, (i, ts, n) in enumerate(zip(live, tokens.tolist(), lengths, strict=True)):
                require(min(remaining[j], 1) <= n <= min(remaining[j], 2), "Bad verification length")
                append(i, ts[:n])
                remaining[j] -= n
        step = end
        keep = [j for j, i in enumerate(live) if not stops[i]]
        if step % 256 == 0:
            print("decode", mode, "steps", step, "rows", len(live), "unfinished", len(keep), flush=True)
        if paced:
            cool(host, memory_check, started)
        pruning = limit == 4096 and step % 32 == 0 and len(keep) < len(live)
        if not pruning and keep and step < limit:
            continue
        if delayed:
            delayed.flush()
        mx.eval(bonus, hidden, [entry.state for entry in cache])
        offsets = [len(ids[i])+step-1 for i in live]
        for layer, entry in zip(lm.model.layers, cache, strict=True):
            if not layer.is_linear:
                require(entry.offset.tolist() == offsets, "Wrong attention offsets")
        hashes = state_hashes(lm, cache)
        require(len(hashes) == 30, "Incomplete recurrent state")
        checkpoints.append(dict(step=step, live=live, offsets=offsets, state=fingerprint(hashes)))
        if not keep or step == limit:
            break
        index = mx.array(keep)
        for entry in cache:
            entry.filter(index)
        bonus, hidden = bonus[index], hidden[index]
        live = [live[j] for j in keep]
        mx.eval(bonus, hidden, [entry.state for entry in cache])
        if delayed:
            delayed = verifier()

    guard(host)
    memory_check()
    info = dict(inputs=fingerprint(ids), outputs=fingerprint(outputs), rows=len(ids),
                lengths=list(map(len, ids)), steps=max(stops) if all(stops) else limit,
                stopped=sum(bool(s) for s in stops), stops=stops, ends=ends, padded_steps=step,
                checkpoints=checkpoints, forced=forced, pair_cycles=pair_cycles)
    print("turn", info["rows"], info["steps"], info["outputs"], flush=True)
    return [batch_tasks.reply(tok, row, bool(s)) for row,s in zip(outputs, stops)], info


def run(lm, tok, host, suite, draft, *, paced=False):
    with patch.object(batch_tasks, "generate", partial(generate, draft=draft, paced=paced)):
        result = batch_tasks.run(lm, tok, host, False, suite)
    result["mode"] = "greedy" if draft is None else "nax"
    result["pair_cycles"] = sum(t.pop("pair_cycles") for t in result["turns"])
    return result


def read(name):
    record = json.loads((RESULTS/f"{name}.json").read_text())
    require("invalid" not in record, "Interrupted reference")
    return record


def solved(rows, expected):
    require(len(rows) == len(expected) and {r["id"] for r in rows} == expected
            and all(type(r["ok"]) is bool for r in rows), "Wrong task set")
    return {r["id"] for r in rows if r["ok"]}


def signature(run):
    keys = ("inputs", "outputs", "rows", "steps", "stopped")
    return [tuple(t[k] for k in keys) for t in run["turns"]]


def check_turn(turn, limit):
    rows, steps, stops = (turn[k] for k in ("rows", "steps", "stops"))
    require(type(rows) is int and rows == len(stops) == len(turn["lengths"]) > 0 and
            all(type(n) is int and n > 0 for n in turn["lengths"]) and turn["lengths"][0] > 8
            and all(type(s) is int and 0 <= s <= limit for s in stops)
            and turn["stopped"] == sum(bool(s) for s in stops)
            and steps == (max(stops) if all(stops) else limit), "Invalid generation length")
    require(len(turn["ends"]) == rows and all(
        (type(token) is int and token >= 0) if s else token is None
        for token,s in zip(turn["ends"],stops)), "Wrong stop tokens")
    padded = turn["padded_steps"]
    expected_end = steps if steps == BUDGET+1 else ((steps+WINDOW-1)//WINDOW)*WINDOW
    require(type(padded) is int and padded == expected_end, "Wrong padding")
    require(all(re.fullmatch("[0-9a-f]{64}", turn[k]) for k in ("inputs","outputs")), "Missing token hash")
    require(len(set(turn["forced"])) == len(turn["forced"]) and
            all(type(i) is int and 0 <= i < rows and (stops[i] or limit) > BUDGET
                for i in turn["forced"]), "Invalid thinking cap")
    boundaries = {padded}
    if limit == 4096:
        boundaries.update(((s+31)//32)*32 for s in stops if s and ((s+31)//32)*32 < padded)
    require([c["step"] for c in turn["checkpoints"]] == sorted(boundaries), "Missing state check")
    live = list(range(rows))
    for c in turn["checkpoints"]:
        require(c["live"] == live and c["offsets"] == [turn["lengths"][i]+c["step"]-1 for i in live]
                and re.fullmatch("[0-9a-f]{64}", c["state"]), "Wrong state or offsets")
        live = [i for i in live if not stops[i] or stops[i] > c["step"]]


def audit(record):
    require("invalid" not in record and record["deploy"] is False and record["correctness_only"] is True,
            "Interrupted or unsupported task run")
    suite, fixture, identity = (record[k] for k in ("suite", "fixture", "identity"))
    terminal = suite == "terminal"
    require(suite in ("terminal","5","6") and (fixture is None or terminal and fixture in TERMINAL),
            "Wrong suite")
    saved = read("expo-batch-terminal" if terminal else "expo-batch-panel-"+suite)
    custom = saved["identity"]
    stock = dict(model=custom["model"], adapter=None, embedding=custom["embedding"])
    require(custom["sha256"] == SHA and custom["modules"] == 170 and identity in (custom,stock)
            and saved["suite"] == suite, "Wrong model")
    ref = saved["runs"][0]
    require(ref["mode"] == "greedy", "Missing greedy baseline")
    if terminal:
        source = read("expo-terminal-01")
        require(source["teacher"] == TARGET_DIGEST, "Wrong Splash target")
        prior = [r["rows"] for r in source["runs"] if r["role"] == "updated"]
        expected = set(TERMINAL)
        required_actions = {case[0]:case[4] for case in batch_tasks.fixtures()}
        fixtures = {r["id"]:r["fixture"] for r in ref["rows"]}
        require(prior and all({r["id"]:r["fixture"] for r in rows} == fixtures for rows in prior),
                "Changed terminal fixture")
    else:
        cases = panel(int(suite))
        expected = {name for name,_,_ in cases}
        labels = ("quality","repeat") if suite == "5" else ("holdout",)
        sources = [read(f"work-{label}-reserve") for label in labels]
        require(all(r["panel_sha256"] == record["panel_sha256"] == fingerprint(cases)
                    and r["role"] == "updated" and r["policy"] == "reserve" for r in sources),
                "Changed panel")
        prior = [r["rows"] for r in sources]
    old = solved(ref["rows"], expected)
    splash = set.union(*(solved(rows, expected) for rows in prior))
    if fixture:
        expected = {fixture}
    runs = record["runs"]
    require([r["mode"] for r in runs] == ["greedy","nax"], "Incomplete pair")
    require(type(record.get("paced", False)) is bool and type(record.get("paired_experts", False)) is bool,
            "Invalid task configuration")
    scores, results = [], []
    for run in runs:
        rows, turns = run["rows"], run["turns"]
        scores.append(solved(rows, expected))
        require("invalid" not in run and run["passed"] == len(scores[-1]) and turns, "Incomplete tasks")
        for t in turns:
            check_turn(t, 1024 if terminal else 4096)
        if record.get("paired_experts") and run["mode"] == "nax":
            # At least eight rows must be active. One cycle can advance a row by one or two tokens.
            low = high = 0
            for turn in turns:
                previous = 1
                for checkpoint in turn["checkpoints"]:
                    if len(checkpoint["live"]) >= 8:
                        steps = checkpoint["step"] - previous
                        low += (steps+1)//2
                        high += steps
                    previous = checkpoint["step"]
            cycles = run.get("pair_cycles")
            require(not record.get("mapped_experts") and type(cycles) is int and low <= cycles <= high
                    and run.get("expert_stats") == dict(eligible=40, calls=40*cycles),
                    "Missing paired expert calls")
        else:
            require("expert_stats" not in run, "Unexpected paired expert calls")
            if run["mode"] == "greedy" and record.get("paired_experts"):
                require(run.get("pair_cycles") == 0, "Greedy control ran verification")
        if terminal:
            for r in rows:
                require(r["fixture"] == fixtures[r["id"]] and 1 <= r["calls"] <= 7
                        and (len(r["actions"]) == r["calls"]-1 or len(r["actions"]) == r["calls"] == 7)
                        and not (r["ok"] and (r["invalid"] or r["failed"])), "Invalid terminal result")
                require(not r["ok"] or r["actions"] == required_actions[r["id"]],
                        "Solved terminal task has wrong actions")
            require([t["rows"] for t in turns] ==
                    [sum(r["calls"] > j for r in rows) for j in range(max(r["calls"] for r in rows))],
                    "Missing terminal turn")
        else:
            tools = {name for name in expected if name == "tool" or name.startswith("tool/")}
            require(len(turns) in (2,3) and len(tools & scores[-1]) <=
                    (turns[2]["rows"] if len(turns)==3 else 0) <= len(tools), "Missing tool turn")
        if not fixture:
            n = 1 if terminal else 2
            require([(t["inputs"],t["rows"]) for t in turns[:n]] ==
                    [(t["inputs"],t["rows"]) for t in ref["turns"][:n]], "Changed initial prompts")
        results.append([{k:v for k,v in r.items() if k not in ("seconds","first_action_s")} for r in rows])
    control, candidate = scores
    exact = results[0] == results[1] and runs[0]["turns"] == runs[1]["turns"]
    complete = all(t["rows"] == t["stopped"] for run in runs for t in run["turns"])
    return dict(suite=suite, fixture=fixture, identity=identity, exact=exact, complete=complete,
                missed=sorted(expected-candidate), lost_vs_control=sorted(control-candidate),
                lost_vs_saved_mlx=sorted((old & expected)-candidate),
                lost_vs_prior_splash=sorted((splash & expected)-candidate),
                saved_mlx_tokens_match=None if fixture else signature(ref) == signature(runs[0]),
                saved_controls="custom", quality_pass=exact and complete and fixture is None
                and candidate == expected, timing=None, deploy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--suite", choices=["terminal","5","6"], default="terminal")
    parser.add_argument("--fixture", choices=TERMINAL)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--paced", action="store_true",
                        help="Rest during prefill and after each decode window. Quality checks only.")
    parser.add_argument("--paired-experts", action="store_true",
                        help="Join verification positions when at least eight rows are active.")
    loaders = parser.add_mutually_exclusive_group()
    loaders.add_argument("--mapped-experts", type=int, default=0)
    loaders.add_argument("--file-experts", action="store_true")
    args = parser.parse_args()
    if args.audit:
        require(args.out is None, "Use only --audit with a result path")
        data = json.loads(args.audit.read_text())
    else:
        require(args.out and (not args.fixture or args.suite=="terminal") and 0 <= args.mapped_experts <= 40,
                "Invalid task configuration")
        require(not (args.paired_experts and args.mapped_experts), "Paired experts need the full table")
        require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
        host = guard()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import mlx.core as mx
        from bench import engine, guard as memory_check
        from native_mtp import BF16, Qwen4ExpMTPSplitter
        data = dict(suite=args.suite, fixture=args.fixture, correctness_only=True, deploy=False,
                    paired_experts=args.paired_experts, singleton_greedy=True, paced=args.paced,
                    invalidate_decode_padding=True, runs=[])
        with args.out.open("x") as f:
            try:
                lm, tok, data["identity"] = load_model(args.stock)
                mx.set_cache_limit(128*1024**2)
                if args.file_experts:
                    from file_experts import install
                    data["file_experts"] = install(lm, engine.D, host)
                if args.mapped_experts:
                    from mapped_experts import install
                    install(lm, engine.D, args.mapped_experts, host)
                    data["mapped_experts"] = args.mapped_experts
                mx.clear_cache()
                guard(host)
                memory_check()
                draft = Qwen4ExpMTPSplitter().load(BF16, lazy=True)
                draft.eval()
                if args.suite != "terminal":
                    data["panel_sha256"] = fingerprint(panel(int(args.suite)))
                cases = [c for c in batch_tasks.fixtures() if not args.fixture or c[0] == args.fixture]
                with patch.object(batch_tasks, "fixtures", lambda: iter(cases)):
                    for head in (None, draft):
                        if head is not None and args.paired_experts:
                            from expert_pair import paired_experts
                            with paired_experts(lm) as stats:
                                result = run(lm, tok, host, args.suite, head, paced=args.paced)
                            result["expert_stats"] = stats
                        else:
                            result = run(lm, tok, host, args.suite, head, paced=args.paced)
                        data["runs"].append(result)
                        print(result["mode"], result["passed"], flush=True)
                        guard(host)
                        memory_check()
            except BaseException as e:
                data["invalid"] = str(e) or type(e).__name__
                raise
            finally:
                print(json.dumps(data, indent=2, allow_nan=False), file=f)
    report = audit(data)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["quality_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
