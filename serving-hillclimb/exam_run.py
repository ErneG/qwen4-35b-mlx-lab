"""One private Splash server at a time. Resume a fixed five-seed text evaluation."""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from pathlib import Path

from ceval_logic import audit
from draft_trace import guard
from exams import SIZES, SOURCES, cases, grade, settings
from lcb_inputs import SYSTEM
from paired import CFG, PORT, api, check, serve
from swift_weights import require

ROLES = ("updated", "stock", "swift")
SEEDS = range(5)
TOTAL = sum(n * (3 if k == "lcb" else len(SEEDS)) for k, n in SIZES.items()) * len(ROLES)
PLAN = "local-exams-2"


def connect(root):
    db = sqlite3.connect(root / "matched.sqlite", timeout=15)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS results(
      suite TEXT, item TEXT, seed INTEGER, role TEXT, row TEXT NOT NULL,
      PRIMARY KEY(suite,item,seed,role));
    CREATE TABLE IF NOT EXISTS interruptions(
      at INTEGER, suite TEXT, item TEXT, seed INTEGER, role TEXT, reason TEXT);
    """)
    pins = {
        "plan": PLAN,
        "sources": SOURCES,
        "ids": {r: CFG["target_ids"][r] for r in ROLES},
        "settings": {k: settings(k) for k in SIZES},
    }
    pin(db, "protocol", pins)
    return db


def pin(db, key, value):
    raw = json.dumps(value, sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO meta VALUES (?,?)", (key, raw))
        require(
            db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()[0] == raw,
            "Changed benchmark identity: " + key,
        )


def identity(db, info, role):
    require(info["target"] == CFG["target_ids"][role] and info["states"] == "exact", "Wrong model")
    pin(db, "engine", {k: info[k] for k in ("engine", "kv", "states", "activations")})


def record(db, case, seed, role, row):
    require(
        seed in (range(3) if case.suite == "lcb" else SEEDS)
        and role in ROLES
        and row["prompt_hash"] == case.digest,
        "Mismatched benchmark row",
    )
    require(
        row["finish"] in ("stop", "length")
        and 0 <= row["thinking"] <= row["output"] <= settings(case.suite)["max_tokens"]
        and (row["correct"] is None if case.suite == "lcb" else type(row["correct"]) is bool),
        "Bad completion",
    )
    raw = json.dumps(row, sort_keys=True)
    with db:
        db.execute("INSERT INTO results VALUES (?,?,?,?,?)", (case.suite, case.key, seed, role, raw))


def import_logic(root, db, items):
    group = [c for c in items["ceval"] if c.key.startswith("logic-")]
    prompts = [(int(c.key.split("-")[1]), c.prompt, c.gold) for c in group]
    for role in ROLES:
        for seed in SEEDS:
            path = root / "logic" / f"ceval-logic-{role}-{seed}.json"
            if not path.exists() or not path.stat().st_size:
                continue
            data = json.loads(path.read_bytes())
            if not data.get("complete") or "invalid" in data:
                continue
            require(
                data["role"] == role
                and data["seed"] == seed
                and audit(data, prompts) == data["summary"],
                "Bad Logic import",
            )
            identity(db, data["identity"], role)
            for case, row in zip(group, data["rows"], strict=True):
                key = ("ceval", case.key, seed, role)
                before = db.execute(
                    "SELECT row FROM results WHERE suite=? AND item=? AND seed=? AND role=?", key
                ).fetchone()
                if before:
                    require(json.loads(before[0]) == row, "Conflicting Logic record")
                else:
                    record(db, case, seed, role, row)


def progress(db, root):
    rows = db.execute("""SELECT suite,role,seed,count(*),sum(json_extract(row,'$.correct')),
        sum(json_extract(row,'$.finish')='length'),sum(json_extract(row,'$.output')),
        sum(json_extract(row,'$.thinking')),sum(json_extract(row,'$.loose')),count(json_extract(row,'$.correct'))
        FROM results GROUP BY suite,role,seed ORDER BY suite,role,seed""")
    summary = []
    for suite, role, seed, n, correct, trunc, output, thinking, loose, graded in rows:
        part = {
            "suite": suite,
            "role": role,
            "seed": seed,
            "done": n,
            "total": SIZES[suite],
            "correct": correct,
            "truncated": trunc,
            "output": output,
            "thinking": thinking,
            "graded": graded,
            "complete": n == graded == SIZES[suite],
        }
        if loose is not None:
            part["loose"] = loose
        summary.append(part)
    n = sum(p["done"] for p in summary)
    interrupted = db.execute("SELECT count(*) FROM interruptions").fetchone()[0]
    state = {
        "done": n,
        "total": TOTAL,
        "generation_complete": n == TOTAL,
        "complete": n == TOTAL and all(p["complete"] for p in summary),
        "interruptions": interrupted,
        "parts": summary,
    }
    tmp = root / f"status-{os.getpid()}.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(root / "status.json")
    return state


def blocks(items):
    # First verify every protocol end to end. Then finish matched batches.
    warm = [items[s][0] for s in ("ceval", "mmlu", "ifbench", "lcb", "aime")]
    yield 0, warm
    # Keep all five Logic passes available as a short matched panel.
    for seed in SEEDS:
        yield seed, [c for c in items["ceval"] if c.key.startswith("logic-")]
    # Round-robin across datasets so a large set cannot delay all smaller ones.
    from itertools import zip_longest

    def chunks(suite, width):
        for seed in SEEDS:
            if suite == "lcb" and seed >= 3:
                continue
            pending = [
                c
                for c in items[suite]
                if not (suite == "ceval" and c.key.startswith("logic-"))
                and not (seed == 0 and c == items[suite][0])
            ]
            for i in range(0, len(pending), width):
                yield seed, pending[i : i + width]

    specs = (("aime", 1), ("ifbench", 5), ("ceval", 28), ("lcb", 4), ("mmlu", 28))
    for group in zip_longest(*(chunks(*spec) for spec in specs)):
        yield from (b for b in group if b is not None)


def next_batch(db, items):
    done = set(db.execute("SELECT suite,item,seed,role FROM results"))
    failed = Counter(db.execute("SELECT suite,item,seed,role FROM interruptions"))
    for i, (seed, block) in enumerate(blocks(items)):
        for j in range(len(ROLES)):
            role = ROLES[(i + j) % len(ROLES)]
            part = [
                c
                for c in block
                if (c.suite, c.key, seed, role) not in done and failed[c.suite, c.key, seed, role] < 3
            ]
            if part:
                return role, seed, part
    return None


def request(case, seed):
    opts = settings(case.suite)
    messages = [{"role": "user", "content": case.prompt}]
    if case.suite == "lcb":
        messages.insert(0, {"role": "system", "content": SYSTEM})
    result = api(PORT, dict(opts, model=CFG["model"], seed=seed, messages=messages), timeout=10830)
    usage, choice = result["usage"], result["choices"][0]
    text = choice["message"].get("content") or ""
    finish = choice["finish_reason"]
    return dict(
        prompt_hash=case.digest,
        finish=finish,
        output=usage["completion_tokens"],
        input=usage["prompt_tokens"],
        thinking=usage["completion_tokens_details"]["reasoning_tokens"],
        **grade(case, text, finish),
    )


def run(root, db, batch, rest):
    role, seed, part = batch
    host = guard()
    data = {}
    with serve(
        role, data, exact_cache=True, verifier="all", ram_only=True, request_timeout=10800
    ) as warnings:
        identity(db, data["identity"], role)
        for n, case in enumerate(part, 1):
            if any((root / flag).exists() for flag in ("PAUSE", "STOP")):
                break
            guard(host)
            require(not warnings, "Host warning")
            print("begin", case.suite, case.key, role, seed, flush=True)
            try:
                row = request(case, seed)
                status = api(PORT)
                require(
                    not warnings
                    and status["requests"]["submitted"] == n
                    and check(status, role) == data["identity"],
                    "Changed model, host or request count",
                )
                guard(host)
            except Exception as exc:
                with db:
                    db.execute(
                        "INSERT INTO interruptions VALUES (?,?,?,?,?,?)",
                        (int(time.time()), case.suite, case.key, seed, role, type(exc).__name__),
                    )
                progress(db, root)
                raise
            record(db, case, seed, role, row)
            print("saved", case.suite, case.key, role, seed, row["output"], flush=True)
            if n == len(part) or n % 5 == 0 or len(part) <= 5:
                progress(db, root)
            time.sleep(rest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("prepare", "status", "run", "check"))
    p.add_argument("--rest", type=int, default=9, choices=range(3, 61))
    args = p.parse_args()
    root = args.root.resolve()
    os.umask(0o077)
    root.mkdir(exist_ok=True, parents=True)
    if args.mode == "prepare":
        from exams import prepare

        prepare(root)
    db = connect(root)
    if args.mode == "status":
        print(json.dumps(progress(db, root), indent=2))
    else:
        items = cases(root)
        import_logic(root, db, items)
        status = progress(db, root)
        print(status["done"], "/", TOTAL, "complete rows", flush=True)
        if args.mode == "run":
            batch = next_batch(db, items)
            if not batch:
                raise SystemExit(10 if status["generation_complete"] else 11)
            run(root, db, batch, args.rest)
