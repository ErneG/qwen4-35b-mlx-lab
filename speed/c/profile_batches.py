"""Check whether requests with the same response profile can share a decode batch."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import batch_tasks
from batch_verify import SHA, fingerprint, guard, load_model, require
from nax_tasks import check_turn, generate, read, solved
from profiles import PROFILES, select_profile
from work_quality import panel


def group_ids(cases):
    groups = {}
    for i, (_, prompt, _) in enumerate(cases):
        body = next(batch_tasks.question(cases[i]))
        kind = select_profile(prompt, body.get("tools"))
        groups.setdefault(kind, []).append(i)
    return groups


TRACE = ("Trace the program in evaluation order. Keep the original inputs separate from "
         "intermediate results. Check each operation before returning the answer.")


def prepare(body, trace):
    prompt = body["messages"][0]["content"]
    if trace and "print(" in prompt and prompt.endswith(PROFILES["integer"].contract +
            " without explanation, headings, quotes, or Markdown fences."):
        return dict(body, messages=[dict(role="user",content=TRACE+"\n"+prompt)])
    return body


def probe(lm, tok, host, cases, draft, paced, trace):
    turns = []
    for kind, group in group_ids(cases).items():
        if kind not in ("source", "integer"):
            continue
        bodies = [prepare(next(batch_tasks.question(cases[i])), trace) for i in group]
        replies, info = generate(lm, tok, bodies, host, False, draft=draft, paced=paced)
        check_turn(info, 4096)
        results = []
        for i, reply in zip(group, replies, strict=True):
            name, _, expected = cases[i]
            choice = reply["choices"][0]
            text = choice["message"]["content"].strip()
            results.append(dict(id=name, ok=choice["finish_reason"]=="stop" and text==expected,
                                text=text, tokens=reply["usage"]["completion_tokens"]))
        print(kind, [r for r in results if not r["ok"]], flush=True)
        turns.append(dict(kind=kind, rows=results, turn=info))
    return turns


def workload(tok, cases, saved):
    """Match the two original input batches before changing their order."""
    bodies = [next(batch_tasks.question(case)) for case in cases]
    ids = [batch_tasks.encode(tok, body) for body in bodies]
    original = [[row for body, row in zip(bodies, ids, strict=True)
                 if (len(body["messages"][0]["content"]) > 4000) == long] for long in (False, True)]
    hashes = [fingerprint(rows) for rows in original]
    require(hashes == [t["inputs"] for t in saved["turns"][:2]], "Changed original inputs")
    return dict(original=hashes, groups={kind: fingerprint([ids[i] for i in group])
                                       for kind, group in group_ids(cases).items()})


def run(lm, tok, host, cases, draft, paced):
    """A session controls its own follow-up and score. Do not retry failed replies."""
    turns, rows = [], []
    for kind, group in group_ids(cases).items():
        with ExitStack() as stack:
            active = {}
            for i in group:
                session = batch_tasks.question(cases[i])
                stack.callback(session.close)
                active[i] = (session, next(session))
            while active:
                bodies = [body for _, body in active.values()]
                replies, info = generate(lm, tok, bodies, host, False, draft=draft, paced=paced)
                check_turn(info, 4096)
                turns.append(dict(kind=kind, indices=list(active), turn=info))
                for i, reply in zip(list(active), replies, strict=True):
                    session, _ = active[i]
                    try:
                        active[i] = session, session.send(reply)
                    except StopIteration as done:
                        choice = reply["choices"][0]
                        rows.append(dict(done.value, finish=choice["finish_reason"],
                                         text=choice["message"]["content"].strip()))
                        del active[i]
            print(kind, "cumulative misses", [r["id"] for r in rows if not r["ok"]], flush=True)
    return dict(mode="greedy" if draft is None else "nax", turns=turns, rows=rows)


def audit(data):
    suite = data["suite"]
    require(suite in ("5","6") and "invalid" not in data and data["deploy"] is False
            and data["correctness_only"] is True and data["probe"] is False and data["trace"] is False,
            "Incomplete or different policy")
    cases = panel(int(suite))
    expected = {name for name,_,_ in cases}
    prior = read("expo-padding-panel"+suite)
    old = read("expo-batch-panel-"+suite)
    custom = prior["identity"]
    stock = dict(model=custom["model"], adapter=None, embedding=custom["embedding"])
    require(custom["sha256"] == SHA and custom["modules"] == 170 and data["identity"] in (custom,stock)
            and data["panel_sha256"] == prior["panel_sha256"] == fingerprint(cases)
            and data["workload"]["original"] == [t["inputs"] for t in prior["runs"][0]["turns"][:2]],
            "Changed model or inputs")
    controls = dict(mixed=prior["runs"][0], saved_mlx=old["runs"][0])
    for label in (["quality","repeat"] if suite == "5" else ["holdout"]):
        for role in (["reserve"] if label == "repeat" else ["reserve","stock"]):
            control = read(f"work-{label}-{role}")
            require(control["panel_sha256"] == fingerprint(cases), "Changed control tasks")
            controls[label+"_"+role] = control
    groups = group_ids(cases)
    require(set(data["workload"]["groups"]) == set(groups), "Incomplete group manifest")
    runs = data["runs"]
    require([r["mode"] for r in runs] == ["greedy","nax"], "Need both decoders")
    for run_data in runs:
        scores = solved(run_data["rows"], expected)
        answers = {name: answer for name,_,answer in cases}
        for row in run_data["rows"]:
            require(row["ok"] == (row["finish"]=="stop" and row["text"]==answers[row["id"]]),
                    "Wrong final score")
        remaining = list(run_data["turns"])
        for kind, group in groups.items():
            require(remaining and remaining[0]["kind"] == kind and remaining[0]["indices"] == group
                    and remaining[0]["turn"]["inputs"] == data["workload"]["groups"][kind],
                    "Wrong prompt group")
            check = [remaining.pop(0)]
            if kind == "lookup":
                require(remaining and remaining[0]["kind"] == kind and remaining[0]["indices"] == group,
                        "Missing tool response")
                check.append(remaining.pop(0))
            for item in check:
                turn = item["turn"]
                check_turn(turn,4096)
                require(turn["rows"] == len(group), "Missing row")
                cycles = turn["pair_cycles"]
                if run_data["mode"] == "greedy" or len(group) < 8:
                    require(cycles == 0, "Unexpected paired decode")
                else:
                    require(0 < cycles < turn["padded_steps"], "Missing paired decode")
        require(not remaining, "Extra turn")
    greedy, candidate = runs
    exact = (greedy["rows"] == candidate["rows"] and
             [dict(item, turn=dict(item["turn"], pair_cycles=0)) for item in candidate["turns"]]
             == greedy["turns"])
    complete = all(t["turn"]["stopped"] == t["turn"]["rows"] for r in runs for t in r["turns"])
    return dict(exact=exact, complete=complete, passed=len(scores), missed=sorted(expected-scores),
                lost={k:sorted(solved(r["rows"],expected)-scores) for k,r in controls.items()},
                quality_pass=exact and complete and scores == expected, timing=None, deploy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--suite", choices=["5","6"], default="6")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    require(bool(args.audit) != bool(args.out), "Choose new result or saved run")
    if args.audit:
        report = audit(json.loads(args.audit.read_text()))
        print(json.dumps(report,indent=2))
        return 0 if report["quality_pass"] else 2
    require(not args.trace or args.probe, "Trace instructions are diagnostic only")
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    from native_mtp import BF16, Qwen4ExpMTPSplitter
    cases = panel(int(args.suite))
    data = dict(suite=args.suite, probe=args.probe, trace=args.trace, panel_sha256=fingerprint(cases),
                correctness_only=True, deploy=False, paced=args.paced, runs=[])
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            guard(host)
            memory_check()
            if args.probe:
                data["runs"].append(probe(lm,tok,host,cases,None,args.paced,args.trace))
            else:
                saved = read("expo-padding-panel"+args.suite)["runs"][0]
                data["workload"] = workload(tok, cases, saved)
                draft = Qwen4ExpMTPSplitter().load(BF16, lazy=True)
                draft.eval()
                for head in (None, draft):
                    data["runs"].append(run(lm,tok,host,cases,head,args.paced))
                    guard(host)
                    memory_check()
            guard(host)
            memory_check()
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


    if not args.probe:
        report = audit(data)
        print(json.dumps(report, indent=2))
        return 0 if report["quality_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
