"""Measure integer-answer accuracy and output cost with fixed reasoning levels."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import batch_tasks
from batch_verify import SHA, fingerprint, guard, load_model, require
from nax_tasks import check_turn
from profile_batches import generate, group_ids, panel

LEVELS = ("xhigh", "high", "low")


def cases(suite):
    rows = panel(suite)
    chosen = [rows[i] for i in group_ids(rows)["integer"]]
    require(len(chosen) == 12, "Unexpected integer workload")
    return chosen


def measure(lm, tok, host, suite, effort, paced):
    tasks = cases(suite)
    bodies = [dict(next(batch_tasks.question(case)), reasoning_effort=effort) for case in tasks]
    replies, info = generate(lm, tok, bodies, host, False, draft=None, paced=paced)
    check_turn(info, 4096)
    rows = []
    for (name, _, answer), reply in zip(tasks, replies, strict=True):
        choice, usage = reply["choices"][0], reply["usage"]
        text = choice["message"]["content"].strip()
        rows.append(dict(id=name, ok=choice["finish_reason"]=="stop" and text==answer,
                         finish=choice["finish_reason"], text=text, tokens=usage["completion_tokens"],
                         thinking=usage["completion_tokens_details"]["reasoning_tokens"]))
    run = dict(suite=suite, workload=fingerprint(tasks), effort=effort, rows=rows, turn=info)
    print(effort, suite, summary(run), flush=True)
    return run


def summary(run):
    tasks, rows, info = cases(run["suite"]), run["rows"], run["turn"]
    check_turn(info,4096)
    require(fingerprint(tasks) == run["workload"] and info["rows"] == len(rows) == len(tasks)
            and info["pair_cycles"] == 0 and not info["forced"], "Changed workload")
    for row, (name, _, answer), stop in zip(rows,tasks,info["stops"],strict=True):
        require(row["id"] == name and row["ok"] is (row["finish"]=="stop" and row["text"]==answer)
                and row["tokens"] == (stop-1 if stop else 4096)
                and 0 <= row["thinking"] <= row["tokens"], "Changed score or token count")
    return dict(missed=[r["id"] for r in rows if not r["ok"]], passed=sum(r["ok"] for r in rows),
                tokens=sum(r["tokens"] for r in rows), thinking=sum(r["thinking"] for r in rows))


def audit(data):
    require("invalid" not in data and data["deploy"] is False and data["correctness_only"] is True,
            "Incomplete run")
    suites = data["suites"]
    require(len(set(suites)) == len(suites) > 0 and set(suites) <= {5,6,7,8}, "Wrong panels")
    require([(r["suite"],r["effort"]) for r in data["runs"]] ==
            [(n,e) for n in suites for e in LEVELS], "Incomplete effort comparison")
    result = {}
    for run in data["runs"]:
        suite = run["suite"]
        table = result.setdefault(suite,{})
        row = summary(run)
        table[run["effort"]] = row
        row["lost"] = sorted(set(row["missed"]) - set(table["xhigh"]["missed"]))
    return result


def compare(custom, stock):
    """Match both models by prompt tokens at each level before comparing task outcomes."""
    require(custom and len(custom) == len(stock), "Missing control")
    identity = custom[0]["identity"]
    require(identity["sha256"] == SHA and identity["modules"] == 170, "Wrong adapter")
    base = dict(model=identity["model"], embedding=identity["embedding"], adapter=None)
    totals = {}
    seen = set()
    for a,b in zip(custom,stock,strict=True):
        require(a["identity"] == identity and b["identity"] == base and a["suites"] == b["suites"]
                and not seen.intersection(a["suites"]), "Mismatched or repeated control")
        seen.update(a["suites"])
        audit(a)
        audit(b)
        for x,y in zip(a["runs"],b["runs"],strict=True):
            require(x["turn"]["inputs"] == y["turn"]["inputs"] and x["workload"] == y["workload"],
                    "Changed inputs")
            for role, result in (("custom",x),("stock",y)):
                table = totals.setdefault(role, {})
                row = table.setdefault(result["effort"],dict(passed=0,tokens=0,thinking=0,missed=[]))
                score = summary(result)
                for key in ("passed","tokens","thinking"):
                    row[key] += score[key]
                row["missed"].extend(f"{result['suite']}/{task}" for task in score["missed"])
    for table in totals.values():
        for row in table.values():
            row["lost_vs_xhigh"] = sorted(set(row["missed"])-set(table["xhigh"]["missed"]))
    for effort in LEVELS:
        row = totals["custom"][effort]
        row["lost_vs_stock"] = sorted(set(row["missed"])-set(totals["stock"][effort]["missed"]))
    return dict(panels=sorted(seen), tasks=12*len(seen), totals=totals, timing=None, deploy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--suites", nargs="+", type=int, choices=(5,6,7,8), default=[5,6])
    parser.add_argument("--rest", type=int, default=0, choices=range(61), metavar="SECONDS")
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--paced", action="store_true")
    args = parser.parse_args()
    require(len(args.suites) == len(set(args.suites)), "Duplicate panel")
    require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    import native_mtp  # Load the batch parity module before the mapped embedding changes sys.path.
    data = dict(suites=args.suites, correctness_only=True, deploy=False, paced=args.paced, rest_s=args.rest, runs=[])
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            for suite in args.suites:
                for effort in LEVELS:
                    if data["runs"] and args.rest:
                        time.sleep(args.rest)
                    guard(host)
                    memory_check()
                    data["runs"].append(measure(lm,tok,host,suite,effort,args.paced))
                    guard(host)
                    memory_check()
            print(json.dumps(audit(data),indent=2))
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
