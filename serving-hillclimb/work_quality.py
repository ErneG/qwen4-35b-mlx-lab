"""Compare automatic effort with fixed effort on custom and unmodified Q8."""
import argparse
import datetime
import hashlib
import json
import os
from functools import partial
from pathlib import Path

from paired import CFG, MODELS, measure, one
from panel import cases, compare
from profiles import automatic
from swift_trials import extra_cases, compare_runs


PASSES = {
    "before": ("updated", one),
    "auto": ("updated", automatic),
    "after": ("updated", one),
    "stock": ("stock", one),
}
FOLLOWUPS = {"verify": ("updated", partial(automatic, verify=True)), "spec": ("updated", automatic),
             "reserve": ("updated", partial(automatic, reserve=True))}


def passes(candidate):
    order = dict(PASSES)
    if candidate == "reserve":
        order["spec"] = FOLLOWUPS["spec"]
    if candidate in FOLLOWUPS:
        order[candidate] = FOLLOWUPS[candidate]
    return order


def verifier_for(label):
    return "auto" if label in ("spec", "reserve") else "all"


def panel(offset):
    return [*cases(harder=True, seed=6631+offset, hard_seed=14267+offset,
                   lookup_seed=117+offset), *extra_cases()]


def fingerprint(tasks):
    return hashlib.sha256(json.dumps(tasks).encode()).hexdigest()


def validate(records, tasks, order):
    runs = []
    for label, (role, strategy) in order.items():
        run = records[label]
        if ("invalid" in run or run["panel_sha256"] != fingerprint(tasks)
                or run["label"] != label or run["role"] != role
                or run["policy"] != ("fixed" if strategy is one else label)
                or run.get("verifier", "all") != verifier_for(label)
                or run["identity"]["target"] != CFG["target_ids"][role]
                or run["identity"]["states"] != "exact"
                or [r["id"] for r in run["rows"]] != [k for k, _, _ in tasks]):
            raise ValueError(f"Invalid or unmatched pass {label}")
        if label == "reserve":
            for row in run["rows"]:
                expected = run["settings"]["max_tokens"] * 3 // 4 if row["profile"] == "reason" else None
                if row.get("budget") != expected:
                    raise ValueError("Unexpected thinking budget")
        runs.append(run)
    return runs


def holdout(records, tasks):
    a, b = validate(records, tasks, {"stock": PASSES["stock"], "reserve": FOLLOWUPS["reserve"]})
    if (a["settings"] != b["settings"] or
            any(a["identity"][k] != b["identity"][k] for k in ("engine", "kv", "states", "activations"))):
        raise ValueError("Different settings or engine")
    result = compare({x["id"]: x["ok"] for x in a["rows"]}, {x["id"]: x["ok"] for x in b["rows"]})
    result["quality_pass"] = not result["lost"] and result["candidate_pass"] == len(tasks)
    return result


def assess(records, tasks, candidate="auto"):
    runs = validate(records, tasks, passes(candidate))
    before, auto, after, stock = runs[:4]
    chosen = records[candidate]
    refs = [before, stock]
    if candidate in FOLLOWUPS:
        refs.append(auto)
    if candidate == "reserve":
        refs.append(records["spec"])
    if candidate in ("spec", "reserve"):
        def choices(run):
            return [(row["profile"], row["effort"]) for row in run["rows"]]
        if choices(auto) != choices(chosen) or choices(auto) != choices(records["spec"]):
            raise ValueError("Different reasoning profiles")
    result = compare_runs([*refs, chosen, after], candidate, include_policies=("auto","spec"))
    result["quality_pass"] = not result["lost_any"] and all(r["ok"] for r in chosen["rows"])
    times = [r["summary"]["seconds"] for r in (before, after)]
    if max(times) > min(times) * (1 + CFG["slowdown_limit"]):
        result["warnings"].append("control times differ by more than the tolerance")
        result["repeat_candidate"] = False
    if candidate in FOLLOWUPS:
        result["warnings"].append("follow-up outside control pair, quality only")
        result["repeat_candidate"] = False
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("action", choices=[*PASSES, *FOLLOWUPS, "check", "check-holdout",
                                           *("check-"+k for k in FOLLOWUPS)])
    parser.add_argument("--offset", type=int, default=5)
    args = parser.parse_args()
    candidate = args.action.removeprefix("check-")
    sequence = passes(candidate)
    paths = {k: Path(f"{args.prefix}-{k}.json") for k in sequence}
    tasks = panel(args.offset)
    if args.action.startswith("check"):
        if candidate == "holdout":
            data = {k: json.loads(Path(f"{args.prefix}-{k}.json").read_text()) for k in ("stock","reserve")}
            result = holdout(data, tasks)
        else:
            result = assess({k: json.loads(p.read_text()) for k,p in paths.items()}, tasks,
                            candidate if candidate in FOLLOWUPS else "auto")
        print(json.dumps(result, indent=2))
        if not result["quality_pass"] or (args.action == "check" and not result["repeat_candidate"]):
            raise SystemExit(2)
        return
    if not (MODELS/"rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use ../bin/gpu-lock --try")
    role, strategy = sequence[args.action]
    record = dict(label=args.action, policy="fixed" if strategy is one else args.action,
                  verifier=verifier_for(args.action),
                  time=datetime.datetime.now().astimezone().isoformat(),
                  panel_sha256=fingerprint(tasks), offset=args.offset)
    with paths[args.action].open("x") as out:
        try:
            measure(role, dict(CFG["settings"], reasoning_effort="xhigh"), tasks, record,
                    run_case=strategy, exact_cache=True, verifier=record["verifier"])
            print(record["summary"], flush=True)
        except BaseException as e:
            record["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            record.pop("command", None)
            print(json.dumps(record, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
