"""Audit one draft offline. Exit 2 if a result is missing, slower or less accurate."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from draft_trace import DRAFT_DIGEST, TARGET_DIGEST
from live_custom import anchor, compare_runs, panel
from paired import CFG, HERE, target_id
from swift_weights import require
from work_quality import panel as reasoning_panel, fingerprint


def timing(a, b):
    require(min(len(a),len(b)) >= 5 and all(math.isfinite(x) and x > 0 for x in a+b), "Bad timing")
    def stats(x):
        return dict(median=median(x), p90=sorted(x)[math.ceil(.9*len(x))-1], low=min(x), high=max(x))
    return dict(base=stats(a), trained=stats(b))


def check_terminal(runs, candidate):
    require(len(runs) == 11, "Need five paired terminal runs plus a final control")
    issues, times = [], {}
    reference = [(r["id"], r["fixture"]) for r in runs[0]["rows"]]
    require([k for k,_ in reference] == ["port","rename","sort"], "Missing terminal task")
    for i, run in enumerate(runs):
        role = ("updated", "expo-trained")[i%2]
        require(run["role"] == role and run["draft"] == (DRAFT_DIGEST,candidate)[i%2]
                and run["identity"]["target"] == target_id(role)
                and dict(run["identity"],target=None) == dict(runs[0]["identity"],target=None)
                and [(r["id"],r["fixture"]) for r in run["rows"]] == reference, "Unpaired terminal test")
        if run.get("pressure_seen"):
            issues.append("memory pressure")
    for j, (name,_) in enumerate(reference):
        controls, trials = [[r["rows"][j] for r in runs[k::2]] for k in (0,1)]
        if any(r["invalid"] or r["failed"] or not r["ok"] for r in trials):
            issues.append(f"{name} incomplete or invalid")
        if any(r["ok"] for r in controls) and not all(r["ok"] for r in trials):
            issues.append(f"{name} lost a solve")
        if not all(r["ok"] for r in controls+trials):
            continue
        times[name] = {}
        for field in ("first_action_s", "seconds"):
            t = timing([r[field] for r in controls],[r[field] for r in trials])
            times[name][field] = t
            if any(t["trained"][k] > t["base"][k] for k in ("median","p90")):
                issues.append(f"{name} {field} has a higher median or P90")
    return issues, times


def audit(folder, fit, live, long, quality, terminal):
    candidate = fit["merged"]
    require(fit["draft"] == DRAFT_DIGEST and candidate != DRAFT_DIGEST and
            candidate == CFG["experimental_drafts"]["expo-trained"]["sha256"], "Draft mismatch")
    for data in (fit, long, quality, terminal):
        require(data["teacher"] == TARGET_DIGEST and "invalid" not in data, "Invalid measurement")
    require("invalid" not in live and terminal["suite"] == "local-terminal-v1"
            and quality["draft"] == candidate, "Mixed candidates")
    issues, times = check_terminal(terminal["runs"], candidate)
    runs = live["runs"]
    require(len(runs) == 12 and runs[1]["draft"] == DRAFT_DIGEST and runs[2]["draft"] == candidate
            and [r["id"] for r in runs[0]["rows"]] == [k for _, k, *_ in panel()], "Incomplete live data")
    checks = compare_runs(runs, anchor()[1])
    for result in checks:
        if result["changed"]:
            issues.append("complete reply changed")
        for key in ("stock", "custom", "original"):
            for name in result[key]["lost"]:
                issues.append(f"missing {key} success {name}")
    for group in runs[1]["summary"]:
        a, b = [[run["summary"][group] for run in runs[index::2]] for index in (1,2)]
        if min(x["tokens_cycle"] for x in b) < max(x["tokens_cycle"] for x in a):
            issues.append(f"fewer accepted tokens per cycle on {group}")
        for field in ("wall_s", "median_decode", "median_prefill" if group=="doc" else None):
            if not field:
                continue
            t = timing([x[field] for x in a], [x[field] for x in b])
            if field == "wall_s":
                if any(t["trained"][k] > t["base"][k] for k in ("median","p90")):
                    issues.append(f"higher wall time on {group}")
            elif t["trained"]["median"] < t["base"]["median"]:
                issues.append(f"lower {field} on {group}")
    require([r["draft"] for r in long["runs"]] == [DRAFT_DIGEST,candidate,DRAFT_DIGEST]
            and all(len(r["rows"]) == 12 for r in long["runs"]), "Missing long control")
    for a,b,c in zip(*(run["rows"] for run in long["runs"])):
        require(a["prompt"] == b["prompt"] == c["prompt"] and a["tokens"] == c["tokens"],
                "Long controls disagree")
        if a["tokens"] != b["tokens"]:
            issues.append(f"long {a['kind']} token mismatch")
    require([r["offset"] for r in quality["panels"]] == [5,6], "Incomplete quality data")
    for run, names in zip(quality["panels"], [("quality","repeat"), ("holdout",)]):
        tasks = reasoning_panel(run["offset"])
        require(run["panel_sha256"] == fingerprint(tasks) and
                [r["id"] for r in run["rows"]] == [t[0] for t in tasks], "Changed panel")
        passed = {x["id"] for x in run["rows"] if x["ok"]}
        for name in names:
            ref = json.loads((folder / f"work-{name}-reserve.json").read_text())
            require(ref["panel_sha256"] == run["panel_sha256"] and ref["settings"] == run["settings"]
                    and "invalid" not in ref and len(ref["rows"]) == len(tasks), "Invalid comparison")
            for lost in sorted({x["id"] for x in ref["rows"] if x["ok"]} - passed):
                issues.append(f"panel {run['offset']} lost {lost}")
    return dict(candidate=candidate, blockers=sorted(set(issues)), terminal_seconds=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE.parent / "results")
    parser.add_argument("--external", type=Path, help="Paired Terminal-Bench 2.1 results")
    args = parser.parse_args()
    def read(name):
        return json.loads((args.folder / f"expo-{name}.json").read_text())
    try:
        result = audit(args.folder, *(read(k) for k in ("draft-fit","live-02","long-01","quality-01","terminal-01")))
        if args.external is None:
            result["blockers"].append("Terminal-Bench 2.1 unverified")
        else:
            external = json.loads(args.external.read_text())
            require(external["suite"] == "Terminal-Bench 2.1" and external["teacher"] == TARGET_DIGEST
                    and external["drafts"] == [DRAFT_DIGEST,result["candidate"]]
                    and external["task_ids"] and set(external["task_ids"]) == set(external["tasks"])
                    and "invalid" not in external, "Missing or incompatible official runs")
            for name, pair in external["tasks"].items():
                a,b = pair["base"],pair["trained"]
                require(len(a)==len(b) and [r["seed"] for r in a]==[r["seed"] for r in b],
                        "Unpaired official task")
                t = timing([r["seconds"] for r in a], [r["seconds"] for r in b])
                if any(x["ok"] and not y["ok"] for x,y in zip(a,b)) or any(
                        t["trained"][k] > t["base"][k] for k in ("median","p90")):
                    result["blockers"].append(f"Terminal-Bench 2.1 regression {name}")
    except (OSError, KeyError, TypeError, IndexError, ValueError) as e:
        result = dict(blockers=[str(e)])
    result["eligible"] = not result["blockers"]
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["eligible"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
