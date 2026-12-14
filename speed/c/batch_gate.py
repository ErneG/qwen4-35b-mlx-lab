"""Audit paired batch data offline. Keep deployment separate from this experiment."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from batch_verify import SHA, require

RESULTS = Path(__file__).resolve().parents[2] / "results"


def summarize(values):
    require(all(isfinite(x) and x > 0 for x in values), "Invalid timing")
    return dict(median=median(values), low=min(values), high=max(values))


def screen(data, modes):
    pairs, batch, steps = (data[key] for key in ("pairs", "batch", "steps"))
    runs = data["runs"]
    require("invalid" not in data and pairs == 5 and steps >= 16 and batch >= 8 and
            len(data["names"]) == len(set(data["names"])) == batch, "Incomplete benchmark")
    require([(r["pair"], r["mode"]) for r in runs] ==
            [(i, m) for i in range(pairs) for m in (modes if i%2 == 0 else modes[::-1])],
            "Unmatched benchmark order")
    require([r["mode"] for r in data["warmup"]] == list(modes), "Missing warmup")
    if "delayed" in modes:
        require(data["warmup"][-1]["abort_checked"], "Missing rollback test")
    groups = {mode: [r for r in runs if r["mode"] == mode] for mode in modes}
    control = groups["greedy"]
    failed = []
    summary = {}
    for mode, group in groups.items():
        ref = control[0]
        if any(r["output"] != ref["output"] or r["first_diff"] or r["matched"] != batch or
               r["continuation_matches"] != batch for r in group):
            failed.append(mode + " changed tokens")
        if any(r["state"] != ref["state"] or r["state_matches"] != 30 for r in group):
            failed.append(mode + " changed recurrent state")
        require(all(isclose(r["seconds"]*r["tps"], batch*steps) for r in group), "Wrong token count")
        stats = {k:summarize([r[k] for r in group]) for k in ("tps","prefill_s","seconds","peak_gib")}
        stats["total_s"] = summarize([r["prefill_s"] + r["seconds"] for r in group])
        summary[mode] = stats
        for key in ("prefill_s","seconds","total_s"):
            if any(stats[key][metric] > summary["greedy"][key][metric] for metric in ("median","high")):
                failed.append(f"{mode} has higher median or worst {key}")
    if "delayed" in modes:
        for old, new in zip(groups["history"], groups["delayed"]):
            if not old["ragged"] or any(old[key] != new[key] for key in ("retained","state","output","cycles")):
                failed.append("Speculative paths differ or missed ragged rows")
                break
    return dict(summary=summary, blockers=failed)


def check_tasks(data, suite, identity):
    if not data or data.get("invalid") or not data.get("runs"):
        return [f"{suite} incomplete"]
    require(data["identity"] == identity and data["suite"] == suite, "Wrong task configuration")
    expected = {"port","sort","rename"}
    if suite != "terminal":
        from work_quality import panel
        expected = {name for name,_,_ in panel(int(suite))}
    runs = data["runs"]
    require(len(runs)%2==0 and [(r["pair"],r["mode"]) for r in runs] ==
            [(i,m) for i in range(len(runs)//2) for m in
             (("pipeline","greedy") if i%2 else ("greedy","pipeline"))], "Wrong task order")
    failed = []
    if len(runs) < 10:
        failed.append(f"{suite} lacks five timing pairs")
    for run in runs:
        rows = run["rows"]
        require({r["id"] for r in rows} == expected and len(rows)==len(expected), "Missing tasks")
        if not run["turns"] or any(t["stopped"] != t["rows"] for t in run["turns"]):
            failed.append(f"{suite} incomplete generation")
        for r in rows:
            if not r["ok"] or r.get("invalid") or r.get("failed"):
                failed.append(f"{suite} unsolved {r['id']}")
    if len({tuple((t["inputs"],t["outputs"],t["rows"],t["steps"]) for t in r["turns"]) for r in runs}) != 1:
        failed.append(f"{suite} changed tokens")
    if len(runs) >= 10:
        before, after = [summarize([r["seconds"] for r in runs if r["mode"]==mode])
                         for mode in ("greedy","pipeline")]
        if any(after[k] > before[k] for k in ("median","high")):
            failed.append(f"{suite} higher time")
    if suite == "terminal":
        reference = {r["id"]:r["fixture"] for r in runs[0]["rows"]}
        require(all({r["id"]:r["fixture"] for r in run["rows"]} == reference for run in runs),
                "Changed terminal fixture")
        for name in sorted(expected):
            for field in ("first_action_s","seconds"):
                values = [[row.get(field) for run in runs if run["mode"]==mode for row in run["rows"]
                           if row["id"]==name] for mode in ("greedy","pipeline")]
                if any(None in group for group in values):
                    failed.append(f"{name} missing {field}")
                else:
                    a,b = map(summarize, values)
                    if any(b[k] > a[k] for k in ("median","high")):
                        failed.append(f"{name} higher {field}")
    return sorted(set(failed))


def compare_answers(data, production):
    """Keep local scheduling effects separate from differences across runtimes."""
    def solved(rows):
        return {r["id"] for r in rows if r["ok"]}
    def ids(rows):
        return {r["id"] for r in rows}
    runs = data["runs"]
    require(all(ids(rows)==ids(runs[0]["rows"]) and len(rows)==len(ids(rows)) for rows in production),
            "Production workload differs")
    prior = set.union(*(solved(rows) for rows in production))
    control = set.union(*(solved(r["rows"]) for r in runs if r["mode"]=="greedy"))
    trial = set.intersection(*(solved(r["rows"]) for r in runs if r["mode"]=="pipeline"))
    return dict(control_pass=len(control), candidate_pass=len(trial),
                lost_vs_control=sorted(control-trial), lost_vs_prior_splash=sorted(prior-trial))


def audit(folder):
    def read(name):
        return json.loads((folder / f"expo-{name}.json").read_text())
    custom, stock, pipeline = map(read, ("batch-05", "batch-stock", "pipeline-01"))
    identity = custom["identity"]
    require(identity == pipeline["identity"] and identity["sha256"] == SHA and identity["modules"]==170
            and stock["identity"] == dict(model=identity["model"], embedding=identity["embedding"], adapter=None),
            "Wrong adapter or stock control")
    for key in ("batch","steps","inputs","names","lengths"):
        require(stock[key] == custom[key] == pipeline[key], "Different workloads")
    modes = ("greedy", "history", "delayed")
    report = dict(custom=screen(custom,modes), stock=screen(stock,modes),
                  prefill=screen(pipeline, ("greedy","pipeline")))
    blockers = report["prefill"]["blockers"]
    comparisons = {}
    for suite in ("terminal","5","6"):
        name = "batch-terminal" if suite=="terminal" else "batch-panel-" + suite
        path = folder / f"expo-{name}.json"
        data = read(name) if path.exists() and path.stat().st_size else None
        blockers.extend(check_tasks(data, suite, identity))
        if data and not data.get("invalid") and data.get("runs"):
            if suite=="terminal":
                terminal = json.loads((RESULTS/"expo-terminal-01.json").read_text())
                original = [r["rows"] for r in terminal["runs"] if r["role"]=="updated"]
                fixtures = {x["id"]:x["fixture"] for x in data["runs"][0]["rows"]}
                require(all({x["id"]:x["fixture"] for x in rows}==fixtures for rows in original),
                        "Different Splash terminal fixtures")
            else:
                from work_quality import panel, fingerprint
                labels = ("quality","repeat") if suite=="5" else ("holdout",)
                records = [json.loads((RESULTS/f"work-{label}-reserve.json").read_text()) for label in labels]
                require(all(r["panel_sha256"]==fingerprint(panel(int(suite))) for r in records),
                        "Different Splash tasks")
                original = [r["rows"] for r in records]
            comparisons[suite] = compare_answers(data, original)
            for name in comparisons[suite]["lost_vs_prior_splash"]:
                blockers.append(f"{suite} missing prior Splash success {name}")
    report["prefill"]["task_checks"] = comparisons
    report["local_checks_passed"] = not any(item["blockers"] for item in report.values())
    report["outside_scope"] = ["Official paired Terminal-Bench 2.1", "Production runtime comparison"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    args = parser.parse_args()
    result = audit(args.folder)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["local_checks_passed"]:
        raise SystemExit(2)
