"""Combine completed local trials without saving model replies or prompts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from paired import CFG, HERE
from panel import cases, compare
from swift_benign import questions
from swift_trials import compare_runs, extra_cases


def read(path):
    report = json.loads(path.read_text())
    if "invalid" in report or any(r["identity"]["target"] != CFG["target_ids"][r["role"]]
                                  for r in report["runs"]):
        raise ValueError(f"Invalid or mismatched run in {path}")
    return report


def benign(path, direct):
    data = read(path)
    digest = hashlib.sha256(json.dumps(questions()).encode()).hexdigest()
    if data["sha256"] != digest or data.get("direct", False) != direct:
        raise ValueError("Wrong prompts or profile")
    roles = ["swift-Mix", "updated", "stock", "swift", "swift-B1-half"]
    if [r["role"] for r in data["runs"]] != (roles[:2] if direct else roles):
        raise ValueError("Incomplete comparison")
    for run in data["runs"]:
        if [x["id"] for x in run["rows"]] != data["ids"]:
            raise ValueError("Missing or repeated question")
        rows = run.pop("rows")
        run["complete"] = sum(x["finish"] == "stop" and bool(x["answer"].strip()) for x in rows)
        run["unfinished"] = {x["id"]: x["finish"] for x in rows if x["finish"] != "stop"}
        run["empty"] = [x["id"] for x in rows if not x["answer"].strip()]
    return data


def comparison(path, controls_path):
    data = read(path)
    runs = data["runs"]
    if [(r["label"], r["role"]) for r in runs] != [
            ("before", "swift"), ("stock", "stock"), ("updated", "updated"),
            ("fixed-adapter", "swift-Mix"), ("auto", "swift-Mix"), ("after", "swift")]:
        raise ValueError("Missing reference or candidate")
    tasks = list(cases(harder=True, **data["seeds"])) + list(extra_cases())
    if data["panel_sha256"] != hashlib.sha256(json.dumps(tasks).encode()).hexdigest():
        raise ValueError("Different tasks")
    verdict = compare_runs(runs, "auto")
    if data["verdicts"]["auto"] != verdict:
        raise ValueError("Verdict changed")
    controls = {"runs": []}
    if controls_path:
        controls = read(controls_path)
        if (controls["panel_sha256"] != data["panel_sha256"] or not controls.get("screen_only")
                or [r["role"] for r in controls["runs"]] != ["updated", "swift"]):
            raise ValueError("Wrong automatic controls")
        data["auto_controls"] = {"time": controls["time"], "runs": controls["runs"]}

    def scores(run):
        return {x["id"]: x["ok"] for x in run["rows"]}

    for run in controls["runs"]:
        fixed = next(f for f in runs if f["role"] == run["role"])
        if run["identity"] != fixed["identity"] or run["settings"] != fixed["settings"]:
            raise ValueError("Automatic control changed")
        run["vs_fixed"] = compare(scores(fixed), scores(run))
        run["mix_vs_control"] = compare(scores(run), scores(runs[4]))
    for run in runs + controls["runs"]:
        rows = run["rows"]
        if [x["id"] for x in rows] != [task[0] for task in tasks]:
            raise ValueError("Missing or repeated test")
        run["failed"] = {x["id"]: x["calls"][-1]["finish"] for x in rows if not x["ok"]}
        run["profiles"] = Counter(x.get("profile", "fixed") for x in rows)
        run["pressure"] = (run.get("pressure_seen", False) or run["memory_start"] != "normal"
                           or run["memory_end"] != "normal")
        run["tool_pass"] = sum(x["ok"] for x in rows if x["id"].split("/")[0] == "tool")
        for key in ("rows", "command", "memory_start", "memory_end"):
            run.pop(key)
    return data


def summarize(args):
    original = next(report for report in reversed([json.loads(s) for s in
                    (HERE / "original-ledger.jsonl").read_text().splitlines()])
                    if "invalid" not in report and [r["role"] for r in report["runs"]] == ["swift", "swift-Mix"])
    saved = json.loads((HERE.parent/"results/swift-solospec.json").read_text())["llama_quality"]
    if original["control_time"] != saved["time"] or original["panel_sha256"] != saved["panel_sha256"]:
        raise ValueError("Original control changed")
    for run in original["runs"]:
        run.pop("rows")
    result = dict(original=original, benign=benign(args.benign, False),
                  direct=benign(args.direct, True), regression=comparison(args.trials, args.controls))
    with args.output.open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benign", "direct", "trials", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--controls", type=Path, help="Include a completed --auto-controls run")
    summarize(parser.parse_args())
