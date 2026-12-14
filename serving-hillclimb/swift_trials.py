"""Run a controlled adapter screen or a fresh regression test with request profiles."""
import argparse
import datetime
import hashlib
import json
import os

from paired import CFG, MODELS, measure, one, verdict
from panel import cases, compare
from profiles import adaptive, automatic


def extra_cases():
    yield "json", "Return only compact JSON with keys name then qty. Name is oat. Qty is 18.", '{"name":"oat","qty":18}'
    yield "csv", "Extract just the labels in order as comma-separated text without spaces. A:9 B:2 C:8", "A,B,C"
    yield "expression", "Return only the Python expression to join words with a colon. Use single quotes.", "':'.join(words)"
    yield "fix", "Return only the replacement for Python range(1, n) to include n. Keep the start. Use one space after the comma and on both sides of +.", "range(1, n + 1)"
    for branch, value in (("release-13", "3821"), ("docs", "50037")):
        yield "tool/" + branch, f"Use lookup to get the build number for branch {branch}. Return only that number.", value


def compare_runs(runs, candidate, *, include_policies=()):
    control, *_, repeat = runs
    chosen = next(r for r in runs if r["label"] == candidate)
    decision = verdict([control, chosen, repeat])
    for ref in runs:
        if ref["settings"] != control["settings"] or any(
                ref["identity"][key] != control["identity"][key]
                for key in ("engine", "kv", "states", "activations")):
            raise ValueError(f"Different settings or engine for {ref['label']}")
    shared = set(decision["shared_successes"])
    decision["matched_seconds"] = [
        round(sum(row["wall_s"] for row in run["rows"] if row["id"] in shared), 3)
        for run in (control, chosen, repeat)
    ]

    def scores(r):
        return {row["id"]: row["ok"] for row in r["rows"]}

    decision["by_reference"] = {
        ref["label"]: compare(scores(ref), scores(chosen)) for ref in runs
        if ref["label"] != candidate and ref["policy"] in ("fixed", *include_policies)
    }
    decision["lost_any"] = sorted({task for v in decision["by_reference"].values() for task in v["lost"]})
    if decision["lost_any"]:
        decision["repeat_candidate"] = False
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regression", choices=[k for k in CFG["target_ids"] if k.startswith("swift")])
    parser.add_argument("--auto", action="store_true", help="Select effort from request text and tools")
    parser.add_argument("--auto-controls", action="store_true",
                        help="Check automatic effort on custom Qwen and Swift, without timing claims")
    parser.add_argument("--gate", action="store_true", help="Exit 2 if the candidate loses any reference success")
    parser.add_argument("--seed-offset", type=int, default=1, help="Change all three regression data seeds")
    parser.add_argument("--screen", action="store_true", help="Only run the two candidate passes without timing claims")
    args = parser.parse_args()
    if args.auto_controls:
        if args.regression or args.gate or args.screen:
            parser.error("Use --auto-controls separately from a regression or gate")
        args.auto = True
    if args.auto and not (args.regression or args.auto_controls):
        parser.error("--auto requires --regression")
    if args.seed_offset < 1 or (args.screen and (not args.regression or args.regression == "swift" or args.gate)):
        parser.error("Use a positive seed offset. A screen requires an adapter and cannot certify a candidate.")
    if not (MODELS / "rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        raise SystemExit("Run under ../bin/gpu-lock --try")
    seeds = {}
    trial = [("swift-A1", "swift-A1", one), ("swift-B1", "swift-B1", one)]
    candidates = ["swift-A1", "swift-B1"]
    if args.regression or args.auto_controls:
        seeds = dict(seed=6631 + args.seed_offset, hard_seed=14267 + args.seed_offset,
                     lookup_seed=117 + args.seed_offset)
        if args.auto_controls:
            trial = [("custom-auto", "updated", automatic), ("swift-auto", "swift", automatic)]
            candidates = []
        else:
            trial = [("stock", "stock", one), ("updated", "updated", one)]
            if args.regression != "swift":
                trial.append(("fixed-adapter", args.regression, one))
            label, policy = ("auto", automatic) if args.auto else ("adaptive", adaptive)
            trial.append((label, args.regression, policy))
            candidates = [label]
    tasks = list(cases(harder=True, **seeds))
    if args.auto:
        tasks.extend(extra_cases())
    settings = dict(CFG["settings"], reasoning_effort="xhigh")
    data = {"time": datetime.datetime.now().astimezone().isoformat(),
            "panel_sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
            "seeds": seeds, "swift_revision": CFG["swift_revision"], "runs": []}
    path = MODELS / "swift-runs" / ("trials-" + data["time"].replace(":", "-") + ".json")
    print(path, flush=True)
    try:
        sequence = trial[-2:] if args.screen or args.auto_controls else [
            ("before", "swift", one), *trial, ("after", "swift", one)]
        for label, role, strategy in sequence:
            run = {"label": label, "policy": "fixed" if strategy is one else label}
            data["runs"].append(run)
            measure(role, settings, tasks, run, run_case=strategy)
            run["summary"]["output"] = sum(c["output"] for row in run["rows"] for c in row["calls"])
            run["summary"]["retries"] = sum(bool(r.get("retried")) for r in run["rows"])
            print(label, run["identity"]["target"], run["summary"], flush=True)
            path.write_text(json.dumps(data, indent=2))
        if (not args.regression and not args.auto_controls
                and data["runs"][1]["identity"]["target"] == data["runs"][2]["identity"]["target"]):
            raise ValueError("Both adapters have the same model ID")
        if args.screen or args.auto_controls:
            data["screen_only"] = True
            return
        data["verdicts"] = {name: compare_runs(data["runs"], name) for name in candidates}
        print(data["verdicts"])
    except BaseException as e:
        data["invalid"] = str(e) or type(e).__name__
        raise
    finally:
        path.write_text(json.dumps(data, indent=2) + "\n")
    if args.gate and any(v["lost_any"] for v in data["verdicts"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
