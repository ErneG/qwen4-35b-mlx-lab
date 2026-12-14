"""Recheck each task against the current profile and the original model, offline."""
import json
from pathlib import Path

from profile_transfer import audit, require, schedule

SUITES = ("5", "6", "transfer")
ROLES = ("stock", "updated")
SETTINGS = ("engine", "kv", "states", "activations")


def compare(records):
    """Treat every lost pass as a failure, even when total accuracy improves."""
    require(set(records) == {(s, r) for s in SUITES for r in ROLES}, "Missing or extra record")
    settings = None
    questions = set()
    report = {}
    for suite in SUITES:
        scores = {}
        results = {}
        inputs = {}
        for role in ROLES:
            data = records[suite, role]
            require((data["role"], data["suite"]) == (role, suite), "Record in wrong slot")
            current = tuple(data["identity"][k] for k in SETTINGS)
            if settings is None:
                settings = current
            require(current == settings and all(current), "Changed engine or cache settings")
            checked = audit(data)
            require(data["summary"] == checked, "Saved score disagrees with replies")
            for policy, counts in checked["metrics"].items():
                label = role + "_" + policy
                results[label] = dict(counts, combined=counts["input"] + counts["output"])
                scores[label] = set(counts["missed"])
                inputs[label] = {row["id"]: row["inputs"] for run in data["runs"]
                                 if run["policy"] == policy for row in run["rows"]}
        prompts = [p for _, policy, cases in schedule(suite) if policy == "auto" for _, p, _ in cases]
        questions.update(prompts)
        changes = {}
        candidate = scores["updated_indexed"]
        for label, missed in scores.items():
            if label != "updated_indexed":
                changes[label] = dict(lost=sorted(candidate - missed), gained=sorted(missed - candidate))
        for policy in ("auto", "indexed"):
            require(inputs["stock_" + policy] == inputs["updated_" + policy], "Different model inputs")
        changed = {name for name, value in inputs["updated_auto"].items()
                   if inputs["updated_indexed"][name] != value}
        by_input = {}
        for role in ROLES:
            base, trial = scores[role + "_auto"], scores[role + "_indexed"]
            by_input[role] = dict(lost=sorted((trial - base) & changed),
                                  gained=sorted((base - trial) & changed),
                                  same_input_flips=sorted((base ^ trial) - changed))
        report[suite] = dict(cases=len(prompts), changed_inputs=len(changed), by_input=by_input,
                             results=results, changes=changes)
    return dict(suites=report, distinct_prompts=len(questions),
                lost_pass=any(change["lost"] for s in report.values() for change in s["changes"].values()),
                timing=None, deploy=False)


def read(directory):
    records = {}
    for suite in SUITES:
        for role in ROLES:
            suffix = "-stock" if role == "stock" else ""
            records[suite, role] = json.loads((directory / f"expo-broad-{suite}{suffix}.json").read_text())
    return compare(records)


if __name__ == "__main__":
    print(json.dumps(read(Path(__file__).resolve().parents[1] / "results"), indent=2))
