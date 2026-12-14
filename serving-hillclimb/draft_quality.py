"""Check the trained draft against all prior successes on both reasoning panels."""
import argparse
from functools import partial
import json
from pathlib import Path

from draft_trace import BASE, DRAFT_DIGEST, TARGET_DIGEST, digest, guard, selection
from paired import CFG, HERE, measure
from panel import compare
from profiles import automatic
from swift_weights import require
from work_quality import panel, fingerprint


def candidate(fit):
    manifest = json.loads((fit / "fit.json").read_text())
    folder = fit.resolve() / "draft"
    sha = manifest["merged"]
    require(manifest["teacher"] == TARGET_DIGEST and manifest["draft"] == DRAFT_DIGEST and
            digest(folder / "model.safetensors") == sha and
            digest(folder / "config.json") == digest(BASE / "config.json"), "Wrong draft")
    selection(folder, sha)
    return folder, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = guard()
    draft, sha = candidate(args.fit)
    report = dict(teacher=TARGET_DIGEST, draft=sha, panels=[])
    with args.out.open("x") as f:
        try:
            for offset, names in [(5, ["quality", "repeat"]), (6, ["holdout"])]:
                tasks = panel(offset)
                controls = [json.loads((HERE.parent / f"results/work-{n}-reserve.json").read_text()) for n in names]
                for ref in controls:
                    require("invalid" not in ref and ref["panel_sha256"] == fingerprint(tasks)
                            and ref["identity"]["target"] == CFG["target_ids"]["updated"]
                            and ref["verifier"] == "auto" and ref["policy"] == "reserve"
                            and ref["settings"] == controls[0]["settings"]
                            and [r["id"] for r in ref["rows"]] == [t[0] for t in tasks], "Invalid reference")
                run = dict(offset=offset, panel_sha256=fingerprint(tasks))
                report["panels"].append(run)
                measure("expo-trained", controls[0]["settings"], tasks, run,
                        run_case=partial(automatic, reserve=True), exact_cache=True, verifier="auto",
                        draft_dir=draft, before_request=lambda: guard(start))
                run.pop("command")
                for ref in controls:
                    require(dict(run["identity"], target=None) == dict(ref["identity"], target=None)
                            and [(r["profile"], r["effort"], r.get("budget")) for r in run["rows"]] ==
                            [(r["profile"], r["effort"], r.get("budget")) for r in ref["rows"]],
                            "Different engine or effort settings")
                reference = {k: any(c["rows"][i]["ok"] for c in controls)
                             for i, (k, _, _) in enumerate(tasks)}
                run["quality"] = compare(reference, {r["id"]: r["ok"] for r in run["rows"]})
                print(offset, run["quality"], flush=True)
                guard(start)
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
