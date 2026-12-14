"""Recompute the headline results from the public records. No model or network needed."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "serving-hillclimb"), str(ROOT / "speed/c")]
import original_quality as original
import profile_compare
import prefill_reduce
import fused_timing
import terminal_short
from swift_weights import require


def read(name):
    data = json.loads((ROOT / "results" / (name + ".json")).read_text())
    require("invalid" not in data, "Invalid " + name)
    return data


def main():
    cases = [(k, q + "\nYour whole response must be the exact requested value. No explanation, markup or work.", a)
             for k, q, a in original.cases(6) if k not in ("cold","warm")]
    report = dict(engine="llama.cpp b13077", options=original.OPTIONS, settings=original.SETTINGS,
                  revision=original.CFG["revision"], swift_revision=original.CFG["swift_revision"],
                  panel_sha256=hashlib.sha256(json.dumps(cases).encode()).hexdigest())
    scores = original.frozen_controls(report, cases)
    print("Original precision panel", {k:sum(v.values()) for k,v in scores.items()}, "of", len(cases))
    for role, labels in scores.items():
        saved = next(r for r in read("swift-solospec")["llama_quality"]["runs"] if r["role"]==role)
        if role != "original":
            require(original.compare(scores["original"],labels)==saved["vs_original"], "Changed original control")
    replay = profile_compare.read(ROOT / "results")
    print("Distinct prompts", replay["distinct_prompts"])
    for suite, row in replay["suites"].items():
        print(suite, {name: m["passed"] for name,m in row["results"].items()}, "of", row["cases"])
        print("Custom losses against current policy", row["changes"]["updated_auto"]["lost"])
    ratios = []
    for suffix in ("", "-reverse", "-stock"):
        data = read("expo-prefill-reduce" + suffix)
        summary = prefill_reduce.summarize(data)
        require(summary == data["summary"], "Unexpected prefill record")
        ratios.extend(summary.get("pair_speedups", []))
    require(len(ratios)==10, "Incomplete paired comparison")
    print("MLX prefill paired gain", round(100*(median(ratios)-1),2), "%")
    print("MLX eight-stream decode", fused_timing.audit(read("expo-fused-time-8"))["tps"])
    print("Local terminal fixtures", terminal_short.audit(read("expo-terminal-short"))["solved"])
    copies = read("cycle-copy-isolated")["runs"]
    require([x["verifier"] for x in copies] == ["all","auto","all"], "Unexpected verification order")
    for run in copies:
        rows = [r for r in run["rows"] if r["mode"]=="whole"]
        require(len(rows)==5 and all(r["ok"] and not r["thinking"] and not r["cached"] for r in rows),
                "Changed copy task")
        rates = [r["decode"] for r in rows]
        print("File copy",run["verifier"],"median",round(median(rates),1),"peak",round(max(rates),1))
    for run in read("work-engine")["runs"]:
        docs = [r for r in run["rows"] if r["kind"]=="doc"]
        edits = [r for r in run["rows"] if r["kind"]=="edit"]
        require(len(docs)==len(edits)==5 and all(r["ok"] and not r["cached"] for r in docs+edits),
                "Unexpected edit or prefill conditions")
        print("Splash", run["ple"], "cold median",round(median(r["prefill"] for r in docs)),
              "edit median",round(median(r["decode"] for r in edits)))


if __name__ == "__main__":
    main()
