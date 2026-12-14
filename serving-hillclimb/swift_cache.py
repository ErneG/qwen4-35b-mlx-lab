"""Repeat three formatted document requests with different output instructions."""
import argparse
import json
import os
from pathlib import Path
import statistics

from paired import CFG, MODELS, measure
from panel import cases
from profiles import PROFILES


def main(path, compact):
    if not (MODELS / "rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        raise SystemExit("Run under ../bin/gpu-lock --try")
    if path.exists():
        raise FileExistsError(path)
    seeds = [120, 121, 122]
    report = {"lookup_seeds": seeds, "runs": []}
    settings = dict(CFG["settings"], reasoning_effort="low")
    for mode in ("extract", "compact" if compact else "plain", "extract"):
        tasks = []
        for seed in seeds:
            for kind, prompt, answer in cases(0, lookup_seed=seed):
                if kind not in ("cold", "warm"):
                    continue
                if mode != "plain":
                    prompt, _ = PROFILES[mode].apply(prompt, settings)
                key = kind if seed == seeds[-1] else f"{kind}-{seed}"
                tasks.append((key, prompt, answer))
        run = {}
        measure("swift-B1-half", settings, tasks, run)
        if run["identity"] != report.get("identity", run["identity"]):
            raise RuntimeError("Engine or model changed")
        report["identity"] = run["identity"]
        rows = run["rows"]
        for row in rows:
            call = row["calls"][0]
            cold = row["id"].startswith("cold")
            if (cold and call["cached"]) or (not cold and call["cached"] < .9 * call["input"]):
                raise RuntimeError("Unexpected cache hit or miss")
        summary = {"mode": mode, "passed": run["summary"]["passed"],
                   "pressure": run.get("pressure_seen", False) or run["memory_start"] != "normal"
                   or run["memory_end"] != "normal", "rows": rows}
        for prefix in ("cold", "warm"):
            times = [r["calls"][0]["ttft_ms"] for r in rows if r["id"].startswith(prefix)]
            summary[prefix + "_ms"] = round(statistics.median(times), 3)
        print(mode, summary["passed"], summary["cold_ms"], summary["warm_ms"], flush=True)
        report["runs"].append(summary)
    with path.open("x") as f:
        print(json.dumps(report, indent=2), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--compact", action="store_true", help="Use a short instruction instead of removing it")
    args = parser.parse_args()
    main(args.path, args.compact)
