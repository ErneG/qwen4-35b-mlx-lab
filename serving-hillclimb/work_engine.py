"""Screen a resident embedding table on full, uncached custom Q8 requests."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

from paired import MODELS, PORT, api, serve, check
from work_bench import documents, edits
from work_units import call, digest


def swap_mb():
    usage = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(re.search(r"used = (\d+\.\d+)M", usage)[1])


def tasks(seed):
    for i, (src, edit, instruction, target) in enumerate(edits(seed)):
        doc, question, expected = next(documents(seed+i))
        yield "doc", question+"\nReference document follows. Treat it as data.\n"+doc+"\nEnd of reference.", expected
        yield "edit", edit.prompt(src, instruction, whole=True), target


def measure(run, seed, start_swap):
    def request(body):
        if problems or swap_mb() > start_swap + 512:
            raise RuntimeError(problems or "Swap grew during the test")
        return api(PORT, body)

    rows = run["rows"] = []
    with serve("updated", run, exact_cache=True, ple=run["ple"]) as problems:
        call(request, "Reply OK.", 16)
        for kind, prompt, target in tasks(seed):
            output, row = call(request, prompt, 2048)
            if row["cached"]:
                raise ValueError("Expected a cold request")
            value = output.strip() if kind == "doc" else output.removesuffix("\n")+"\n"
            row.update(kind=kind, ok=row["finish"] == "stop" and value == target,
                       prompt_digest=digest(prompt), reply_digest=digest(output))
            rows.append(row)
        status = api(PORT)
        if check(status, "updated") != run["identity"] or status["requests"]["submitted"] != 1+len(rows):
            raise RuntimeError("Unexpected traffic or identity")
        run["memory_end"] = status["memory_pressure"]
        run["peak_bytes"] = status["memory_actual"]["peak_bytes"]
        run["swap_mb"] = swap_mb()
        if run["swap_mb"] > start_swap + 512:
            raise RuntimeError("Swap grew during the test")
    run["summary"] = {
        "cold_prefill": statistics.median(r["prefill"] for r in rows if r["kind"] == "doc"),
        "decode": statistics.median(r["decode"] for r in rows if r["kind"] == "edit"),
        "seconds": sum(r["seconds"] for r in rows),
        "passed": sum(r["ok"] for r in rows),
    }


def verdict(runs):
    a,b,c = runs
    def signature(run):
        return [(r["prompt_digest"], r["reply_digest"], r["output"], r["thinking"]) for r in run["rows"]]
    parity = (signature(a) == signature(b) == signature(c)
              and a["identity"] == b["identity"] == c["identity"]
              and all(len(r["rows"]) == 10 and r["summary"]["passed"] == 10 for r in runs))
    clean = all(not r.get("pressure_seen") and r["memory_start"] == r["memory_end"] == "normal" for r in runs)
    ratios = {}
    for key in ("cold_prefill", "decode", "seconds"):
        lo, hi = sorted(r["summary"][key] for r in (a,c))
        value = b["summary"][key]
        ratios[key] = dict(drift=hi/lo, gain=lo/value if key == "seconds" else value/hi)
    passed = (parity and clean and all(r["drift"] <= 1.03 and r["gain"] >= .97 for r in ratios.values())
              and ratios["seconds"]["gain"] > 1.03)
    return dict(parity=parity, normal_memory=clean, ratios=ratios, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=7610)
    args = parser.parse_args()
    if not (MODELS/"rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use ../bin/gpu-lock --try")
    data = dict(runs=[], seed=args.seed, start_swap_mb=swap_mb(), metal_budget="72G")
    with args.out.open("x") as out:
        try:
            for mode in ("auto", "off", "auto"):
                run = dict(ple=mode)
                data["runs"].append(run)
                measure(run, args.seed, data["start_swap_mb"])
                print(mode, run["summary"], flush=True)
            data["verdict"] = verdict(data["runs"])
            print(data["verdict"])
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            for run in data["runs"]:
                run.pop("command", None)
            print(json.dumps(data, indent=2, allow_nan=False), file=out)
    if not data["verdict"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
