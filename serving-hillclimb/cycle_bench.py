"""Screen draft verification and cold input changes on the existing custom weights."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from paired import MODELS, PORT, api, check, serve
from panel import cases
from work_engine import tasks, swap_mb
from work_units import call, digest


def samples(seed):
    yield from tasks(seed)
    for _, prompt, expected in list(cases(seed=seed))[:5]:
        yield "reason", prompt+"\nPlain text only. No Markdown.", expected


def summarize(rows):
    result = {}
    for kind in ("edit", "doc", "reason"):
        group = [r for r in rows if r["kind"] == kind]
        cycles = sum(r["cycles"] for r in group)
        accepted = sum(r["accepted_draft_tokens"] for r in group)
        drafted = sum(r["drafted_tokens"] for r in group)
        if len(group) != 5 or not cycles or not 0 <= accepted <= drafted or not drafted:
            raise ValueError("Missing or invalid speculation counters")
        result[kind] = dict(correct=sum(r["ok"] for r in group), seconds=sum(r["seconds"] for r in group),
                            tokens_per_cycle=1+accepted/cycles, accepted_fraction=accepted/drafted,
                            proposals_per_cycle=drafted/cycles, cycles=cycles,
                            median_decode=median(r["decode"] for r in group),
                            median_prefill=median(r["prefill"] for r in group))
    return result


def measure(run, seed, start_swap):
    mode = run["mode"]
    verifier = "auto" if mode == "auto" else "all"
    rows = run["rows"] = []
    with serve("updated", run, exact_cache=True, verifier=verifier, ram_only=mode=="ram") as problems:
        def request(body):
            if problems:
                raise RuntimeError(problems)
            data = api(PORT, body)
            request.message = data["choices"][0]["message"]
            return data

        call(request, "Reply OK.", 16)
        for kind, prompt, target in samples(seed):
            if swap_mb() > start_swap + 512:
                raise RuntimeError("Swap grew during the test")
            output, row = call(request, prompt, 2048)
            if row["cached"]:
                raise ValueError("Unexpected cache hit")
            value = output.removesuffix("\n")+"\n" if kind == "edit" else output.strip()
            row.update(kind=kind, ok=row["finish"] == "stop" and value == target,
                       prompt_digest=digest(prompt), reply_digest=digest(json.dumps(request.message, sort_keys=True)))
            rows.append(row)
        status = api(PORT)
        if (check(status, "updated", verifier=verifier) != run["identity"]
                or status["requests"]["submitted"] != 1+len(rows)):
            raise RuntimeError("Unexpected server identity or traffic")
        run["memory_end"] = status["memory_pressure"]
        run["peak_bytes"] = status["memory_actual"]["peak_bytes"]
    run["summary"] = summarize(rows)
    print(mode, run["summary"], flush=True)


def verdict(runs, mode):
    left, trial, right = runs
    if [r["mode"] for r in runs] != ["all", mode, "all"] or mode not in ("auto", "ram"):
        raise ValueError("Missing controls")
    if any(r["identity"] != left["identity"] for r in runs):
        raise ValueError("Different model or engine")
    def signature(r):
        return [(x["kind"], x["prompt_digest"], x["reply_digest"], x["output"], x["thinking"])
                for x in r["rows"]]
    same = signature(left) == signature(trial) == signature(right)
    clean = all(not r.get("pressure_seen") and r["memory_start"] == r["memory_end"] == "normal" for r in runs)
    exact = all(len(r["rows"]) == 15 and all(x["ok"] for x in r["rows"]) for r in runs)
    metrics = {}
    for name in ("edit", "doc", "reason"):
        field = "median_prefill" if name == "doc" else "median_decode"
        lo, hi = sorted(r["summary"][name][field] for r in (left,right))
        metrics[name] = dict(gain=trial["summary"][name][field]/hi, drift=hi/lo)
    total = [sum(x["seconds"] for x in r["rows"]) for r in runs]
    target = "edit" if mode == "auto" else "doc"
    passed = (same and clean and exact and metrics[target]["gain"] > 1.03
              and all(m["gain"] >= .97 and m["drift"] <= 1.03 for m in metrics.values())
              and total[1] < min(total[0], total[2]))
    return dict(matched=same, all_correct=exact, clean=clean, ratios=metrics, seconds=total, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=7720)
    args = parser.parse_args()
    if not (MODELS/"rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use ../bin/gpu-lock --try")
    data = dict(seed=args.seed, runs=[], start_swap_mb=swap_mb())
    with args.out.open("x") as out:
        try:
            for mode in ("all", "auto", "all", "ram", "all"):
                run = dict(mode=mode)
                data["runs"].append(run)
                measure(run, args.seed, data["start_swap_mb"])
                if len(data["runs"]) in (3, 5):
                    name = data["runs"][-2]["mode"]
                    data[name] = verdict(data["runs"][-3:], name)
                    print(name, data[name], flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            for run in data["runs"]:
                run.pop("command", None)
            print(json.dumps(data, indent=2, allow_nan=False), file=out)
    if not all(data[name]["passed"] for name in ("auto", "ram")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
