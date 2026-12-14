"""Compare checked rewrites and selected-line previews on complete source files."""
import argparse
from itertools import zip_longest
import json
import os
from pathlib import Path
import random
from statistics import median
import time

from paired import MODELS, PORT, api, check, serve
from work_bench import edits
from work_engine import swap_mb
from work_units import LineEdit, call, digest, preview_request


def files(seed):
    rng = random.Random(seed)
    for src, edit, instruction, target in edits(seed):
        prefix = "REGIONS = {\n" + "".join(
            f"    'R{i:02}': ({rng.randrange(100,999)}, {rng.randrange(100,999)}),\n"
            for i in range(48)) + "}\n\n"
        yield (prefix+src, LineEdit.select(prefix+src, edit.line+prefix.count("\n")),
               instruction, prefix+target)


def execute(case, mode, request):
    src, edit, instruction, target = case
    started = time.monotonic()
    if mode == "whole":
        text, row = call(request, edit.prompt(src, instruction, whole=True), 4096, effort="off")
        result = text.removesuffix("\n")+"\n" if row["finish"] == "stop" else ""
    else:
        text, row = preview_request(edit, src, instruction, request, mode=mode)
        try:
            result = edit.preview(src, text, row["finish"], tool=mode=="tool")
        except ValueError:
            result = ""
    row.update(mode=mode, source=digest(src), target=digest(target), result=digest(result),
               ok=result == target, wall_s=time.monotonic()-started)
    if result != target:
        # These are generated test fixtures. Store only the locations of differences.
        mismatches = [i for i,(before,after) in enumerate(zip_longest(target.splitlines(keepends=True),
                      result.splitlines(keepends=True)), 1) if before != after]
        row.update(different_lines=len(mismatches), first_difference=next(iter(mismatches), None),
                   requested_line=edit.line, reply_chars=len(text))
    return row


def summary(rows):
    out = {}
    for mode in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == mode]
        rates = [r["decode"] for r in group]
        cycles = sum(r.get("cycles", 0) for r in group)
        out[mode] = dict(passed=sum(r["ok"] for r in group), seconds=sum(r["wall_s"] for r in group),
                         tokens=sum(r["output"] for r in group), median_decode=median(rates),
                         rates=[min(rates),max(rates)], cached=sum(r["cached"] for r in group),
                         median_s=median(r["wall_s"] for r in group),
                         tokens_per_cycle=1+sum(r.get("accepted_draft_tokens", 0) for r in group)/cycles
                         if cycles else None)
    return out


def measure(run, seed, start_swap):
    rows = run["rows"] = []
    verifier = run["verifier"]
    with serve("updated", run, exact_cache=True, verifier=verifier) as problems:
        def request(body):
            if problems:
                raise RuntimeError(problems)
            # Separate even identical tool declarations without modifying model input.
            return api(PORT, dict(body, cache_salt=f"copy-{seed}-{len(rows)}-{body['max_tokens']}"))

        call(request, "Reply OK.", 16, effort="off")
        for i, case in enumerate(files(seed)):
            modes = ["whole", "low", "direct", "tool"]
            n = (i+run["index"]) % len(modes)
            for mode in modes[n:]+modes[:n]:
                if swap_mb() > start_swap + 512:
                    raise RuntimeError("Swap grew during the test")
                row = execute(case, mode, request)
                rows.append(row)
                print(verifier, i, mode, row["ok"], row["cached"], round(row["decode"],1), flush=True)
        status = api(PORT)
        if (check(status, "updated", verifier=verifier) != run["identity"]
                or status["requests"]["submitted"] != 1+len(rows)):
            raise RuntimeError("Unexpected server identity or traffic")
        run["memory_end"] = status["memory_pressure"]
    run["summary"] = summary(rows)
    print(run["summary"], flush=True)


def verdict(runs):
    if [r["verifier"] for r in runs] != ["all","auto","all"]:
        raise ValueError("Missing controls")
    if any(r["identity"] != runs[0]["identity"] for r in runs):
        raise ValueError("Different engine or model")
    clean = all(not r.get("pressure_seen") and r["memory_start"] == r["memory_end"] == "normal" for r in runs)
    scores = {}
    for mode in ("whole", "low", "direct", "tool"):
        groups = [[x for x in r["rows"] if x["mode"] == mode] for r in runs]
        ids = [[(x["source"], x["target"]) for x in g] for g in groups]
        if not (ids[0] == ids[1] == ids[2] and len(ids[0]) == len(set(ids[0])) == 5):
            raise ValueError("Incomplete or unmatched tasks")
        valid = all(x["ok"] and x["target"] == x["result"] and not x["cached"]
                    and (mode == "low" or not x["thinking"]) for g in groups for x in g)
        scores[mode] = clean and valid
    a,b,c = (r["summary"]["whole"] for r in runs)
    lo, hi = sorted((a["median_decode"],c["median_decode"]))
    stable = hi <= lo*1.03 and max(a["seconds"], c["seconds"]) <= min(a["seconds"], c["seconds"])*1.03
    faster = b["median_decode"] > 1.03*hi and b["seconds"]*1.03 < min(a["seconds"],c["seconds"])
    whole = [[(r["input"], r["output"]) for r in run["rows"] if r["mode"] == "whole"] for run in runs]
    same = whole[0] == whole[1] == whole[2]
    return dict(valid=scores, stable=stable, faster=faster, same_counts=same,
                passed=scores["whole"] and same and stable and faster)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=7830)
    args = parser.parse_args()
    if not (MODELS/"rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use ../bin/gpu-lock --try")
    data = dict(seed=args.seed, runs=[], start_swap_mb=swap_mb(), isolated_cache=True)
    with args.out.open("x") as out:
        try:
            for i, verifier in enumerate(("all","auto","all")):
                run = dict(index=i, verifier=verifier)
                data["runs"].append(run)
                measure(run, args.seed, data["start_swap_mb"])
            data["verdict"] = verdict(data["runs"])
            print(data["verdict"])
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            for run in data["runs"]:
                run.pop("command", None)
            print(json.dumps(data, indent=2, allow_nan=False), file=out)
    if not data["verdict"]["passed"] or not all(data["verdict"]["valid"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
