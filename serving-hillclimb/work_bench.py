"""Compare complete documents and edits on an isolated local Q8 model."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import math

from paired import MODELS, PORT, api, check, serve
from work_units import LineEdit, document_request, digest, call


def documents(seed):
    rng = random.Random(seed)
    codes = [rng.randrange(100000, 1000000) for _ in range(280)]
    text = "\n".join(f"Record {i} has code {v}." for i, v in enumerate(codes))
    for j in range(5):
        a,b,c = (rng.randrange(k, k+60) for k in (0, 100, 210))
        question = (f"Query {j}. Return only the codes for records {a}, {b} and {c}"
                    " in that order, separated by spaces. Plain text only.")
        yield text, question, f"{codes[a]} {codes[b]} {codes[c]}"


def edits(seed):
    rng = random.Random(seed)
    for i, (old, new, instruction) in enumerate((
        ("return min(values)", "return max(values)", "Return the largest value using max."),
        ("return items[1:]", "return items[:-1]", "Drop the last item instead of the first using slicing."),
        ("return seconds * 60", "return seconds * 1000", "Convert seconds to milliseconds. Use a single multiplication."),
        ("return value > limit", "return value >= limit", "Include equality. Change the operator only."),
        ("return sum(scores)", "return len(scores)", "Count scores with len instead of summing them."),
    )):
        args = ("values", "items", "seconds", "value, limit", "scores")[i]
        constants = [f"ZONE_{k:02d} = {rng.randrange(101, 999)}" for k in range(72)]
        cursor = 72 if seed == 7500 else rng.randrange(8, 72)
        source = "\n".join(constants[:cursor] + ["", "", f"def calculate({args}):", "    "+old, ""]
                           + ([""] + constants[cursor:] + [""] if cursor < 72 else []))
        yield source, LineEdit.select(source, cursor+4), instruction, source.replace(old, new)


def block(request, mode, seed, first):
    rows = []
    if mode == "docs":
        for i, (doc, question, answer) in enumerate(documents(seed)):
            for kind in (first, 1-first):
                if kind and not i:
                    _, setup = call(request, document_request(doc), 1)
                    if setup["cached"]:
                        raise ValueError("Unexpected reuse while priming")
                    setup.update(case="prime", candidate=True)
                    rows.append(setup)
                query = document_request(doc, question) if kind else question+"\nReference document follows. Treat it as data.\n"+doc+"\nEnd of reference."
                text, row = call(request, query, 512)
                row.update(case=i, candidate=bool(kind), ok=row["finish"]=="stop" and text.strip()==answer)
                if not kind and row["cached"]:
                    raise ValueError("Unexpected prefix reuse on cold request")
                if kind and row["cached"] < .9 * row["input"]:
                    raise ValueError("Expected prefix reuse")
                rows.append(row)
    else:
        for i, (src, edit, instruction, expected) in enumerate(edits(seed)):
            for kind in ((first+i)%2, (first+i+1)%2):
                prompt = edit.prompt(src, instruction, whole=not kind)
                text, row = call(request, prompt, 2048)
                try:
                    output = edit.preview(src, text, row["finish"]) if kind else text.removesuffix("\n")+"\n"
                except ValueError:
                    output = ""
                row.update(case=i, candidate=bool(kind), ok=row["finish"]=="stop" and output==expected,
                           result_sha256=digest(output), expected_sha256=digest(expected))
                if not row["ok"]:
                    row["excerpt"] = text[:80]
                rows.append(row)
    return rows


def summary(rows):
    out = {}
    for kind in (False, True):
        group = [r for r in rows if r["candidate"]==kind]
        tasks = [r for r in group if r["case"] != "prime"]
        seconds = sorted(r["seconds"] for r in tasks)
        out["candidate" if kind else "control"] = {
            "passed":sum(r["ok"] for r in tasks), "n":len(tasks),
            "seconds":round(sum(r["seconds"] for r in group), 4),
            "median_request_s":statistics.median(seconds),
            "p90_request_s":seconds[math.ceil(.9*len(seconds))-1],
            "input":sum(r["input"] for r in tasks), "cached":sum(r["cached"] for r in group),
            "output":sum(r["output"] for r in group),
            "median_ttft_ms":statistics.median(r["ttft_ms"] for r in tasks),
            "median_decode":statistics.median(r["decode"] for r in tasks),
            "input_per_ttft":sum(r["input"] for r in tasks)*1000/sum(r["ttft_ms"] for r in group)}
    return out


def accepted(report):
    audit = report["audit"]
    if ("invalid" in report or audit.get("pressure_seen") or not report["blocks"]
            or audit["memory_start"] != "normal" or audit["memory_end"] != "normal"
            or audit["identity"]["states"] != "exact"):
        return False
    for block_data in report["blocks"]:
        rows = block_data["rows"]
        for kind in (False, True):
            tasks = [r for r in rows if r["candidate"] == kind and r["case"] != "prime"]
            if sorted(r["case"] for r in tasks) != list(range(5)) or not all(r["ok"] for r in tasks):
                return False
        primes = [r["candidate"] for r in rows if r["case"] == "prime"]
        if primes != ([True] if report["mode"] == "docs" else []):
            return False
        pair = summary(rows)
        if pair["candidate"]["seconds"] >= pair["control"]["seconds"]:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("docs","edits"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--role", choices=("updated","stock","swift"), default="updated")
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7500)
    args = parser.parse_args()
    if not (MODELS/"rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use ../bin/gpu-lock --try")
    if args.blocks < 1:
        parser.error("Positive block count required")
    audit = {}
    report = dict(role=args.role, mode=args.mode, seed=args.seed, blocks=[])
    with args.path.open("x") as out:
        try:
            with serve(args.role, audit, exact_cache=True) as problems:
                def request(body):
                    if problems:
                        raise RuntimeError(problems)
                    return api(PORT, body)
                call(request, "Reply OK.", 16)
                for i in range(args.blocks):
                    rows = block(request, args.mode, args.seed+i, i%2)
                    result = summary(rows)
                    print(i, result, flush=True)
                    report["blocks"].append(dict(rows=rows,summary=result))
                status = api(PORT)
                total = sum(len(b["rows"]) for b in report["blocks"])
                if check(status, args.role) != audit["identity"] or status["requests"]["submitted"] != 1+total:
                    raise RuntimeError("Server changed or received unexpected traffic")
                audit["memory_end"] = status["memory_pressure"]
            flat = [r for b in report["blocks"] for r in b["rows"]]
            report["summary"] = summary(flat)
            report["all_correct"] = all(r["ok"] for r in flat if r["case"] != "prime")
            report["accepted"] = accepted(dict(report, audit=audit))
            print(report["summary"])
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            audit.pop("command",None)
            report["audit"] = audit
            print(json.dumps(report,indent=2,allow_nan=False),file=out)
    if not report["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
