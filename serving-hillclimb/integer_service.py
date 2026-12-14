"""Check lower effort on the serving engine with a private local server."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

from draft_trace import guard
from paired import CFG, PORT, api, check, one, serve
from profiles import PROFILES, select_profile
from swift_weights import require
from work_quality import fingerprint, panel

LEVELS = ("xhigh","low")
SUITES = (5,6,7,8,9)


def schedule(indexed=False, fresh=False):
    for index, suite in enumerate(range(10,15) if fresh else SUITES):
        cases = [(name, prompt, answer) for name, prompt, answer in panel(suite)
                 if select_profile(prompt) == "integer"]
        require(len(cases) == 12, "Unexpected integer workload")
        for effort in LEVELS[::(-1 if index % 2 else 1)]:
            profile = PROFILES["integer-indexed" if indexed and effort=="low" else "integer"]
            requests = [(name, profile.apply(prompt,{})[0], answer) for name,prompt,answer in cases]
            yield suite, effort, requests


def audit(data):
    role = data["role"]
    require(data.get("verifier","auto") in ("auto","all"), "Unknown verification mode")
    require("invalid" not in data and data["deploy"] is False and role in ("updated","stock")
            and data["identity"]["target"] == CFG["target_ids"][role] and data["identity"]["states"] == "exact"
            and data["submitted"] == 2 + 24*len(SUITES), "Incomplete service run")
    scores, times, tokens, thinking, cached = {}, {}, {}, {}, {}
    for trial, (suite, effort, cases) in zip(data["runs"], schedule(data.get("indexed",False),data.get("fresh",False)), strict=True):
        require((suite,effort) == (trial["suite"],trial["effort"])
                and trial["workload"] == fingerprint(cases)
                and trial["settings"] == dict(CFG["settings"], reasoning_effort=effort),
                "Changed workload or effort")
        seconds = 0
        for row, (name, _, answer) in zip(trial["rows"],cases,strict=True):
            call, = row["calls"]
            require(row["id"] == name and math.isfinite(row["wall_s"]) and row["wall_s"] > 0
                    and 0 <= call["thinking"] <= call["output"] <= 4096
                    and 0 <= call["cached"] <= call["input"]
                    and row["ok"] is (row["text"]==answer and call["finish"]=="stop"),
                    "Invalid task or score")
            scores.setdefault(effort,{})[f"{suite}/{name}"] = row["ok"]
            seconds += row["wall_s"]
            tokens[effort] = tokens.get(effort,0) + call["output"]
            thinking[effort] = thinking.get(effort,0) + call["thinking"]
            cached[effort] = cached.get(effort,0) + call["cached"]
        times.setdefault(effort,[]).append(seconds)
    missed = {e:sorted(key for key,ok in results.items() if not ok) for e,results in scores.items()}
    ratios = [a/b for a,b in zip(times["xhigh"],times["low"],strict=True)]
    clean = not data.get("pressure_seen") and data["memory_start"] == data["memory_end"] == "normal"
    return dict(passed={e:sum(v.values()) for e,v in scores.items()}, missed=missed,
                lost=sorted(set(missed["low"])-set(missed["xhigh"])), output=tokens, thinking=thinking,
                cached=cached, seconds=times, normal_memory=clean, wins=sum(x>1 for x in ratios),
                median_speedup=statistics.median(ratios), deploy=False)


def measure(data, host):
    role = data["role"]
    verifier = data["verifier"]
    with serve(role, data, exact_cache=True, verifier=verifier, ram_only=True) as problems:
        def request(body):
            require(not problems, "Host warning")
            return api(PORT, body)
        for effort in LEVELS:
            request(dict(model=CFG["model"], max_tokens=16, temperature=0, reasoning_effort=effort,
                         messages=[dict(role="user",content="Reply only OK.")]))
        for suite, effort, cases in schedule(data["indexed"],data["fresh"]):
            guard(host)
            settings = dict(CFG["settings"], reasoning_effort=effort)
            rows = []
            for name,prompt,answer in cases:
                texts = []
                def observe(body):
                    result = request(body)
                    texts.append((result["choices"][0]["message"].get("content") or "").strip())
                    return result
                row = one(name, prompt, answer, settings, observe)
                row["text"], = texts
                rows.append(row)
                guard(host)
            data["runs"].append(dict(suite=suite,effort=effort,settings=settings,
                                     workload=fingerprint(cases),rows=rows))
            print(role,suite,effort,sum(r["ok"] for r in rows),flush=True)
            time.sleep(2)
        status = api(PORT)
        require(check(status,role,verifier=verifier) == data["identity"], "Changed engine or target")
        data.update(memory_end=status["memory_pressure"], submitted=status["requests"]["submitted"])
        guard(host)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stock",action="store_true")
    parser.add_argument("--verifier", choices=("auto","all"),default="auto")
    parser.add_argument("--indexed", action="store_true", help="Prefix the low effort code questions only.")
    parser.add_argument("--fresh", action="store_true", help="Use panels 10 through 14.")
    args = parser.parse_args()
    host = guard()
    data = dict(role="stock" if args.stock else "updated", runs=[], deploy=False, verifier=args.verifier,
                indexed=args.indexed, fresh=args.fresh)
    with args.out.open("x") as f:
        try:
            measure(data,host)
            data["summary"] = audit(data)
            print(data["summary"],flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            data.pop("command",None)
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__ == "__main__":
    main()
