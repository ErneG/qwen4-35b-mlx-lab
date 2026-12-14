"""Summarize completed Splash requests with tool definitions, without reading chats.

Run python3 speed/t3_latency.py [log] [--run N]. Runs start at 1 at each
Ready line. The default is the last run with qualifying requests. A server run
can include several threads. Sums are service times, not task wall times.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median


START = re.compile(r"Started · request (\d+) · .*?effort (\w+)")
FIRST = re.compile(r"TTFT of request (\d+): ([\d.]+) ms: own prefill ([\d.]+)")
DONE = re.compile(
    r"Done · request (\d+) · input ([\d,]+) · cached ([\d,]+) · "
    r"(?:deduplicated [\d,]+ · )?output ([\d,]+) · tools \d+·\S+ · "
    r"TTFT [\d.]+s · ([\d.]+) tok/s · ([\d.]+) tok/cycle"
)


def read_runs(lines):
    runs, starts, timings = {}, {}, {}
    run = 0
    for line in lines:
        if " Ready · " in line:
            run += 1
            starts.clear()
            timings.clear()
        elif match := START.search(line):
            extra = re.search(r"KV matched ([\d,]+) tokens past", line)
            starts[match[1]] = (match[2], int(extra[1].replace(",", "")) if extra else 0)
        elif match := FIRST.search(line):
            timings[match[1]] = (float(match[2]) / 1000, float(match[3]) / 1000)
        elif match := DONE.search(line):
            key, prompt, cached, output, rate, cycle = match.groups()
            if key not in starts or key not in timings or float(rate) <= 0:
                continue
            effort, past_state = starts.pop(key)
            first, prefill = timings.pop(key)
            prompt, cached, output = (int(s.replace(",", "")) for s in (prompt, cached, output))
            # Splash excludes the first batch from its rate. Logs omit batch size.
            decode = (output - 1) / float(rate)
            runs.setdefault(run, []).append(dict(
                effort=effort, prompt=prompt, cached=cached, output=output,
                first=first, prefill=prefill, decode=decode, rate=float(rate),
                cycle=float(cycle), past_state=past_state,
            ))
    return runs


def summary(rows):
    def total(field):
        return sum(row[field] for row in rows)

    def middle(field):
        return median(row[field] for row in rows)

    first, decode = total("first"), total("decode")
    times = sorted(row["first"] + row["decode"] for row in rows)
    longest = sorted(rows, key=lambda row: row["output"], reverse=True)[:5]
    return {
        "requests": len(rows),
        "effort": dict(Counter(row["effort"] for row in rows)),
        "input_tokens": total("prompt"),
        "cached_tokens": total("cached"),
        "matched_beyond_state_tokens": total("past_state"),
        "output_tokens": total("output"),
        "median_input_tokens": middle("prompt"),
        "median_output_tokens": middle("output"),
        "median_tokens_per_cycle": middle("cycle"),
        "median_stream_tokens_s": middle("rate"),
        "median_first_s": round(middle("first"), 3),
        "median_request_s_est": round(median(times), 3),
        "p90_request_s_est": round(times[(9 * len(rows) - 1) // 10], 3),
        "sum_first_s": round(first, 3),
        "sum_own_prefill_s": round(total("prefill"), 3),
        "sum_decode_s_est": round(decode, 3),
        "longest_five_decode_s_est": round(sum(row["decode"] for row in longest), 3),
        "sum_request_s_est": round(first + decode, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path,
                        default=Path.home() / "models/logs/splash-heretic.log")
    parser.add_argument("--run", type=int)
    args = parser.parse_args()
    with args.log.open(errors="replace") as log:
        runs = read_runs(log)
    run = args.run if args.run is not None else max(runs, default=None)
    if run not in runs:
        parser.error(f"No timed tool requests in this run. Available runs {list(runs)}")
    print(json.dumps({"run": run, **summary(runs[run])}, indent=2))
