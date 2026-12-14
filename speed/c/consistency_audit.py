"""Audit greedy fingerprints separately from throughput. No release decision."""
import argparse
import json
import re
from math import isclose, isfinite
from pathlib import Path

from batch_gate import RESULTS, screen
from batch_verify import SHA, fingerprint, require


EXPERT_BYTES = 40 * 855638016


def check_calls(record, paired):
    live = record.get("live_experts",False)
    require(type(live) is bool and (not live or paired), "Live experts need paired verification")
    bounded = record.get("bounded_state", False)
    split = record.get("split_all", False)
    fused = record.get("fused_bounded", False)
    require(type(fused) is bool and (not fused or (bounded and split)),
            "Fused bounded needs bounded state and split-all")
    queued, live_state = record.get("queue_state", False), record.get("live_state", False)
    require(type(queued) is bool and type(live_state) is bool and (not (queued or live_state) or fused),
            "State options require fused bounded verification")
    positions = record.get("live_positions", False)
    require(type(positions) is bool and (not positions or (live and bounded)),
            "Live positions need bounded state and live experts")
    aligned = record.get("align_cache", False)
    rebuild = record.get("rebuild_cache", False)
    require(type(split) is bool and type(aligned) is bool and type(rebuild) is bool
            and (not split or bounded) and (not aligned or split) and (not rebuild or aligned),
            "Invalid projection or cache settings")
    require(type(bounded) is bool and (not bounded or (
        paired and (not live or split) and record.get("correctness_only") is True
        and record["pairs"] == 1 and not record["warmup"]
        and not record.get("file_experts") and not record.get("mapped_experts")
        and [r["mode"] for r in record["runs"]] == ["greedy", "nax"])),
        "Invalid bounded state experiment")
    for r in record["warmup"] + record["runs"]:
        if aligned:
            layout = r.get("layout", {})
            # The transaction already trims any position rejected by every row.
            extra = (0 if r["mode"] == "greedy" else
                     sum(map(max, r["lengths_by_round"])) - record["steps"])
            require(layout.get("trimmed") == extra and extra >= 0 and
                    all(len(layout.get(k, [])) == n and all(re.fullmatch("[0-9a-f]{64}", s)
                        for s in layout[k]) for k,n in (("attention",10), ("history",30))),
                    "Invalid cache alignment evidence")
        else:
            require("layout" not in r, "Unexpected cache alignment")
        extra_abort = 0
        if bounded and r["mode"] == "nax":
            n = r["cycles"]
            mixed = next((i for i, row in enumerate(r["lengths_by_round"], 1)
                          if len(set(row)) > 1), None)
            require(r["abort_checked"] is True and mixed is not None and mixed < n,
                    "Missing bounded state work or rollback")
            if fused:
                from fused_bounded import expected_fused_stats
                expected = expected_fused_stats(n, mixed, queued=queued,
                                                live_lengths=r["lengths_by_round"] if live_state else None,
                                                steps=record["steps"])
            else:
                expected = dict(group_size=2, flushes=n, groups=15*n, output_calls=30*(n+2),
                                midstream_abort_after=mixed)
            require(r.get("bounded_stats") == expected, "Missing bounded state work or rollback")
            extra_abort = 1
        else:
            require("bounded_stats" not in r, "Unexpected bounded state work")
        if live and r["mode"] == "nax":
            from live_experts import expected_stats
            steps = record["steps"] if "pair" in r else 2
            require(r.get("live_stats") == expected_stats(r["lengths_by_round"],record["batch"],steps,
                                                          positions=positions),
                    "Wrong live expert count")
        else:
            require("live_stats" not in r, "Unexpected live expert count")
        if paired and r["mode"] == "nax":
            trimmed = r.get("trimmed_tail",False)
            if record.get("short_tail"):
                require(("trimmed_tail" in r) != ("skipped_last_draft" in r)
                        and r.get("skipped_last_draft",trimmed) is (max(r["lengths_by_round"][-1]) == 1),
                        "Incorrect final round")
            else:
                require("trimmed_tail" not in r and "skipped_last_draft" not in r, "Unexpected final round")
            calls = r["cycles"] + int(r["abort_checked"]) + extra_abort - int(trimmed)
            expected = dict(eligible=40, calls=40*calls + int(fused))
            require(r.get("expert_stats") == expected, "Missed paired expert calls")
        else:
            require("expert_stats" not in r, "Unexpected paired expert calls")


def read(name):
    return json.loads((RESULTS / f"expo-{name}.json").read_text())


def verify_lengths(lengths, batch, steps):
    remaining = [steps]*batch
    require(len(lengths) <= steps, "Too many rounds")
    for row in lengths:
        require(len(row) == batch and any(remaining), "Extra or missing verification work")
        for i,n in enumerate(row):
            require(type(n) is int and min(remaining[i],1) <= n <= min(remaining[i],2),
                    "Invalid prefix length")
            remaining[i] -= n
    require(not any(remaining), "Unfinished sequence")


def utilization(lengths, batch, steps):
    """Count work after the first row finishes. This does not predict speed."""
    verify_lengths(lengths,batch,steps)
    work = [sum(n > 0 for n in row) for row in lengths]
    split = next((i for i,n in enumerate(work) if n < batch),len(work))
    return dict(rounds=len(work), tail_rounds=len(work)-split,
                tail_tokens=sum(map(sum,lengths[split:])), committed=batch*steps,
                inactive_slots=batch*len(work)-sum(work), slots=batch*len(work))


def audit(data, baseline):
    require("invalid" not in data and "invalid" not in baseline, "Interrupted benchmark")
    for key in ("identity", "inputs", "names", "lengths", "batch", "steps"):
        require(data[key] == baseline[key], f"Different {key}")
    identity = data["identity"]
    if identity["adapter"] is not None:
        require(identity["sha256"] == SHA and identity["modules"] == 170, "Wrong adapter")
    batch, pairs, steps = (data[key] for key in ("batch","pairs","steps"))
    runs = data["runs"]
    require(batch == len(set(data["names"])) == len(data["names"]) == len(data["lengths"])
            and batch >= 8 and steps >= 16 and pairs >= 1 and len(runs) == 2*pairs, "Incomplete benchmark")
    mode = runs[1]["mode"]
    require(mode in ("consistent", "serial", "nax"), "Unexpected candidate")
    modes = ("greedy", mode)
    require([(r["pair"],r["mode"]) for r in runs] ==
            [(i,m) for i in range(pairs) for m in (modes if i%2 == 0 else modes[::-1])],
            "Unmatched benchmark order")
    reference = baseline["runs"][0]
    require(reference["mode"] == "greedy" and reference["matched"] == batch
            and reference["state_matches"] == 30 and reference["continuation_matches"] == batch,
            "Incomplete reference")
    def matches(r):
        return (r["matched"] == r["continuation_matches"] == batch and not r["first_diff"]
                and r["state_matches"] == 30 and r["output"] == reference["output"]
                and r["state"] == reference["state"])

    require(all(matches(r) for r in runs if r["mode"] == "greedy"), "Greedy baseline changed")
    require(all(isfinite(r["seconds"]) and r["seconds"] > 0 and
                isclose(r["tps"]*r["seconds"], batch*steps) for r in runs), "Invalid timing")
    candidates = [r for r in runs if r["mode"] == mode]
    paired = data.get("paired_experts",False)
    require(type(paired) is bool and (not paired or (mode == "nax" and not data.get("mapped_experts"))),
            "Invalid expert pairing")
    if data.get("file_experts") is not None:
        require(not data.get("mapped_experts") and data["file_experts"] ==
                dict(layers=40,tensors=360,bytes=EXPERT_BYTES), "Incomplete expert mapping")
        require(data.get("correctness_only") is True and pairs == 1
                and data.get("grouped_prefill") is True and data.get("expert_staging") == "scratch",
                "Streamed experts are for correctness only")
    check_calls(data,paired)
    if mode == "nax":
        require(any(r["mode"] == mode and r["abort_checked"] for r in data["warmup"] + candidates),
                "Missing abort check")
        if data.get("mapped_experts"):
            require(data.get("correctness_only") and pairs == 1, "Mapped run cannot qualify for timing")
        for r in candidates:
            if paired or data.get("file_experts"):
                require("lengths_by_round" in r, "Missing verification trace")
            if "lengths_by_round" in r:
                lengths = r["lengths_by_round"]
                verify_lengths(lengths,batch,steps)
                require(fingerprint(lengths) == r["retained"] and len(lengths) == r["cycles"]
                        and sum(len(set(row))>1 for row in lengths) == r["ragged"],
                        "Changed acceptance trace")
    require(all(r["ragged"] > 0 for r in candidates), "No mixed acceptance")
    report = dict(candidate=mode, batch=batch, pairs=pairs, exact=all(map(matches,candidates)),
                  timing=None, deploy=False)
    if data.get("align_cache"):
        before, after = [r["layout"] for r in runs]
        changed = {key:[i for i,(a,b) in enumerate(zip(before[key],after[key],strict=True)) if a!=b]
                   for key in ("attention","history")}
        report["changed_cache_layers"] = changed
        report["exact"] &= not any(changed.values())
        if "trace" in before or "trace" in after:
            keys = ("seed","dtype","positions","metadata","embedding","logits")
            a, b = before["trace"], after["trace"]
            require(len(a["layers"]) == len(b["layers"]) == 40, "Incomplete continuation trace")
            report["changed_trace_fields"] = [k for k in keys if a[k] != b[k]]
            report["first_changed_layer"] = next((i for i in range(40)
                                                   if a["layers"][i] != b["layers"][i]), None)
            if "block7" in a or "block7" in b:
                require(set(a["block7"]) == set(b["block7"]) ==
                        {"input","positions","mask","attention","mixer","router","routes","experts","moe"},
                        "Incomplete second attention trace")
                report["changed_block7"] = [k for k in a["block7"] if a["block7"][k] != b["block7"][k]]
            report["exact"] &= a == b
    if report["exact"] and all("lengths_by_round" in r for r in candidates):
        schedules = {r["retained"]:utilization(r["lengths_by_round"],batch,steps) for r in candidates}
        report["schedules"] = list(schedules.values())
    if pairs == 5:
        require(not data.get("correctness_only") and not data.get("paced"),
                "Correctness run cannot qualify for timing")
        report["timing"] = screen(data, modes)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
    else:
        baseline = read("batch-stock" if data["identity"]["adapter"] is None else "batch-05")
    report = audit(data, baseline)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["exact"] or (report["timing"] and report["timing"]["blockers"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
