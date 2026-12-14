"""Select a verifier once per fresh, fixed batch in an isolated MLX experiment.

Use saved measurements before allocating a draft or any caches.

    policy = qualify(measurement, independent_greedy, task_records)
    mode = policy.select(identity, list(map(len, ids)), steps, cache_limit_mib=128,
                         mapped_experts=0, file_experts=mapping, paired_experts=paired)
    draft = load_draft() if mode == "nax" else None
    with paired_experts(lm) if mode == "nax" and paired else nullcontext():
        run, tokens, hashes = leg(lm, draft, ids, mode, steps, host)

Only resident weights can qualify. Set file_experts to None for resident weights.
Keep the runner's choice through the final flush.
This check does not authorize deployment or replace production benchmarks.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re

from batch_verify import ADAPTER, SHA, fingerprint, require
from consistency_audit import audit, read, check_calls


@dataclass(frozen=True)
class Policy:
    blockers: tuple
    stock: bool = False
    batch: int = 0
    steps: int = 0
    shortest: int = 0
    longest: int = 0
    paired_experts: bool = False

    def select(self, identity, lengths, steps, *, cache_limit_mib, mapped_experts,
               file_experts, paired_experts):
        if (self.blockers or identity != model_identity(self.stock)
                or type(steps) is not int or steps != self.steps
                or cache_limit_mib != 128 or mapped_experts != 0
                or file_experts is not None or paired_experts is not self.paired_experts
                or "MLX_GATED_DELTA_CHUNK" in os.environ
                or not isinstance(lengths, (list, tuple)) or not lengths or len(lengths) != self.batch
                or not all(type(n) is int and self.shortest <= n <= self.longest for n in lengths)
                or lengths[0] <= 8):
            return "greedy"
        return "nax"


def model_identity(stock):
    identity = dict(model="Qwen4-35B-A3B-MLX-8bit", embedding="mapped", adapter=None)
    if not stock:
        identity.update(adapter=ADAPTER.name, sha256=SHA, modules=170)
    return identity


def expert_settings(record):
    paired = record.get("paired_experts", False)
    require(type(paired) is bool and record.get("mapped_experts", 0) == 0
            and record.get("file_experts") is None and not record.get("grouped_prefill")
            and not record.get("paced") and not record.get("short_tail") and not record.get("live_experts")
            and not record.get("bounded_state") and not record.get("split_all")
            and not record.get("align_cache") and not record.get("rebuild_cache"),
            "Invalid expert settings or on-demand expert reads")
    return paired


def check_greedy(record):
    """The saved control provides hashes. Compare speeds only within paired runs."""
    batch, steps = record["batch"], record["steps"]
    controls = [r for r in record["runs"] if r["mode"] == "greedy"]
    require(not record.get("correctness_only") and 1 <= record["pairs"] <= 10
            and [r["pair"] for r in controls] == list(range(record["pairs"])),
            "Incomplete greedy control")
    retained = fingerprint([[1]*batch]*steps)
    for run in controls:
        require(all(type(run[k]) in (int, float) and isfinite(run[k]) and run[k] > 0
                    for k in ("seconds", "prefill_s", "tps"))
                and isclose(run["seconds"] * run["tps"], batch*steps)
                and run["cycles"] == steps and run["retained"] == retained,
                "Invalid greedy control timing or token count")
        require(run["matched"] == run["continuation_matches"] == batch
                and run["state_matches"] == 30 and run["first_diff"] == {}
                and all(run[k] == controls[0][k] and re.fullmatch("[0-9a-f]{64}", run[k])
                        for k in ("output", "state")), "Greedy control drift")
    return {(r["prefill_s"], r["seconds"]) for r in controls}


def check_measurement(data, baseline):
    require("invalid" not in data and "invalid" not in baseline, "Interrupted benchmark")
    require(data.get("invalidate_decode_padding") is True, "Verifier predates padding correction")
    require(not data.get("mapped_experts") and not data.get("correctness_only"),
            "On-demand reads only check correctness")
    paired = expert_settings(data)
    require(paired == expert_settings(baseline), "Different expert settings in greedy control")
    require(data["modes"] == ["greedy", "nax"] and data["cache_limit_mib"] == 128
            and baseline.get("cache_limit_mib", 128) == 128
            and data["first_prefill_length"] == data["lengths"][0] > 8
            and baseline.get("first_prefill_length", data["lengths"][0]) == data["lengths"][0],
            "Unsupported verification settings")
    batch, steps = data["batch"], data["steps"]
    stock = data["identity"]["adapter"] is None
    require(data["identity"] == model_identity(stock), "Wrong model or adapter")
    require(type(batch) is int and 8 <= batch <= 128 and type(steps) is int and 16 <= steps <= 128
            and all(type(n) is int and n > 0 for n in data["lengths"])
            and re.fullmatch("[0-9a-f]{64}", data["inputs"]), "Invalid batch")
    require(data["pairs"] == 5, "Need five full timing pairs")
    report = audit(data, baseline)
    require(check_greedy(data).isdisjoint(check_greedy(baseline)),
            "Supply an independent greedy control")
    check_calls(baseline, paired)
    require(report["exact"], "Candidate changed tokens, continuations or recurrent state")
    greedy, nax = data["warmup"]
    require(nax["abort_checked"] is True and all(greedy[k] == nax[k]
            and re.fullmatch("[0-9a-f]{64}", nax[k]) for k in ("state", "output")),
            "Missing rollback or warmup mismatch")
    candidates = [r for r in data["runs"] if r["mode"] == "nax"]
    require(all("lengths_by_round" in r and r["retained"] == candidates[0]["retained"]
                for r in candidates), "Incomplete or unstable acceptance trace")
    timing = report["timing"]
    require(not timing["blockers"], ", ".join(timing["blockers"]))
    stats = timing["summary"]
    require(stats["nax"]["seconds"]["high"] < stats["greedy"]["seconds"]["low"],
            "Full decode time ranges overlap")
    return Policy((), stock, batch, steps, min(data["lengths"]), max(data["lengths"]), paired)


def check_quality(tasks, data):
    required = {"terminal", "5", "6"}
    require(len(tasks) == len(required), "Need terminal and both reasoning panels")
    from nax_tasks import audit as audit_tasks
    for record in tasks:
        require(record.get("invalidate_decode_padding") is True, "Task predates padding correction")
        require(expert_settings(record) == expert_settings(data), "Different task expert settings")
        result = audit_tasks(record)
        require(result["suite"] in required and result["fixture"] is None
                and result["identity"] == data["identity"] and result["quality_pass"] is True
                and result["exact"] is True, "Wrong, partial or failed task suite")
        if data["identity"]["adapter"] is not None:
            require(result["saved_mlx_tokens_match"] is True, "Saved custom task tokens changed")
        required.remove(result["suite"])


def qualify(data, baseline, tasks=()):
    """Build an immutable selection rule. Do not retain prompts or acceptance traces."""
    try:
        policy = check_measurement(data, baseline)
        check_quality(tasks, data)
        return policy
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, OSError) as error:
        return Policy((str(error) or "Invalid evidence",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, nargs="?", help="Defaults to the saved custom schedule")
    parser.add_argument("--baseline", type=Path, help="Defaults to the eight-row custom control")
    parser.add_argument("--task", type=Path, action="append", default=[])
    args = parser.parse_args()
    data = json.loads(args.result.read_text()) if args.result else read("nax-schedule")
    baseline = json.loads(args.baseline.read_text()) if args.baseline else read("batch-05")
    policy = qualify(data, baseline, [json.loads(p.read_text()) for p in args.task])
    mode = policy.select(data.get("identity"), data.get("lengths"), data.get("steps"),
                         cache_limit_mib=data.get("cache_limit_mib"),
                         mapped_experts=data.get("mapped_experts", 0),
                         file_experts=data.get("file_experts"),
                         paired_experts=data.get("paired_experts", False))
    print(json.dumps(dict(mode=mode, deploy=False, blockers=policy.blockers,
                          profile=None if policy.blockers else asdict(policy)), indent=2))


if __name__ == "__main__":
    main()
