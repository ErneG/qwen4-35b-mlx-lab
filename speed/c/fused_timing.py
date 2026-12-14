"""Time greedy and two bounded decoders from one verified, reusable small prefill."""
import argparse
import json
from math import isclose, isfinite
import os
from pathlib import Path
import re
import sys
import time

from batch_verify import fingerprint, guard, leg, load_model, pipeline, prompts, require
from batch_gate import summarize
from consistency_audit import read, verify_lengths
from fused_bounded import expected_fused_stats
from live_experts import expected_stats

MODES = ("greedy", "fused", "queued")
STEPS = 16


def schedule():
    for group in range(-1,5):
        for mode in MODES[::(-1 if group > 0 and group%2 else 1)]:
            yield group, mode


def baseline(batch, stock):
    require(batch in (8,32) and (not stock or batch==8), "No independent control at this size")
    return read("batch-stock" if stock else "batch-05" if batch==8 else "consistent-03")


def capture(lm, cache, token, hidden):
    states = []
    for layer, entry in zip(lm.model.layers, cache, strict=True):
        if layer.is_linear:
            require(entry.left_padding is None and entry.lengths is None and not entry.history_capacity,
                    "Unexpected recurrent metadata")
        else:
            require(entry._idx == entry.index_offset and not hasattr(entry,"trim_right"),
                    "Expected a new batch attention cache")
        states.append(tuple(entry.state))
    require(len(states) == 40 and len(token) in (8,32), "Unexpected snapshot size")
    return states, token, hidden, lm._position_ids, lm._rope_deltas


def restore(mx, lm, types, snapshot):
    """Use separate MLX array handles and fresh mutable containers for every leg."""
    def clone(value):
        if isinstance(value, tuple):
            return tuple(map(clone,value))
        return mx.array(value) if isinstance(value,mx.array) else value
    states, token, hidden, positions, deltas = snapshot
    cache = []
    for layer, cls, state in zip(lm.model.layers,types,states,strict=True):
        if layer.is_linear:
            entry = cls(len(state))
            entry.state = list(clone(state))
        else:
            entry = cls([0]*len(token))
            entry.state = clone(state)
        cache.append(entry)
    lm._position_ids, lm._rope_deltas = clone(positions), clone(deltas)
    return cache, clone(token), clone(hidden)


def validate(data, trial, baseline_run, acceptance):
    batch, mode, warm = data["batch"], trial["mode"], trial["group"] == -1
    require(trial["initial"] == data["initial"] and trial["output"] == baseline_run["output"]
            and trial["state"] == baseline_run["state"] and len(trial["hashes"]) == 30
            and fingerprint(trial["hashes"]) == trial["state"]
            and len(trial["tokens"]) == batch and all(len(row)==STEPS+4 for row in trial["tokens"])
            and fingerprint(trial["tokens"]) == trial["output"], "Changed inputs, state or outputs")
    require(all(isfinite(trial[k]) and trial[k]>0 for k in ("seconds","peak_gib","tps","restore_s"))
            and isclose(trial["seconds"]*trial["tps"],batch*STEPS), "Invalid timing")
    if mode == "greedy":
        require(not trial["abort_checked"] and trial["cycles"] == STEPS and not trial["ragged"]
                and not {"live_stats","expert_stats","bounded_stats"}.intersection(trial),
                "Greedy control ran verification")
        return
    lengths = trial["lengths_by_round"]
    verify_lengths(lengths,batch,STEPS)
    mixed = [i for i,row in enumerate(lengths,1) if len(set(row))>1]
    require(mixed and trial["ragged"] == len(mixed) and trial["cycles"] == len(lengths)
            and fingerprint(lengths) == trial["retained"] == acceptance
            and trial["abort_checked"] is warm, "Changed verification schedule or rollback")
    queued = mode == "queued"
    stats = expected_fused_stats(len(lengths), mixed[0] if warm else 0, queued=queued,
                                 live_lengths=lengths if queued else None, steps=STEPS, timed=not warm)
    require(trial["bounded_stats"] == stats and
            trial["expert_stats"] == dict(eligible=40, calls=40*len(lengths)+(81 if warm else 0))
            and trial["live_stats"] == expected_stats(lengths,batch,STEPS,positions=True),
            "Wrong verification work")
    if queued:
        require(stats["live_calls"]>0 and stats["skipped_positions"]>0, "No live kernel work")


def audit(data):
    base = baseline(data["batch"],data["stock"])
    require("invalid" not in data and "invalid" not in base and data["deploy"] is False
            and data["steps"] == base["steps"] == STEPS and data["prefills"] == 1
            and all(data[k]==base[k] for k in ("inputs","identity","names","lengths","batch"))
            and re.fullmatch("[0-9a-f]{64}",data["initial"]), "Wrong workload or control")
    runs = data["runs"]
    require([(r["group"],r["mode"]) for r in runs] == list(schedule()), "Missing or out-of-order leg")
    for r in runs:
        validate(data,r,base["runs"][0],runs[1]["retained"])
    times = {m:[r["seconds"] for r in runs if r["mode"]==m and r["group"]>=0] for m in MODES}
    rates = {m:summarize([data["batch"]*STEPS/t for t in values]) for m,values in times.items()}
    wins = {m:sum(a<b for a,b in zip(times["queued"],times[m],strict=True)) for m in MODES[:-1]}
    return dict(exact=True, tps=rates, seconds={m:summarize(x) for m,x in times.items()}, wins=wins,
                faster=all(max(times["queued"]) < min(times[m]) for m in MODES[:-1]),
                scope="Decode only. Excludes model load, shared prefill, snapshot restoration, "
                      "guard checks, hashes, warmup probes and continuation.", deploy=False)


def measure(lm, draft, ids, host, group, mode, initial, reset):
    from expert_pair import paired_experts
    if mode == "greedy":
        row, tokens, hashes = leg(lm,draft,ids,"greedy",STEPS,host,restore=reset)
    else:
        queued = mode == "queued"
        live = {}
        with paired_experts(lm) as stats:
            row, tokens, hashes = leg(lm,draft,ids,"nax",STEPS,host,rollback=group==-1,restore=reset,
                live_stats=live,live_positions=True,bounded_state=True,fused_bounded=True,
                queue_state=queued,live_state=queued,split_all=True)
        row.update(expert_stats=stats,live_stats=live)
    row.update(mode=mode,group=group,tokens=tokens,hashes=hashes,initial=initial,restore_s=row.pop("prefill_s"))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",nargs="?",type=Path)
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--batch",type=int,choices=(8,32),default=8)
    parser.add_argument("--rest",type=int,choices=range(31),default=0,metavar="SECONDS")
    parser.add_argument("--stock",action="store_true")
    args = parser.parse_args()
    require(bool(args.audit) != bool(args.out), "Choose new result or saved run")
    if args.audit:
        print(json.dumps(audit(json.loads(args.audit.read_text())),indent=2))
        return
    base = baseline(args.batch,args.stock)
    require("MLX_GATED_DELTA_CHUNK" not in os.environ,"Use default recurrence")
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from native_mtp import BF16, Qwen4ExpMTPSplitter
    from bench import guard as memory_check
    from prefill_grouped import digest
    data = dict(deploy=False,batch=args.batch,stock=args.stock,steps=STEPS,runs=[],rest_s=args.rest)
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            mx.clear_cache()
            draft = Qwen4ExpMTPSplitter().load(BF16,lazy=True)
            draft.eval()
            names, ids = prompts(tok,args.batch)
            data.update(inputs=fingerprint(ids),names=names,lengths=list(map(len,ids)))
            require(all(data[k]==base[k] for k in ("inputs","identity","names","lengths")),
                    "Mismatched reference")
            guard(host)
            memory_check()
            cache, token, hidden = pipeline(lm,ids,host,False)
            mx.eval(token,hidden,[c.state for c in cache])
            snapshot = capture(lm,cache,token,hidden)
            types = list(map(type,cache))
            del cache, token, hidden
            data.update(prefills=1, initial=digest(snapshot))
            restored = []
            def reset():
                values = restore(mx,lm,types,snapshot)
                actual = digest(capture(lm,*values))
                require(actual == data["initial"], "Changed snapshot before generation")
                restored.append(actual)
                return values
            for group, mode in schedule():
                if data["runs"] and args.rest:
                    time.sleep(args.rest)
                guard(host)
                memory_check()
                trial = measure(lm,draft,ids,host,group,mode,data["initial"],reset)
                require(restored == [trial["initial"]], "Missing snapshot restoration")
                restored.clear()
                guard(host)
                memory_check()
                data["runs"].append(trial)
                validate(data,trial,base["runs"][0],data["runs"][1]["retained"] if mode!="greedy" else None)
                print(group,mode,round(trial["seconds"],4),round(trial["tps"],2),flush=True)
            require(digest(snapshot)==data["initial"],"Prefill snapshot changed")
            data["summary"] = audit(data)
            print(json.dumps(data["summary"],indent=2))
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__ == "__main__":
    main()
