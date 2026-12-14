"""Measure resident custom Q8 greedy decode. Do not load a draft or change a server."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from unittest.mock import patch

import batch_verify as batch
from batch_verify import fingerprint, require
from paired import available

WIDTHS = (128, 256, 384)
MODES = ("greedy", "keys")
STEPS = 16
WINDOW = 4
ATTENTION = 10
RESULTS = Path(__file__).resolve().parents[2] / "results"


class KeyWindows:
    """Short unmasked index selection never uses queries. Preserve keys for later requests."""

    def __init__(self, mx, cache_type, original, width, steps, window):
        self.mx = mx
        self.cache_type = cache_type
        self.original = original
        self.width = width
        self.steps = steps
        self.window = window
        self.history = {}
        self.appends = 0

    def select(self, indexer, hidden_states, cache, position_ids):
        x, mx = hidden_states, self.mx
        if not isinstance(cache,self.cache_type) or x.shape[:2] != (self.width,1):
            return self.original(indexer,x,cache,position_ids)
        key = id(indexer)
        count, pending = self.history.setdefault(key,(0,[]))
        # The three continuation steps must use the original indexer.
        if count == self.steps:
            return self.original(indexer,x,cache,position_ids)
        length = cache.index_offset + len(pending)
        require(cache._idx == length and (length+1)//indexer.compress_ratio <= indexer.block_topk
                and indexer.kv_heads == 1, "Unsupported indexer window")
        if position_ids is None:
            position_ids = indexer._default_position_ids(self.width,cache.offset,1)
        op, size = indexer.index_qk_proj, indexer.head_dim
        require(op.weight.shape[0] == (indexer.n_heads+1)*size and "bias" not in op,
                "Unexpected indexer projection")
        # Slice the output rows. Keep every input column, group and affine offset.
        if hasattr(op,"bits"):
            require((op.group_size,op.bits,op.mode)==(64,8,"affine"), "Wrong index quantization")
            raw = mx.quantized_matmul(x,op.weight[-size:],op.scales[-size:],op.biases[-size:],
                                      transpose=True,group_size=op.group_size,bits=op.bits,mode=op.mode)
        else:
            raw = x @ op.weight[-size:].T
        pending.append((raw,position_ids))
        if len(pending) == self.window:
            cache.update_indexer(mx.concatenate([k for k,_ in pending],axis=1),
                                 mx.concatenate([p for _,p in pending],axis=-1))
            require(cache.index_offset == length+1, "Short index append")
            pending.clear()
            self.appends += 1
        self.history[key] = count+1,pending
        return None

    def stats(self):
        require(len(self.history) == ATTENTION and
                all(n == self.steps and not pending for n,pending in self.history.values())
                and self.appends == ATTENTION*self.steps//self.window, "Incomplete key windows")
        return dict(projections=ATTENTION*self.steps, appends=self.appends)


def schedule(pairs):
    if pairs == 0:
        yield "runs","greedy"
        return
    if pairs == 5:
        for mode in MODES:
            yield "warmup",mode
    for i in range(pairs):
        for mode in MODES[::-1 if i%2 else 1]:
            yield "runs",mode


def reference(data):
    """Reuse only greedy evidence from the separate 128-stream experiment."""
    if data["batch"] != 128 or data["identity"]["adapter"] is None:
        return None
    saved = json.loads((RESULTS/"expo-padding-128-simple.json").read_text())
    require("invalid" not in saved and all(saved[k]==data[k] for k in
            ("batch","steps","inputs","lengths","names","identity")), "Different saved workload")
    ref = saved["runs"][0]
    require(ref["mode"]=="greedy" and ref["matched"]==ref["continuation_matches"]==128
            and ref["state_matches"]==30, "Incomplete saved greedy reference")
    return ref


def check_run(data,run):
    n = data["batch"]
    require(run["mode"] in MODES and run["cycles"] == STEPS and run["ragged"] == 0
            and run["retained"] == fingerprint([[1]*n]*STEPS) and not run["abort_checked"],
            "Unexpected decode work")
    counters = dict(projections=ATTENTION*STEPS, appends=ATTENTION*STEPS//data["window"])
    require(run.get("keys") == (counters if run["mode"]=="keys" else None), "Wrong key work")
    require(len(run["tokens"]) == n and all(len(row)==STEPS+4 and
            all(type(t) is int and t>=0 for t in row) for row in run["tokens"])
            and fingerprint(run["tokens"])==run["output"], "Incomplete token output")
    require(len(run["recurrent"])==30 and len(run["attention"])==ATTENTION and
            all(re.fullmatch("[0-9a-f]{64}",h) for h in run["recurrent"]+run["attention"]) and
            fingerprint(run["recurrent"])==run["state"], "Missing cache hashes")
    require(all(math.isfinite(run[k]) and run[k] > 0 for k in ("seconds","prefill_s","peak_gib","tps"))
            and math.isclose(run["seconds"]*run["tps"],n*STEPS), "Wrong timing denominator")
    saved = reference(data)
    if saved and run["mode"]=="greedy":
        require(all(saved[k]==run[k] for k in ("output","state")), "Greedy changed at 128")
    ref = (data["warmup"] or data["runs"])[0]
    require(run["output"] == ref["output"] and run["state"] == ref["state"]
            and run["attention"] == ref["attention"], "Changed output or cache")


def audit(data):
    n, pairs = data["batch"],data["pairs"]
    require("invalid" not in data and data["deploy"] is False and n in WIDTHS and pairs in (0,1,5)
            and data["steps"] == STEPS and data["window"] in (1,WINDOW)
            and data["correctness_only"] is (pairs!=5) and type(data["paced"]) is bool
            and not (data["paced"] and pairs==5), "Interrupted or unsupported experiment")
    ident = data["identity"]
    require(ident["embedding"] == "mapped" and ident["model"]=="Qwen4-35B-A3B-MLX-8bit" and
            (ident["adapter"] is None or (ident["adapter"] == batch.ADAPTER.name
            and ident["sha256"] == batch.SHA and ident["modules"]==170)), "Wrong target")
    require(len(data["names"])==len(set(data["names"]))==len(data["lengths"])==data["unique"]==n
            and min(data["lengths"])>8 and re.fullmatch("[0-9a-f]{64}",data["inputs"]), "Wrong inputs")
    trials = [(group,r) for group in ("warmup","runs") for r in data[group]]
    require([(group,r["mode"]) for group,r in trials] == list(schedule(pairs)), "Wrong run order")
    host = data.get("host") or {}
    # Guard each four-row prefill, each four-step decode and all index digests.
    # Paced runs also check the machine again after each pause.
    minimum = ATTENTION + 5 + (n//4 + STEPS//4)*(1 + data["paced"])
    require(type(host.get("checks")) is int and host["checks"] >= minimum*len(trials)
            and 45 <= host.get("start_free_pct",-1) <= 100
            and 12 <= host.get("min_free_pct",-1) <= host["start_free_pct"]
            and 0 <= host.get("max_swap_growth_mib",-1) <= 512,
            "Incomplete checks or memory pressure")
    for _,run in trials:
        check_run(data,run)
    report = dict(batch=n, compared=pairs>0, saved_control=reference(data) is not None, timing=None,
                  peak_gib=max(r["peak_gib"] for _,r in trials), deploy=False)
    if pairs==5:
        summary = {}
        for mode in MODES:
            runs = [r for r in data["runs"] if r["mode"]==mode]
            summary[mode] = {}
            for key in ("tps","seconds","total_s"):
                values = [r[key] if key!="total_s" else r["prefill_s"]+r["seconds"] for r in runs]
                summary[mode][key] = dict(median=statistics.median(values),low=min(values),high=max(values))
        report["timing"] = summary
    return report


def measure(lm,ids,host,mode,data):
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language
    from prefill_grouped import digest
    from bench import guard as memory_check
    check_host, get_states = batch.guard, batch.state_hashes
    attention = []
    def checked(before):
        reading = check_host(before)
        memory_check()
        stats = data["host"]
        stats["checks"] += 1
        stats["max_swap_growth_mib"] = max(stats["max_swap_growth_mib"],reading[1]-host[1])
        stats["min_free_pct"] = min(stats["min_free_pct"], available())
        return reading
    def capture(model,cache):
        for layer,entry in zip(model.model.layers,cache,strict=True):
            if layer.is_linear:
                require(entry[1].dtype==mx.float32, "Changed recurrent precision")
            else:
                require(entry.index_offset==entry._idx==max(data["lengths"])+STEPS, "Incomplete index")
                attention.append(digest((entry.index_keys,entry.index_position_ids,entry.offset)))
                checked(host)
        return get_states(model,cache)
    with ExitStack() as stack:
        stack.enter_context(patch.object(batch,"guard",checked))
        stack.enter_context(patch.object(batch,"state_hashes",capture))
        if mode=="keys":
            cls = language.Qwen4ExpQSAIndexer
            keys = KeyWindows(mx,language.BatchQSAKVCache,cls.select,len(ids),STEPS,data["window"])
            def select(self,hidden_states,cache,position_ids):
                return keys.select(self,hidden_states,cache,position_ids)
            stack.enter_context(patch.object(cls,"select",select))
        run,tokens,states = batch.leg(lm,None,ids,"greedy",STEPS,host,paced=data["paced"])
        run.update(mode=mode,tokens=tokens,recurrent=states,attention=attention)
        if mode=="keys":
            run["keys"] = keys.stats()
    checked(host)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,nargs="?")
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--batch",type=int,choices=WIDTHS,default=128)
    parser.add_argument("--pairs",type=int,choices=(0,1,5),default=1,help="Use 0 for one greedy feasibility check.")
    parser.add_argument("--window",type=int,choices=(1,WINDOW),default=WINDOW)
    parser.add_argument("--paced",action="store_true")
    parser.add_argument("--stock",action="store_true")
    parser.add_argument("--rest",type=int,choices=range(61),default=0,metavar="SECONDS")
    args = parser.parse_args()
    require(bool(args.out)!=bool(args.audit),"Choose one output or audit file")
    if args.audit:
        print(json.dumps(audit(json.loads(args.audit.read_text())),indent=2))
        return
    require(not (args.paced and args.pairs==5) and "MLX_GATED_DELTA_CHUNK" not in os.environ,
            "Do not time paced runs or override recurrence")
    host = batch.guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check
    import native_mtp  # Resolve the batch imports before the mapped loader changes sys.path.
    free = available(True)
    data = dict(batch=args.batch, steps=STEPS, pairs=args.pairs, window=args.window, rest_s=args.rest,
                paced=args.paced, correctness_only=args.pairs!=5, deploy=False, warmup=[], runs=[],
                host=dict(start_free_pct=free,min_free_pct=free,max_swap_growth_mib=0,checks=0))
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = batch.load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            batch.guard(host)
            memory_check()
            names,ids = batch.prompts(tok,args.batch)
            data.update(names=names, inputs=fingerprint(ids), lengths=list(map(len,ids)),
                        unique=len(set(map(tuple,ids))))
            require(data["unique"] == args.batch and min(data["lengths"])>8, "Short or repeated prompts")
            reference(data)
            for group,mode in schedule(args.pairs):
                if args.rest and (data["warmup"] or data["runs"]):
                    time.sleep(args.rest)
                batch.guard(host)
                memory_check()
                result = measure(lm,ids,host,mode,data)
                data[group].append(result)
                print(group,mode,result["peak_gib"],data["host"],flush=True)
                check_run(data,result)
            data["report"] = audit(data)
            print(json.dumps(data["report"],indent=2))
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    main()
