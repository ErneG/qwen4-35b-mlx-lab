"""Measure a real first-layer switch on two token positions. No model or server changes."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from batch_verify import fingerprint, guard, load_model, prompts, require
from expert_pair import grouped, paired_experts


def capture(mx, lm, ids, check):
    """Stop after the first real mixer. Collect adjacent prompt positions in pairs."""
    model = lm.model
    layer = model.layers[0]
    pairs = []
    def collect(block, x):
        n = x.shape[1]//2
        pairs.append(x[:,:2*n].reshape(n,2,-1))
        return mx.zeros_like(x)

    with patch.object(type(layer.mlp),"__call__",collect):
        for row in ids:
            check()
            tokens = mx.array([row])
            h = mx.tile(model.embed_tokens(tokens),(1,1,model.args.hc_count))
            layer(h,tokens,mask=None,cache=lm.make_cache()[0],position_ids=None)
            mx.eval(pairs[-1])
    check()
    return mx.concatenate(pairs,axis=0)


def benchmark(mx, lm, features, batch, check):
    block = lm.model.layers[0].mlp
    switch = block.switch_mlp
    require(block.top_k == 8 and features.shape[0] >= batch, "Insufficient paired inputs")
    x = mx.contiguous(features[:batch])
    gates = mx.concatenate([block.gate(mx.contiguous(x[:,i:i+1])) for i in range(2)],axis=1)
    scores = mx.softmax(gates,axis=-1,precise=True)
    ids = mx.argpartition(scores,kth=-8,axis=-1)[...,-8:]
    mx.eval(x,ids)
    routes = ids.tolist()
    touched = [set(j for row in routes for j in row[i]) for i in (0,1)]
    check()
    # Use the actual installed SwitchGLU on this model as the reference.
    ref = switch(x,ids)
    mx.eval(ref)
    require(ref.shape == (batch,2,8,2048) and ref.dtype == mx.bfloat16 and
            mx.isfinite(ref).all().item(), "Unexpected reference")
    times = {"native":[],"paired":[]}
    def run(name):
        start = time.perf_counter()
        out = switch(x,ids)
        mx.eval(out)
        elapsed = (time.perf_counter()-start)*1000
        require(out.shape == ref.shape and out.dtype == ref.dtype and
                mx.array_equal(ref.view(mx.uint16),out.view(mx.uint16)).item(),
                f"Expert output changed at batch {batch} on {name}")
        return elapsed

    with paired_experts(lm) as stats:
        run("paired")
        require(stats["calls"] == 1, f"Paired path did not run {stats}")
    for i in range(5):
        check()
        for name in (("native","paired") if i%2==0 else ("paired","native")):
            if name == "native":
                times[name].append(run(name))
            else:
                with paired_experts(lm) as stats:
                    times[name].append(run(name))
                    require(stats["calls"] == 1, "Missing paired call")
    check()
    return dict(batch=batch, exact=True, calls=5, grouped=grouped(batch), routes=fingerprint(routes),
                distinct=list(map(len,touched)),union=len(touched[0]|touched[1]),
                common=len(touched[0]&touched[1]),ms=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--batches",type=int,nargs="+",default=[8,32,64,128,384])
    parser.add_argument("--stock",action="store_true")
    args = parser.parse_args()
    require(len(set(args.batches))==len(args.batches)<=12 and
            all(8<=b<=512 for b in args.batches), "Bad batch sizes")
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    from bench import guard as memory_check, GIB
    def check():
        guard(host)
        memory_check()
        require(mx.get_active_memory() < 5*GIB, "Expected only one layer")
    data = dict(batches=args.batches,layer=0,pairs=5,runs=[],deploy=False)
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            mx.clear_cache()
            check()
            _,ids = prompts(tok,16)
            data["inputs"] = fingerprint(ids)
            features = capture(mx,lm,ids,check)
            for batch in args.batches:
                row = benchmark(mx,lm,features,batch,check)
                data["runs"].append(row)
                print(row,flush=True)
            check()
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            data["peak_gib"] = mx.get_peak_memory()/GIB
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    main()
