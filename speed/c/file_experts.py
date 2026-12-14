"""Stage selected checkpoint rows in one reusable full-size expert table."""
import argparse
import json
import mmap
import sys
from pathlib import Path

from batch_verify import guard, load_model, require
from mapped_experts import read_projection


def fields(lm, directory, layers):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    headers = {}
    for i in layers:
        switch = lm.model.layers[i].mlp.switch_mlp
        for proj in ("gate_proj","up_proj","down_proj"):
            op = getattr(switch,proj)
            require((op.group_size,op.bits,op.mode)==(64,8,"affine") and "bias" not in op,
                    "Expected Q8 experts")
            for field in ("weight","scales","biases"):
                key = f"language_model.model.layers.{i}.mlp.switch_mlp.{proj}.{field}"
                expected = op[field]
                raw = read_projection(directory,index,headers,key,expected.shape,
                                      "U32" if field=="weight" else "BF16")
                yield i,key,op,field,raw


class Scratch:
    """One synchronous private model owns the buffers. Only selected rows are valid."""
    def __init__(self):
        self.buffers = []
        self.busy = False

    def load(self, slot, raw, rows):
        import numpy as np
        import mlx.core as mx
        if slot == len(self.buffers):
            # Anonymous maps give Metal a page-aligned address. Reuse only after mx.eval.
            mem = mmap.mmap(-1, raw.nbytes)
            self.buffers.append(np.ndarray(raw.shape, dtype=raw.dtype, buffer=mem))
        dest = self.buffers[slot]
        require(dest.dtype == raw.dtype and dest.shape == raw.shape, "Expert shape changed")
        if rows is None:
            np.copyto(dest, raw)
        else:
            for index in rows:
                np.copyto(dest[index],raw[index])
        return mx.asarray(dest,copy=False)


def install(lm, directory, host, layers=None):
    import mlx.core as mx
    import numpy as np
    from bench import guard as memory_check
    layers = range(len(lm.model.layers)) if layers is None else layers
    total = tensors = 0
    scratch = Scratch()

    class Streamed:
        def __init__(self, switch, last):
            self.switch = switch
            self.fields = []
            self.last = last
            self.scratch = scratch

        def __call__(self, x, indices):
            from prefill_grouped import stage_fields
            rows = np.unique(np.asarray(indices))
            require(rows.size and rows[0] >= 0 and rows[-1] < 256, "Invalid expert route")
            with stage_fields(self, mx, rows):
                result = self.switch(x,indices)
                mx.eval(result)
            if self.last:
                guard(host)
                memory_check()
            return result

    for i,key,op,field,raw in fields(lm,directory,layers):
        if tensors % 9 == 0:
            mlp = lm.model.layers[i].mlp
            wrapped = Streamed(mlp.switch_mlp,i == layers[-1])
        require(raw.shape[0] == 256 and op[field].dtype == (mx.uint32 if field=="weight" else mx.bfloat16),
                "Expert layout changed")
        wrapped.fields.append((op,field,raw))
        del op[field]
        total += raw.nbytes
        tensors += 1
        if tensors % 9 == 0:
            mlp.switch_mlp = wrapped
            memory_check()
        if tensors % 72 == 0:
            guard(host)
    guard(host)
    return dict(layers=len(layers),tensors=tensors,bytes=total)


def probe(lm,host):
    import mlx.core as mx
    from bench import engine, guard as memory_check
    layer = lm.model.layers[0].mlp.switch_mlp
    mx.random.seed(701)
    inputs = []
    for batch in (1,8,32,128):
        x = mx.random.normal((batch,1,2048)).astype(mx.bfloat16)
        ids = mx.arange(batch*8).reshape(batch,1,8)*73%256
        ids = mx.where(ids==73,255,ids).astype(mx.uint32)
        inputs.append((x,ids))
    before = [layer(*x) for x in inputs]
    mx.eval(before)
    guard(host)
    memory_check()
    info = install(lm,engine.D,host,[0])
    mx.clear_cache()
    for ref, args in zip(before,inputs,strict=True):
        trial = lm.model.layers[0].mlp.switch_mlp(*args)
        require(mx.array_equal(ref.view(mx.uint16),trial.view(mx.uint16)).item(), "Expert output changed")
        guard(host)
        memory_check()
    return dict(mapping=info,batches=[x.shape[0] for x,_ in inputs], exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    data = {}
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(False)
            data.update(probe(lm,host))
            print(data,flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__ == "__main__":
    main()
