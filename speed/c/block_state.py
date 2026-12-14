"""Check one fp32 recurrent layer with delayed commit and variable acceptance."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "serving-hillclimb"))
from draft_trace import guard
from swift_weights import require


# Each SIMD group retains one 128-wide row. Commit only the previous accepted
# prefix, then verify the next block in registers. Discard its tentative state.
SOURCE = r"""
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.y;
    uint z = thread_position_in_grid.z;
    uint b = z / 32, h = z % 32;
    uint base = (z * 128 + row) * 128 + lane * 4;
    float s[4];
    for (uint j=0; j<4; ++j) s[j] = state[base+j];
    for (uint pass=0; pass<2; ++pass) {
        uint steps = pass == 0 ? uint(keep[b]) : (Flush ? 0 : Width);
        for (uint i=0; i<steps; ++i) {
            uint t = b*Width + i;
            uint key = (t*16 + h/2)*128 + lane*4;
            uint value = (t*32+h)*128 + row;
            float memory = 0.0f;
            float keys[4];
            for (uint j=0; j<4; ++j) {
                keys[j] = float(pass ? k[key+j] : prev_k[key+j]);
                s[j] *= pass ? g[t*32+h] : prev_g[t*32+h];
                memory += s[j]*keys[j];
            }
            float value_in = float(pass ? v[value] : prev_v[value]);
            float gate = float(pass ? beta[t*32+h] : prev_beta[t*32+h]);
            float delta = (value_in-simd_sum(memory))*gate;
            float output = 0.0f;
            for (uint j=0; j<4; ++j) {
                s[j] += keys[j]*delta;
                if (pass) output += s[j]*float(q[key+j]);
            }
            if (pass) {
                output = simd_sum(output);
                if (lane==0) y[((b*Width+i)*32+h)*128+row] = bfloat(output);
            }
        }
        if (!pass) for (uint j=0; j<4; ++j) committed[base+j] = s[j];
    }
"""


def make_verifier(mx, *, header="", source=SOURCE, nax=False, packed=False, live=False):
    require(nax == (source != SOURCE) and (nax or not packed), "Unexpected verifier layout")
    require(not live or (nax and not packed), "Live recurrent positions require the unpacked NAX layout")
    name = "verify_fp32_prefix"
    if nax:
        name = "verify_packed_prefix" if packed else "verify_chunk16_prefix"
    names = ["q", "k", "v", "g", "beta", "prev_k", "prev_v", "prev_g", "prev_beta", "state", "keep"]
    if live:
        name += "_live"
        names.append("widths")
    kernel = mx.fast.metal_kernel(
        name=name, input_names=names,
        output_names=["y", "advanced" if nax else "committed"], header=header, source=source)

    def verify(current, previous, state, keep, *, flush=False, widths=None):
        # keep comes from validated host lengths. Never read a rejected position.
        batch, width = current[0].shape[:2]
        key = (batch, width, 16, 128)
        val = (batch, width, 32, 128)
        gate = (batch, width, 32)
        specs = [(key, mx.bfloat16), (val, mx.bfloat16), (gate, mx.float32), (gate, mx.bfloat16)]
        expected = [(key, mx.bfloat16), *specs, *specs,
                    ((batch, 32, 128, 128), mx.float32), ((batch,), mx.int32)]
        inputs = [*current, *previous, state, keep]
        require(live == (widths is not None) and (not live or (width == 2 and not flush)),
                "Unexpected live verification widths")
        if live:
            inputs.append(widths)
            expected.append(((batch,), mx.int32))
        for i, (a, spec) in enumerate(zip(inputs, expected, strict=True)):
            require((a.shape, a.dtype) == spec, f"Unexpected input {i}: {a.shape} {a.dtype}, expected {spec}")
        return kernel(inputs=inputs, template=[("Width", width), ("Flush", flush)],
                      grid=(32,8 if nax else 128,batch*32), threadgroup=(32,4,1),
                      output_shapes=[(1,) if flush else val, state.shape],
                      output_dtypes=[mx.bfloat16,mx.float32])

    return verify


def probe(mx, batch, width, host):
    kernel = make_verifier(mx)
    mx.random.seed(662+width)
    shape = (batch, 2*width, 16, 128)
    q, k = [(mx.random.normal(shape)/128**.5).astype(mx.bfloat16) for _ in range(2)]
    v = mx.random.normal((batch, 2*width, 32, 128)).astype(mx.bfloat16)
    g = mx.random.uniform(.85, 1., (batch, 2*width, 32))
    beta = mx.random.uniform(.3, .7, g.shape).astype(mx.bfloat16)
    state = mx.random.normal((batch, 32, 128, 128)) * .01
    keep = mx.arange(batch) % width + 1
    args = [q, k, v, g, beta]
    mx.eval(args, state, keep)
    steps = [[mx.contiguous(a[:, i:i+1]) for a in args] for i in range(2*width)]
    mx.eval(steps)

    current = [mx.contiguous(a[:, width:]) for a in args]
    previous = [mx.contiguous(a[:, :width]) for a in args[1:]]
    mx.eval(current, previous)

    def verify():
        return kernel(current, previous, state, keep)

    def stepwise():
        st = state
        outputs = []
        for i in range(2*width):
            # Compare to ordinary unmasked decode. The masked primitive can
            # change rounding, even for the live rows of an all-true mask.
            out, advanced = mx.fast.gated_delta_update(*steps[i], initial_state=st)
            st = mx.where((keep > i)[:,None,None,None], advanced, st) if i < width else advanced
            if i == width-1:
                committed = st
            if i >= width:
                outputs.append(out.astype(mx.bfloat16))
        return mx.concatenate(outputs, axis=1), committed

    def serial():
        # Cost of ordinary decode for width tokens with no speculative work.
        st = state
        outputs = []
        for i in range(width):
            y, st = mx.fast.gated_delta_update(*steps[i], initial_state=st)
            outputs.append(y.astype(mx.bfloat16))
        return mx.concatenate(outputs, axis=1), st

    expected, got = stepwise(), verify()
    mx.eval(expected, got, serial())
    parity = {}
    for key, ref, trial in zip(("outputs","state"), expected, got):
        diff = mx.abs(ref.astype(mx.float32)-trial.astype(mx.float32))
        parity[key] = dict(exact=mx.array_equal(ref,trial).item(), max_abs=diff.max().item(),
                           mismatch=(ref != trial).sum().item())
    # Corrupt rejected rows and confirm they cannot affect subsequent outputs.
    old_v = previous[1]
    rejected = mx.arange(width)[None,:] >= keep[:, None]
    previous[1] = mx.where(rejected[:, :, None, None], -old_v, old_v)
    changed = verify()
    require(all(mx.array_equal(a,b).item() for a,b in zip(got,changed)), "Rejected rows leaked")
    previous[1] = old_v
    flushed = kernel(current, previous, state, keep, flush=True)[1]
    require(mx.array_equal(got[1], flushed).item(), "Flush differs from commit")
    require(all(v["exact"] for v in parity.values()), f"Unmasked serial check failed {parity}")
    if batch == 8:
        for b, retained in enumerate(keep.tolist()):
            st = state[b:b+1]
            for i in [*range(retained), *range(width, 2*width)]:
                token, st = mx.fast.gated_delta_update(*(a[b:b+1] for a in steps[i]), initial_state=st)
                if i == retained - 1:
                    require(mx.array_equal(st[0], got[1][b]).item(), "Single-stream commit failed")
                if i >= width:
                    require(mx.array_equal(token[0,0].astype(mx.bfloat16), got[0][b,i-width]).item(),
                            "Single-stream output failed")
    times = {"serial": [], "verify": []}
    for _ in range(7):
        guard(host)
        for name, run in [("serial",serial), ("verify",verify)]:
            start = time.perf_counter()
            result = run()
            mx.eval(result)
            times[name].append((time.perf_counter()-start)*1000)
    guard(host)
    cost = statistics.median(times["verify"])/statistics.median(times["serial"])
    return dict(batch=batch, width=width, mean_keep=keep.astype(mx.float32).mean().item(),
                break_even_tokens=cost*width, parity=parity, rejected_isolated=True, ms=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    host = guard()
    import mlx.core as mx
    results = []
    with args.out.open("x") as f:
        for batch, width in [(8,4),(384,2),(384,4),(384,8)]:
            row = probe(mx,batch,width,host)
            print(row, flush=True)
            results.append(row)
        print(json.dumps(results, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
