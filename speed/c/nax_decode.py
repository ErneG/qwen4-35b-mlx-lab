"""One-token Qwen4 recurrence for the MLX 0.32.5 M5 chunk-16 path."""
from block_state import require

# M5 cooperative tensor layout. Keep the two 16x16 halves of each 32-wide
# fragment adjacent. Matrix products must use the same FP32 input rounding
# as the target, including the identity products for the gated K and V.
HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_tensor>
using namespace mpp::tensor_ops;

struct Panel {
    float x[16];
};

template<bool Dot, bool Outer=false>
inline Panel contract(thread const Panel& lhs, thread const Panel& rhs,
                      thread const Panel& seed) {
    constexpr auto shape = matmul2d_descriptor(16, Dot ? 16 : 32, Dot ? 32 : 16,
        Outer, Dot, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<float,float,float>();
    auto b = op.template get_right_input_cooperative_tensor<float,float,float>();
    using Left = decltype(op.template get_left_input_cooperative_tensor<float,float,float>());
    using Right = decltype(op.template get_right_input_cooperative_tensor<float,float,float>());
    auto c = op.template get_destination_cooperative_tensor<Left,Right,float>();
    #pragma clang loop unroll(full)
    for (int j=0; j<16; j++) {
        if (Dot || j<8) a[j] = lhs.x[j];
        b[j] = rhs.x[j];
        if (!Dot || j<8) c[j] = seed.x[j];
    }
    op.run(a,b,c);
    Panel result = {};
    #pragma clang loop unroll(full)
    for (int j=0; j<(Dot ? 8 : 16); j++) result.x[j] = c[j];
    return result;
}
"""

SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint col = (((lane >> 2) & 2) | (lane & 1)) * 4;
    const uint z = thread_position_in_grid.z;
    const uint vrow = thread_position_in_grid.y * 16;
    const uint s0 = (z * 128 + vrow + row) * 128 + col;
    Panel S[4];
    #pragma clang loop unroll(full)
    for (int p=0; p<4; ++p) {
        #pragma clang loop unroll(full)
        for (int j=0; j<16; ++j) {
            uint offset = p*32+(j/8)*16+j%4+((j/4)%2)*8*128;
            S[p].x[j] = state[s0+offset];
        }
    }

    auto step = [&](uint t, const device bfloat *k, const device bfloat *v,
                    const device float *g, const device bfloat *beta,
                    bool emit, bool advance) __attribute__((always_inline)) {
        const uint v0 = t * 128 + vrow + col;
        const uint k0 = (t / 2) * 128 + col;
        // Broadcasting preserves the reference log/exp rounding boundary.
        const float lg = lane == 0 ? metal::fast::log(max(g[t], 1.e-6f)) : 0.f;
        const float decay = metal::fast::exp(simd_broadcast(lg, 0));
        const float gate = float(beta[t]);
        Panel K[4];
        Panel unit = {}, value = {}, prediction = {}, prior = {}, attention = {};
        for (int j=0; j<8; ++j) {
            unit.x[j] = (row+(j/4)*8 == col+j%4) ? 1.f : 0.f;
            if (row==0 && j<4) value.x[j] = float(v[v0+j])*gate;
        }
        const Panel zero = {};
        Panel update = contract<false>(unit, value, zero);
        #pragma clang loop unroll(full)
        for (int p=0; p<4; ++p) {
            Panel weighted = {}, query = {};
            #pragma clang loop unroll(full)
            for (int j=0; j<16; ++j) {
                uint offset = p*32+(j/8)*16+j%4;
                bool live = row==0 && j%8<4;
                K[p].x[j] = live ? float(k[k0+offset]) : 0.f;
                weighted.x[j] = K[p].x[j]*gate;
                query.x[j] = emit && live ? float(q[k0+offset]) : 0.f;
            }
            Panel W = contract<false>(unit,weighted,zero);
            attention = contract<true>(query,K[p],attention);
            // The product with S needs only one row for each of W and Q.
            // Row 8 shares the same lanes as row 0 in a cooperative tensor.
            if constexpr (Packed) {
                for (int j=0; j<16; ++j) if (j%8<4) W.x[j+4] = query.x[j];
            }
            for (int j=0; j<16; ++j) {
                W.x[j] *= decay;
                query.x[j] *= decay;
            }
            prediction = contract<true>(W,S[p],prediction);
            if constexpr (!Packed) prior = contract<true>(query,S[p],prior);
        }
        if constexpr (Packed) {
            for (int j=0; j<4; ++j) {
                prior.x[j] = prediction.x[j+4];
                prediction.x[j+4] = 0.f;
            }
        }
        for (int j=0; j<8; ++j) update.x[j] -= prediction.x[j];
        Panel out = contract<false>(attention,update,prior);
        if (emit && row==0) for (int j=0; j<4; ++j) y[v0+j] = bfloat(out.x[j]);
        if (advance) for (int p=0; p<4; ++p) {
            for (int j=0; j<16; ++j) S[p].x[j] *= decay;
            S[p] = contract<false,true>(update,K[p],S[p]);
        }
    };
"""

STORE = r"""
    #pragma clang loop unroll(full)
    for (int p=0; p<4; ++p) {
        #pragma clang loop unroll(full)
        for (int j=0; j<16; ++j) {
            uint offset = p*32+(j/8)*16+j%4+((j/4)%2)*8*128;
            advanced[s0+offset] = S[p].x[j];
        }
    }
"""

ADDRESS = r"""
    const uint batch_row = z / 32;
    const uint base = batch_row*Width*32 + z%32;
"""

COMMIT = ADDRESS + r"""
    for (uint i=0; i<uint(keep[batch_row]); ++i)
        step(base+i*32, prev_k, prev_v, prev_g, prev_beta, false, true);
"""

VERIFY = r"""
    if (!Flush) {
        for (uint i=0; i<Width; ++i)
            step(base+i*32, k, v, g, beta, true, i+1<Width);
    }
"""


# A full SIMD group handles one state tile for one row. All its lanes take
# the same branch. Zero discarded slots so downstream layers see finite data.
VERIFY_LIVE = r"""
    const uint count = uint(widths[batch_row]);
    for (uint i=0; i<count; ++i)
        step(base+i*32, k, v, g, beta, true, i+1<count);
    if (row==0) for (uint i=count; i<Width; ++i)
        for (int j=0; j<4; ++j) y[(base+i*32)*128+vrow+col+j] = bfloat(0.f);
"""


def make_delayed(mx, *, packed=False, live=False):
    from block_state import make_verifier
    option = "constexpr bool Packed = " + ("true;" if packed else "false;")
    verify = VERIFY_LIVE if live else VERIFY
    return make_verifier(mx, header=HEADER, source=option+SOURCE+COMMIT+STORE+verify,
                         nax=True, packed=packed, live=live)


def make_output_only(mx):
    """Verify two positions from a committed prefix. Return only the activations."""
    kernel = mx.fast.metal_kernel(
        name="verify_chunk16_output", header=HEADER,
        source="constexpr bool Packed = false;"+SOURCE+ADDRESS+VERIFY,
        input_names=["q","k","v","g","beta","state"], output_names=["y"])

    def output(q, k, v, g, beta, state):
        batch = q.shape[0]
        require(q.shape == k.shape == (batch,2,16,128) and v.shape == (batch,2,32,128)
                and g.shape == beta.shape == (batch,2,32) and state.shape == (batch,32,128,128)
                and q.dtype == k.dtype == v.dtype == beta.dtype == mx.bfloat16
                and g.dtype == state.dtype == mx.float32, "Unsupported verification tensors")
        return kernel(inputs=[q,k,v,g,beta,state], template=[("Width",2),("Flush",False)],
                      grid=(32,8,batch*32), threadgroup=(32,4,1),
                      output_shapes=[v.shape], output_dtypes=[v.dtype])[0]
    return output


def make_decode(mx):
    kernel = mx.fast.metal_kernel(name="one_position_chunk16", header=HEADER,
                                  source="constexpr bool Packed = false;"+SOURCE+"step(z,k,v,g,beta,true,true);"+STORE,
                                  input_names=["q","k","v","g","beta","state"],
                                  output_names=["y","advanced"])

    def decode(q, k, v, g, beta, state):
        batch = q.shape[0]
        require(q.shape == k.shape == (batch,1,16,128) and v.shape == (batch,1,32,128)
                and g.shape == beta.shape == (batch,1,32) and state.shape == (batch,32,128,128)
                and q.dtype == k.dtype == v.dtype == beta.dtype == mx.bfloat16
                and g.dtype == state.dtype == mx.float32, "Unsupported decode tensors")
        return kernel(inputs=[q,k,v,g,beta,state], grid=(32,8,batch*32), threadgroup=(32,4,1),
                      output_shapes=[v.shape,state.shape], output_dtypes=[v.dtype,state.dtype])
    return decode


def check_decode(mx, captured, state, host, schedule=None, test_packed=False):
    """Alternate five pairs on a chain of recurrent calls. Include the final sync."""
    import time
    from bench import guard as memory_check
    from draft_trace import guard
    decode = make_decode(mx)
    steps = 16
    def native(q,k,v,g,beta,st):
        return mx.fast.gated_delta_update(q,k,v,g,beta,initial_state=st)

    def compare(ref, trial):
        for a,b in zip(ref,trial,strict=True):
            require(a.shape == b.shape and a.dtype == b.dtype, "Output layout changed")
            bits = mx.uint32 if a.dtype == mx.float32 else mx.uint16
            require(mx.array_equal(a.view(bits),b.view(bits)).item(), "Recurrent bits changed")
            require(mx.isfinite(b).all().item(), "Nonfinite recurrence")

    # Test the original two positions first. Include zero beta and clipped decay.
    for i in range(2):
        x = [mx.contiguous(t[:,i:i+1]) for t in captured]
        compare(native(*x,state), decode(*x,state))
        x[-1] = mx.zeros_like(x[-1])
        x[-2] = mx.zeros_like(x[-2])
        compare(native(*x,state), decode(*x,state))

    fused = make_delayed(mx)
    def measure(batch):
        guard(host)
        memory_check()
        rows = mx.arange(batch) % state.shape[0]
        initial = state[rows]
        inputs = [[mx.contiguous(t[rows,i:i+1]) for t in captured] for i in (0,1)]
        mx.eval(initial,inputs)
        def chain(fn):
            current = initial
            outputs = []
            for i in range(steps):
                y,current = fn(*inputs[i%2],current)
                outputs.append(y)
            mx.eval(outputs,current)
            return [*outputs,current]
        ref = chain(native)
        compare(ref,chain(decode))
        block = [t[rows] for t in captured]
        keep = mx.arange(batch) % 3
        # Mix zero, one and two retained positions. Poison all rejected values.
        prev = block[1:]
        rejected = mx.arange(2)[None,:] >= keep[:,None]
        poisoned = [mx.where(rejected.reshape(batch,2,*([1]*(t.ndim-2))),
                             mx.full_like(t, float("nan")), t) for t in prev]
        committed = initial
        for i in range(2):
            _, new = native(*inputs[i],committed)
            committed = mx.where((keep>i)[:,None,None,None], new, committed)
        first, next_state = native(*inputs[0],committed)
        second, _ = native(*inputs[1],next_state)
        compare([mx.concatenate([first,second],axis=1),committed],
                fused(block,poisoned,initial,keep))
        compare([committed],[fused(block,poisoned,initial,keep,flush=True)[1]])
        empty = mx.zeros_like(keep)
        full = mx.full((batch,), 2, dtype=mx.int32)
        mx.eval(block,empty,full)
        def verify():
            # Time an optimistic all-accepted chain, including the final flush.
            current = initial
            outputs = []
            for i in range(steps//2):
                y,current = fused(block,prev,current,full if i else empty)
                outputs.extend([y[:,:1], y[:,1:]])
            _, current = fused(block,prev,current,full,flush=True)
            mx.eval(outputs,current)
            return [*outputs,current]
        compare(ref,verify())
        times = {"native":[], "one":[], "fused":[]}
        modes = [("native",lambda:chain(native)),("one",lambda:chain(decode)),("fused",verify)]
        if schedule:
            # Use two alternating real inputs. Prepare the blocks before the
            # timer. Only the acceptance pattern comes from the full model.
            cursor = [0]*batch
            rounds = []
            emitted = [[] for _ in cursor]
            for r, lengths in enumerate(schedule):
                counts = [lengths[j%len(lengths)] for j in range(batch)]
                odd = (mx.array(cursor)%2 == 1)
                current = [mx.where(odd.reshape(batch,*([1]*(t.ndim-1))),t[:,::-1],t) for t in block]
                rounds.append((current,mx.array(counts,dtype=mx.int32)))
                for j,n in enumerate(counts):
                    cursor[j] += n
                    emitted[j].extend([2*r+i for i in range(n)])
            require(cursor == [steps]*batch, "Bad replay schedule")
            gather = mx.array(emitted)[:,:,None,None]
            mx.eval(rounds,gather)

            def mixed(verify_block):
                current, previous, lengths = initial, prev, empty
                outputs = []
                for proposal, counts in rounds:
                    y,current = verify_block(proposal,previous,current,lengths)
                    outputs.append(y)
                    previous, lengths = proposal[1:], counts
                _,current = verify_block(block,previous,current,lengths,flush=True)
                mx.eval(outputs,current)
                return [*outputs,current]

            def committed_result(result):
                accepted = mx.take_along_axis(mx.concatenate(result[:-1],axis=1),gather,axis=1)
                return [*mx.split(accepted,steps,axis=1),result[-1]]
            compare(ref,committed_result(mixed(fused)))
            times = {"native":[], "mixed":[]}
            modes = [modes[0],("mixed",lambda:mixed(fused))]
            if test_packed:
                packed = make_delayed(mx, packed=True)
                compare(ref,committed_result(mixed(packed)))
                times["packed"] = []
                modes.append(("packed",lambda:mixed(packed)))
        for i in range(5):
            guard(host)
            memory_check()
            for name,fn in (modes if i%2==0 else modes[::-1]):
                start = time.perf_counter()
                result = fn()
                times[name].append((time.perf_counter()-start)*1000)
                compare(ref,committed_result(result) if name in ("mixed","packed") else result)
                del result
        guard(host)
        memory_check()
        return dict(batch=batch,steps=steps,exact=True, rejected_isolated=True, chain_ms=times)

    batches = (len(schedule[0]),128) if schedule else (1,8,32,128)
    return [measure(batch) for batch in batches]
