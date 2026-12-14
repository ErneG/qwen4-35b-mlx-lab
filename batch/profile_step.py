"""ERN-649: per-module-type time of one batched decode step (eval barrier after each wrapped call)."""
import sys, time, collections; sys.path.insert(0, "batch")
import mlx.core as mx
import mlx_batch_decode as E
from mlx_vlm.models.qwen4_exp import language as LG
B = int(sys.argv[1]) if len(sys.argv) > 1 else 128
lm, tok = E.get_lm()
import fast_patches; fast_patches.gdn(); print("ple:", fast_patches.ple(lm))
T = collections.defaultdict(float); N = collections.Counter(); ON = [False]
def wrap(cls, name):
    orig = cls.__call__
    def f(self, *a, **k):
        if not ON[0]: return orig(self, *a, **k)
        mx.eval(a[0]); t0 = time.perf_counter(); out = orig(self, *a, **k); mx.eval(out)
        T[name] += time.perf_counter() - t0; N[name] += 1; return out
    cls.__call__ = f
for cls, name in [(LG.Qwen4ExpGatedDeltaNet, "GDN mixer"), (LG.Qwen4ExpAttention, "QSA attn mixer"),
                  (LG.Qwen4ExpSparseMoeBlock, "MoE block"), (LG.Qwen4ExpPLELayer, "PLE layer"),
                  (LG.Qwen4ExpGatedResidual, "hyper-conn")]:
    wrap(cls, name)
cache, y = E.prefill_rows(lm, E.bench_prompts(tok, B))
for i in range(3):
    t0 = time.perf_counter(); y = mx.argmax(lm(y[:, None], cache=cache).logits[:, -1], -1); mx.eval(y); print("warm step", round(time.perf_counter()-t0, 3), flush=True)
ON[0] = True
t0 = time.perf_counter(); y = mx.argmax(lm(y[:, None], cache=cache).logits[:, -1], -1); mx.eval(y); tot = time.perf_counter() - t0
print(f"B={B} step total (with barriers) {tot*1e3:.1f} ms")
from mlx_vlm.models.qwen3_5 import gated_delta as GD
print(f"  {'other (by diff)':16s} {(tot - sum(T[k] for k in T if k != 'hyper-conn') - T['hyper-conn'])*1e3:8.1f} ms")
for k in T: print(f"  {k:16s} {T[k]*1e3:8.1f} ms  calls {N[k]}")
