# ERN-649: large-batch MLX decode for Qwen4-35B-A3B 8-bit (spike)

Date: 2026-12-10. Machine: Apple M5 Max (40-core GPU), 128 GiB. MLX 0.32.5, mlx_vlm 0.8.4 (`qwen4_exp`),
venv `~/models/rt/venv-mlx`. Model: `~/models/omlx-models/Qwen4-35B-A3B-MLX-8bit` (affine 8-bit, group 64).
Splash (port 8301) was idle during the runs. Raw logs and JSON: `results/ern649/`.

## Answer

- Feasible, with a gap to the target. Measured peak: **1,249 tok/s aggregate at batch 384** and **1,152 tok/s at
  batch 256**, greedy, 256 new tokens. That is 3.2x today's Splash eval loop (386 tok/s at 8 slots).
  The 2,000 tok/s target at batch >= 128 is **not reached**: batch 128 gives 875 tok/s.
- No new model port was necessary. mlx_vlm 0.8.4 already has Qwen4 (`qwen4_exp`) with batched caches
  (`BatchQSAKVCache` for attention, `ArraysCache` for the GDN conv and recurrent state and the PLE n-gram window).
  The blocker was one switch: mlx_vlm runs Qwen4 decode through a "batch-invariant" path that scales about
  linearly with batch (batch 128: ~1.6 s per step, ~80 tok/s). Turning it off gives one batched forward per step.
- The rank-k edit works in memory: 96 matrices (9.45 GB at 8-bit) in **2.56 s** (1.19 s warm). Undo is a reference
  swap of the kept 8-bit arrays: 0.3 ms, and the logits are bit-exact again.

## Engine

`batch/mlx_batch_decode.py` (spike, not a server):
1. Prefill each prompt at batch 1 with `lm.make_cache()` (row-exact).
2. Merge the per-row caches with each cache class's `merge` (ragged prompt lengths become left padding).
3. Decode: one `(B, 1)` forward per step, greedy argmax, `mx.async_eval` pipeline, EOS ignored.
4. `lm._supports_batch_invariant_decode = lambda: False` turns off the slow invariant path.

Runtime patches (`batch/fast_patches.py`, flag `--patches`, nothing on disk changes):
- `gdn()`: GatedDeltaNet decode through `mx.fast.gated_delta_update` (state bit-identical in
  `batch/gdn_decode_bench.py`; 15% faster at batch 256).
- `ple(lm)`: join the 128 8-bit PLE n-gram shards (160M rows, 20.5 GB) into one `QuantizedEmbedding`. A lookup is
  then one gather, not a host sync plus one gather and one scatter per touched shard. Checked equal on random ids.

## Decode throughput (step 2)

Prompts of 26 to 34 tokens (ragged) from `long_context.txt`, 256 new tokens, greedy. Decode time only
(prefill and merge are separate columns). Peak = `mx.get_peak_memory()` of the process (model alone: 59.0 GB).

| Batch | Agg tok/s (patched) | Agg tok/s (no patches) | Per-seq tok/s | ms/step | Peak GB | Prefill+merge s |
|---|---|---|---|---|---|---|
| 1 | 47.6 | 45.3 | 47.6 | 21.0 | 59.1 | 0.8 |
| 8 | 216.9 | 200.9 | 27.1 | 36.9 | 59.8 | 0.5 |
| 32 | 454.8 | 404.5 | 14.2 | 70.4 | 62.1 | 2.3 |
| 64 | 583.3 | 534.7 | 9.1 | 109.7 | 65.1 | 4.3 |
| 128 | 875.0 | 821.1 | 6.8 | 146.3 | 71.2 | 9.0 |
| 256 | 1,151.7 | 1,067.1 | 4.5 | 222.3 | 83.4 | 17.7 |
| 384 | 1,248.9 | - | 3.3 | 307.5 | 95.6 | 32.7 |

Stock mlx_vlm (batch-invariant decode on): batch 32 = 152 ms/step (210 tok/s); batch 128 = ~1.6 s/step (~80 tok/s).
Batch 512 was not run: at batch 384 the system swap grew by 2 GB (other processes hold memory).

## Where the time goes (batch 256, patched)

Per-module time with an eval barrier after each module (`batch/profile_step.py`; barriers add overhead, so use the
shares, not the sum): GDN mixer 36%, MoE block 31%, hyper-connection glue 16%, other 11%, QSA attention 5%, PLE 1%.

- MoE is weight-bandwidth bound and flat with batch (97 ms at 128, 98 ms at 256): all 256 experts are read each
  step once batch >= ~64 (34 GB of expert weights per step).
- GDN grows with batch: the fp32 recurrent state is 2 MiB per sequence per layer (32 heads x 128 x 128 x 4 B), read
  and written each step. Measured kernel rate 448 GB/s (mx.fast) -> 75 ms per step at batch 256 for 30 layers.
- Marginal cost: +85 ms per +128 sequences (256 -> 384) = 0.66 ms per sequence per step. GDN state traffic is
  ~0.28 ms of it. With this cost, today's kernels saturate near ~1,500 tok/s (derived).

## Greedy match (step 1)

5 prompts, 32 greedy tokens. Reference: Splash (GGUF Q8_0) `/v1/completions`, temperature 0. Metric: tokens before
the first difference (Splash text re-tokenized with the model tokenizer).

| Compare | Prefix-match tokens | Rate | Prompts with all 32 equal |
|---|---|---|---|
| MLX batch 1 vs Splash | 105 / 160 | 66% | 2 / 5 (all 5 equal for the first 8 tokens) |
| MLX batch 128 vs Splash | 103 / 160 | 64% | 2 / 5 |
| MLX batch 128 vs MLX batch 1 | 130 / 160 | 81% | 3 / 5 |

The texts stay coherent after a difference (for example "mix two of them" vs "mix two of the three"). The
differences come from different quantization (MLX affine 8-bit vs GGUF Q8_0) and, for batch vs batch 1, from
non-batch-invariant kernels. The batch-invariant path is exact but ~11x slower at batch 128. An HF BF16 reference
was not run (open item).

## Weight edit (step 3)

`python batch/mlx_batch_decode.py edit --rank 4 --weight 1.0`. Matrices in layers 8-39: `linear_attn.out_proj`
(24 GDN layers), `self_attn.o_proj` (8 attention layers), `mlp.shared_expert.down_proj` (32),
`mlp.switch_mlp.down_proj` (32, all 256 experts): 96 matrices, 9.45 GB at 8-bit. Per matrix: dequantize to fp32,
`W <- W - w R^T (R W)` on the 2048-wide output (residual) axis with R = 4 orthonormal rows, requantize (8-bit, group 64).

| Measure | Value |
|---|---|
| Edit time, first | 2.56 s |
| Edit time, warm repeat | 1.19 s |
| Undo (swap back the kept 8-bit arrays) | 0.0003 s |
| Extra memory for the undo copy | 9.45 GB |
| max abs logit diff, edited vs base | 1.70 (edit changes the forward pass) |
| max abs logit diff, restored vs base | 0.0 (exact undo) |
| Peak memory | 73.8 GB |

Not measured: requantization noise alone (w = 0).

## Blockers

1. Target gap: 1,249 tok/s measured vs 2,000 target. Kernel work is needed (below).
2. mlx_vlm Qwen4 decode is batch-invariant by default; the fast path loses exact batch-1 equality (81% prefix match).
   An eval loop that needs reproducible greedy output per prompt must accept this or keep batch fixed.
3. Prefill is per row (17.7 s for 256 prompts of ~30 tokens). Fine for a 256-token eval; slow for long prompts.
   Batched prefill is blocked by the same batch-shape-sensitive code; the model itself loops rows in batched prefill.
4. Memory: batch 384 peaks at 95.6 GB. Batch 512 with fp32 GDN state (~30 GB of state) does not fit next to the
   other processes on this Mac without swap.

## Next steps (derived, not measured)

1. bf16 GDN recurrent state (custom Metal kernel, fp32 math, bf16 store): halves GDN traffic. Batch 256:
   ~75 -> ~37 ms per step -> ~1,250 -> ~1,400 tok/s; also makes batch 512 fit (~15 GB of state).
2. Fuse the per-layer glue for decode shapes (hyper-connection, norms, gates; `mx.compile` per decoder layer or one
   Metal kernel). Glue plus "other" is ~27% of a batch-256 step.
3. With 1 and 2 at batch 512: ~MoE 98 ms + GDN 75 ms + glue ~40 ms = ~215 ms -> ~2,400 tok/s. This is the
   only path to >= 2,000 tok/s found here.
4. Before kernel work: test Splash itself at 32 to 64 slots. Splash is faster than this engine at batch 8
   (386 vs 217 tok/s) because of fused kernels; it may scale further than 8 slots. Needs the Splash owner.
5. Continuous batching: mlx_vlm `BatchGenerator` has insert/remove and cache `filter`/`extend`; wire it with the
   flag from step 4 of the Engine list for a server.
6. Run an HF BF16 greedy reference to tell which 8-bit side (MLX or GGUF) differs from BF16.

## Files

- `batch/mlx_batch_decode.py`: engine; modes `match`, `bench`, `edit`.
- `batch/fast_patches.py`: mx.fast GDN decode, joined PLE table.
- `batch/profile_step.py`: per-module time of one decode step.
- `batch/gdn_decode_bench.py`: GDN decode kernel at large batch.
- `results/ern649/`: `bench-fast.json`, `bench-patched.json`, `match-mlx.json`, `match-splash.json`,
  `match-summary.json`, `edit.json`, logs.
