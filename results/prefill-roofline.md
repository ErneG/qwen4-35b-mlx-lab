# Qwen4-35B-A3B prefill roofline (ERN-636)

Date: 2026-12-09. Machine: Apple M5 Max (40-core GPU), 128 GiB. MLX 0.32.5, mlx_vlm 0.8.4, torch 2.15.
Code: `tools/local-llm/prefill/`. Raw JSON: `results/prefill/`.
Noise: all numbers in this file come from runs with `pgrep -f review.py` empty, unless marked.
The first child's JSON files (`layer-profile-b50x64.json`, `mlx-layer-bench.json`, `mlx-fast-gdn.json`,
`proto-*.json`) were taken while other GPU jobs ran. Reruns on a quiet GPU were 1.5x to 2.5x faster.
Use the `*-rerun.json` files and the numbers below.

## Answer

- Work per prompt token: **6.0 GFLOP** (flat in context, because QSA caps each query at 2048 keys).
- Practical ceiling with today's MLX kernels, glue fully fused: **about 4,500 tok/s**.
- Hard ceiling at the bf16 tensor peak (50 to 60 TFLOPS measured): **about 5,900 to 8,300 tok/s**.
- Ceiling with an int8 x int8 (W8A8) path at the measured 95 to 105 TOPS: **about 9,000 to 11,000 tok/s**.
- Splash today: **3,974 tok/s** cold at 4,295 tokens = 24 TFLOPS effective = 89% of the practical ceiling.
- In-process torch path today: **1,245 tok/s** (40 layers only, batch 50 x 64, quiet GPU).
- So faster kernels give 1.1x (today's kernels) to 2.8x (W8A8) for serving, and 3.6x to 9x in-process. A 100x gain needs avoided work
  (prefix and state reuse). See `prefill-rnd.md`.

## 1. Work per prompt token (`prefill/flops_model.py`, from config.json)

Prefill skips the lm_head (only the last token needs logits). Values at context 4096.

| Component | GFLOP/token | Share |
|---|---:|---:|
| GatedDeltaNet (GDN) projections, 30 layers | 2.02 | 33.5% |
| Routed experts, top-8 of 256, 40 layers | 2.01 | 33.4% |
| Hyper-connections (hc=4, low rank 256), 2 per layer | 0.69 | 11.4% |
| Attention projections + QSA indexer projection, 10 layers | 0.57 | 9.5% |
| Shared expert + router | 0.29 | 4.9% |
| Attention core (QSA, budget 2048 keys) | 0.25 | 4.2% |
| GDN core (chunked delta rule) | 0.16 | 2.6% |
| PLE + indexer scores | 0.04 | 0.7% |
| **Total** | **6.03** | |

At context 32768 the total is 6.14 GFLOP/token. Weights per forward pass: 36.7 GB at Q8_0. At a 2048-token
chunk all 256 experts are touched, and 36.7 GB / 450 GB/s = 82 ms per chunk, against about 250 ms of compute.
So prefill is compute-bound at chunk >= ~512, not bandwidth-bound.

## 2. Measured kernel throughput (quiet GPU)

`prefill/roofline_bench.py`, `prefill/kernel_extras.py`, `prefill/int8_w8a8.py`.

| Kernel, shape | Result |
|---|---:|
| torch MPS bf16 GEMM 2048x2048x12288 | 62.0 TFLOPS |
| MLX bf16 GEMM 8192^3 | 50.2 TFLOPS |
| MLX q8 `quantized_matmul` 2048x2048x12288 (GDN in_proj shape) | 51.5 TFLOPS |
| MLX q8 `quantized_matmul` 2048x2048x1024 (small N) | 29.5 TFLOPS |
| MLX q4, mxfp8, mxfp4, nvfp4 at the same shapes | 45 to 48 / 27 to 29 TFLOPS (no gain over q8) |
| MLX routed experts, `gather_qmm` q8, 2048 tokens, gate_up + down | 3.66 ms = 28.2 TFLOPS |
| same, q4 / mxfp4 | 3.16 / 3.05 ms (1.2x) |
| MLX `mx.fast.gated_delta_update`, B1 x 2048 | 2.19 ms per layer (~5 TFLOPS, latency-bound) |
| MLX `mx.fast.gated_delta_update`, B32 x 64 | 1.06 ms per layer |
| MLX SDPA 16q/2kv hd256, 2048 queries, causal | 1.55 ms = 22 TFLOPS |
| torch MPS `_int_mm` int8 x int8, 2048x2048x12288 | 104.9 TOPS |
| torch MPS `_int_mm` int8 x int8, 2048x2048x1024 | 95.0 TOPS |
| same, with eager-torch per-token activation quantization + rescale | 10 to 23 TOPS (the unfused glue eats the gain) |
| MLX int8 x int8 matmul | not supported in MLX 0.32.5 |
| Memory: MLX sum 2 GiB / torch copy 2 GiB | 449 GB/s read / 374 GB/s read+write |

Findings:
- Lower-bit weights do not help prefill: MLX dequantizes to bf16 before the tensor cores, so q4 and fp4 run at q8 speed.
- int8 x int8 runs at 1.7x to 2x the bf16 rate on the M5 GPU. This is the only format lever, and it needs fused
  activation quantization (in the norm before the GEMM) and a fused int32 -> bf16 rescale.
- The GDN core runs at ~5 TFLOPS: 2.6% of the FLOPs, but about 14% of the practical chunk time.

## 3. Practical ceiling per 2048-token chunk (one sequence)

FLOPs from section 1, divided by the measured kernel rate at the real shape. Glue (norms, gates, reshapes) is
counted as memory traffic only (~10 passes over 2048 x 8192 bf16 per layer at 400 GB/s), that is, fully fused.

| Part | ms per chunk |
|---|---:|
| GDN projections (4.14 TFLOP at ~45 TFLOPS) | 92 |
| Routed experts (4.12 TFLOP at 28 TFLOPS) | 147 |
| Hyper-connections (1.40 TFLOP at ~28 TFLOPS) | 50 |
| Attention projections + indexer (1.17 TFLOP at ~35 TFLOPS) | 33 |
| Shared expert + router | 21 |
| Attention core, 10 x 1.55 ms | 16 |
| GDN core, 30 x 2.19 ms | 66 |
| Glue, memory-bound, 40 layers | 34 |
| **Total** | **~460 ms = ~4,450 tok/s** |

| Scenario | ms per chunk | tok/s |
|---|---:|---:|
| Practical, today's MLX kernels, glue fused | ~460 | ~4,450 |
| All GEMMs at 50 TFLOPS bf16 peak, GDN core as today | ~345 | ~5,900 |
| Pure FLOP bound at 50 TFLOPS | 247 | ~8,300 |
| W8A8 GEMMs at 100 TOPS, GDN core as today | ~231 | ~8,900 |
| W8A8 GEMMs at 100 TOPS, GDN core at 20 ms | ~185 | ~11,000 |

## 4. Where the time goes today

### 4a. Splash 1.7.8 (serving, GGUF Q8_0), from `results/splash-q8-dflash-verifyall.json`

| Prompt | TTFT | Prefill |
|---|---:|---:|
| 4,295 tokens, cold | 1.081 s | 3,974 tok/s (24 TFLOPS effective) |
| 4,295 tokens, prefix-cache hit (`results/splash-q8-dflash.json`, second run) | 0.022 s | 196,537 tok/s (49x) |
| 64 to 94 tokens | 0.034 to 0.081 s | 824 to 2,735 tok/s (fixed overhead, not FLOPs) |

Splash is closed to profiling here; its split needs a slot (see `prefill-rnd.md`, needs a slot).

### 4b. mlx_vlm 0.8.4 (MLX 8-bit), one layer, real weights (`mlx_layer_split.py`, `mlx_mixer_sub.py`, `mlx_layer_bench.py`)

40-layer stack, layers only: 1,932 tok/s at 50 x 64, 1,823 at 1 x 4096, 1,735 at 1 x 16384 (`mlx-layer-bench-rerun.json`).

| Part, 1 x 2048 tokens | GDN layer (ms) | Attention layer (ms) |
|---|---:|---:|
| Layer total | 19.8 | 29.5 |
| Mixer, stock | 13.4 (GDN, per-token kernel) | 20.9 (QSA) |
| Mixer, sum of its kernels | 7.2 (projections 3.7 + norm 0.8 + conv 0.5 + core 2.2 with `mx.fast`) | 5.2 (projections 2.4 + indexer 1.3 + SDPA 1.5) |
| Hyper-connections, both sides | 5.5 | 4.0 |
| MoE block (router 0.2, shared 0.4, routed 4.4 to 5.8) | 5.0 to 6.4 | 5.0 |

Waste found:
- QSA attention: 20.9 ms for 5.2 ms of kernels. When the context fits the 2048-key budget, sparse = dense causal.
  `prefill/mlx_qsa_fastpath.py` routes that case to dense SDPA: attention layer 34.6 -> 15.2 ms at 2048 tokens
  (2.27x), 9.3 -> 6.1 ms at 512 (1.52x). Parity rel L2 3.5e-3 (bf16 accumulation order). At 16k context the
  attention layer costs 344 ms vs 200 ms for a GDN layer, so the sparse path also needs a faster kernel past 2048 keys.
- GDN mixer: ~4 ms of unfused glue per layer (q/k l2norm, decay, casts) and 2.2 ms more from the stock per-token kernel.
- Hyper-connections: 5.5 ms per layer pair vs ~2.2 ms estimated when fused.

### 4c. In-process torch (qwen4_loader, int8 experts), one layer, real weights (`layer_profile.py`, quiet rerun)

`results/prefill/layer-profile-b50x64-rerun.json`, batch 50 x 64 = 3,200 tokens:

| Part | GDN layer (ms) | Attention layer (ms) | Stack share |
|---|---:|---:|---:|
| Layer total | 67.3 | 55.0 | |
| Routed experts (Python loop over 256 experts, dequantize + linear) | 32.8 | 32.6 | 51% |
| Mixer | 21.0 | 9.2 | 24.5% GDN + 3.6% attention |
| Hyper-connections | 8.8 | 8.7 | 13.7% |
| Residual math, shared expert, router | 5.0 | 4.4 | 7% |
| **40-layer stack** | | | **2,569 ms = 1,245 tok/s** |

Hybrid (MLX `gather_qmm` experts + MLX GDN core, copies through CPU): 1,437 tok/s (1.15x). The copies and two
allocators cost most of the kernel gain (hyper-connections went from 8.8 to 16.4 ms in the same run).
