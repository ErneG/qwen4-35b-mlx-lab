# Qwen4-35B-A3B prefill: ranked changes (ERN-636)

Date: 2026-12-09. Basis: `results/prefill-roofline.md` (ceilings, kernel rates, splits). Raw JSON: `results/prefill/`.
"Measured" = run on this Mac on a quiet GPU. "Derived" = arithmetic from measured parts; check it in a slot.

## Answer

- A 100x prefill gain from kernels alone is not possible. Splash cold prefill (3,974 tok/s) is at 89% of the
  practical ceiling of today's MLX kernels (~4,450 tok/s). The best kernel work (W8A8 int8 plus a faster GDN core)
  reaches ~11,000 tok/s: 2.8x for serving, 8.8x in-process.
- 100x is reachable only through avoided work: a prefix and state cache hit. Splash already has one.
  Measured: 4,295-token prompt, 1.081 s cold, 0.022 s on a hit = **49x**. Derived: a hit stays ~22 ms, so prompts
  of ~9k tokens or more give >= 100x. This needs the slot sweep below to confirm.
- In-process (heretic on qwen4_loader), exact work avoidance gives ~4.2x on prefill tokens, and an MLX engine gives
  ~3.5x more: ~15x in total (derived). But a heretic trial is decode-bound: prefill is ~8% of a trial
  (derived: 12.2k prefill tokens at 1,245 tok/s = ~10 s, against 10,000 decode tokens at the 86 tok/s noted in
  `heretic/config.toml` = ~116 s). Infinite prefill speed gives at most ~1.09x per trial.

## Serving (Splash 1.7.8, GGUF Q8_0)

| # | Change | Gain | Evidence | Effort | Risk |
|---|---|---|---|---|---|
| S1 | Prefix and state cache hit (built in, on by default) | 49x at 4.3k tokens; >= 100x at >= ~9k tokens | measured 49x; 100x derived | none | low |
| S2 | Raise the hit rate: clients keep the prompt start byte-stable (system prompt and tools first, volatile text such as dates last); `--persistent-cache` so hits survive restarts | turns cold requests into S1 hits; workload-dependent | derived | low (client + flag) | low |
| S3 | `--cache-history-spacing 1024` (default 4K): an edited or regenerated turn recomputes from a checkpoint at most 1k tokens back instead of 4k | worst-case recompute 1.0 s -> 0.26 s (up to 4x on edit/regenerate) | derived from 3,974 tok/s | flag | low: more SSD writes |
| S4 | `--cached-states exact` | no speed gain; makes a restored GDN state exact (int8 by default) | Splash help text | flag | memory, SSD |
| S5 | Faster kernels inside Splash (fused glue, faster GDN core) | <= 1.1x | Splash at 89% of the practical ceiling | very high (upstream Splash, Apache-2.0) | medium |
| S6 | W8A8 int8 GEMMs with fused activation quantization | up to 2.2x to 2.8x | int8 GEMM measured 95 to 105 TOPS vs bf16 50 to 62; eager glue drops it to 10 to 23 TOPS | very high: new Metal kernels; MLX has no int8 matmul | high: activation outliers need SmoothQuant-style scaling and an eval |
| S7 | Neural Engine share (`--disable-ane` vs default) | likely none: Splash uses the ANE for dense models only | Splash help text | slot test only | low |
| - | Lower-bit weights (q4, mxfp4, nvfp4) for prefill | none (1.0x to 1.2x on experts) | measured: MLX dequantizes to bf16 | - | - |

## In-process (heretic, `heretic/qwen4_loader.py`, torch MPS; loader not edited)

Per trial today: KL set 100 prompts (prefill only, `max_new_tokens=1`) + refusal set 100 prompts (100 new tokens).
`prefill/prompt_stats.py`: 46 tokens per prompt on average; the first **27 tokens are the same in every prompt**
(two system turns + user tag) = 58% of all prompt tokens; padding adds 32% (12,200 padded vs 9,219 real tokens).

| # | Change | Gain on prefill | Evidence | Effort | Risk |
|---|---|---|---|---|---|
| I1 | Length bucketing: sort prompts by length before batching (in `run_heretic.py`) | 1.32x | derived from token counts | low | low; check with `test_batch_invariance.py` |
| I2 | Shared prefix once per batch: prefill the 27-token prefix at batch 1, copy KV + conv + GDN state + QSA index keys to all rows, prefill only the suffix | 1.79x alone; 3.1x with I1 | derived (12.2k -> 3.9k tokens) | medium: Qwen4 cache has 4 state kinds; left padding must move into the suffix | medium: mask and position handling |
| I3 | Cross-trial cache below the edit: ARA edits only layers `start_layer_index` (uniform 0..20) and up, so the residual stream entering that layer is the same in every trial; cache it per prompt (~150 MB per layer boundary) | 1.33x average, exact | derived from `heretic/modifiers/ara.py` | medium (hook the decoder loop) | low: exact |
| I4 | Prefill engine in MLX (mlx_vlm qwen4_exp + `mlx_fast_gdn` + `mlx_qsa_fastpath` + fused glue) | measured 1.55x stock (1,932 vs 1,245 tok/s); ~3.5x projected with the patches | measured stock; QSA fast path measured 2.27x per attention layer; rest derived | high: heretic needs torch hooks and PEFT LoRA; MLX side must apply the LoRA delta and capture hidden states | medium: rel L2 ~3e-3 per layer vs torch |
| I5 | Hybrid: MLX `gather_qmm` experts + MLX GDN core inside the torch path | 1.15x | measured (1,437 vs 1,245); copies through CPU eat the gain | done as prototype | low |
| I6 | Grouped int8 expert GEMM as a torch Metal kernel (`torch.mps.compile_shader`), no copies | ~1.7x (experts 32.8 -> ~5.7 ms per layer at 3,200 tokens) | derived from the MLX kernel rate | high | high: tensor-core access from compile_shader not checked |
| - | Not prefill, but the biggest per-trial lever: lower `max_response_length` (100) for the keyword scorer | up to ~2x per trial | derived | low | changes the score; owner decision |

Combined: I1 + I2 + I3 = ~4.2x (exact or near-exact); with I4 = ~15x. Ceiling for in-process prefill compute is
~11,000 tok/s (8.8x over today) even with W8A8.

## Prior art (prefix and state reuse for hybrid linear-attention models; GDN kernel)

Feature existence checked by `gh search code` on 2026-12-09. The approach column is a summary; the code was not
read in full.

| Project | Approach | Fit here | License | Activity |
|---|---|---|---|---|
| SGLang `MambaRadixCache` (python/sglang/srt) | radix tree over tokens; stores recurrent-state snapshots at tree nodes next to KV pages; forks state on a hit | the reference design for I2 and S1; CUDA-first, not runnable here | Apache-2.0 | pushed 2026-12-09, 39.6k stars |
| llama.cpp `--ctx-checkpoints` (common/arg.cpp) | keeps a few full state checkpoints per slot for recurrent and SWA models; restores the nearest | same shape as Splash `--cache-history-spacing`; runs on Metal | MIT | pushed 2026-12-09, 138k stars |
| mlx-lm `LRUPromptCache` (mlx_lm/server.py, models/cache.py) | LRU of whole prompt caches incl. `ArraysCache` (GDN state); longest-prefix reuse | best fit for I2/I4 in MLX: same cache classes as mlx_vlm | MIT | pushed 2026-12-04, 7.9k stars |
| vLLM hybrid prefix caching (`mamba_cache_mode`) | block-aligned state checkpoints in the KV cache manager | same idea as SGLang; CUDA | Apache-2.0 | pushed 2026-12-09, 98.5k stars |
| flash-linear-attention `chunk_gated_delta_rule` | chunked WY-form GDN kernel (Triton) | design reference for a faster GDN core (2.2 ms -> <1 ms per layer target) | MIT | pushed 2026-12-09, 6.1k stars |

Pick: for serving, Splash already does what SGLang and llama.cpp do; tune it (S2, S3). For in-process, copy the
mlx-lm pattern (compute prefix cache once, broadcast) for I2, and use FLA as the design reference for a GDN kernel.

## Needs a slot (parent runs these; each needs the GPU free; no review job)

1. Splash cold / hit / edit curve, default flags. Terminal A: `cd ~/qwen4-35b-mlx-lab && ./serve-qwen4.sh`.
   Terminal B: `~/models/rt/venv-mlx/bin/python prefill/serve_prefill_sweep.py --url http://127.0.0.1:8300 --model Qwen/Qwen4-35B-A3B --sizes 512 2048 8192 32768 65536 --label splash-q8-default`
   Answers: is cold prefill flat to 64k (QSA claim)? Does hit TTFT stay ~22 ms (100x claim)?
2. Same sweep after restarting with `./serve-qwen4.sh --cache-history-spacing 1024 --cached-states exact`, `--label splash-q8-sp1k-exact`. Answers S3/S4.
3. Same sweep, sizes `8192 32768`, after restarting with `./serve-qwen4.sh --disable-ane`, `--label splash-q8-noane`. Answers S7.
4. Full-model MLX prefill, stock vs patched (Splash stopped; ~37 GB): `~/models/rt/venv-mlx/bin/python prefill/full_mlx_prefill.py --sizes 2048 8192 32768`. Untested: it needs the full model. Answers I4.
5. Heretic trial split, prefill vs decode: `cd ~/qwen4-35b-mlx-lab/heretic && ~/models/rt/venv-oathburn/bin/python profile_step.py --bs 64 --steps 100`. Answers the "prefill is ~8% of a trial" claim.
6. Optional, Splash kernel split: during a 32k cold request from step 1, `xctrace record --template 'Metal System Trace' --attach $(cat ~/models/rt/splash.pid) --time-limit 10s --output ~/models/logs/splash-prefill.trace`.
