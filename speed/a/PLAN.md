# ERN-655 prompt prefill experiments

## 2026-12-11. Estimates before implementation

The target is 19,900 tok/s on the original 4,295-token cold Splash prompt. At that rate
the whole request has 216 ms. Use the same input IDs and fresh MLX caches. Time selection,
forward passes, cache writes and the first logits. Record original tokens and model rows.
Bracket each set of five candidate samples with five stock samples. Use the local 8-bit
checkpoint and a shared mapped PLE table to reduce memory pressure on both sides.

| Experiment | Work estimate and expected limit |
|---|---|
| Old prompt experts, top 4 and top 2 | Removing 4 or 6 of 8 routes removes 1.01 or 1.51 GFLOP per row. The total drops from 6.03 to 5.03 or 4.52 GFLOP. At 105 TOPS the compute limits are 20.9k and 23.2k tok/s. The prior 486 ms expert split limits the MLX wall gain to about 1.14× and 1.23× if expert time scales with route count. |
| Old prompt depth, bypass 10 or 20 Gated DeltaNet layers | The recurrence and projections use 2.18 GFLOP across 30 Gated DeltaNet layers. Add about 0.075 GFLOP per skipped layer for its feed-forward and residual paths. Skipping 20 saves approximately 2.95 GFLOP per old row. Leave the last 64 rows and every full-attention layer stock. Estimate 1.6× to 1.9× faster in MLX. |
| Prompt span selection, 768 or 384 rows | Preserve the prompt ends. Select other spans from the original in order. At 768 and 384 rows the long forward has about 18% and 9% of the original rows. At the 2.19k MLX baseline, proportional work would give 12.2k and 24.5k effective tok/s. Expert weight traffic and dispatch can hold the 384 case below 19.9k. |
| Hidden-state row selection after four layers | Run four of 40 layers on all rows, then send 768 rows through the other 36. Approximate compute is 26% of stock, or a 3.85× ceiling. Preserve the first attention cache, original rotary positions and the final rows. |
| Recent-key attention | Replace the 2,048-key learned search with 512 recent keys and a small set of start keys. At 4K the attention core estimate falls by about 0.17 GFLOP per token. The work bound is 1.03×. The prior 648 ms QSA split leaves a larger wall gain if removing selection and sparse launches also removes 300 ms. Run a longer input to expose the context cost. |
| GPU neural accelerators | Need over 120 TOPS for the unchanged graph, or over 100 TOPS plus a 17% work cut. Check the existing Metal kernel at the 2,048 × 2,048 × 12,288 mixer projection. Feed identical operations to the stock and native paths. |
| ANE and SME overlap | One shared FFN is about 5% of the model's work. Perfect overlap saves up to 5% of compute time. A 2,048 × 2,048 × 512 leg is 4.29 GFLOP. To hide it under a 2.1 ms dense GPU projection, the offload path needs over 2.04 TFLOPS including transfers. Use one CPU BLAS thread. Check the actual Core ML device and time the join. |

Report stock top-64 KL with one bucket for the rest of the probability. Measure 100
thinking-on harmless Alpaca prompts. Use long retrieval and a document summary to
check prompt changes that leave short prompts intact. Run the full 100 × 128 greedy
gate for any lossless claim. A lossy path needs a recovery plan if it gives a large gain.

## Prior evidence

- Splash cold was 3,974 tok/s for the original baseline. The previous lane measured
  3,194 tok/s over six cold variants and 3,981 / 4,068 / 4,099 tok/s in its activation
  control / candidate / control. The activation flag failed to beat both controls.
- Mapped PLE stock measured 2,189 tok/s. Tiled QSA on the same selected keys measured
  2,637 tok/s and changed the final distribution by 0.0125 full-vocabulary KL on one
  prompt. Chunked Gated DeltaNet changed the first token and gave KL 0.158.
- The prior device-tensor Metal probe timed out. The 128³ FP16 register test passed
  its output check. The previous native Splash and dense Metal comparison jobs did
  not leave measurements in the ledger.
- Rebuild the previous Splash patch with upstream commit
  `5c70870d77156074615081e173eecc09db3fee31` and `build_splash_w8a8.sh`. The two
  patches are `../common/splash-w8a8-experts.patch` and `splash-prefill-bench.patch`.
- Raw prior measurements stay in `../../results/speed-ledger.jsonl`.

## Follow-up estimates

- At 192 retained rows the projection work is 4.5% of stock. At 144 retained
  rows it is 3.4%. Test both to see how quickly the route count and weight
  reads set a wall-time floor. The budget for each candidate is 216 ms.
- A 192-row request fits below the learned attention budget. In that case
  tiled causal attention sees the same keys as learned attention. Estimated
  attention operator time falls from the fixed 2,048-key launch cost to the
  causal cost for 192 keys. Check the logits because the reduction order changes.
- On the longer document the recent-key variant still reads at most 544 keys
  per query. Stock attention reads at most 2,051. Expect about a quarter of the
  key operations in late chunks. Projections and the rest of the model stay in
  the measured wall time.
- For a 512-wide shared projection, native SME uses four outer-product tiles
  and one CPU thread. Native ANE uses the same FP16 work on shared buffers.
  Compare each path with two GPU projections in one command buffer. The test
  preloads inputs, so its overlap is an upper bound on the model gain.
- Test Qwen embedding similarity to the two prompt ends as a recovery method
  for the 384-row cut. It adds about 17 MB of activation reads and fewer than
  2 GFLOP of work for up to 96 query vectors. The first 384-row median leaves
  24 ms inside the target time for scoring and synchronization.
- Finish the prior native Splash W8A8 patch comparison. Routed experts account
  for one third of the 4K FLOPs. If INT8 halves that time and the other work
  takes the same time, the whole graph would run about 1.2× faster. Record the
  kernel dispatch and test whether the small per-expert batches reach that rate.
- Test one learned search per 256-query tile, with up to 256 global keys and
  512 recent keys. The first query in each tile selects from the old prefix.
  At most 800 keys serve a query, 39% of the stock 2,048-key budget. The
  indexer makes 1/256 as many queries. It still needs every index key.
- Test the 768-row selector with native Splash W8A8. The 4,295-row W8A8
  run took 873 ms. At 768 rows, proportional compute takes 156 ms. The
  candidate can spend 60 ms on smaller batches, dispatch and row selection
  within the 216 ms target. Check logits against stock at both 768 and 4,295 rows.

## First speed results

- Dropping six of eight routes measured 2,605 tok/s. The two stock medians
  were 2,374 and 2,453. Top-64 KL was 2.8825. Four routes measured 2,621 tok/s
  with KL 1.5029. The 4-route samples overlap the first stock control.
- Skipping 10 and 20 recurrent layers gave 2,781 and 3,773 tok/s. Their
  top-64 KL was 2.4555 and 4.6738. Both changed the first token.
- The 768-row and 384-row cuts gave 13,633 and 22,370 effective tok/s.
  Their KL was 1.1532 and 1.3682. Only the 768-row cut matched the first token.
- Recent-key attention gave 3,261 tok/s against 2,474 and 2,321 tok/s.
  Top-64 KL was 0.4969. The first token matched.
- The same recent-key variant gave 3,047 tok/s on 8,569 tokens. Stock was
  2,265 and 2,207 tok/s. All rows ran. The first token matched and top-64 KL
  was 0.0073.
- ANE overlap was 1.872 ms for two projections. The GPU-only controls were
  2.211 and 1.984 ms. The ranges overlap. This was an isolated test with
  prepacked inputs.
- The first SME run stopped on `cntd` before entering streaming mode. The
  generic Armv9 target emitted the instruction. The Apple M5 target removes
  it. The corrected target ran both checked projections. GPU plus SME took
  13.143 ms against the two GPU-only controls of 3.335 and 2.441 ms. Kill this
  single-thread FP32 offload path.
- At 2,048 × 2,048 × 12,288, Metal tensor register paths measured 23.4 TFLOPS
  for FP16, 22.4 TFLOPS for BF16, 24.6 TOPS for INT8, and 38.0 TFLOPS for FP8
  by wall time. FP8 reached 42.1 TFLOPS by GPU time. Each path passed 25 scalar
  output checks. None beat both controls. Torch INT8 reached 76.5 TOPS in the
  faster control. BF16 controls around FP8 were 49.1 and 42.1 TFLOPS.
- Keeping all rows for the first four layers and 768 rows for the rest
  measured 7,690 effective tok/s and KL 0.2717. The shallow cache kept its full
  length. Both stock medians were below 2,200 tok/s.
- Scoring 384 rows with Qwen embeddings measured 18,423 effective tok/s and
  KL 0.8432. This was below the speed target. The simpler 384-row cut gave
  KL 1.3682 in its bracket.
- Cutting to 192 and 144 rows measured 22,511 and 28,262 effective tok/s.
  Their KL was 3.2169 and 6.1147. The 192-row samples covered a wide range.
- Tiled causal attention after the 192-row cut measured 26,157 effective
  tok/s. Its top-64 KL was 3.3373 against full stock in that bracket.
- Tile-level learned key selection measured 2,940 tok/s against 2,363 and
  2,285 stock at 4K. Its top-64 KL was 0.2553. It retained every row and
  changed the first token.
- On 8,569 tokens, tile-level selection gave 3,123 tok/s against 2,381 and
  2,402 stock. Top-64 KL was 0.0052 and the first token matched.
- The native Splash patch measured 4,922 tok/s against 4,048 and 4,002
  stock. All 4,295 rows ran. The routed Q8_0 INT8 kernel dispatched. The first
  token matched and top-64 KL was 0.2241. GPU time alone gave 4,965 tok/s.
- Native stock Splash with 768 retained rows reached 24,159 and 24,071
  effective tok/s with five samples each. Its top-64 KL against the full
  prompt was 0.4697 and its first token matched. W8A8 gave 24,118 tok/s and
  KL 1.0128 against full stock. The native expert kernel ran. It changed
  the first token and gave no measurable speed gain at 768 rows.

## Quality status

The first 100 thinking-on Alpaca prompts exercised the route, depth and recent-key
changes. Mean top-64 KL was 0.0782 at top 4 and 0.1773 at top 2. It was 0.1922 and
0.7758 for 10 and 20 skipped layers. Recent-key attention gave 0.00163. All 100
prompts fit below the 384- and 768-row budgets. Their zero KL records the unchanged
short path. Run separate long prompts to measure the cut itself.

The thinking-on answer panel used the source document, three planted checksums
and one arithmetic question. Stock recovered all three checksums. The lexical
768-, 384- and 192-row cuts all recovered them. The 768- and 384-row summaries
reported garbled or truncated text. The 144-row cut found two checksums and
did not close thinking within 384 summary tokens. The hidden-state 768-row
candidate found one checksum. Recent-key attention and top-4 routes each
found three. Top-2 found one. The 20-layer cut found zero. See
`answer-checks.jsonl` for the text and the token limits.

On 20 long Alpaca prompts, every clipped case cut rows. Mean top-64 KL was
0.00561 at 768 rows, 0.00944 at 384 rows and 0.01614 at 144 rows. It was
0.01649 with the Qwen embedding score and 0.00408 with hidden-state selection.
Recent-key attention gave 0.00228 and tile-level learned attention gave
0.00196. All cases matched the first token on all 20 prompts.

The supplemental 100 Alpaca prompts all fit within 144 rows. Span selection
stayed inactive on them. Mean KL was 0.00163 for both the 192-row tiled
attention case and the tile-level learned attention case. The learned
attention case found all three checksums with thinking on.

Native stock Splash produced five summary points with 768 rows and thinking
on. It omitted the library description and assigned Intel's GPU list to
Metal. The source lists those GPUs under SYCL. Native W8A8 also produced
five points. It kept the library description in this sample. The tested
summaries are in `native-answer-checks.jsonl`.

## Recovery plan for prompt cuts

Freeze the 8-bit model. Collect teacher logits and answer spans on long
thinking-on prompts. Use prompts with answers in the middle as well as near
the ends. Train a small span scorer on frozen Qwen embeddings. Mark spans that
hold the answer or that stock attention selects across layers. Then freeze
the selector. Train a rank-8 adapter on the recurrent output projections
and shared expert outputs. Use the paired last prompt token and the same
stock continuation for top-64 KL. Reuse the training loop in
`heretic/lora_kl.py`.

Keep the source document for a retry. Learn a coverage threshold from held-out
documents. Use the full prompt if the scorer falls below that threshold. Check
the fast cases and retries together on cold time to first token, long-prompt
retrieval, summaries and the stock short-prompt panel. Recheck all three
document depths after any change to the row budget.

## Rebuild the overlap test

Use the Splash 5c70870 runtime headers and stock static library. Compile
`../common/sme_matmul.c` with `xcrun clang -O3 -mcpu=apple-m5`. Compile
`overlap_probe.mm` with Objective-C ARC and C++20. Link the object files and
the Splash library with Foundation, Metal, MetalPerformanceShaders, IOSurface
and IOKit. Pass the binary and the stock Metal library to `overlap_measure.py`.
Run it under the GPU lock.
