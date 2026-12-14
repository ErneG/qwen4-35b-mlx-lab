# ERN-655 prefill report

The 19,900 tok/s target was reached with lossy prompt selection. Native stock Splash used 768 of 4,295 rows and reached 24,159 effective tok/s. The repeat reached 24,071.

Cold Splash 1.7.8 baseline was 3,974 tok/s. Six fresh variants remeasured at 3,194 tok/s. Each new speed result used five samples and stock controls on both sides.

| Idea | Work estimate | Measured result |
|---|---|---|
| Old prompt top 4 / top 2 | Save 1.01 / 1.51 GFLOP per old row | 2,621 / 2,605 tok/s. Top-64 KL 1.503 / 2.882. |
| Skip 10 / 20 Gated DeltaNet layers | Save about 1.48 / 2.95 GFLOP per old row | 2,781 / 3,773 tok/s. KL 2.455 / 4.674. |
| MLX span cuts | Run 17.9% of rows at 768 and 3.4% at 144 | 13,633 / 22,370 / 22,511 / 28,262 effective tok/s at 768 / 384 / 192 / 144 rows. Tiled attention at 192 rows gave 26,157. |
| Score spans with embeddings or shallow hidden states | Add less than 2 GFLOP for embeddings. Four shallow layers retain about 26% of stock compute. | 18,423 tok/s at 384 rows with embedding scores. 7,690 at 768 rows with shallow layers. KL 0.843 / 0.272. |
| Recent keys / one learned search per tile | Up to 544 / 800 keys per query | 3,261 / 2,940 tok/s at 4K. On 8,569 tokens, 3,047 / 3,123 tok/s with KL 0.0073 / 0.0052. |
| Native Splash W8A8, all rows | About 1.2× if expert time halves | 4,922 tok/s against 4,048 / 4,002 stock. KL 0.224. |
| Native Splash at 768 rows | 156 ms if time scales with rows at the full W8A8 rate | Stock 24,159 effective tok/s, KL 0.470. W8A8 24,118 tok/s, KL 1.013. |
| Metal neural accelerator | Full model needs about 120 TOPS | INT8 24.6 TOPS. FP8 38.0 TFLOPS by wall time. Neither beat both controls. |
| Neural Engine and CPU matrix overlap | The shared expert uses about 5% of compute | Neural Engine 1.872 ms with overlapping ranges. CPU SME 13.143 ms against 3.335 / 2.441 ms for two GPU projections. |

Peak was 28,262 effective input tok/s with 144 rows at 948 model rows/s. KL was 6.115 on the benchmark prompt. The 768-row native cut ran 4,332 model rows/s, matched the first token and put Intel SYCL GPUs in the Metal list in its five-point summary. The full-prompt run remains 14,978 tok/s below the target.

With thinking on, the MLX 384- and 768-row cuts and the learned attention case found all three planted checksums. The two cuts described truncated input in their summaries. The 144-row cut found two checksums and gave no final summary in 384 generated tokens. Mean top-64 KL on 20 long Alpaca prompts was 0.0056 at 768 rows, 0.0094 at 384 and 0.0161 at 144. All 100 short Alpaca prompts fit within 144 rows.

## Handoff

- Done. The speed runs, 100-prompt short KL, 20-prompt long KL, thinking-on answers and accelerator probes are in the ledger.
- Files. See `speed/a/PLAN.md`, `speed/a/configs/best-config.json`, `speed/a/answer-checks.jsonl`, `speed/a/native-answer-checks.jsonl` and `speed-ledger.jsonl`.
- Open. The lossless gate remains open. The plan describes selector recovery with paired stock logits and a full-prompt fallback when coverage is low.
