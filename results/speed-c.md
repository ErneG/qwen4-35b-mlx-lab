# Lane C batched decode

Peak decode reached 2,184 tok/s at batch 512, 1.75× the earlier 1,249 tok/s. The gap to 3,750 was 1,566 tok/s. The peak used a lossy model.

The earlier batch-256 profile with evaluation barriers gave 36% gated delta work, 31% experts, 16% hyper-connections, 5% sparse attention, 1% embeddings and 11% other work. The previous mapped run gave 623 tok/s at batch 384.

| Change | Estimate | Result |
|---|---|---|
| Four routes per token | Save up to 40 ms of compute | 699 tok/s between controls of 560 and 1,057. KL 0.506. Drop. |
| Mask to 64 experts | Save 57 ms of weight reads | Static mask gave 530 tok/s with swap growth. KL 1.289. A new pool each step gave 792 versus 1,087 and 1,163. KL 0.860. Drop both. |
| Reuse routed output on the next token | At most 1.18× | 1,031 tok/s between 808 and 1,108. KL 2.421. Drop. |
| Store gated delta state in int8 | Cut traffic from 120 to 31 MiB per output token | One layer fell from 3.12 to 1.05 ms at batch 384. Full experts with joined embeddings reached 1,754 tok/s at batch 512. |
| Pack 64 experts and use four routes | Save 57 ms of weight reads | Saved 58 ms per step. Reached 2,184 tok/s versus 1,746 and 1,754. Peak memory fell from 68.1 to 44.5 GiB. |
| Fit a scale per channel | Recover amplitude error at about 82,000 multiplies per token | Train error fell 57%. At batch 384, KL fell from 1.350 to 1.079. The fitted run gave 1,688 tok/s. |
| Shared INT8 tensor tile | Use 24 of 64 rows per tile | 1.17 TOPS padded and 0.44 TOPS useful for the larger expert projection. Drop single-expert dispatch. |
| Native two-token speculation | Needs 40% acceptance if the round costs 1.4× | The head agreed on 75.8%. Verification took 197 ms and gave 283 tok/s versus 472 to 485. Drop. |
| Refill from prior review order | At least 16,384 steps at width 256 | The scaled live replay took 107.4 s versus 132.7 s over five paired blocks and 650 requests. |
| Shorter thinking | A 40% cut in the longest 65 would save 15.6% of trace tokens | Concise prompt cut 16.3%. Caps at 128 and 384 cut 10.1% and 0%. All kept 10 of 10 math answers. The judge marked two of eight benign pairs equivalent for each change. |

KL measures logit distribution change from stock. At batch 512, full experts with int8 state gave 0.02727 nats and three exact prefixes out of 100. Compact experts gave 1.34888 and zero matches. The lossless gate requires KL below 0.001 and at least 95 exact 128-token prefixes.
The compact and fitted models solved zero of ten math tasks. They returned 14 and 18 empty answers out of 18 at a 1,024-token limit. The full-expert int8 path solved all ten.
The earlier Splash review took 59.5 minutes. The full-length refill model gives 40.1 to 40.5 minutes with a prefill and context allowance. Long-cache copies and a full review run remain open.

Next. Distill compact experts on full stock traces and check answer length before another speed run. Reduce cache commit work for speculative passes.
Files. See [experiment log](../speed/c/PLAN.md), [limits](../speed/c/THEORY.md), [review summary](speed-c-review-summary.json) and [ledger](speed-ledger.jsonl).
