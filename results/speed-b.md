# ERN-656 single-stream decode

Top-6 reached **330.77 tok/s** at 5.99 tokens per cycle. It was 569.23 tok/s short of 900. Top-6 is lossy.

The prior Splash control reached 296.6 tok/s at 6.10 tokens per cycle. The two native controls reached 304.35 and 302.16 tok/s at 6.10 tokens per cycle. Each used the same 20 thinking-on prompts. The patched stock run matched all 100 prior stock sequences for the first 128 tokens. Its KL divergence was zero at 800 positions.

The memory test measured 474.5 GB/s. The eight-row trace accounts for 6.68 GB of distinct target weights per cycle. If those weights come from memory, 900 tok/s needs 12.7 accepted tokens per cycle before draft and cache reads. Top-6 needs a 6.65 ms cycle at its measured acceptance. Its measured cycle took 17.82 ms.

| Idea | First-principles limit or estimate | Measured result and decision |
| --- | --- | --- |
| Early exit as a draft | Layer 32 saves about 0.6 GB. Layer 24 saves about 1.2 GB. | Held-out replay reached 1.37 and 1.02 tokens per cycle. Drop both exits. |
| Native multi-token prediction | The full 8-bit head and one draft row read about 0.625 GB. | Four rows reached 82.04 tok/s and 3.52 tokens per cycle in MLX. All six 96-token sequences matched. A 1,195-token draft head gave 54.50 tok/s and 1.81 tokens per cycle for two rows. The full head gave 54.33 and 1.94. |
| Trained parallel head | A 128-rank head that matches 90% at each position could emit about six tokens per cycle. | The fitted head reached 1.33 tokens per cycle on 12 held-out prompts. Drop it. |
| DFlash2 selector and 16-row block | One more accepted token gives up to 16% at the same cycle time. | Mean held-out acceptance moved from 2.80 to 2.82. The top-16 oracle reached 4.93. Fitted live speed was 12.04 tok/s. The 16-row controls reached 9.79 and 12.30. The 8-row controls reached 37.68 and 41.87. Drop the longer block and fit. |
| Expert Huffman coding | A 20% expert-byte cut could give up to 1.18x at a 75% expert share. | Exact coding saved 3.1% of the bytes. Its fused dot product took 2.115 ms against 1.002 and 0.551 ms. Drop it. |
| Expert prefetch | It needs enough correct predictions and spare bandwidth to hide the extra reads. | Plain lookahead recalled 71.0%. The 32-expert verifier forecast recalled 64.9%. Of its predictions, 38.1% were unused. The traffic bound gives at most 1.15x. Drop this forecast for the 3x target. |

| Lossy change | Estimate | Measured result on the stock prefixes and answer set |
| --- | --- | --- |
| Top-6 routes | Up to 1.23x from weight reads at a 75% expert share. | 330.77 tok/s and 5.99 tokens per cycle. KL 0.104362 nats. 0/100 exact sequences. 11/16 answers right, the same answers as stock. |
| Top-4 routes | Up to 1.60x at a 75% expert share. | 328.05 tok/s and 5.42 tokens per cycle. KL 0.361853. 0/100 exact. 10/16 right. Drop it. |
| Top-6 with fitted scales | Replace 40 KiB of output scales in the existing table. | 330.18 tok/s and 5.95 tokens per cycle. KL 0.065838. 0/100 exact. 10/16 right. Drop the fit on answer accuracy. |

Files. `speed/b/PLAN.md`, `speed/b/THEORY.md`, `speed/b/decode-profile.patch`, `speed/b/runs/` and `results/speed-ledger.jsonl`.
Open. A longer draft must raise acceptance and preserve expert reuse. Prefetch overlap came from route replay. Live prefetch throughput remains open.
