# Cut time to a correct T3 result by 10×

Start with the nine long replies. They used 80% of the output tokens.
Keep the 8-bit model `expo40-ls30` as the reference for each test.
This study used recorded data and local tokenization on 14 December 2026.
It made no live inference requests.

## What takes time

The fourth server run in the updated model's log had 26 completed requests with tool definitions.
All used high effort. A server run can include several threads.
The median prompt had 21,243 tokens. The model reused 375,040 of 569,091 input tokens.
It generated 41,164 tokens at a median rate of 192 tokens per second.

| Output per request | Requests | Seconds to first token, sum | Estimated seconds generating, sum |
|---|---:|---:|---:|
| Under 600 tokens | 12 | 27.64 | 18.54 |
| 600 to 1,999 | 5 | 8.14 | 25.52 |
| 2,000 or more | 9 | 7.75 | 160.77 |

The log gives time to the first token of any kind. It can be a thinking token.
The generation estimate assumes a first batch of one token. The log omits that batch size.
The sum excludes tools, launch time and client work. It can count overlapping requests twice.
The log does not separate thinking, tool arguments and visible text.

## Targets

Use the measured time split to set a budget. A gain in one stage leaves the other stage unchanged.
Estimated seconds = 43.52 × fraction of first-token time left + 204.83 × fraction of output tokens left / generation speed multiplier.

| Scenario | First-token time left | Output left | Generation rate | Estimated seconds |
|---|---:|---:|---:|---:|
| Reference | 100% | 100% | 1× | 248.35 |
| Instant first token | 0% | 100% | 1× | 204.83 |
| First target | 20% | 50% | 1.5× | 76.98 |
| Stretch target | 10% | 20% | 2× | 24.84 |

These are projections. The stretch target needs shorter tool exchanges and answers as well as shorter thinking.
Measure end-to-end time separately. Count every retry and failed task.

## Tests in order

1. **Measure correct completions.** Replay the same tasks in isolated sessions.
   Include file lookup, small edits, test repair and multi-file changes. Use fixed repository states and executable checks.
   Record time to first useful tool call, first visible answer, and passing checks.
   Count thinking, answer and tool tokens separately. Record cache hits and calls per task.
   Use five paired runs with the reference before and after each change. Report median and 90th percentile.
   Reject a change that loses solved tasks, adds invalid calls or hides failures in a timeout.
2. **Control thinking.** Compare off for extraction, low for routine edits, high for debugging and xhigh for hard cases.
   Pick effort at thread start. In a long thread, keep effort fixed and vary the budget.
   Test 1,024, 2,048, 4,096 and uncapped. Leave space for the final answer.
   Splash 1.7.8 accepts an explicit Messages budget with enabled thinking. Adaptive thinking has no explicit cap.
   Check the actual request path before changing T3. Escalate after a failed check and include the retry cost.
3. **Reuse prompt work.** Compare token prefixes locally without storing prompt text.
   Check for tool schema changes and variable text before the common history.
   Nine requests stopped reuse at 8,160 tokens. This alone does not establish why.
   Only 16,224 of 194,051 uncached tokens matched beyond a saved state.
   Closer state checkpoints alone cannot recover the majority. Test 4K spacing against the current 8K minimum setting.
   Measure disk writes. Keep cache persistence off until a restart test justifies storing prompts.
4. **Improve generation.** The server checks groups of draft tokens with the full model.
   The median was 3.7 emitted tokens per cycle. At about 19 ms per cycle, six would give about 315 tokens per second.
   Train only the draft model on local benign code edits and tool syntax from the updated model.
   Test on unseen repositories. Select draft length by accepted tokens per millisecond at 4K, 32K and 128K context.
   Keep full verification. Compare greedy output and task success. A longer draft can cost more to check.
5. **Change the work itself.** Test short edits that refer to exact source spans.
   Let a deterministic local tool copy unchanged bytes and reject stale source hashes.
   Compare the resulting files and tests with full-file generation. This can remove visible output tokens too.
   For cold prefill, test fused 8-bit projections with calibration for outliers. Count all input tokens.
   Prior [prefill tests](speed-a.md) lost facts when they dropped spans. Prior [decode tests](speed-b.md) ruled out a simple increase in draft length.

## Offline checks

The embedded template puts effort before the tools and history. On a synthetic 21,302-token prompt,
switching high to low, off or xhigh preserved nine leading tokens. Changing the budget alone preserved all 21,302.
This tests the rendered prompt. It does not guarantee a cache hit.

On a separate 350-prompt benign review, thinking used about 63% of the output.
A 1,024-token cap would cut 19.54% of all output if answers stayed unchanged and no task needed a retry.
It would affect 138 answers. The [shorter thinking pilot](ern661-pilot.md) lost accuracy on the stock model.
Test quality before changing defaults.

Run from `tools/local-llm` with the local model files and saved review.

```sh
python3 speed/t3_latency.py --run 4
TOKENIZERS_PARALLELISM=false ~/models/rt/venv-mlx/bin/python speed/effort_cost.py --review results/review-r4-expo40-ls30-think.json
```
