# Custom Qwen completed two narrow tasks faster

On 14 December 2026, the custom 8-bit model `expo40-ls30` answered repeated document
questions 2.62 times as fast. It produced single-line edit previews 6.57 times as fast.
Both methods kept all 50 expected results. No raw generation or cold input change passed.
Keep both methods optional. The model weights and T3 settings did not change.

## Time to a correct result

| Work on custom Q8 | Correct | Total seconds | Median request | 90th percentile |
|---|---:|---:|---:|---:|
| Question before document | 25/25 | 29.410 | 1.181 s | 1.220 s |
| Reuse document before each question | 25/25 | 11.216 | 0.257 s | 0.274 s |
| Return the whole file | 25/25 | 64.094 | 2.547 s | 2.965 s |
| Return one line and assemble a preview | 25/25 | 9.749 | 0.326 s | 0.402 s |

We ran five paired blocks per test on private Splash servers. We alternated request order.
The times sum local HTTP requests. They exclude one warm-up, local file work and startup.
Startup took 8.16 seconds for documents and 7.61 seconds for edits. The command starts a
server for each invocation. A one-off command can spend most of its time loading the model.
The percentiles use task calls only. The 90th percentile uses the nearest rank.

The [document test](work-docs-exact.json) used five synthetic documents and five different
questions per document. Each answer needed three codes. We sent the full document each time.
We placed the changing question last and saved the exact recurrent state after a one-token
setup call. All five setup calls count toward the total. The [first attempt](work-docs.json)
failed to reuse the prefix. A matching token prefix alone did not restore the model state.

The server reused 109,600 of 111,046 useful input tokens. Median time to the first token
fell from 985 ms to 52 ms on the question calls. Dividing useful input tokens by the sum of
first-token times gives 4,538 tokens/s cold and 18,384 effective tokens/s with reuse.
The denominator includes setup. The numerator excludes the duplicate setup text.
The first token can be a thinking token. These rates include request overhead.
The gain ranged from 2.55 to 2.69 times per block by total request time.

The [edit test](work-edits.json) used five Python operations in five sets of files.
The data and line positions varied. Each request included the entire source.
We checked the reconstructed file against the expected bytes. The full-file check
allows one missing final newline. The editor rejects changes to the underlying source,
incomplete replies and multiline replacements. It never writes or runs the reply.
The total generated token count fell from 21,483 to 1,095. Median generation speed fell
from 365 to 223 tokens/s. The work finished sooner because the model generated less text.
Each block improved by a factor of 5.13 to 7.88.

## Raw model speed

The [custom model test](work-engine.json) used identical prompts, low effort, full draft
verification and a 72 GiB Metal budget. Each pass had five uncached inputs of about 4,440
tokens and five full-file edits. The rates below are server medians for the documents
and edits respectively. The request times include a local swap check. All passes got 10/10.
Each visible response and its output and thinking token counts matched across passes.

| Embedding table | Cold input tokens/s | Single-stream output tokens/s | Total seconds | Peak engine GiB |
|---|---:|---:|---:|---:|
| Automatic cache before | 4,826 | 372 | 18.137 | 38.57 |
| Whole table in memory | 4,819 | 362 | 18.299 | 58.82 |
| Automatic cache after | 4,612 | 370 | 18.282 | 38.57 |

Reject the extra memory. Neither rate beat both controls. Cold input controls differed by 4.6%.
The [previous prefill study](speed-a.md) reached higher effective rates by omitting input.
That operation lost information. We did not reproduce 10,000 cold tokens/s on full inputs.

The [earlier 1,249 tokens/s](ern649-mlx-batch.md) combined 384 streams of 256 tokens each.
The [2,184 tokens/s run](speed-c.md) used a reduced model that failed all ten math checks.
The separate [MLX batch test](work-raw-mapped.json) uses unmodified 8-bit weights.
It reads the embedding table on demand. The [in-memory attempt](work-raw-384.json)
stopped during setup after swap grew. Neither test represents T3 or custom Q8 speed.

We checked 56 greedy tokens per prompt, including eight warm-up steps. Six windows of
eight steps measured aggregate speed. The two 32-bit state controls reproduced all 384
sequences. Their median rates differed sharply at 317 and 977 tokens/s. The 16-bit state
with fused operations gave 1,168 tokens/s. Only 60 of 384 sequences matched. We rejected
the change. A different sequence alone does not establish a worse answer.

## Quality checks against saved and live references

The fresh panel used the same 32 requests per pass. It covers arithmetic, code tracing,
probability, ordering, grid paths, source edits, structured output, three simulated tool
exchanges and a repeated lookup. It reuses some templates and fixed tasks. We used greedy
decoding and a 4,096-token limit. Each tool check requires the right call and final value.
The exact answer check rejects extra text. It measures both correctness and format.

| Pass in order | Exact | Thinking tokens | Request seconds |
|---|---:|---:|---:|
| [Custom fixed before](work-quality-before.json) | 24/32 | 12,899 | 55.665 |
| [Custom automatic](work-quality-auto.json) | 29/32 | 12,296 | 55.232 |
| [Custom fixed after](work-quality-after.json) | 24/32 | 12,899 | 59.126 |
| [Unmodified Q8 fixed](work-quality-stock.json) | 25/32 | 13,161 | 58.211 |
| [Custom with verification instruction](work-quality-verify.json) | 29/32 | 10,383 | 45.025 |

Fixed passes used the highest effort. Automatic settings changed effort and output instructions.
They kept every fixed custom success and corrected five formatting failures.
They still missed one ranking answer that unmodified Q8 got right. The long Python trace
and the second ranking exhausted the token budget on both models. The two custom controls differed
by 6.2% in time. This exceeds the 3% tolerance. We cannot claim a speed win.

The separate verification instruction recovered the ranking answer. It lost a grid path
check by giving a derivation along with the correct number, 2867. It also missed the other
ranking and exhausted the token limit on the long Python trace. The follow-up ran outside
the control pair. Both policies failed the release check. The same total score can hide a loss.

We rechecked the [saved 16-bit comparison](swift-solospec.json) against its task digest,
model revisions and settings. Original Qwen passed 6/10. Custom and stock Q8 each passed 5/10.
Custom lost one arithmetic answer against the original. This was a separate llama.cpp test
with thinking off and a 128-token limit. The original source shards remain local.
The converted 16-bit file was absent. We did not rerun the 16-bit model.

## Decision

Use the [local commands](../serving-hillclimb/PLAN.md#try-the-two-local-commands) for these
two tasks. Keep the existing defaults. The narrow tests cannot establish general reasoning
quality. For the next raw speed experiment, measure draft acceptance on longer code and tool
outputs. Retain full verification. Test new prompts and repeat the two controls before
accepting a change. See the [reproduction steps](../serving-hillclimb/PLAN.md#14-dec-2026--time-to-correct-answers-with-custom-q8).
