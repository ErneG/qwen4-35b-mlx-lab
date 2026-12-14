# Keep the current Qwen4 model in T3

Swift merits a separate test on longer coding tasks. The current checks do not justify a base change.
No Swift weights were merged into the custom model. No T3 default changed in this test.

## What we verified on 14 December 2026

The [Swift release](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/b4be5d497ee6c2ac6312aa32f88fdfead364422e)
has the same 1,466 tensor names as the [official release](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
We downloaded 2,558,525,440 bytes of changed weights plus metadata and shard headers.
We filled the remaining ranges from the local official weights.
All 34 reconstructed Swift shard hashes matched the published SHA-256 values.
The local copy keeps the original file layout and tokenizer. We ran no code from the Swift release.

Only 130 attention projections changed. The routers and experts stayed identical.
Our expo40-ls30 adapter changes all 130 of those projections and 40 shared expert output projections.
A direct merge could change both effects. The overlap alone does not establish a conflict.

We used file clones on the Mac to keep Swift separate.
For each of 100 packed 8-bit matrices we first reproduced the stock bytes from the original weights.
We then converted the Swift matrix and checked its bytes after writing it.
The private server reported a separate model ID for each 8-bit file.
See the [build and test commands](../serving-hillclimb/PLAN.md#test-swift-in-isolation)
and [measurements](swift-solospec.json).

## Tests on the M5 Max

Splash used the same DFlash2 draft model and checked every draft row.
Each pass used a fresh server, greedy decoding and a limit of 4,096 output tokens per request.
The repeated control ran before and after each candidate.
We used exact final answers and checked the tool arguments and result.
Memory pressure prevents a speed verdict. Token counts measure work and do not give elapsed time.

| Effort | Tasks | Models in run order | Exact passes | Thinking tokens |
|---|---:|---|---|---|
| high | 18 | Swift, stock Q8, Swift | 16, 16, 16 | 1,850, 1,811, 1,850 |
| high | 18 | Custom, Swift, custom | 16, 16, 16 | 1,909, 1,848, 1,905 |
| xhigh | 18 | Stock Q8, Swift, stock Q8 | 14, 16, 14 | 1,916, 1,802, 1,916 |
| xhigh | 26 | Custom, Swift, custom | 24, 23, 24 | 7,065, 6,515, 7,065 |
| xhigh | 26 | Stock Q8, Swift, stock Q8 | 21, 23, 21 | 6,846, 6,515, 6,846 |

The 26 checks include the first 18. The two retrieval checks share a prompt.
These results do not give 44 independent samples. The eight additions cover code tracing, probability,
ordering and grid paths. Both custom runs solved all eight. Stock and Swift each solved seven.

- Swift lost two checks against the custom model. It returned the correct integer 378 in bold.
  It also gave 1/8 for the chance that three dice sum to 8 or have product 60.
  We counted 21 outcomes for the sum and 12 for the product. None overlap. The answer is 33/216 or 11/72.
- Swift gained one exact check. It supplied only the missing TypeScript text.
  The custom model included the right text with an explanation. Both enclosed the right Python slice in a code block.
- Stock Q8 put three correct integers in bold. It gave 6,232 for a grid with 2,992 valid paths.
  Both Swift runs on the larger set solved that grid and missed the dice problem.
- At high effort, both Swift and the custom model included extra text or code fences for two edits.
  We kept the strict scores because a program can insert the answer directly into source code.

Swift used 7.8% fewer thinking tokens than the custom model across 26 tasks.
On the 22 exact successes common to those runs it used 5,586 versus 6,145, a 9.1% reduction.
On the 20 successes shared with stock Q8 it used 5,120 versus 5,044, a 1.5% increase.
The two common sets differ. Do not compare their totals directly.

The [Swift model card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) reports a median reduction of 54.2%
on Terminal-Bench 2.1. It used 16-bit weights, temperature 1 and xhigh effort.
Our short greedy checks use 8-bit models and report sums. They cannot confirm or refute that result.

## Separate check against original weights

Splash rejected both the official 16-bit files and the unquantized GGUF conversion.
We used llama.cpp b13077 for all four models in this check. We converted the original text
weights to 558 BF16 and 324 F32 tensors. We left out the unused prediction head.
The first load hit critical memory pressure. The monitor stopped the test.
The completed run used memory mapping and loaded embedding rows on demand.
It kept five layers of expert weights on the CPU and used one CPU thread.

We disabled thinking and used a 128-token limit. The ten prompts requested exact plain text.
Each model ran once. This panel has different prompts and settings from the Splash runs.

| Weights | Exact passes | Lost against original | Gained against original |
|---|---:|---|---|
| Official BF16 | 6/10 | — | — |
| Stock Q8 | 5/10 | One arithmetic question | None |
| Custom Q8 | 5/10 | Same arithmetic question | None |
| Swift Q8 | 7/10 | None | One TypeScript re-export |

All four missed the three Python output predictions. Keep thinking enabled for code tracing.
Both stock Q8 and custom Q8 answered 113 for (6 × 59 − 9) / 3. The correct answer is 115.
The custom model returned the correct full re-export line when asked for only the missing text.
These ten checks cannot establish general quality or separate training effects from precision changes.
The [original model test](../serving-hillclimb/PLAN.md#original-16-bit-weights) can rebuild the temporary 111 GB file.
We removed that file and the duplicate Swift download ranges after testing.

## SoloSpec

[NVIDIA's paper](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf) describes a way to propose tokens.
The original model checks the proposals. Only the draft pass uses the trained adapter.
It shares experts across draft positions and reuses predictions from the last check.
The method needs training and changes to the runtime.
The [project](https://nvlabs.github.io/SoloSpec/) does not list a Qwen4 adapter or a Metal implementation.

Table 4 compares Qwen3.6-35B-A3B on an RTX PRO 6000.
SoloSpec reached 1.60 times the baseline generation rate. DFlash reached 1.34 times.
The relative gain was 19% on that mix and 4.5% on LiveCodeBench with thinking on.
These figures exclude prompt processing. This model used DFlash. Our Mac uses DFlash2.
Tables 11 and 12 describe a 16-row draft, eight shared experts and a 520-million-parameter adapter trained for 260,000 steps.
We did not train or run SoloSpec.

## Decision

Keep expo40-ls30 as the working model. Leave Swift separate.
Test fixed thinking budgets on the custom model first. Charge all retries to the task.
Prioritize long code edits with automatic checks. Repeat with a quiet system before using any time result.
For draft changes, measure accepted tokens per millisecond at 4K, 32K and 128K input lengths.
The [previous tests](speed-b.md) found that a longer draft alone slowed generation.
Require full verification and check for lost answers before spending time on a new adapter.
