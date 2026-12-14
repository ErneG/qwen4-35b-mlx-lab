# Speculative decoding on custom Qwen Q8

The largest gain came from copying long unchanged sections of a file. Keep fixed
verification as the default. The other workloads do not establish a general speed gain.

## What changed

The target was the existing `expo40-ls30` model. The draft was the original DFlash2.
We changed how many rows Splash verifies in one cycle. The fixed setting checks a
block of eight rows. The adaptive setting can use up to 16. The draft network proposes
up to seven tokens after the starting token. Splash can also propose tokens from
earlier matching text. The target checks proposals in both modes. Changes to the
shape of a computation can change the output, even with greedy decoding.

We ran one private server at a time on the M5 Max. The server used exact recurrent
cache states and a 56 GiB Metal budget. Times exclude process startup and one warm-up.
Generation rates exclude the first emission. The reported tokens per cycle include
the starting token. We divided total accepted proposals by total cycles and added one.
We made no changes to the target, draft, or shared T3 settings.

## Mixed requests with thinking

The [first experiment](cycle-bench.json) used five inputs per group with low effort.
All five passes got all 15 answers right. The same custom model served all requests.
The times include failed attempts if any. We made no retries.

| Pass | File output tokens/s | Document input tokens/s | Reasoning output tokens/s | Total seconds |
|---|---:|---:|---:|---:|
| Fixed | 357 | 4,960 | 310 | 19.96 |
| Adaptive | 486 | 4,886 | 300 | 16.92 |
| Fixed | 347 | 4,653 | 302 | 20.64 |
| Fixed with disk cache disabled | 345 | 4,600 | 293 | 21.08 |
| Fixed | 342 | 3,947 | 295 | 21.79 |

File output rose from 6.91 to 10.44 tokens per cycle. The mean number of proposals
rose from 7 to 11.72. The share accepted fell from 84.4% to 80.5%. The five files
needed 422 cycles with adaptive verification and 625 with fixed verification.
All five adaptive file rates fell between 462 and 542 tokens/s. The first fixed
range was 347 to 372. The second was 337 to 361. Adaptive mode used 742 thinking
tokens on the files. Each fixed control used 656.

Eight complete message hashes changed. The visible results passed their checks.
The mixed run failed the strict comparison. The only reasoning checks here were
short arithmetic and Python questions.

Disabling the disk cache did not beat both adjacent controls for cold input.
Each document had about 4,440 tokens with zero prefix reuse. The two controls
differed by 17.9%. No setting reached 10,000 cold tokens/s. The earlier
[18,384 effective tokens/s](work-performance.md) included repeated document text.
At the [estimated 6.03 billion operations per token](../speed/a/THEORY.md),
10,000 cold tokens/s needs about 60 trillion operations per second.

## Longer source files

The [pilot](cycle-copy.json) exposed two problems. Some preview requests reused
1,600 source tokens or 160 tool declaration tokens. Both the adaptive pass and
the second fixed pass missed the same source file. Their result hashes matched.
The first fixed pass solved it. We cannot assign that difference to the verifier.
We excluded the pilot from the cold comparison. The rerun gave each request its
own cache key without changing the model input.

The [isolated comparison](cycle-copy-isolated.json) used five synthetic Python files.
Each file had one function, 72 constants and a table of 48 regions. Every call included
the whole source. Each pass rotated the order of the four methods. All 60 requests
had zero cached tokens and returned the expected result. The full-file check permits
one missing final newline. The preview check requires exact bytes after local assembly.

| Full rewrite without thinking | Median output tokens/s | Range | Tokens per cycle | Seconds for five files |
|---|---:|---:|---:|---:|
| Fixed before | 380.2 | 371.9–388.3 | 7.95 | 22.390 |
| Adaptive | 623.7 | 611.7–638.0 | 15.51 | 14.299 |
| Fixed after | 385.3 | 384.5–388.4 | 7.95 | 22.065 |

All three passes produced 7,777 tokens. Both controls took 978 cycles. The candidate
took 501. The adaptive median rate beat the faster control by 61.9%. Total time fell
35.2% against the faster control. Both control metrics stayed within 3%. Each of the
five adaptive requests cleared 600 tokens/s on this run. Most output tokens copied
unchanged source. This test cannot predict the speed of writing new code.

## Time to the edited file

| Five edits | Fixed before | Adaptive | Fixed after |
|---|---:|---:|---:|
| Full file, thinking off | 22.390 s | 14.299 s | 22.065 s |
| Replacement line, low effort | 2.639 s | 2.564 s | 2.732 s |
| Replacement line, thinking off | 2.010 s | 1.896 s | 2.062 s |
| Preview tool, thinking off | 2.857 s | 2.713 s | 2.928 s |

The timer includes prompt creation, the HTTP call and in-memory assembly. It excludes
file reads and a server start of 8.1 to 9.1 seconds. Each pass generated only 30 tokens
for direct replacements, 169 at low effort and 151 for the tool. With fixed verification,
direct previews completed the work 11.14 and 10.70 times as fast as whole files.
All ten fixed pairs exceeded 10 times. Compared with the faster adaptive full rewrite,
the adaptive direct preview achieved 7.54 times. The gains do not multiply.

Use the direct preview for simple local transformations. Keep thinking available when
the change requires reasoning. The tool gives a structured response. It costs more time
than plain text here. The preview checks the source hash, indentation, line count and
finish reason. It cannot certify the meaning of arbitrary code. It never writes or runs it.

## Reasoning and tool use

The [adaptive verification run](work-quality-spec.json) solved 30 of the 32 tasks in
the [previous panel](work-performance.md). It kept all 29 answers from the
[fixed verifier with automatic effort](work-quality-auto.json). It recovered a
ranking question. It also kept every success of [stock Q8](work-quality-stock.json)
and both fixed-effort custom controls. All three simulated lookup exchanges passed.
This is one quality run on known tasks. It does not show general improvement.
The [saved 16-bit test](swift-solospec.json) uses a different engine and ten other
checks. We did not combine those scores or retest 16-bit weights.

The long Python trace took 12.72 seconds. The second ranking question took
21.79 seconds. Each used all 4,096 tokens for thinking. Together they took
34.51 of the 56.08 request seconds. Neither returned an answer.

We then set a thinking limit of 3,072 on the eight questions classified as reasoning.
This left 1,024 tokens for a reply. All other profiles stayed the same. The
[first run](work-quality-reserve.json) passed 32/32. The [repeat](work-repeat-reserve.json)
passed 31/32. It returned Dan on the second ranking question. The correct answer was Anna.
Both passes kept every success of the original 30/32 run. The repeat lost a success
of the 32/32 run. The answer limit ended both empty replies but did not make results
repeatable. We cannot attribute the first perfect score to the limit alone.

On the second panel, [custom Q8 with adaptive verification and a reserve](work-holdout-reserve.json)
passed 31/32. [Stock Q8 with fixed settings](work-holdout-stock.json) passed 24/32.
The custom run kept every stock success. Six gains corrected the output format.
The seventh answered a probability question where stock exhausted the budget.
Both returned 234 on a Python trace. The two odd values were 11 and −11.
Their squares sum to 242. Subtracting the maximum of 11 gives 231.

The second panel changed 21 unique prompts and repeated one of them for the cache test.
Ten tasks stayed fixed. The comparison changed both weights and inference settings.
It cannot establish which change caused the gains. The strict release check requires
every answer to pass. Keep this combination optional.

## Batch generation

This separate MLX test uses the stock 8-bit model. It keeps 32-bit recurrent state.
The candidate fuses operations around attention and the feed-forward block.
We checked 384 different prompts and compared every greedy token with the control.
The [first attempt](cycle-batch.json) stopped when the Mac switched to battery power.
We excluded its timings.

The [rerun](cycle-batch-repeat.json) completed a separate warm-up pass, then three
passes with fresh states. Each pass used eight warm-up steps and six windows of eight
steps. The fused version matched 56 tokens on each of 384 rows, 21,504 tokens in all.
The controls reached 1,028 and 981 aggregate tokens/s. The candidate reached 1,008
with a range of 988 to 1,051. It fell within the control range. Control drift was 4.8%.
We rejected the speed change. The embedding table used on-demand reads. The
[earlier 1,249 tokens/s](ern649-mlx-batch.md) used a joined table and 256 output tokens.

At 384 streams, the [memory traffic estimate](../speed/c/THEORY.md) gives
120 MiB per output token for state and about 36.5 GB per batch step for weights.
At 3,750 tokens/s this would need about 828 GB/s. The [measured read rate](../speed/b/THEORY.md)
was 474.5 GB/s. This estimate assumes one full read of the weights each step.
Fusing small operations alone cannot close that gap under these assumptions.
The next experiment should test multiple verified tokens per state load.

See the [commands](../serving-hillclimb/PLAN.md#14-dec-2026--adaptive-speculative-decoding-on-custom-q8)
to repeat the experiments or use the optional local modes.
