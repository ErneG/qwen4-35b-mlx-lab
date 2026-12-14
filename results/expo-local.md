# Custom Qwen local checks

Keep the current T3 settings. The owner deferred [official Terminal-Bench](terminal-bench-plan.md).
The local terminal tasks use fixed files and actions. They cannot establish an official score.

These private tests use the M5 Max with 128 GiB of unified memory.
The MLX runtime loads Qwen4 35B at 8 bits with mapped embeddings.
It checks the digest of the expo40-ls30 adapter and all 170 projections.
Stock MLX uses the same base with the adapter off.
Splash uses separate custom and stock Q8 files with [fixed target IDs](../serving-hillclimb/configs/paired.json).
Each job holds the [GPU lock](../bin/gpu-lock). It checks the power supply, memory,
swap, thermal state and idle T3 services. No test changes the live server or weights.

## Cold input

The [fused reduction](../speed/c/prefill_reduce.py) combines three operations.
It restores the order of the expert outputs, multiplies by route weights and adds the products.
It retains the original rounding order. Calibration selected one accumulator for both chunk sizes.
Each pass used a fresh cache and 4,295 tokens in chunks of 2,048, 2,048, 198 and 1.
The change ran 120 times per candidate pass. The clock includes all four model calls
and synchronization through the last logits. It excludes loading, tokenization, host checks and hashes.
Cold input here means no prompt cache. Model weights can be warm.

| Custom run | Control seconds, median and range | Fused seconds, median and range | Control tokens/s | Fused tokens/s |
|---|---:|---:|---:|---:|
| [Control first](expo-prefill-reduce.json) | 1.906 (1.866–2.082) | 1.847 (1.837–2.007) | 2,254 | 2,325 |
| [Fused first](expo-prefill-reduce-reverse.json) | 1.909 (1.866–1.949) | 1.836 (1.827–1.901) | 2,250 | 2,339 |

Both runs warmed each path once. Each then alternated the order for five pairs.
The candidate won all ten pairs. The median of the ten control-to-candidate ratios was 1.0235.
The time ranges overlap. The result applies to this prompt and this MLX implementation.
The 10,000 tokens/s target remains open.
The [stock pair](expo-prefill-reduce-stock.json) checked accuracy only.
Both models matched the hidden outputs, cache states and final logits from their own
[custom](expo-prefill-fast.json) and [stock](expo-prefill-fast-stock.json) controls.

## Local terminal tasks

Reject the [prefix snapshot](expo-terminal-prefix.json). The actions and scores matched.
The port task used 114 output tokens instead of 111. The extra three tokens came from thinking.
The second turn changed its output hash.

The [short-context path](../speed/c/terminal_short.py) keeps the entire input.
For turns up to 2,048 tokens, all complete attention blocks fit.
It omits ranking and discards the unused index after the turn.
Never reuse that cache for a continuation.
The [custom check](expo-terminal-short.json) skipped 110 input and 1,860 generation index operations.
It matched all three tasks, actions, token hashes, recurrent hashes and ordinary attention hashes.
The control already uses [early stop and queueing](expo-batches.md).

## Reasoning quality

Keep the original effort policy. The [comparison](../serving-hillclimb/profile_compare.py)
recomputes each score from the replies. It checks the workload, engine, state settings,
model identity, token counts, tool calls and number of requests.
It tests every custom candidate answer against three controls.
The two mixed panels share prompts. All three sets contain 112 distinct prompt texts.

The [optional policy](../serving-hillclimb/profile_transfer.py) changes only requests
classified as integer questions. It uses low effort instead of the highest effort.
It adds an instruction about sequence indexes to code with a print call.
The other requests retain their original profiles. The limit stays at 4,096 tokens.
General reasoning requests reserve 1,024 of those tokens for the final answer.
Each model uses all-row verification. These runs measure quality only.
The two passes can have different cache hits.

| Set | Custom current | Custom candidate | Stock current | Stock candidate |
|---|---:|---:|---:|---:|
| [Mixed 5](expo-broad-5.json) and [stock](expo-broad-5-stock.json) | 30/32 | 31/32 | 31/32 | 30/32 |
| [Mixed 6](expo-broad-6.json) and [stock](expo-broad-6-stock.json) | 29/32 | 31/32 | 32/32 | 32/32 |
| [New questions](expo-broad-transfer.json) and [stock](expo-broad-transfer-stock.json) | 58/60 | 57/60 | 58/60 | 57/60 |

Only 12 requests changed on each mixed panel. On panel 5, one ordering result on custom
and one sequence result on stock changed with identical request settings.
Do not credit those changes to the new instruction.
On panel 6 the custom candidate recovered two Python answers.
Both custom profiles missed a probability question that stock solved.

All 60 [new questions](../serving-hillclimb/transfer_cases.py) changed effort.
They cover 12 families across five blocks. Each block contains six math and six code questions.
The custom candidate used 8,622 output tokens instead of 12,489.
Its total input and output fell from 18,982 to 16,045 tokens.
It lost one exclusive-divisibility answer and one Python alias answer.
It recovered one dictionary answer. Stock lost two slice answers and recovered another.
These losses block adoption. Both stock attempts with thermal changes
([first](expo-broad-transfer-stock-thermal.json), [second](expo-broad-transfer-stock-thermal2.json))
are excluded. The complete stock repeat rested two seconds after each case and six seconds after each block.

## Generation

The [queued verifier](../speed/c/fused_bounded.py) submits pairs of recurrent layers.
It skips work on positions that already finished.
The [eight-stream check](expo-queued-live-8.json) and [128-stream check](expo-queued-live-128.json)
matched the independent [small](expo-batch-05.json) and [large](expo-bounded-128.json)
greedy controls. At 128 streams, all 2,048 decode positions, three more tokens per stream
and all 30 recurrent state hashes matched. The test included partial and full interruptions.
The run skipped 34,020 recurrent positions and 27,480 expert positions.
It queued 121 pairs and waited 61 times across 181 groups, including the recovery probe.
This paced test measures correctness only.

The [eight-stream timing test](expo-fused-time-8.json) restored one prefill before each run.
It checked the starting state, output tokens and final recurrent hashes.
After one warmup per path, five rounds alternated the order of the three methods.
The clock excludes load, prefill, restoration, host checks, hashes and continuation.
Rates count aggregate generation across eight streams.

| Decoder | Median tokens/s | Range |
|---|---:|---:|
| Greedy | 99.92 | 95.14–107.70 |
| Previous verifier | 90.75 | 87.58–101.49 |
| Queued verifier | 96.29 | 92.84–105.28 |

The queued version beat the previous verifier in five rounds and greedy in two.
Keep greedy as the control. The [first 32-stream run](expo-fused-time-32.json)
stopped on a thermal change. The retry had no complete record at the time of this report.

The [128-stream key check](expo-wide-128.json) matched all tokens, all 30 recurrent hashes
and all ten attention index hashes. MLX peaked at 44.66 GiB.
The [256-stream check](expo-wide-256.json) tested greedy alone. Peak use reached 54.56 GiB.
Neither run increased swap use. Both used pauses. Neither supports a speed claim.
The [wide timing runner](../speed/c/wide_timing.py) can compare allocator limits
or attention key updates. The 384-stream comparison remains open.
The 3,750 aggregate generation tokens/s target remains open.

## Offline verification

Run these commands from the serving-hillclimb directory with the speed environment active.
The offline suite passed all 226 tests.

```sh
python3 -m unittest -q
python3 profile_compare.py
python3 ../speed/c/fused_timing.py --audit ../results/expo-fused-time-8.json
python3 ../speed/c/consistency_audit.py ../results/expo-queued-live-8.json --baseline ../results/expo-batch-05.json
python3 ../speed/c/consistency_audit.py ../results/expo-queued-live-128.json --baseline ../results/expo-bounded-128.json
python3 ../speed/c/wide_greedy.py --audit ../results/expo-wide-128.json
python3 ../speed/c/wide_greedy.py --audit ../results/expo-wide-256.json
python3 ../speed/c/terminal_short.py --audit ../results/expo-terminal-short.json
```
