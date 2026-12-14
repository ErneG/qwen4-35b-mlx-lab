# Keep ordinary greedy decoding

The two-token verifier failed the output and speed checks on 14 December 2026.
The prefill experiment passed the short output check. Its speed gain is uncertain.
The [offline check](expo-batch-gate.json) blocks release. T3 and the model files did not change.

## Scope

The tests used MLX on an M5 Max with 128 GiB of memory. Each custom run checked the
SHA-256 of the saved `expo40-ls30` adapter and loaded all 170 projections over the 8-bit model.
The stock control removed only the adapter. MLX uses different quantization from the Q8 GGUF file
that Splash serves in T3. The stock control is the original MLX 8-bit model.
These runs do not establish parity with the original 16-bit weights or the production server.
The experiment used the bundled multi-token prediction head. It did not use the rejected trained draft.
Splash already delays state writes in its native decode kernel. The experiment tests that approach in MLX.

The first run with joined embeddings [stopped on the host check](expo-batch-02.json).
Swap grew by about 1.9 GiB. Subsequent runs loaded embedding rows on demand.
The next [run stopped on a cache error](expo-batch-03.json). All eight final attention offsets
were two positions too far ahead. The runtime looked for keys directly on the attention cache.
The wrapper stored them in its inner cache. The test now exposes a per-row trim operation
on each local cache and verifies every attention layer's final positions.

## Generation

The [custom run](expo-batch-05.json) and [stock run](expo-batch-stock.json) used eight different prompts.
They covered terminal instructions, arithmetic and Python. These short prefixes do not score task completion.
Each test warmed every path. Five rounds alternated the order of the three paths.
Each path used fresh prompt state and emitted 16 decode tokens per row.
The clock covers proposal, verification, rollback of rejected positions, final state writes and synchronization.
It excludes prefill, host safety checks between windows, digest checks and three further continuation tokens.
The rate counts all 128 committed tokens divided by elapsed decode time, including the last unfinished row.
These are aggregate rates. Earlier large-batch peaks used different batch sizes and workloads.

| Path | Custom tokens/s, median (range) | Stock tokens/s, median (range) | Custom matching rows | Stock matching rows |
|---|---:|---:|---:|---:|
| Ordinary greedy | 183.5 (178.3–186.4) | 220.0 (143.9–228.0) | 8/8 | 8/8 |
| Two positions with state history | 160.0 (146.5–160.1) | 188.0 (163.7–195.4) | 7/8 | 6/8 |
| Two positions with delayed commit | 165.1 (159.9–169.5) | 205.1 (189.3–213.7) | 7/8 | 6/8 |

The [Metal kernel](../speed/c/block_state.py) keeps a state row in registers. It first
applies the accepted prefix of the previous block. It writes that state once, then checks
the next block. The [full model](../speed/c/batch_verify.py) keeps only the projected keys,
values and gates needed for the next update. It publishes these after a successful transaction.
The test injects an abort during warmup. It checks the recurrent state and first attention cursor.
It flushes pending updates before ordinary continuation.

All five custom pairs and all five stock pairs matched the existing two-position verifier
on acceptance lengths, output digests and all 30 recurrent state digests. The custom model
used 37.47 GiB of peak MLX memory against 38.41 GiB with history. Greedy used 37.12 GiB.
The delayed path beat history in all five custom pairs. It lost to greedy in all five.
The custom rate before the first row finished reached a median 211.9 tokens/s.
That partial rate excludes the final flush and the slowest rows. It cannot support a speed claim.

Against greedy, the custom verifier diverged on Python at token index 11. The stock verifier
diverged on Python at index 3 and sorting at index 12. Index 0 is the first token from prefill.
None of the 30 recurrent layer digests matched greedy at the final position.
A [shorter check](expo-batch-04.json) also caught differences after the return to ordinary decode.

The [single-layer test](expo-state-03.json) isolated the arithmetic. Its four-position block
at batch 384 took a median 3.77 ms against 13.15 ms for four serial steps over seven pairs.
Outputs and state matched. Rejected values did not affect the result.
This test omits the rest of the model.

The [activation trace](../speed/c/batch_trace.py) compared the same first input position at widths one and two.
At [batch 8](expo-batch-trace-03.json), 1,814 values differed in the first attention mixer
before the first recurrent update. At [batch 32](expo-batch-trace-32.json), three injection weights differed.
[Direct projection](expo-batch-trace-32-direct.json) removed that mismatch but changed the recurrent gates.
[Separate projection per position](expo-batch-trace-32-split.json) matched the first mixer and recurrence.
The first mixture of experts still differed at 6,880 values. The next trace should compare the router,
expert indices, expert projections and weighted sum separately. Keep the one-token reference for each comparison.

## Prefill and terminal tasks

[Queued prefill](expo-pipeline-01.json) submits up to four independent single-prompt forwards before waiting.
The control waits after each prompt. Both use the same row order, checks, cache merge and greedy decode.
The prefill clock includes the cache merge and host checks. All five pairs matched all eight output
sequences, three continuation tokens per row and all 30 recurrent layer digests.
Median prefill fell from 1.421 s (1.323–1.509) to 1.356 s (1.327–1.464).
Only three of five pairs improved. Median prefill plus decode was 2.145 s (2.040–2.245)
and 2.078 s (2.037–2.204). The overlap leaves the gain uncertain.

The [local terminal run](expo-batch-terminal.json) used three temporary directories and only fixed actions.
Both paths produced identical token digests across five turns. Both solved numeric sort.
Both stopped after inspection on rename. Both inspected twice on port repair, then fixed and tested the file.
The fixture requires exactly one inspection. The earlier Splash baseline solved port repair and sorting.
This difference blocks switching runtimes. A single pair with different warmup costs cannot measure a speed gain.
The [five-pair timing attempt](expo-batch-terminal-5.json) stopped when the thermal state changed to fair.
The audit excludes that attempt.

The [first attempt at panel 6](expo-batch-panel-6-interrupted.json) stopped on battery power.
Both full panels then ran on AC power. Each used one pair with greedy sampling, the original
effort selection, a 4,096-token limit and a 3,072-token reasoning limit where applicable.
The runner grouped long retrieval prompts separately. Each group used fresh cache state.
The repeated retrieval prompt checks accuracy only. It does not measure a production cache hit.

| Panel | Ordinary MLX | Queued MLX | Miss on both paths |
|---|---:|---:|---|
| [5](expo-batch-panel-5.json) | 31/32 | 31/32 | Ordering constraints |
| [6](expo-batch-panel-6.json) | 31/32 | 31/32 | Python trace |

Both paths produced identical token digests across all six groups, including the tool follow-ups.
These results cover one pass per path. They do not prove equal latency or general ability.
Splash passed the ordering question [once](work-quality-reserve.json) and missed it on the
[repeat](work-repeat-reserve.json). It missed the same [Python trace](work-holdout-reserve.json).
The audit keeps every prior success as a requirement.

The local fixtures do not establish an official Terminal-Bench 2.1 score. This checkout has no official
runner or remote check script. Use an external runner for the same tasks, agent, tools, seeds, token limits,
timeouts and hardware on both paths. Compare each solve and time. Local containers are disabled.

## Research from 7 to 14 December 2026

These are arXiv submission dates. The reported results below belong to the papers.

- [SamePath, 7 Dec](https://arxiv.org/abs/2612.11575) keeps the operation order fixed across batch shapes.
  This informed the first-position trace and the separate projection test. Its hardware tests cover NVIDIA and AMD.
- [EdgeRock audit, 7 Dec](https://arxiv.org/abs/2612.10981) found higher cost per emitted token in an
  unequal-length trial. This motivated the comparison through the last row and the final state flush.
- [Kimi Delta Attention on AMX, 8 Dec](https://arxiv.org/abs/2612.12960) keeps recurrent work local and
  splits independent value rows. The Metal test uses the same independence. The paper measures Xeon CPUs.
- [Memory-length-aware state pruning, 8 Dec](https://arxiv.org/abs/2612.12939) shows how short calibration
  can hide retrieval losses. Keep full precision and include long retrieval in the task check.
- [HiDraft, 9 Dec](https://arxiv.org/abs/2612.14420) uses target attention to choose distant pages for the draft.
  The authors report mean DFlash2 speedup over their target rising from 2.82× to 4.04×.
  Their hardware includes H100 and GB200 GPUs. On unified memory, test page selection first. Keep target
  attention intact. Measure selection time and committed throughput at 8K, 32K and 64K context.
- [BudgetSpec, 10 Dec](https://arxiv.org/abs/2612.17739) chooses verification work from measured costs.
  Its A100 study reports 6.07% and 7.90% gains over two baselines at concurrency 64.
  Our comparison counts the entire verification loop. An adaptive width policy needs exact outputs first.
- [OPQSpec, 10 Dec](https://arxiv.org/abs/2612.16478) scores draft quantization by acceptance and cost.
  Keep draft compression separate from target arithmetic. The previous trained selector lost live quality.
- [How Far Can Draft Trees Go?, 11 Dec](https://arxiv.org/abs/2612.18604) optimizes committed progress per
  measured loop time. Its oracle uses future outcomes. A fixed portfolio can run online.
- [PivotDraft, 11 Dec](https://arxiv.org/abs/2612.18073) uses an FP8 preview and a BF16 verifier.
  Its Qwen3 results do not validate this Qwen4 8-bit target.

[CurveK, 3 Dec](https://arxiv.org/abs/2612.05252) predates the week. It estimates throughput from
observed acceptance depth. It is useful after the verifier passes the output check.

## Reproduce

Run from `tools/local-llm/serving-hillclimb` on AC power with the prepared MLX environment.
Use a fresh output directory. Each command takes the GPU lock separately. An exit code of 2 flags
a failed comparison. Inspect a host error before running another job.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/models/rt/venv-speed-c/bin/python"
out=$(mktemp -d "$HOME/models/logs/expo-batch.XXXXXX")
../bin/gpu-lock --try "$py" ../speed/c/block_state.py "$out/expo-state-03.json"
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/expo-batch-05.json" --steps 16 --pairs 5
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/expo-batch-stock.json" --stock --steps 16 --pairs 5
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/expo-pipeline-01.json" --pipeline --steps 16 --pairs 5
../bin/gpu-lock --try "$py" ../speed/c/batch_trace.py "$out/trace.json" --batch 32 --mode split
../bin/gpu-lock --try "$py" ../speed/c/batch_tasks.py "$out/expo-batch-terminal.json"
../bin/gpu-lock --try "$py" ../speed/c/batch_tasks.py "$out/expo-batch-panel-6.json" --suite 6
../bin/gpu-lock --try "$py" ../speed/c/batch_tasks.py "$out/expo-batch-panel-5.json" --suite 5
python3 ../speed/c/batch_gate.py --folder "$out"
python3 -m unittest -q
```

The [task runner](../speed/c/batch_tasks.py) uses the existing terminal actions and panel prompts.
Add `--pairs 5` to the terminal and panel commands for timing after the quality failures are resolved.
It groups long retrieval prompts separately. The [offline audit](../speed/c/batch_gate.py) reads
the recorded files by default. It checks the unmodified stock control and the custom adapter separately.
Its local result cannot authorize production deployment.
