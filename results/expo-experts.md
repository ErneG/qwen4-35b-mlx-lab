# Expert batching on the custom Qwen model

Keep the current T3 decoder. The new verifier passes a 32-prompt output check.
The local MLX tests use the 8-bit Qwen4 base and the checked `expo40-ls30` adapter.
The adapter covers 170 projections. Stock tests use the same MLX base without this adapter.
The T3 service uses Splash and a different Q8 file. No service or weight file changed.

## Full-model output check

The [32-prompt experiment](expo-scratch-32.json) matched the [saved greedy control](expo-consistent-03.json).
It covered 16 decode steps and three more tokens per row. All 30 recurrent state hashes matched.
All 32 attention offsets matched at every attention layer. The accepted lengths matched
the saved serial verifier. The new verifier used ten rounds. Each round had a mix of accepted lengths.
The runner also checked an interrupted update. The 40 layers made 440 paired expert calls in total.

The [staging code](../speed/c/file_experts.py) keeps the 256 original expert IDs.
It reserves one 855,638,016-byte table. It copies only selected rows during decode.
Each layer finishes before the next layer uses this table. It loads a whole layer once for prefill.
The full verifier used 9.56 GiB of peak MLX memory. File reads and host copies make this
a correctness check only. The [first layer](expo-scratch-check.json) matched at batches 1, 8, 32 and 128.

Earlier direct mappings [failed on misaligned offsets](expo-file-32-01.json).
A [verified temporary cache](expo-expert-cache.json) aligned 203 tensors.
The [full mapping](expo-file-32-02.json) caused memory pressure during prefill.
I interrupted that run. Swap use rose from 11,665 to 24,688 MiB.
The [per-layer mapping](expo-file-32-stream.json) hit memory pressure during decode.
I removed the 25.37 GB alignment cache. The current staging code needs no disk cache.

The [resident 32-row run](expo-paired-32.json) stopped when the host reported a fair thermal state.
Three legs completed. All three matched the saved outputs and states. They cannot establish a speed change.

The [resident eight-row run](expo-paired-eight.json) completed five alternating pairs after warmup.
All ten legs reproduced the [custom greedy outputs and state](expo-batch-05.json).
The [stock control](expo-paired-stock.json) also matched its [own reference](expo-batch-stock.json).
The stock run used one pair for correctness only.
Each timed custom leg committed 128 tokens. The clock includes proposal, verification,
state updates, the last partially active round and synchronization.
It excludes host checks between windows, output checks and the three continuation tokens.
The totals add prompt prefill to this decode time.

| Path | Aggregate tokens/s, median (range) | Decode seconds, median (range) | Total seconds, median (range) |
|---|---:|---:|---:|
| Greedy | 167.2 (159.2–172.8) | 0.765 (0.741–0.804) | 2.471 (2.328–2.625) |
| Paired verifier | 151.6 (145.0–159.8) | 0.844 (0.801–0.883) | 2.485 (2.323–2.596) |

Median throughput fell by 9.3%. The [selector](../speed/c/adaptive_verify.py)
keeps greedy decoding when timing or quality evidence fails.
Greedy won on decode time in all five pairs. The verifier used ten rounds in each pair.
It committed 118 of 128 tokens in the first eight rounds. The final two rounds ran
all eight rows to commit only ten tokens. At batch 32 the final two rounds committed
42 of 512 tokens. The [audit](../speed/c/consistency_audit.py) now counts this work.
The [128-row attempt](expo-paired-128.json) stopped during the control after a thermal change.
I added cooling breaks for a [correctness run](expo-paired-128-paced.json).
The greedy control finished. I interrupted the candidate after memory pressure rose to level 2.
Swap use grew by 584 MiB. Neither run supports a 128-row speed or parity claim.

### Last round

The [one-position final round](expo-short-tail.json) skipped the last draft and the second target position.
It preserved all emitted tokens. Only 6 of 30 state hashes matched.
[Explicit positions](expo-short-tail-position.json) gave the same failure. I removed that path.
The [revised check](expo-skip-last.json) skipped only the draft when every row needed at most one token.
It kept the two-position calculation and discarded the unused result. All output and state checks passed.
Over five alternating pairs the verifier achieved a median 153.9 tokens/s (147.4–156.8).
Greedy achieved 168.8 (158.6–172.7). The verifier lost every pair.

## Expert projection times

The [probe](../speed/c/expert_probe.py) used adjacent positions from real prompts.
The [paired path](../speed/c/expert_pair.py) sorts both positions together.
It selects the matrix or vector operation using the original single-position batch size.
It restores the route order before weighting. Each output matched the original bits.
The clock covers the first layer's routed projections and synchronization.
It excludes routing, attention, the remaining layers and token selection.

[Five alternating pairs](expo-experts-01.json) followed warmup. Times are median milliseconds with minimum and maximum.

| Rows | Native | Paired |
|---:|---:|---:|
| 8 | 2.67 (2.20–5.03) | 2.19 (1.58–2.94) |
| 32 | 7.03 (4.82–8.05) | 6.66 (5.35–7.37) |
| 64 | 6.45 (4.69–10.71) | 5.34 (5.24–9.40) |
| 128 | 9.84 (8.95–10.37) | 4.55 (2.93–6.73) |
| 384 | 11.34 (7.37–13.12) | 6.74 (4.15–8.66) |

Only batch 128 had separate timing ranges. These measurements do not predict the full generation rate.

## Prefill

The low-memory evaluator processes one layer across all eight independent prompts.
It keeps separate attention, state and positions for each prompt.
All cache bytes and hidden states matched. The [full run](expo-prefill-grouped-full.json)
also checked the final logits. It ran one pair for correctness.
Five alternating pairs after warmup measured the shorter paths.

| Layers | Original median seconds (range) | Grouped median seconds (range) |
|---:|---:|---:|
| [1](expo-prefill-grouped.json) | 0.541 (0.516–0.565) | 0.095 (0.095–0.118) |
| [4](expo-prefill-grouped-four.json) | 2.085 (1.827–2.210) | 0.470 (0.416–0.523) |

### Resident prefill

The [new path](../speed/c/prefill_routes.py) groups expert work across prompts.
It preserves the router, attention, position and recurrent state of each prompt.
It separates vector and matrix work according to each original prompt length.
The [four-layer check](expo-prefill-join-4.json) matched the low-memory test.
The [40-layer run](expo-prefill-join-40.json) used 614 input tokens across eight prompts.
The two paths matched all cache, hidden-state and final-logit hashes in warmup and five alternating pairs.
Each measurement included eight host checks. It excluded cache merge and output hashing.
The resident control took a median 2.014 s (1.556–2.371).
The joined path took 1.859 s (1.767–2.393). The median fell by 7.7%.
The timing ranges overlap. The slowest joined run took longer than the slowest control.
This result does not pass the speed check.

## Terminal checks

The [first full run](expo-nax-tasks-terminal.json) used three local fixtures.
Both paths solved the port task. They missed sorting and renaming.
They produced identical tokens and stop positions. The two one-row turns changed recurrent state.
The [prior MLX control](expo-batch-terminal.json) solved sorting only.
The [prior Splash control](expo-terminal-01.json) solved sorting and the port task.
The old MLX runner started with a short warmup. The current runner starts with a real prompt.
The [arithmetic tests](expo-nax.md) show that the first call can change subsequent calculations.
The first prompt hashes match. The output hashes differ. A single total score would hide this change.
The terminal suite uses at most three active rows. The paired projections start at eight rows.
These fixtures test local tool calls. They do not measure official Terminal-Bench performance.

The [repeat](expo-nax-terminal-single.json) uses ordinary greedy decoding for single-row turns.
The verifier also returns to greedy when a batch shrinks to one row after a state flush.
All four turns matched the fresh greedy control on tokens, stop positions, offsets and state.
The solved task set did not improve. The [quality check](../speed/c/nax_tasks.py) still rejects release.
The [held-out reasoning and coding panel](expo-nax-panel6.json) stopped during the greedy control
when the thermal state changed to fair. It produced no score. The other full panel remains untested
for this candidate. The earlier saved scores do not establish parity for the new verifier.

## Reproduce

From `tools/local-llm/serving-hillclimb`, run the offline checks first.
The eight-row timing and terminal quality audits return exit code 2 for the failed checks.

```sh
python3 -m unittest -q
python3 ../speed/c/consistency_audit.py ../results/expo-scratch-32.json --baseline ../results/expo-consistent-03.json
python3 ../speed/c/consistency_audit.py ../results/expo-paired-stock.json
python3 ../speed/c/consistency_audit.py ../results/expo-paired-eight.json
python3 ../speed/c/nax_tasks.py --audit ../results/expo-nax-terminal-single.json
```

Run each GPU command separately with the prepared model environment.
Use AC power and a quiet host. Stop if the host check fails.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/models/rt/venv-speed-c/bin/python"
out=$(mktemp -d "$HOME/models/logs/expo-experts.XXXXXX")
../bin/gpu-lock --try "$py" ../speed/c/expert_probe.py "$out/layer.json"
../bin/gpu-lock --try "$py" ../speed/c/file_experts.py "$out/scratch.json"
../bin/gpu-lock --try "$py" ../speed/c/prefill_grouped.py "$out/pre.json" --layers 40 --batch 8 --pairs 5 --resident --join
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/b32.json" --nax --steps 16 --batch 32 --file-experts --paired-experts
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/stock.json" --nax --steps 16 --paired-experts --stock
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/b8.json" --nax --steps 16 --pairs 5 --paired-experts
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/last.json" --nax --steps 16 --pairs 5 --paired-experts --short-tail
../bin/gpu-lock --try "$py" ../speed/c/nax_tasks.py "$out/terminal.json" --suite terminal --paired-experts
../bin/gpu-lock --try "$py" ../speed/c/nax_tasks.py "$out/holdout.json" --suite 6 --paired-experts
../bin/gpu-lock --try "$py" ../speed/c/nax_tasks.py "$out/reasoning.json" --suite 5 --paired-experts
```
