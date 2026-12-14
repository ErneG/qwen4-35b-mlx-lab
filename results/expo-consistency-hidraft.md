# Keep the current T3 model and decoder

The serial verifier matched the tested greedy output. It was slower in both short runs.
HiDraft required two more replay rounds on one retrieval prompt.
Neither experiment qualifies for release. No weights or T3 settings changed.

## Arithmetic consistency on 14 December 2026

These tests used an M5 Max with 128 GiB of memory. MLX loaded the 8-bit Qwen4 model.
The loader checked the SHA-256 of the custom `expo40-ls30` adapter and all 170 projections.
The T3 server uses Splash with a separate Q8 GGUF file.

[SamePath](https://arxiv.org/abs/2612.11575) motivated keeping the reduction order fixed.
The [router trace](expo-moe-trace.json) showed 124 different scores at batch 32.
The selected experts and their individual outputs matched.
The weighted mixture differed in 6,880 values.
[Separate projections](../speed/c/consistent.py) restored the first-position checks at
[batch 8](expo-moe-trace-08.json) and [batch 32](expo-moe-trace-02.json).
The [second-position trace](expo-moe-trace-08e.json) found 6,635 differences in the first
recurrent output. The isolated reference matched on both paths.

### Why the synthetic check missed the error

MLX 0.32.5 [selects the recurrent chunk size](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/gated_delta_update.cpp)
from the sequence length. The [configuration lookup](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/config.cpp)
saves the first value for `MLX_GATED_DELTA_CHUNK` in the process.
With the default configuration, the first call can change subsequent arithmetic.

The [layer probe](../speed/c/recurrent_probe.py) used the same eight prompts in three fresh processes.
It held back the last two prompt tokens per row. It compared each step with the delayed Metal kernel.
The peak MLX allocation stayed below 0.61 GiB. This probe uses different tokens from the full decode trace.

| First recurrent call | Same prefill state as normal | Different outputs at step 1 | Different outputs at step 2 |
|---|---|---:|---:|
| [Normal 69-token prefill](expo-recurrent-natural.json) | Yes | 5,862 | 6,582 |
| [8 scratch tokens](expo-recurrent-8.json) | No | 0 | 0 |
| [9 scratch tokens](expo-recurrent-9.json) | Yes | 5,862 | 6,582 |

The short scratch call makes the two kernels agree by changing the control.
Keep the normal prefill first. Check the saved greedy state and output before accepting a result.

### Full model checks

The [verifier](../speed/c/batch_verify.py) used a bundled prediction head to propose one token.
It then checked two positions. Each test generated 16 decode tokens per row.
The comparison included the first token from prefill and three further greedy tokens.
It checked all 30 recurrent state hashes before continuation. Each hash covers the whole batch.
The serial path used two ordinary recurrent calls inside one speculative transaction.

| Single pair | Exact sequences | Exact state hashes | Greedy tokens/s | Candidate tokens/s |
|---|---:|---:|---:|---:|
| [Split projections and delayed Metal, batch 8](expo-consistent-01.json) | 7/8 | 0/30 | 164.6 | 168.2 |
| [Serial, batch 8](expo-consistent-02.json) | 8/8 | 30/30 | 176.8 | 109.4 |
| [Serial, batch 32](expo-consistent-03.json) | 32/32 | 30/30 | 372.6 | 169.8 |

The delayed path changed the terminal port prompt at token index 2.
The batch 8 greedy results matched the [earlier five-pair control](expo-batch-05.json).
Batch 32 has only the same-run control. The two batches overlap on eight prompts.
The aggregate clock includes proposals, verification, rejected-token handling, synchronization
and the final flush through the last row. It excludes prefill, host checks, hashes and continuation.
These single pairs cannot establish a speed gain.

The [five-pair attempt](expo-consistent-04.json) stopped during warmup as swap use grew.
The [stock 8-bit attempt](expo-consistent-stock.json) also stopped during prefill.
Swap use rose from 8,653 to 11,866 MiB around that attempt. Neither produced a timed pair.
No new comparison against the original 16-bit weights is available.

## HiDraft replay

[HiDraft](https://arxiv.org/abs/2612.14420) uses target attention to select distant pages for a draft.
The [prototype](../speed/c/hidraft.py) used the original pinned DFlash2 draft.
The [first loader](expo-hidraft-01.json) rejected the causal configuration.
The private loader now restores causal mode before layer construction.
It checks all five layers and strictly loads 81 tensors. It leaves the installed files intact.

The draft sees 2,047 positions. It selects 23 whole pages of 64 tokens and retains 575 recent tokens.
The score sums causal attention mass from the last eight queries at target layer 19, counting from zero.
This estimate uses dense scores even when the target uses sparse attention.
The target always runs its ordinary greedy path. It supplies the next token only after all proposals.
The draft stores projected keys and values in unified memory. There is no asynchronous page transfer.

The [completed replay](expo-hidraft-02.json) used 400 records, 6,339 prompt tokens and low thinking effort.
The target gave the correct answer and emitted 62 tokens before stopping.
The first window proposal matched the installed draft. Each round counts the anchor plus accepted tokens.
The mean below uses all 55 prefixes with seven future tokens. The round count skips consumed prefixes.

| Draft context | Rounds | Mean accepted draft tokens per complete prefix | Proposal ms, median (range) |
|---|---:|---:|---:|
| Recent window, original positions | 15 | 3.491 | 7.66 (5.80–18.12) |
| Recent window, compact positions | 15 | 3.400 | 7.39 (5.70–28.84) |
| Selected pages, compact positions | 17 | 3.473 | 8.47 (6.10–72.31) |

The clock covers selection, gathering and draft evaluation through token readback.
It excludes the first two proposals per path, target evaluation and bank updates.
These are proposal times on one trace. Live speculative throughput remains unknown.

The [first larger run](expo-hidraft-03.json) stopped at memory pressure level 2.
The [second](expo-hidraft-04.json) stopped during the 8,259-token prompt with warning memory
and fair temperature. Neither reached the longer prompts.
The current default retains only recent hidden features for the initial window check.
It uses 256-token prefill chunks and tracks coverage of the three requested records.
The completed replay used 512-token chunks and a full initial check. It predates coverage tracking.
The updated memory path and trace instrumentation still need a GPU check.

## Release requirements

The [previous panels](expo-batch.md) scored 31/32 twice on greedy and queued prefill.
Both paths solved one of three local terminal fixtures. [Splash](expo-draft.md) solved two.
Those scores cover different paths. Neither new prototype completed those suites.
Official Terminal-Bench 2.1 remains unverified. Local containers are disabled.
Require the same solved tasks, matching outputs and states, and five alternating timing pairs
before considering a change. Check each stock and custom baseline separately.

## Reproduce

Run from `tools/local-llm/serving-hillclimb`. These offline checks need no GPU.
The [audit](../speed/c/consistency_audit.py) reports timing only for five complete pairs.
It exits with code 2 for the failed delayed comparison.

```sh
python3 -m unittest -q
python3 ../speed/c/consistency_audit.py ../results/expo-consistent-02.json
python3 ../speed/c/consistency_audit.py ../results/expo-consistent-01.json
```

Use a quiet Mac on AC power. Run each job separately. Stop if a host check fails.
The probe must start in a fresh process with the default MLX settings.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/models/rt/venv-speed-c/bin/python"
out=$(mktemp -d "$HOME/models/logs/expo-consistency.XXXXXX")
../bin/gpu-lock --try "$py" ../speed/c/recurrent_probe.py "$out/normal.json"
../bin/gpu-lock --try "$py" ../speed/c/recurrent_probe.py "$out/short.json" --first 8
../bin/gpu-lock --try "$py" ../speed/c/recurrent_probe.py "$out/long.json" --first 9
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/serial.json" --serial --steps 16 --pairs 5
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/stock.json" --serial --stock --steps 16 --pairs 5
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/large.json" --serial --batch 32 --steps 16
python3 ../speed/c/consistency_audit.py "$out/large.json" --baseline ../results/expo-consistent-03.json
../bin/gpu-lock --try "$py" ../speed/c/hidraft.py "$out/window.json" --records 400 --chunk 512 --full-control
../bin/gpu-lock --try "$py" ../speed/c/hidraft.py "$out/long-replay.json" --records 520 1040 2080
```

The current verifier limits the MLX cache to 128 MiB for serial and split-delayed tests.
Earlier single pairs used the old cache limit. Compare like settings for timing.
