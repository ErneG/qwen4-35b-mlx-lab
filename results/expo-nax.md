# Exact batched verification on the M5 Max

Keep the current T3 decoder. The new Metal kernel passed short full-model checks.
There is no valid end-to-end speed result yet.

## What changed

The [earlier verifier](expo-consistency-hidraft.md) changed the recurrent state.
The [new kernel](../speed/c/nax_decode.py) specializes the MLX 0.32.5 chunk-16 path for one position.
It removes the triangular solve. It preserves the matrix operations that round the gated keys and values.
It broadcasts the logarithm of the decay across the GPU lanes before exponentiation.
The first version combined those two operations. Its [outputs matched](expo-nax-02.json),
but 976,763 state elements differed on the first step. [Separate operations](expo-nax-03.json)
matched the reference on both steps.

The two-position version keeps a 16-by-128 state tile in registers.
It applies the previous accepted prefix, writes that state once, then checks two new positions.
It skips the unused final tentative state. The [runner](../speed/c/batch_verify.py)
publishes the accepted lengths after a successful transaction. It flushes pending work before
three ordinary continuation tokens. It also checks an injected abort.

The [MLX implementation](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/metal/kernels/gated_delta_update_nax.h)
shows the order of the matrix products. This experiment targets the M5 Max and its matrix hardware.
The first recurrent call uses a real prompt. Do not initialize the runtime with a one-token test.

## Full model

The [first resident run](expo-nax-batch-01.json) matched warmup output and state.
Memory pressure reached level 2 with 36.7 GiB of active MLX memory.
The [second attempt](expo-nax-batch-02.json) reached level 2 at 35.1 GiB.
Both stopped before the first timed pair. Neither supplies a speed estimate.
The [32-prompt run](expo-nax-large.json) used 22 layers with on-demand reads.
Its greedy control reproduced the [saved 32-row hashes](expo-consistent-03.json).
Memory pressure reached level 2 during the candidate abort test at 22.1 GiB.
This run does not establish 32-row verification parity.
The [retry](expo-nax-large-02.json) mapped all 40 expert layers.
The host reported a fair thermal state during prefill. The guard stopped the job.

The [lower-memory runner](../speed/c/mapped_experts.py) reads selected rows of the original
8-bit expert weights, scales and biases from the checkpoint. It keeps all 256 experts available.
The router chooses the same eight routes. The runner restores the route order before weighting.
These checks include disk reads and extra synchronization. Use them only for correctness.
The custom run with 16 mapped layers peaked at 25.18 GiB during verification.
The stock run used the same placement and peaked at 25.06 GiB.

| Model | Batch | Matching sequences | Matching state hashes | Rounds for 16 steps |
|---|---:|---:|---:|---:|
| [Custom](expo-nax-mapped-01.json) | 8 | 8/8 | 30/30 | 10 |
| [Stock](expo-nax-stock.json) | 8 | 8/8 | 30/30 | 9 |

The custom model used the checked `expo40-ls30` adapter with all 170 projections.
The stock control removed the adapter. Both used the same MLX 8-bit base.
The [audit](../speed/c/consistency_audit.py) checked each model against its own previously recorded
[custom](expo-batch-05.json) or [stock](expo-batch-stock.json) greedy control.
A sequence includes the first token, 16 decode steps and three continuation tokens.
Each state hash covers one complete recurrent layer across all rows.
These checks do not establish parity with 16-bit weights or the Splash Q8 production runtime.
They cover short prefixes. Complete terminal, coding and reasoning task scores remain unverified.

## Isolated performance

The [layer test](expo-nax-fused-02.json) used two positions held out from each of eight real prompts.
It repeated the captured inputs to form a 16-step chain. Larger batches repeat those rows.
Each path ran once for warmup. Five timed rounds alternated the order of the paths.
The clock covers building the chain, GPU execution, the final flush and synchronization.
It excludes model load, input preparation, the rest of the model, draft generation and comparison.
Each timed chain matched every output and the final FP32 state bit for bit.
The test also replaced rejected key, value and gate inputs with invalid numbers.
They did not affect the committed state or the next outputs.

The first test assumes that the target accepts every proposal. Units are milliseconds for one layer.
Each cell gives the median and range.

| Batch | Native | Fused |
|---:|---:|---:|
| 1 | 1.82 (0.49–2.56) | 0.82 (0.66–2.40) |
| 8 | 3.86 (2.91–4.92) | 4.81 (2.99–10.71) |
| 32 | 17.99 (16.91–18.68) | 13.07 (10.64–14.18) |
| 128 | 101.25 (99.03–104.57) | 59.72 (56.97–60.93) |

The small-batch ranges overlap. At batch 128, each full state is 256 MiB.
The native chain reads and writes that state 16 times. The fused chain does this nine times
including the flush. That reduces logical state traffic from 8 GiB to 4.5 GiB.
This count excludes caches and other tensors. It does not measure physical memory traffic.
The one-position variant still moves the state 16 times and showed no clear improvement at batch 128.

## Replay with rejections

The [repeat custom run](expo-nax-schedule.json) mapped 32 expert layers.
Verification peaked at 12.43 GiB of active MLX memory.
The ten rounds committed 128 decode tokens in total. The acceptance digest matches
the first custom run and the [serial reference](expo-consistent-02.json).
The [replay](expo-nax-replay.json) uses those recorded per-row lengths.
It alternates the same two real layer inputs and repeats the eight-row schedule 16 times at batch 128.
It does not represent 128 independent prompts. Its 11 state transfers per direction include the flush.

| Batch | Native ms | Fused ms | Pairs faster with fusion |
|---:|---:|---:|---:|
| 8 | 6.64 (3.92–8.21) | 11.74 (7.57–12.68) | 0/5 |
| 128 | 144.25 (132.09–150.86) | 101.47 (98.98–112.86) | 5/5 |

The clock includes work for discarded proposals. It excludes preparation of the input blocks
and gathering the accepted outputs for the bit check. The baseline drifted between experiments.
Compare paths only within the same run. At batch 128 the median layer time fell by 29.7%.
At eight rows it increased in all five pairs. Keep ordinary greedy decode for small batches.
The next full timing test needs room for resident weights and all caches.
Measure the complete verification loop through the final row. Include proposal generation and
projection costs. Rerun the same terminal fixtures and both reasoning panels before any release.

The [second replay](expo-nax-packed.json) added a third path.
It places the query and gated key in separate rows of the same matrix product.
All three paths matched every committed layer output and final state bit.
The packed variant showed no clear further gain at batch 128.
At batch eight its timing range overlapped both other paths.
This option is available only in the layer test. Add `--packed` to the replay command.

| Batch | Native ms | Fused ms | Packed ms |
|---:|---:|---:|---:|
| 8 | 5.35 (4.26–8.79) | 11.23 (7.14–15.16) | 6.93 (6.07–11.29) |
| 128 | 138.77 (129.77–141.49) | 99.52 (90.44–100.80) | 100.76 (90.76–105.46) |

## Reproduce

Run from `tools/local-llm/serving-hillclimb`. These checks read saved results without the GPU.

```sh
python3 -m unittest -q
python3 ../speed/c/consistency_audit.py ../results/expo-nax-schedule.json
python3 ../speed/c/consistency_audit.py ../results/expo-nax-stock.json
```

Use the prepared MLX environment on AC power with normal memory and temperature.
Run each command separately. Stop if a host check fails. The two layer commands use
the saved weights and the recorded eight-row schedule.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/models/rt/venv-speed-c/bin/python"
out=$(mktemp -d "$HOME/models/logs/expo-nax.XXXXXX")
../bin/gpu-lock --try "$py" ../speed/c/recurrent_probe.py "$out/layer.json" --decode
../bin/gpu-lock --try "$py" ../speed/c/recurrent_probe.py "$out/replay.json" --replay ../results/expo-nax-schedule.json
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/custom.json" --nax --steps 16 --mapped-experts 32
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/stock.json" --nax --steps 16 --stock --mapped-experts 16
../bin/gpu-lock --try "$py" ../speed/c/batch_verify.py "$out/resident.json" --nax --steps 16 --pairs 5
```
