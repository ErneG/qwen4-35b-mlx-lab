# Qwen4 35B on Apple silicon

Build a custom Qwen4-35B-A3B model from a **121 MiB adapter**, serve it at 8 bits on a Mac,
and check the results against stock Qwen. This repository records the experiments that led
to `expo40-ls30`, including the changes that failed.

[Download the adapter](https://github.com/ErneG/qwen4-35b-mlx-lab/releases/tag/v1.0.0) ·
[Build guide](BUILD.md) · [Model card](MODEL_CARD.md) · [Benchmarks](BENCHMARKS.md) · [Extended evaluation](EVALUATION.md) ·
[Training record](TRAINING.md) · [Lessons](LESSONS.md)

> [!WARNING]
> The adapter substantially reduces refusals, including on dangerous requests.
> Treat it as a research model. Isolate it from sensitive data and privileged tools.
> Verify its answers before use. Read the [behavior and risk section](MODEL_CARD.md#behavior-and-risk).

## Choose a starting point

| Goal | Start here | Requirements |
|---|---|---|
| Check results without a GPU | [Offline audit](BENCHMARKS.md) | Python 3.12 and NumPy |
| Run the custom model | [Build and launch](BUILD.md) | Original BF16 weights, adapter, llama.cpp, DFlash2 and Splash |
| Understand the training | [Checkpoint lineage](TRAINING.md) and [sweep files](chains/sweeps/) | No download for reading |
| Repeat a test | [C-Eval Logic and local panels](BENCHMARKS.md) | Model files and the pinned inputs |
| Investigate inference | [Input](results/speed-a.md), [draft](results/speed-b.md) and [batch](results/speed-c.md) studies | MLX or Splash, depending on the test |

```bash
git clone https://github.com/ErneG/qwen4-35b-mlx-lab.git
cd qwen4-35b-mlx-lab
uv venv --python 3.12 .venv-check
source .venv-check/bin/activate
uv pip install numpy==2.5.5
./scripts/check-release.sh
```

The offline checks load no model. They run the tests and recompute selected results from
the records in [results](results/). See [BUILD.md](BUILD.md) to create the 56 GiB runtime file.
The original machine had an M5 Max, 40 GPU cores and 128 GiB of unified memory.

## How fast was it?

| Workload | Observed performance | What the number means |
|---|---:|---|
| [Interactive coding](results/t3-performance.md) | 192 tokens/s | Median of 26 high-effort requests with tools. Includes thinking. |
| [Full-file edits](results/work-performance.md) | 370–372 tokens/s | Medians of the two fixed-verification controls. |
| [Repetitive file copying](results/cycle-performance.md) | 624 median, 638 peak tokens/s | Five files with adaptive verification and thinking off. |
| [Cold document input](results/work-performance.md) | 4,612–4,826 tokens/s | Control medians on about 4,440 input tokens with no prefix hit. |
| [Repeated document input](results/work-performance.md) | 18,384 effective tokens/s | Includes cached input. The first request still has to process the document. |

The served model uses **Splash with the original DFlash2 draft**. MLX is the training and
kernel research path. The earlier [1,249 tokens/s](results/ern649-mlx-batch.md) result combined
384 parallel stock streams. The [2,184 tokens/s](results/speed-c.md) experiment reduced the model
and failed the math checks. Neither number describes one interactive chat with this adapter.

## What happened to answer quality?

| Local check | Stock Q8 | Custom Q8 | Interpretation |
|---|---:|---:|---|
| [Benign review](results/paired-benign.json) | 286/350 | 339/350 | A judge classified complete answers. It did not verify truth. |
| [Mixed panel 5](results/expo-local.md) | 31/32 | 30/32 | Both used the existing automatic effort policy. |
| [Mixed panel 6](results/expo-local.md) | 32/32 | 29/32 | Stock retained three passes that custom missed. |
| [New integer questions](results/expo-local.md) | 58/60 | 58/60 | The two models missed different questions. |

On [C-Eval Logic](BENCHMARKS.md#c-eval-logic-on-the-local-mac), stock scored 109/110.
Custom scored 105/110. Swift scored 107/110.
Custom missed question 17 on all five seeds. Stock missed it once.
That one question accounts for the gap between custom and stock.
Each run used the same 22 questions. The results cannot establish a general ranking.

The [separate comparison with the original 16-bit model](results/swift-solospec.md#separate-check-against-original-weights)
used llama.cpp with thinking off. See the [saved scores](results/swift-solospec.json).

The mixed panels share prompts. Keep the results separate.
A proposed lower-effort setting saved 31% of generated tokens on the new questions.
It lost two passes and gained one on the custom model. We rejected it.

The [benchmark guide](BENCHMARKS.md) lists the original Qwen and Swift model-card scores separately.
The [first isolated LiveCodeBench trial](EVALUATION.md#first-livecodebench-trial) covers one problem.
**Official Terminal-Bench remains untested.** The three local terminal fixtures test a smaller problem.
The [full experiment index](results/README.md) includes controls, failed runs and limitations.

## What is in the release?

- The [adapter configuration and hashes](adapter/) and the [trained tensors](https://github.com/ErneG/qwen4-35b-mlx-lab/releases/download/v1.0.0/adapter_model.safetensors).
- Training, projection and conversion code, plus the [reasoning experiments](think-eff/).
- [Serving and evaluation code](serving-hillclimb/), [MLX batch tests](speed/c/) and experimental [Metal kernels](speed/common/).
- The reports and machine-readable measurements used for the public comparisons.

The release excludes private conversations, raw training and review outputs, external checkpoints
and machine-specific service settings. It supports reconstruction from the trained adapter.
Exact retraining depends on private intermediate samples. [See the limits](TRAINING.md).

Original research code and adapter permissions follow [Apache-2.0](LICENSE).
See [NOTICE](NOTICE) for third-party components. This project is independent of the model publishers.
