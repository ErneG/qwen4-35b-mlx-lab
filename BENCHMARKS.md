# Reproduce the measurements

Start with the saved records. They let you check the calculations without a model.
Run commands from the repository root with Python 3.12. Use a new directory for new runs.
Never overwrite a reference file.

```bash
uv venv --python 3.12 .venv-check
source .venv-check/bin/activate
uv pip install numpy==2.5.5 pyarrow==26.0.1
./scripts/check-release.sh
```

This runs the offline tests, checks the shell launchers and recomputes selected headlines.
The [auditor](scripts/check-results.py) checks model identities, matched workload,
exact answers, timing order and saved output hashes where the corresponding record supports them.
The [latest report](results/expo-local.md) lists additional cache and continuation audits.

## Which numbers can you compare?

| Measurement | Denominator | Main limitation |
|---|---|---|
| [Interactive generation](results/t3-performance.md) | Output tokens after the first emission per second of generation | Includes thinking and tool arguments. Private session logs are excluded. |
| [Cold prefill](results/work-performance.md) | New input tokens per second on documents with zero cached tokens | Different from effective throughput on a repeated prompt. |
| [Full-file copy](results/cycle-performance.md) | Output tokens per second, thinking disabled | Most output already occurred in the source. |
| [Batch generation](results/ern649-mlx-batch.md) | Tokens across all simultaneous sequences per second | Earlier 384-stream result used stock weights. |
| [Paired task score](results/expo-local.md) | Exact passes over the same requests, including tool follow-ups | Some panels share prompts. They cannot be pooled as independent evidence. |

The performance tests used one private server at a time. They exclude model loading unless stated.
For new measurements, report the machine, engine, quantization, prompt length, cache hits, thinking
level, output length, concurrency, warmup count, median and range. Alternate the order of paired runs.
Check the answers and record failures. Never count cooldown runs as speed measurements.

## C-Eval Logic on the local Mac

We ran all 22 Logic validation questions on three Q8 models with Splash 1.7.8.
Each model saw the same prompts and sampling settings for each seed.
The token columns show means per answer across all five seeds. Output includes thinking.

| Model | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Correct | Output tokens | Thinking tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock Qwen | [22](results/ceval-logic-stock-0.json) | [22](results/ceval-logic-stock-1.json) | [22](results/ceval-logic-stock-2.json) | [22](results/ceval-logic-stock-3.json) | [21](results/ceval-logic-stock-4.json) | 109/110 | 517.6 | 359.1 |
| Custom expo40-ls30 | [21](results/ceval-logic-updated-0.json) | [21](results/ceval-logic-updated-1.json) | [21](results/ceval-logic-updated-2.json) | [21](results/ceval-logic-updated-3.json) | [21](results/ceval-logic-updated-4.json) | 105/110 | 582.2 | 399.7 |
| Swift | [21](results/ceval-logic-swift-0.json) | [22](results/ceval-logic-swift-1.json) | [21](results/ceval-logic-swift-2.json) | [21](results/ceval-logic-swift-3.json) | [22](results/ceval-logic-swift-4.json) | 107/110 | 418.1 | 330.3 |

All 15 runs finished without truncation. Stock missed question 17 on seed 4.
Custom missed question 17 on all five seeds.
Swift missed question 17 on seeds 0 and 2. It missed question 11 on seed 3.
The same 22 questions appear in each run. These results cannot establish a general ranking.

We ran one model at a time. Custom ran first on seeds 0 and 2, followed by stock and Swift.
Stock ran first on seeds 1 and 3. Custom ran second on seed 1. Swift ran second on seed 3.
Swift ran first on seed 4, followed by custom and stock.
Seeds 2 through 4 used the [extended queue](EVALUATION.md).
We checked the saved answers and token counts against the validation labels and server logs.
The records for seeds 2 through 4 omit startup and memory measurements.

We excluded the first custom attempt. The host changed from nominal to fair thermal state.
The server stopped before the final identity check. We repeated the complete run.
The recorded runs include cooling pauses. Do not derive speed from their elapsed time.

## Run the external Logic comparison

[C-Eval](https://huggingface.co/datasets/ceval/ceval-exam/tree/617524a00b307ff6f9933702f724131fe12ca7ce/logic)
has 52 subjects. This comparison uses **one complete subject**, Logic.
It uses all five development examples and 22 validation questions in dataset order.
The [public protocol](https://github.com/UkisAI/Benchmark_configs/blob/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks/ceval.py)
specifies the prompt and the last exact `答案：A` through `答案：D` marker.
The [shared settings](https://github.com/UkisAI/Benchmark_configs/blob/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks/common.py)
use temperature 1, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1.
The runner requests xhigh effort and 16,384 output tokens. It sends effort in the Splash request field.
It logs the prediction, prompt hash, token counts, stop reason and model identity.
It saves no model reasoning or question text. Seeds are request parameters. Different backends can sample differently.

Fetch only the two pinned data files. Verify the saved runs first.

```bash
./scripts/fetch-ceval.sh
python3 scripts/score-ceval.py --include-swift --seed-count 5
```

For new runs first [build the custom model](BUILD.md).
Activate `.venv` from the build guide for this step. The baseline needs a second GGUF. Use the same checkout and conversion environment.
This stock export omits the native prediction head. Both servers use the same external draft.
Keep a record of any difference in conversion flags.

```bash
m="$HOME/models"
mkdir "$m/Qwen4-35B-A3B-GGUF-local"
./bin/gpu-lock --try python3 "$m/rt/llama-src/convert_hf_to_gguf.py" \
  "$m/Qwen4-35B-A3B" --outtype q8_0 --no-nextn \
  --outfile "$m/Qwen4-35B-A3B-GGUF-local/Qwen4-35B-A3B-Q8_0.gguf"
```

Use the check environment for the following commands. Stop your own foreground server.
The harness checks for idle servers on ports 8300 and 8301 and starts its own on port 8359.
It needs AC power and a quiet Mac. It checks memory, swap and thermal state.
It refuses another running job and never stops another user's service.
The [configuration](serving-hillclimb/configs/paired.json) pins target identities from the reference engine.
An identity mismatch can indicate different metadata, weights, quantization or a different draft.
Investigate it before recording a new reference. Do not edit historical results.

```bash
source .venv-check/bin/activate
mkdir -p "$HOME/models/rt" .scratch/repeat
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for role in updated stock; do
  ./bin/gpu-lock --try python3 serving-hillclimb/ceval_logic.py \
    .scratch/ceval ".scratch/repeat/ceval-logic-$role-0.json" \
    --role "$role" --seed 0 --rest 9 || exit 1
done
python3 scripts/score-ceval.py --results .scratch/repeat
```

To include Swift, use an APFS volume and the build environment.
The first command downloads changed tensor ranges from the [pinned Swift release](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/b4be5d497ee6c2ac6312aa32f88fdfead364422e).
It uses verified stock weights to reconstruct the remaining bytes. The next command checks
all 34 Swift shards. Then build and verify the separate Swift Q8 copy.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./bin/gpu-lock --try python3 serving-hillclimb/swift_weights.py .scratch/swift-meta
./bin/gpu-lock --try python3 serving-hillclimb/verify_swift.py .scratch/swift-meta
./bin/gpu-lock --try python3 serving-hillclimb/swift_q8.py
./bin/gpu-lock --try python3 serving-hillclimb/swift_q8.py --verify
source .venv-check/bin/activate
./bin/gpu-lock --try python3 serving-hillclimb/ceval_logic.py .scratch/ceval \
  .scratch/repeat/ceval-logic-swift-0.json --role swift --seed 0 --rest 9
python3 scripts/score-ceval.py --results .scratch/repeat --include-swift
```

For a five-seed extension use seeds 0 through 4 with matching filenames and `--all-seeds`.
Use `--include-swift` only when all matching Swift records exist.
See the [separate Swift study](results/swift-solospec.md) for its source and conversion checks.
The small comparison is sensitive to individual answers. One changed answer moves the score by 4.55 percentage points.
Do not compare this score with an overall C-Eval percentage.

## Reproduce the local panels

Use the same stock and custom files. Each panel runs two policies. A pass requires the correct
final answer, a valid stop and a valid tool exchange when requested. Tool results are simulated.

```bash
mkdir -p .scratch/panels
for suite in 5 6 transfer; do
  for role in updated stock; do
    suffix=''; flag=''
    if [ "$role" = stock ]; then suffix=-stock; flag=--stock; fi
    ./bin/gpu-lock --try python3 serving-hillclimb/profile_transfer.py \
      ".scratch/panels/expo-broad-$suite$suffix.json" --suite "$suite" $flag \
      --rest 6 --case-rest 2 || exit 1
  done
done
PYTHONPATH=serving-hillclimb python3 -c 'from pathlib import Path; import profile_compare as p; print(p.read(Path(".scratch/panels")))'
```

## Compare against original BF16 weights

The [original precision study](results/swift-solospec.md#separate-check-against-original-weights)
used a separate engine and ten short tasks with thinking disabled.
The [record](results/swift-solospec.json) contains the task outcomes under `llama_quality`.
The offline check verifies the prompt hash and recomputes pass counts and changes.

| Original BF16 | Stock Q8 | Custom Q8 | Swift Q8 |
|---:|---:|---:|---:|
| 6/10 | 5/10 | 5/10 | 7/10 |

Stock and custom Q8 both lost the same arithmetic task against BF16.
All four models missed three Python tasks. This test cannot separate quantization effects
from the effects of training. Use the paired Q8 controls to isolate the adapter.

To repeat the [original test](serving-hillclimb/PLAN.md#original-16-bit-weights), first build all three Q8 files.
Use the build environment. The script expects `llama-server` from
[llama.cpp b13077](https://github.com/ggml-org/llama.cpp/releases/tag/b13077) at
`~/models/rt/llama-b13077/llama-b13077/llama-server`. Allow another 112 GB of temporary space.
This is a high-memory check. The first attempt stopped under critical memory pressure.

## How to extend the comparison

Use the [extended local evaluation guide](EVALUATION.md) for all 52 subjects and the other text suites.

For the full C-Eval protocol use the [publisher harness](https://github.com/UkisAI/Benchmark_configs/tree/b17d9b9f18c26b6c149471283021c42380dbbf1c).
The local Logic runner intentionally rejects other subjects. A full pass requires 6,730
responses per model before retries. Run all 52 subjects with the same five seeds on every model.
Pair outcomes by subject, question and seed. Calculate each seed's score across 1,346 items.
Then take the mean across seeds. Report missing items and errors.

Record the dataset revision and split, prompt template, sampling parameters, model revision
and precision, serving engine, grader and scoring rule. Keep the task list fixed.
Count missing, truncated and invalid responses. Publish both lost and gained task IDs.
Never substitute the publisher's base score for a matching local control.

## Published reference scores

These two tables contain the publishers' numbers. Neither publisher evaluated the released adapter.
Different harnesses, task sets, precision and budgets prevent direct comparison.
A missing local result means untested. It never means zero.

### Qwen model card

[Source card](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
and [score image](https://qianwen-res.oss-cn-beijing.aliyuncs.com/qwen4-35ba3b/score.png).
The table keeps the units from the chart.

| Benchmark | Qwen4 35B | What a matched run needs |
|---|---:|---|
| DeepSWE v1.1 | 61.8 | Isolated task environments and the matching agent |
| Terminal Bench 4.1 | 21.2 | Matching Artificial Analysis harness and isolated runner |
| FrontierCode-AA 2.0 | 16.1 | Artificial Analysis protocol |
| NL2Repo | 51.7 | Repository builds and isolated execution |
| Work360 | 42.9 | Qwen internal evaluation |
| APEX Agents v1.1 | 59.0 | Mercor evaluation |
| AA-Briefcase v1.1 | 1,486 Elo | Matching opponent pool and rating procedure |
| AutomationBench-AA | 57.9 | Artificial Analysis task environment |
| HealthBench Professional | 47.4 | Matching clinical rubrics and grader |
| GPQA | 86.9 | Confirm exact split, sampling and grader |
| Chartography | 27.8 | Vision pipeline and matching pixel budget |
| VideoIndex | 52.9 | Video pipeline and matching sampling |

### UkisAI Swift model card

[Source card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/b4be5d497ee6c2ac6312aa32f88fdfead364422e)
and [protocols](https://github.com/UkisAI/Benchmark_configs/tree/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks).
The publisher used BF16 on vLLM with 262,144 context and xhigh reasoning.
Most single-turn scores average five seeds. The table follows the card's per-benchmark run counts.

| Test | Qwen base | Swift | Protocol detail |
|---|---:|---:|---|
| Terminal-Bench 2.1 | 70.11% | ~77.12% | Five trials per task, 200,000 tokens |
| DeepSWE v1.1 | 52.21% | 53.39% | Three trials per task |
| GPQA-Diamond | 87.07% | 87.17% | 100,000 output tokens |
| MMLU-Pro | 84.91% | 84.48% | 100,000 output tokens |
| C-Eval | 91.77% | 92.20% | All 1,346 validation items, five seeds |
| IFBench | 43.80% | 44.60% | 81,920 output tokens |
| AIME 2026 | 94.00% | 95.33% | 250,000 output tokens |
| LiveCodeBench | 65.03% | 72.16% | Three paired runs, 32,768 output tokens |

The official [terminal run](results/terminal-bench-plan.md) remains pending.
The local Mac uses a text-only Q8 service. It cannot reproduce the publisher's BF16 vLLM setup.
Do not execute generated code or repository tasks on the inference host.
Run them on an isolated machine with a private test endpoint.
The published configuration repository omits its exact upstream environment pins.
New results must identify the revisions they actually used.
