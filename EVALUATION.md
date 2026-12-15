# Run the extended local evaluation

This is an ongoing evaluation of the three Q8 files on Apple silicon.
A prepared dataset is not a score. A complete single subject is not a full benchmark.
The [original reference tables](BENCHMARKS.md#published-reference-scores) describe different engines
and model precision. We do not submit these runs to a leaderboard.

## Scope

| Evaluation | Items per model | Repeats | Output limit | Local method |
|---|---:|---:|---:|---|
| C-Eval | 1,346 | 5 | 16,384 | All 52 validation subjects, five examples per subject |
| MMLU-Pro | 12,032 | 5 | 100,000 | All 14 categories, five examples per category |
| IFBench | 300 | 5 | 81,920 | Official strict and loose graders on visible text |
| AIME 2026 | 30 | 5 | 250,000 | MathArena integer problems, final boxed answer |
| LiveCodeBench v6 | 1,055 | 3 | 32,768 | Generate locally. Grade each program in isolation. |

The plan covers 215,115 responses. It uses the custom model, stock Qwen and Swift.
The [pinned protocols](https://github.com/UkisAI/Benchmark_configs/tree/b17d9b9f18c26b6c149471283021c42380dbbf1c/benchmarks)
supply the prompts and sampling rules. The published scripts include AIME 2024 and 2025.
For AIME 2026 we apply the same integer prompt and extraction to [MathArena 2026](https://huggingface.co/datasets/MathArena/aime_2026).
For LiveCodeBench we follow the Swift card's three trials and 32,768 token limit.
The script defaults to five trials and 100,000 tokens. This difference remains unresolved.
The exact upstream revisions from the publisher are private. Our [dataset versions](serving-hillclimb/configs/exams.json)
and [code task files](serving-hillclimb/configs/lcb.json) have fixed hashes.

We send one request at a time. Splash checks every draft row and uses exact cached states.
Temperature is 1, top-p is 0.95 and top-k is 20. Effort is xhigh except on IFBench.
IFBench uses the server default, as in the published request code.
The request seed is an input to the server. It cannot guarantee identical samples across engines.
The local engine has a different context limit and cache format from vLLM.

## Prepare a fresh run

First [build the custom model](BUILD.md) and [both controls](BENCHMARKS.md#run-the-external-logic-comparison).
The following commands require Bash, Python 3.12 and the GPU lock in this repository.
Keep the run folder private. It contains third-party data and untrusted model-generated code.

~~~bash
export RUN="$HOME/models/benchmark-runs/paired-01"
umask 077
mkdir -p "$RUN/nltk" "$HOME/models/rt"
uv venv --python 3.12 "$RUN/venv"
source "$RUN/venv/bin/activate"
uv pip install -r environments/exams.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m nltk.downloader -q -d "$RUN/nltk" punkt punkt_tab stopwords averaged_perceptron_tagger_eng
python3 serving-hillclimb/exam_run.py "$RUN" prepare
./scripts/check-release.sh
~~~

Preparation reads about 4.5 GB of LiveCodeBench JSON and checks each file.
It indexes the questions and starter code. It does not deserialize the private test objects.
It checks out the pinned [Allen Institute IFBench](https://github.com/allenai/IFBench)
implementation. The IFBench data uses ODC-BY-1.0. Follow each dataset's own terms.
Do not use the test data for training.

## Run and inspect

~~~bash
./scripts/run-exams.sh "$RUN"
~~~

The script runs in the foreground. In a second terminal set the same RUN path.
Use the status command to update the summary from the local database.

~~~bash
"$RUN/venv/bin/python" serving-hillclimb/exam_run.py "$RUN" status
touch "$RUN/PAUSE"
# To resume the waiting process
unlink "$RUN/PAUSE"
# To exit after the current request
touch "$RUN/STOP"
~~~

Remove the STOP file before restarting. Keep the same run folder to resume.
Each accepted response is committed to SQLite. The queue checks both interactive ports,
power, memory and temperature. It releases the GPU lock between batches.
The nine-second rest between requests is outside model generation.
The script stops after repeated failures. Read the session logs before restarting.
A trial interrupted three times stays incomplete. Do not remove failures to improve scores.

The queue first exercises each protocol. It then completes Logic and alternates datasets.
It rotates model order between batches. To import completed Logic records instead of repeating
them, put matching files in the run folder's `logic` directory before starting.
They must pass the original prompt, target and score checks.

## Interpretation

Inspect `status.json` for counts per seed and model. Report accuracy only when each planned seed
has the full denominator. Report truncations and interruptions. C-Eval and MMLU-Pro use the
publisher's extraction code on visible output even on a length stop. AIME and IFBench require
a clean stop. Code outputs have a null score until a separate execution grader verifies them.
Never run generated code on the inference host. Do not publish the database or raw responses.
The test records omit hidden reasoning. Partial scores cannot support a claim of no regression.

## Video-Index

The [dataset](https://huggingface.co/datasets/Video-Index/Video-Index/tree/fb63b6c93948e78e76aee9c87745bf78358d3011)
contains 840 videos. Each source has its own license. Allow 10 GB for the videos
and another 861 MiB for the BF16 projector. This file connects the vision model to the text model.
All three Q8 files use the same projector. A Q8 projector failed to load on Splash 1.7.8.

Use the converter and build environment from [BUILD.md](BUILD.md).
Run these commands before starting the queue. The converter needs the original Qwen BF16 files.

~~~bash
source .venv/bin/activate
./bin/gpu-lock --try python3 "$HOME/models/rt/llama-src/convert_hf_to_gguf.py" \
  "$HOME/models/Qwen4-35B-A3B" --mmproj --outtype bf16 --outfile "$RUN/mmproj-bf16.gguf"
source "$RUN/venv/bin/activate"
python3 scripts/prepare-video.py "$RUN"
touch "$RUN/VIDEO"
./scripts/run-exams.sh "$RUN"
~~~

The download checks every video against its SHA-256 digest.
The runner also checks the model, draft and projector against the Splash selection records.
It uses the [Video-Index protocol](https://github.com/Espere-1119-Song/Video-Index/tree/4819d9252ae177f87a134f0ceda74855847afe2a).
It samples one frame per second with a limit of 512 frames and a short side of at most 224 pixels.
It sends frames before the question. A size rejection can reduce the frame count.
The local settings use JPEG quality 95, temperature zero, thinking off and at most 512 output tokens.
Each question also runs four times without frames. These trials use fixed option orders.

The video plan adds 12,600 requests. Each fourth batch uses video while both queues have work.
Use the following command after the first video batch starts.

~~~bash
python3 serving-hillclimb/video_exam.py "$RUN" --status
~~~

The report withholds the gain until a model has all five responses for all 840 questions.
Divide video successes by 840 and blind successes by 3,360. Subtract the blind percentage
from the video percentage to get the gain in percentage points.
We cannot confirm that the Qwen card used these exact settings.

## First LiveCodeBench trial

The [execution record](results/lcb-v6-first-trial.json) covers the first problem in the fixed queue,
Codeforces 1873_A at seed 0. Custom passed. Stock and Swift failed. All three stopped normally.
The two failed programs allowed only one position to differ. A single swap can change two positions.
Custom handled that case. This checks the grading process on one problem.
It gives no estimate of the full benchmark score.

The first image could not read the grader as the restricted user. No program ran.
The revised image sets read permissions inside the image and checks imports before grading.
We recorded the three results only after the worker completed each trial.

## Code execution and remaining coverage

The generation process never runs the solutions. To prepare one private LiveCodeBench trial
after its generation, use the example below. It checks the source file, question and prompt hash.
It writes one JSON file in the private packets directory. The file contains untrusted code and tests.
Keep it out of Git. The command does not assign a score.

~~~bash
for role in updated stock swift; do
  python3 serving-hillclimb/lcb_packet.py "$RUN" 1873_A "$role" 0
done
~~~

For larger runs, count the problems with three ungraded answers at the same seed.
The second command prepares up to eight groups. It prints one line of JSON per group.
Each line contains the problem ID, seed and packet hashes in custom, stock and Swift order.

~~~bash
python3 serving-hillclimb/lcb_batch.py "$RUN"
python3 serving-hillclimb/lcb_batch.py "$RUN" --prepare 8 > "$RUN/pending.jsonl"
~~~

The [batch tool](serving-hillclimb/lcb_batch.py) skips incomplete groups and previously graded groups.
It stops if only some grades exist. It checks existing packets before reuse.
Within one process, it reuses a file hash while the file identity, size and timestamps stay the same.
A new process checks the source again. Keep one result directory per group.
Only import a group after all three workers finish.

Use a disposable isolated worker for the [pinned LiveCodeBench grader](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24).
The upstream loader can deserialize private test objects. Keep that step in the worker.
Give the worker one trial, no host files, no credentials and no network.
The published grader allows ten seconds per test. Record infrastructure failures separately.

The [worker files](environments/lcb-worker/) require the upstream `lcb_runner/benchmarks`,
`lcb_runner/evaluation` and `LICENSE` from the linked revision in the build directory.
Keep the packets outside that directory. The worker reads one JSON packet from standard input.
We used an isolated Linux VM with two CPU cores, 12 GiB of RAM and no host shares.
Each trial used a fresh container with one CPU, 3 GiB of RAM, a read-only root,
a 256 MiB temporary directory, no network and no added privileges.
The worker user was 65534. The outer timeout was 660 seconds.
The image ID identifies this build. The base image and transitive dependencies can change.

Keep one private result directory per problem and seed. Store the image ID in `image`
and each worker's standard output in `<packet hash>.out`. Only accept a successful worker exit
with exactly one `RESULT <packet hash> <0 or 1>` line. Verify the hash against the input.
Write the hash and grade separated by one space to `checked.txt`, one line per model.
Use the following commands on the inference host to import the checked results.

~~~bash
python3 serving-hillclimb/lcb_import.py "$RUN" "$RESULT_DIR" 1873_A 0
python3 serving-hillclimb/exam_run.py "$RUN" status
~~~

The importer checks all three packets against the original data and generated programs.
It rejects missing or conflicting grades. Repeating the same import leaves the grades unchanged.
The report counts saved responses under `done` and scored responses under `graded`.
A seed is complete only when both counts reach the full size of that suite.

| Benchmark | What remains |
|---|---|
| Terminal-Bench 2.1 and DeepSWE 1.1 | The task sets have 89 and 113 tasks respectively. They need isolated execution with the matching agent and verifier. |
| NL2Repo | The public setup needs an isolated OpenHands runtime. |
| GPQA-Diamond and APEX Agents | The datasets require access approval. |
| Terminal Bench 4.1, FrontierCode-AA 2.0, AA-Briefcase and AutomationBench-AA | We lack the matching Artificial Analysis environments. Terminal-Bench 2.1 is a different test. |
| HealthBench Professional | We lack the matching clinical evaluation and judge. |
| Chartography v1.1 | The public preview has two of 100 examples. It cannot give a complete score. |
| Work360 | The model card describes an internal evaluation. |

The full runs are in progress. The [Logic records](BENCHMARKS.md#c-eval-logic-on-the-local-mac)
cover all five seeds of one subject. We have no complete extended suite scores yet.
