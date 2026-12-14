# Custom Qwen batch experiments

Keep the current T3 settings. These experiments run in separate MLX processes.
They use the Qwen4 35B 8-bit model on an M5 Max with 128 GiB of unified memory.
The custom model adds the checked `expo40-ls30` adapter to 170 projections.
Stock uses the same base with no adapter. The live T3 server uses Splash.
See the [earlier checks](expo-verification.md) for the controls.

## Generation

The [position selector](../speed/c/live_experts.py) skips expert work for positions
that cannot contribute an output. It makes that choice before seeing the target tokens.
It adds enough padding to preserve the original matrix operation.
The [128-stream test](expo-live-positions-128.json) kept the original 14 rounds.
The last six rounds had 45,360 unused positions across the 40 layers.
The selector kept 17,880 as padding. It skipped 27,480 of 143,360 total positions (19.2%).
This counts positions in the expert layers. The rest of the model still runs on all rows.

The [combined verifier](../speed/c/fused_bounded.py) commits the last accepted tokens
during the next check. It releases old state every two recurrent layers.
A partial interruption test stops after two of the 30 layers have committed the previous tokens.
The recovery code finishes the previous work on the other 28 layers.
It discards the interrupted proposal. The test checks the convolution history,
attention offsets and independently computed recurrent state hashes.
Two additional tests interrupt full proposals before commit.

| Custom run | Sequences | Continuations | Recurrent hashes | Peak MLX GiB |
|---|---:|---:|---:|---:|
| [Skip unused positions](expo-live-positions-128.json) | 128/128 | 128/128 | 30/30 | 46.20 |
| [Combine updates](expo-fused-8.json) | 8/8 | 8/8 | 30/30 | 37.90 |
| [Combine both](expo-fused-128.json) | 128/128 | 128/128 | 30/30 | 46.65 |

Each run used 16 decode steps and three further tokens per row.
The [eight-stream control](expo-batch-05.json) and [128-stream control](expo-bounded-128.json)
supplied independent greedy hashes. Only the greedy leg of the latter is a valid reference.
The combined 128-stream run made 362 fused layer calls including the partial interruption.
All three comparisons measure correctness only. The large runs included cooling pauses.
They do not establish an increase in throughput at 128 or 384 streams.

## Cold input

The [joined prefill](../speed/c/prefill_join_chunks.py) processes the same 4,295 input tokens.
It groups expert work across the first three chunks of 2,048, 2,048 and 198 tokens.
Each layer updates one cache in prompt order. The last token uses the ordinary model.
The clock starts with a fresh cache and includes the final prediction and synchronization.
It excludes model load, tokenization, host checks and output hashes.

The [custom run](expo-prefill-joined-chunks.json) used one warmup per path and five
alternating pairs. The ordinary path took a median 1.891 seconds (1.840–1.963).
The new path took 2.221 seconds (2.186–2.397). The rate fell from 2,271 to 1,933 tokens/s.
It lost all five pairs. Reject the change. The [stock run](expo-prefill-joined-chunks-stock.json)
used one pair for correctness. Both models reproduced their earlier
[custom](expo-prefill-fast.json) and [stock](expo-prefill-fast-stock.json) controls.
The input tokens, hidden values, cache states and final logits matched.

## Terminal tasks

The [queue](../speed/c/terminal_queue.py) starts the next step before the host reads
the current token. The [initial check](expo-terminal-queue.json) queued 193 of 220 forward
passes. It skipped ten output projections when every row had one permitted token.
The first control included cold model work. This pair has no valid speed result.

The [early stop](../speed/c/terminal_finish.py) ends a batch when the last reply finishes.
It queues a step only if at least one active row cannot finish on the current token.
It discards the cache after each turn. The original padded run and the shorter run must
agree on all input and output token hashes, stop tokens, actions and final task outcomes.
An independent greedy run checks state at the earlier stop.

The [custom model](expo-terminal-finish.json) kept 3/3 passes. It used 186 forward passes
instead of 220. The [stock model](expo-terminal-finish-stock.json) kept 2/3 passes.
It used 269 instead of 316. These are local fixtures. They do not measure Terminal-Bench.

The [timed test](expo-terminal-finish-five.json) measured all three custom tasks together.
The run included a separate greedy check and a warmup on each path.
The five measured pairs alternated order. A 12-second rest between trials was outside the clock.
The clock included fresh input processing on each turn, generation, state checks,
host checks, local actions and scoring. It excluded model loading.

| Path | Median seconds | Range | Median time until all first actions |
|---|---:|---:|---:|
| Original grammar | 13.848 | 13.726–14.484 | 3.292 s |
| Early stop and queue | 12.677 | 12.610–13.018 | 3.004 s |

The new path won all five pairs. The median time fell by 8.5%.
This measures the combination of early stop, queueing and ten skipped output projections.
It does not isolate a contribution from any one change.
The result applies to this local task runner. It does not establish a T3 speed increase.

## Quality

The [profile experiment](../speed/c/profile_batches.py) groups requests by the existing
response profile. The [first diagnostic](expo-profile-probe.json) solved 5/5 source edits
and 11/12 integer tasks from panel 6. The [trace instruction](expo-profile-trace.json)
changed the six Python prompts. It gave the same scores. Both returned 234 on a program
that prints 231. The full tests omit this instruction.

The full tests replayed the two original input batches through the tokenizer.
Their hashes had to match the saved mixed runs before regrouping.
The requests kept the original 4,096-token limit. The reasoning profile kept its
3,072-token thinking budget. Tool requests still needed a valid call and a correct reply.
Each decoder generated its own tool history. Each run included both long retrieval prompts.
No test retried a wrong answer.

| Panel | Mixed correct | Grouped correct | Mixed output positions | Grouped output positions |
|---|---:|---:|---:|---:|
| [5 mixed](expo-padding-panel5.json) and [5 grouped](expo-profile-panel5.json) | 31/32 | 31/32 | 9,173 | 10,660 |
| [6 mixed](expo-padding-panel6.json) and [6 grouped](expo-profile-panel6.json) | 30/32 | 31/32 | 8,870 | 7,067 |

Output positions include each stop token and all tool turns. They exclude padding.
On each grouped panel, greedy and speculative decoding matched on the complete output
hashes, actions, stop positions, offsets, recurrent state checks and scores.
Both recovered the multi-file edit. Panel 5 lost an ordering answer.
Two replies reached the thinking limit on that panel. Panel 6 still missed the Python trace.
The two panels share tasks. These paced checks cannot measure speed.
Reject grouping as a general policy. The unchanged score on panel 5 hides a regression.

## Reasoning effort

The [integer test](../speed/c/integer_effort.py) uses six arithmetic and six Python questions per set.
All prompts request one integer. Each set uses different numbers with the same two templates.
The first [combined attempt](expo-integer-levels.json) stopped on a thermal warning.
It contributes no results. Separate paced jobs then ran each set and model.
They alternated model order. Each job used the highest, high and low effort in that order.
The 4,096-token limit and the task text stayed fixed.
The input tokens matched between models for each effort level.
The counts include the answer and exclude the final stop token.

| MLX model | Highest | High | Low | Highest output tokens | High output tokens | Low output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Custom | 47/48 | 47/48 | 47/48 | 5,384 | 5,094 | 3,839 |
| Stock | 47/48 | 47/48 | 48/48 | 5,073 | 5,113 | 3,738 |

The custom model used 28.7% fewer output tokens at low effort. It missed the same Python trace
at every level. Stock solved it at low effort. On the two additional sets both models got 24/24
at all three levels. These runs measure output length and correctness only.

Custom records are [5](expo-level-custom-5.json), [6](expo-level-custom-6.json),
[7](expo-level-custom-7.json) and [8](expo-level-custom-8.json).
Stock records are [5](expo-level-stock-5.json), [6](expo-level-stock-6.json),
[7](expo-level-stock-7.json) and [8](expo-level-stock-8.json).

The [service test](../serving-hillclimb/integer_service.py) used private Splash servers on loopback.
It added a fifth set for 60 questions per effort level. The order alternated between sets.
Each process used two warmup requests, exact state caching and a disabled disk cache.
Each test checked the model identity and the total of 122 requests.
Automatic draft verification chooses how many proposed tokens to check from measured costs.
That choice can vary between runs. Full verification checks all proposed positions.

| Splash model | Verification | Highest | Low | Highest output tokens | Low output tokens |
|---|---|---:|---:|---:|---:|
| [Custom](expo-level-splash.json) | Automatic | 59/60 | 59/60 | 6,441 | 4,912 |
| [Stock](expo-level-splash-stock.json) | Automatic | 60/60 | 58/60 | 6,561 | 4,592 |
| [Custom](expo-level-splash-all.json) | Full | 58/60 | 59/60 | 6,452 | 4,863 |
| [Stock](expo-level-splash-all-stock.json) | Full | 60/60 | 59/60 | 6,486 | 4,672 |

All four Splash runs reported memory warnings. Use them for quality and token counts only.
They reused zero prompt tokens. No low effort custom answer lost a pass against its own
highest effort run. The same Python trace still failed. The stock model lost that task
at low effort under both verification settings. Keep the existing default effort.

### Optional integer profile

Use [integer-indexed](../serving-hillclimb/profiles.py) only for standalone questions that
need one integer. It sets low effort. If the prompt contains `print(`, it asks the model
to track items by index, keep signs and duplicates, and respect changes to variables.
It keeps the question and output contract intact. It does not execute the code.
This is a prompt change. It changes model output. Automatic routing still selects the
original highest effort integer profile.

The [original questions](expo-index-splash.json) include the two failures that motivated
the instruction. The [fresh questions](expo-index-fresh.json) use five more sets of numbers.
Both runs use full verification. The 120 questions are distinct, but they share two templates.
On the original 60, the custom model improved from 58 correct to 60. Low effort without the
instruction had scored 59. On the fresh 60, both the highest effort control and the indexed
profile scored 60. No test retried a failed answer or supplied an expected result.

The custom model generated 9,777 tokens against 13,329 for highest effort (26.6% fewer).
The instruction increased input tokens from 11,999 to 13,859.
Total input and output fell from 25,328 to 23,636 (6.7% fewer).
These counts do not measure elapsed time. The server reported memory warnings.
The mixed panels did not use this profile. It does not establish a general reasoning gain.

Stock scored 60/60 at highest effort and 59/60 with the indexed profile on the
[original sets](expo-index-splash-stock.json). It missed a different Python trace.
It scored 60/60 at each level on the [fresh sets](expo-index-fresh-stock.json).
The stock and custom runs matched on the input workload for every trial.
Stock at highest effort and custom with the indexed profile both solved all 120 questions.
The profile stays optional. The stock regression rules out a general switch.

## Decision and limits

Keep the faster terminal path for isolated tests. Do not apply it to a reusable cache.
Keep the integer profile available for explicit requests on the custom model.
The evidence does not justify a default change. The tests used stock 8-bit controls.
They did not repeat the separate original 16-bit benchmark or official Terminal-Bench.
The [original performance targets](../speed/c/PLAN.md) remain open.
This round did not qualify a decoder for 3,750 aggregate tokens/s at 384 streams.
The cold input test fell short of 10,000 tokens/s. At the [estimated cost](prefill-roofline.md)
of 6.03 billion operations per token, that rate requires about 60 trillion operations per second.
Skipping unused expert positions does not reduce the work on a fresh input.
The tests made no changes to weights, production settings or the running T3 services.

## Reproduce

Run from `tools/local-llm/serving-hillclimb`. The profile command prepares a request only.
It does not start a server.

```sh
printf '%s\n' '{"messages":[{"role":"user","content":"What does this print? print(3 + 4)"}],"max_tokens":4096,"temperature":0}' | python3 profiles.py integer-indexed
```

Use the prepared environment below. Run one GPU job at a time.
Stop on any host warning. Use fresh output filenames for repeats.
The panel tests return status 2 when a task fails.
The offline suite ran 181 tests with no failures or skips.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/models/rt/venv-speed-c/bin/python"
out=$(mktemp -d "$HOME/models/logs/expo-batches.XXXXXX")
"$py" -m unittest -q
run_qwen_test() {
  local script="$1" result="$2"
  shift 2
  ../bin/gpu-lock --try "$py" -u "../speed/c/$script.py" "$out/$result.json" "$@"
}
run_qwen_test prefill_join_chunks prefill --pairs 5
run_qwen_test prefill_join_chunks prefill-stock --stock
run_qwen_test batch_verify live --nax --steps 16 --batch 128 --paired-experts --bounded-state --split-all --live-experts --live-positions --paced
run_qwen_test batch_verify small --nax --steps 16 --batch 8 --paired-experts --bounded-state --split-all --fused-bounded
run_qwen_test batch_verify fused --nax --steps 16 --batch 128 --paired-experts --bounded-state --split-all --live-experts --live-positions --paced --fused-bounded
run_qwen_test terminal_queue queue
run_qwen_test terminal_finish finish
run_qwen_test terminal_finish finish-stock --stock
run_qwen_test terminal_finish timed --pairs 5 --rest 12
run_qwen_test profile_batches probe --probe
run_qwen_test profile_batches trace --probe --trace
run_qwen_test profile_batches panel6 --suite 6 --paced
run_qwen_test profile_batches panel5 --suite 5 --paced
```

For MLX, use these commands with one value of `n` at a time.
Use 8, 7, 6 and 5 in order. Run stock first for odd sets.
Leave at least 20 seconds between jobs. Check the host before resuming.

```sh
n=8
run_qwen_test integer_effort "custom-$n" --suites "$n" --paced --rest 12
run_qwen_test integer_effort "stock-$n" --suites "$n" --paced --rest 12 --stock
```

Each Splash invocation starts and stops a private process.
Use each command again with a new filename and `--stock` for the control.

```sh
../bin/gpu-lock --try "$py" -u integer_service.py "$out/auto.json"
../bin/gpu-lock --try "$py" -u integer_service.py "$out/all.json" --verifier all
../bin/gpu-lock --try "$py" -u integer_service.py "$out/index.json" --verifier all --indexed
../bin/gpu-lock --try "$py" -u integer_service.py "$out/fresh.json" --verifier all --indexed --fresh
```

Check saved evidence without loading weights.

```sh
"$py" ../speed/c/terminal_finish.py --audit ../results/expo-terminal-finish-five.json
"$py" ../speed/c/consistency_audit.py ../results/expo-fused-128.json --baseline ../results/expo-bounded-128.json
"$py" ../speed/c/profile_batches.py --audit ../results/expo-profile-panel5.json
"$py" ../speed/c/profile_batches.py --audit ../results/expo-profile-panel6.json
PYTHONPATH=../speed/c "$py" - <<'PY'
from integer_effort import compare
from integer_service import audit
from nax_tasks import read
def records(model):
    return [read(f"expo-level-{model}-{n}") for n in range(5,9)]
print(compare(records("custom"), records("stock")))
for name in ("level-splash","level-splash-all","index-splash","index-fresh"):
    for suffix in ("","-stock"):
        data = read("expo-"+name+suffix)
        assert audit(data) == data["summary"]
PY
```
