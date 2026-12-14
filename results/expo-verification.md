# Custom Qwen verification on 14 December 2026

Keep the current T3 decoder. The new tool grammar solved all three local terminal tasks.
The padding correction restored the 128-row continuation check.
The batch and prefill changes did not pass the speed checks.

The Mac has an M5 Max, 18 CPU cores and 128 GiB of unified memory.
The MLX runtime loaded the Qwen4 35B 8-bit base.
The custom runs checked the digest of the `expo40-ls30` adapter and all 170 projections.
The stock controls used the same base without the adapter.
T3 runs Splash with a separate 8-bit file. These tests did not change that service.

## Terminal tasks

The [ordinary custom run](expo-protocol-02.json) solved the port task.
It produced malformed markup on sorting and renaming.
[Stopping at the first valid call](expo-protocol-nax.json) still solved only the port task.
[Closing a complete function](expo-protocol-closed.json) also missed both tasks.
The [first attempt](expo-protocol-custom.json) stopped at a module import. It has no score.

The [grammar](../speed/c/terminal_protocol.py) activates only after the model chooses
a tool call as its first visible text. The tool must disable parallel calls.
It must declare one string argument with a fixed set of values.
The grammar encodes all allowed calls. The target model selects the most likely legal next token.
The grammar has no task names, expected actions or answers.
It leaves reasoning and plain text alone. A mixed text and tool reply still fails.
The [task runner](../serving-hillclimb/draft_terminal.py) checks the sequence of actions,
command status and exact final text. Each test has a new temporary directory.
These are three small local tasks. They do not measure official Terminal-Bench performance.

| Model and policy | Port | Rename | Sort |
|---|---|---|---|
| [Stock, ordinary or stop at first call](expo-protocol-stock.json) | Pass | Fail | Fail |
| [Stock, close complete function](expo-protocol-closed-stock.json) | Pass | Fail | Fail |
| [Stock, grammar](expo-protocol-grammar-stock.json) | Pass | Pass | Fail |
| [Custom, ordinary or stop at first call](expo-protocol-02.json) | Pass | Fail | Fail |
| [Custom, grammar](expo-protocol-grammar.json) | Pass | Pass | Pass |
| [Custom, grammar and speculation](expo-protocol-grammar-nax.json) | Pass | Pass | Pass |

Each grammar run on the custom model made eight valid calls.
The [greedy repeat](expo-protocol-grammar-repeat.json) reproduced all three passes.
The [repeat with the padding fix](expo-protocol-grammar-final.json) also matched the greedy run.
All actions, output token hashes, stop positions, offsets and recurrent state hashes matched
between greedy and speculative decoding under this rule. This is a separate generation policy.
It changes tokens relative to the original policy. It does not qualify as a lossless speed change.

## Generation

The [live expert path](../speed/c/live_experts.py) skips routed projections on rows that
have already committed all requested tokens. The combined experiment also skips the final
draft when no row can accept another proposal. All 40 layers retain the original router.
The [custom comparison](expo-live-tail.json) used eight prompts and 16 steps per prompt.
It matched the [independent greedy reference](expo-batch-05.json), including three continuation
tokens and all 30 recurrent state hashes. The [stock check](expo-live-tail-stock.json) matched
its own [reference](expo-batch-stock.json) in a single pair.

The first eight rounds committed 118 of 128 tokens. Two more rounds committed ten.
The new path removed eight of 80 row slots in the routed part of each layer.
That saved 320 pairs of row projections across 40 layers. The rest of the model still ran
for the whole batch. The stock run saved 120 such pairs.

The clock covers the full generation loop, proposals, cache updates, final flush and synchronization.
It excludes host checks between windows, hashing, model load and the three continuation steps.
The total adds fresh prefill. Both paths ran a warmup and five alternating pairs.
Each row gives the median and range. Throughput combines eight streams.

| Path | Tokens/s | Generation seconds | Total seconds |
|---|---:|---:|---:|
| Greedy | 169.9 (144.3–173.3) | 0.753 (0.738–0.887) | 2.312 (2.116–2.801) |
| Live experts and final draft skip | 137.1 (59.6–159.2) | 0.933 (0.804–2.148) | 2.473 (2.317–6.054) |

Greedy won all five generation pairs. The fourth pair had high variation.
Do not use the median gap to predict a general slowdown. Keep greedy at this size.

The [repeat after the padding correction](expo-padding-live.json) matched all outputs
and states. The combined change still lost all five generation pairs. Its median throughput
was 8.6% lower. These ranges exclude a speed gain on this workload.
The [stock repeat](expo-padding-stock.json) again matched its independent greedy reference.

| Path | Tokens/s | Generation seconds | Total seconds |
|---|---:|---:|---:|
| Greedy | 180.0 (176.7–181.5) | 0.711 (0.705–0.724) | 2.135 (2.083–2.178) |
| Live experts and final draft skip | 164.6 (152.8–166.7) | 0.778 (0.768–0.838) | 2.205 (2.146–2.453) |

## Cold prefill

The [prefix test](../speed/c/prefill_fast.py) omits ranking where all complete attention blocks fit.
It shortens the list of empty slots in the first 2,048 tokens. It preserves the reduction order.
Both paths process all 4,295 tokens in four chunks. Each starts with a fresh cache.
Both synchronize hidden outputs, cache state and the last logits in the timed region.
The clock excludes model load, tokenization, host checks and output hashes.
All hashes matched on the [custom run](expo-prefill-fast.json) and the [one-pair stock check](expo-prefill-fast-stock.json).

Five alternating custom pairs followed warmup. The control median was 2.089 s (1.919–2.226).
The candidate median was 2.045 s (1.925–2.506). This gives 2,056 and 2,101 input tokens/s.
The candidate won two pairs. The difference is inconclusive.
Only the first chunk changed. Its control median was 0.860 s out of 2.089 s for the full input.
Even zero time for that chunk would leave most work in place.

## Memory and continuation

The [bounded verifier](../speed/c/batch_verify.py) writes accepted recurrent state for two
layers at a time before each new transaction. Its [Metal kernel](../speed/c/nax_decode.py)
returns activations without another state copy during verification.
At 128 rows, each layer holds 256 MiB of recurrent state. A second full set would use 7.5 GiB.
Each test checks rollback before the first round and after the first mixed acceptance.
It checks all attention offsets, 30 recurrent state hashes and three further greedy tokens.
These single-pair runs measure correctness only. The 128-row runs include cooling pauses.

| Run | Complete sequences | Recurrent hashes | Candidate peak MLX GiB |
|---|---:|---:|---:|
| [8 rows](expo-bounded-8.json) | 8/8 | 30/30 | 37.90 |
| [32 rows](expo-bounded-32.json) | 32/32 | 30/30 | 39.46 |
| [128 rows](expo-bounded-128.json) | 86/128 | 0/30 | 46.15 |
| [128 rows with split projections](expo-bounded-128-split.json) | 120/128 | 30/30 | 46.18 |

The [split path](../speed/c/consistent.py) evaluates dense and adapter products one position at a time.
All 128 prefixes matched through 16 generation steps. Eight rows first differed in the next three steps.
Both 128-row greedy controls reproduced the same output and state hashes.
The [earlier interrupted run](expo-paired-128-paced.json) had the same greedy hashes.
It supplies no candidate result.

### Cache checks

The [alignment experiment](expo-align-8.json) removes only leading padding shared by all rows.
The audit subtracts positions the transaction already removed when every row rejected them.
At eight rows this left three padding positions to remove. The continuation matched.
At [128 rows](expo-align-128.json) it left ten. All 30 history hashes and ten attention hashes
matched for valid positions. Twelve continuations differed. [Clearing inactive slots](expo-rebuild-128.json)
and rebuilding both attention caches reproduced those same differences.

The [first continuation trace](expo-trace-128.json) compared the first ordinary forward pass.
The starting token, position data, padding, embedding and outputs of layers 0 through 6 matched.
The first difference appeared at layer 7, the second full-attention layer.
The output logits differed. The failed check rules out this path at 128 rows.

### Padding correction

The [next trace](expo-trace-block.json) isolated the first change inside layer 7.
Its attention input, positions and mask matched. Its attention output differed.
Split attention had saved each layer's left padding before speculative verification
discarded rejected positions. Ordinary Qwen4 refreshed only the first attention layer.
The other layers could use stale padding even when the underlying keys and values matched.

The [verifier](../speed/c/batch_verify.py) now removes the derived padding from each layer
after a commit or abort. Each layer then reads the current padding.
The [corrected run](expo-padding-128.json) matched all 128 sequences, all 30 recurrent
hashes, all 40 layer outputs on the first continuation step and the final logits.
The acceptance schedule did not change. The peak MLX allocation was 46.18 GiB.
The [8-row](expo-padding-8.json) and [32-row](expo-padding-32.json) checks also passed.
The [128-row repeat](expo-padding-128-simple.json) omitted alignment, rebuilding and tracing.
It reproduced all output and state hashes. The correction needs no cache rebuild.

The 128-row run used 14 rounds. Six rounds after the first row finished committed only
342 of 2,048 tokens. In total 526 of 1,792 row slots committed zero tokens.
This identifies wasted work. It does not measure a speed benefit at 128 rows.

## Reasoning and code

Both runs kept the original prompts, scoring rules and 4,096-token output budget.
The [earlier first panel](expo-nax-panel5-paced.json) and [earlier second panel](expo-nax-panel6-paced.json)
predate the padding correction. The selector rejects those records for the revised verifier.
The repeats after the correction reproduced every turn on both paths.
The reasoning profile reserves the last 1,024 tokens for the answer.
Each run used an independent greedy pass and a speculative pass.
Cooling breaks make the times unsuitable for speed comparisons.
The [first panel](expo-padding-panel5.json) scored 31/32 on both paths.
The [second panel](expo-padding-panel6.json) scored 30/32 on both.
The panels share tasks. Do not treat them as 64 independent checks.
All output hashes, stop tokens, checkpoint states, attention offsets and task scores agreed.
The paired expert code ran 8,760 times on the first panel and 8,800 on the second.

Both paths missed the same multi-file edit on both panels.
The saved MLX and Splash controls had solved this edit.
On the first panel both paths solved an ordering task the saved MLX control had missed.
On the second panel both paths also missed a Python trace.
The earlier MLX controls used a shorter warmup. That can affect arithmetic.
The results do not prove which change caused the lost edit.
The grammar experiment uses separate terminal tasks. It does not repair the panel scores.

### Source edits in a separate batch

The [source probe](../speed/c/source_probe.py) used the five shared source edits and five new cases.
Each batch had ten prompts and a 1,024-token limit. There were no retries.
The same effort level used the same input tokens across models. Both models ran low effort first.

| Model | Low effort correct | Low reasoning tokens | High effort correct | High reasoning tokens |
|---|---:|---:|---:|---:|
| [Custom](expo-source-effort.json) | 10/10 | 1,110 | 9/10 | 1,934 |
| [Stock](expo-source-effort-stock.json) | 8/10 | 546 | 7/10 | 1,902 |

The high effort stock run exhausted the token budget on one task. It counts as a failure.
Keep low effort for this source profile. These are single passes on small batches.
The custom model solved the multi-file edit in both passes. The mixed panels already used low
effort for that request. The smaller batch does not establish a fix for the mixed panels.

## Reproduce

Run from `tools/local-llm/serving-hillclimb`. Use the prepared MLX environment.
Use a fresh output directory. Keep both T3 servers idle with weights released.
Run each GPU command separately. Stop on any host warning.
The panel checks and the failed continuation checks return status 2.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
py="$HOME/models/rt/venv-speed-c/bin/python"
out=$(mktemp -d "$HOME/models/logs/expo-check.XXXXXX")
"$py" -m unittest -q
run_qwen_test() {
  local script="$1" result="$2"
  shift 2
  ../bin/gpu-lock --try "$py" -u "../speed/c/$script.py" "$out/$result.json" "$@"
}
run_qwen_test terminal_protocol ordinary
run_qwen_test terminal_protocol stock --stock
run_qwen_test terminal_protocol serial --mode serial --nax
run_qwen_test terminal_protocol close --mode constrained
run_qwen_test terminal_protocol close-stock --mode constrained --stock
run_qwen_test terminal_protocol grammar --mode grammar
run_qwen_test terminal_protocol grammar-repeat --mode grammar
run_qwen_test terminal_protocol grammar-stock --mode grammar --stock
run_qwen_test terminal_protocol grammar-nax --mode grammar --nax
python3 ../speed/c/terminal_protocol.py --audit "$out/grammar.json" --compare-nax "$out/grammar-nax.json"
run_qwen_test batch_verify live --nax --steps 16 --pairs 5 --paired-experts --live-experts --short-tail
run_qwen_test batch_verify live-stock --nax --steps 16 --paired-experts --live-experts --short-tail --stock
run_qwen_test prefill_fast prefill --pairs 5
run_qwen_test prefill_fast prefill-stock --stock
run_qwen_test batch_verify bounded-8 --nax --steps 16 --paired-experts --bounded-state --split-all
run_qwen_test batch_verify bounded-32 --nax --steps 16 --paired-experts --bounded-state --batch 32 --split-all
run_qwen_test batch_verify bounded-128 --nax --steps 16 --paired-experts --bounded-state --batch 128 --paced
run_qwen_test batch_verify split --nax --steps 16 --paired-experts --bounded-state --batch 128 --paced --split-all
run_qwen_test batch_verify align-8 --nax --steps 16 --paired-experts --bounded-state --split-all --align-cache
run_qwen_test batch_verify align-128 --nax --steps 16 --paired-experts --bounded-state --batch 128 --paced --split-all --align-cache
run_qwen_test batch_verify rebuild --nax --steps 16 --paired-experts --bounded-state --batch 128 --paced --split-all --align-cache --rebuild-cache
run_qwen_test nax_tasks panel-6 --suite 6 --paired-experts --paced
run_qwen_test nax_tasks panel-5 --suite 5 --paired-experts --paced
run_qwen_test source_probe source
run_qwen_test source_probe source-stock --stock
```

The following commands check saved runs without loading the model.
The timing and panel checks report failed release conditions.

```sh
python3 ../speed/c/terminal_protocol.py --audit ../results/expo-protocol-grammar-repeat.json --compare-nax ../results/expo-protocol-grammar-nax.json
python3 ../speed/c/consistency_audit.py ../results/expo-live-tail.json
python3 ../speed/c/consistency_audit.py ../results/expo-live-tail-stock.json
python3 ../speed/c/consistency_audit.py ../results/expo-padding-live.json
python3 ../speed/c/consistency_audit.py ../results/expo-bounded-32.json --baseline ../results/expo-consistent-03.json
python3 ../speed/c/consistency_audit.py ../results/expo-align-128.json --baseline ../results/expo-bounded-128.json
python3 ../speed/c/consistency_audit.py ../results/expo-rebuild-128.json --baseline ../results/expo-bounded-128.json
python3 ../speed/c/consistency_audit.py ../results/expo-trace-block.json --baseline ../results/expo-bounded-128.json
python3 ../speed/c/consistency_audit.py ../results/expo-padding-128.json --baseline ../results/expo-bounded-128.json
python3 ../speed/c/consistency_audit.py ../results/expo-padding-128-simple.json --baseline ../results/expo-bounded-128.json
python3 ../speed/c/nax_tasks.py --audit ../results/expo-padding-panel5.json
python3 ../speed/c/nax_tasks.py --audit ../results/expo-padding-panel6.json
```
