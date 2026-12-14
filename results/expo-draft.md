# Keep the current DFlash2 draft

The trained draft failed the release check. The custom Q8 target and T3 settings stayed unchanged.
The private test used Splash 1.7.8 on an M5 Max with 128 GiB of memory.
The [release check](expo-gate.json) records each blocker. It does not install a model.

## Terminal and answer quality

The [local terminal test](expo-terminal-01.json) used five alternating pairs and a final control.
Each task started in a new temporary directory. The model chose fixed actions.
The test measured time from the first request through the final answer, including checks before each request.
It excluded server startup. No command text from the model ran in a shell.

| Task | Original draft | Trained draft |
|---|---:|---:|
| Port lookup, fix and test | 6/6 | 5/5 |
| Rename across three files and run | 0/6 | 0/5 |
| Numeric sort with duplicates | 6/6 | 5/5 |

The port task took a median of 1.219 s (1.209–1.231) with the original and 1.281 s (1.257–1.325) with the candidate.
The candidate emitted 156 tokens against 146 in the first pair. The sort took 1.039 s (1.021–1.094) and 1.030 s (1.010–1.120).
A separate inspection reproduced the rename failure. Both selected the correct action and supplied an extra
`rename` argument. The schema allows only `action`. The test rejected the call before writing any file.

**Official Terminal-Bench 2.1 remains unverified.** The previous number came from the Swift model card.
This checkout has no official runner or remote check script. The Mac rules prohibit local containers.
Use an isolated external runner with identical tasks, agent, tools, seeds, token limits, effort, timeouts
and hardware. Alternate the draft only. Keep failures and retries. Record each solved task and its elapsed time.
The offline check requires the external comparison and never substitutes the local test for it.

The [reasoning check](expo-quality-01.json) reran the two 32-task panels with adaptive verification,
the same effort choices and the same 3,072-token reasoning limit where applicable.

- Panel 5 scored 31/32. The original draft scored [32/32](work-quality-reserve.json) and
  [31/32](work-repeat-reserve.json). The ordering failure also occurred on the repeat.
- Panel 6 scored 30/32 against [31/32](work-holdout-reserve.json). The candidate lost one dice problem.
  Both missed the same Python trace. The two lost answers used the full reasoning budget.
- Each candidate panel ran once. These observations block release. They cannot establish a lasting change in ability.

## Training and live acceptance

The native profiler captured DFlash2 inputs and candidate scores from the exact `expo40-ls30` Q8 file.
Its SHA-256 matched the pinned digest. All input files except the draft weights matched between model manifests.
Splash derives the target cache identifier from a record that includes the draft. The first
[identity check](expo-live-01.json) stopped before candidate inference. The new check pins both identifiers.
The original draft file retains its initial digest.

The [fit](expo-draft-fit.json) changed only the selector projection. It used a rank-32 adapter and three epochs.
The code checked every byte outside that tensor and reloaded the merged projection. The model kept all other 80 tensors.
The draft ranks 16 candidates for each of seven positions. The adapter cannot add a missing token.
The training set used 60 prompts and 2,888 complete blocks. Twelve development prompts selected the scale.
Twelve test prompts supplied 576 blocks. The splits share task formats. The JSON examples simulate tool syntax.
The initial BF16 replay had 13.17% relative score error. Matching the runtime's 4-bit projection reduced this
to 0.19% and reproduced the top first choice in every training block.

Greedy replay rose from 5.137 to 5.342 tokens per block. Splash also checks branches and repeated text.
The [live test](expo-live-02.json) found no clear overall speed gain. Five trained passes took a median
of 7.395 s (7.301–7.628). Six original passes took 7.544 s (7.364–8.487). Each pass had 24 tasks and no prompt cache hits.
All passes and one stock Q8 run solved the same 19 tasks. Four complete message digests changed.
The saved [16-bit comparison](swift-solospec.json) solved 6 of the 10 shared tasks with thinking off.
All Q8 runs solved 5. The missing math answer predates training. The 16-bit run used a different engine.

| Fixed verification | Original tokens per cycle | Trained tokens per cycle |
|---|---:|---:|
| Short code | 4.000 | 4.022 |
| Reasoning | 5.643 | 5.565 |
| Tool calls | 3.024 | 3.098 |

The [longer screen](expo-long-01.json) used 12 unseen prompts with 384 generated tokens each.
Both original passes returned identical token sequences. All 12 trained sequences changed.
Code needed 377 cycles against 375. Reasoning needed 331 against 311. JSON needed 317 against 321.
These are generation prefixes. They do not measure correctness. The two controls each needed 1,007 cycles.
The candidate needed 1,025. Do not select a draft from replay alone.

## State traffic and cold prefill

The [batch prototype](expo-state-02.json) retains one row of recurrent state in GPU registers.
It commits the accepted prefix of the previous block, writes that state once, then checks the next block.
It discards the tentative state. Changing rejected values had no effect. The [first test](expo-state-01.json)
differed from a masked reference. The masked operation rounds differently. The final reference runs
ordinary unmasked steps and selects the retained state per sequence. A separate eight-stream check ran
each stream alone without rejected tokens. Outputs and FP32 state matched exactly.

At batch 384 on synthetic inputs, seven paired samples of one layer took 3.756 ms (3.692–4.259)
for a four-position block and 13.150 ms (13.041–14.234) for four serial steps.
This covers only the recurrence. The block needs a mean of more than 1.14 retained tokens to save time
on this layer. The test excluded the draft, attention, expert computation and full-model integration.
It gives no end-to-end generation rate.

The [cold test](expo-tile-01.json) used three different 4,428-token requests per pass.
The native engine started each request with empty state. A separate profile confirmed the 64-row expert
kernels ran on both full 2,048-token chunks. The last chunk kept 32-row tiles. All 30 answers were correct.
All final prompt logits and answer IDs matched byte for byte. Across five alternating pairs the median
aggregate rate was 4,866 tokens/s (4,623–4,949) with 32 rows and 4,675 (4,526–4,943) with 64.
The timing ranges overlap. The wider tiles did not reduce the median expert dispatch time.
Keep the original tiles.

## Reproduce

Use the prepared local model selection and Splash source at commit `5c70870d77156074615081e173eecc09db3fee31`.
On a clean profiler checkout apply [the profiler patch](../speed/b/decode-profile.patch) then
[the trace patch](../speed/b/selector-trace.patch) with `git apply`. The current checkout has both.
Build the profiler and Metal libraries with at most two workers. Run from `tools/local-llm/serving-hillclimb`.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 LANE_B_LOCKED=1
make -C ../speed/b/upstream-splash -j2 build/engine-tests/decode-profile build/splash.metallib build/host-step.metallib
python3 ../speed/a/build_tile_probe.py
py="$HOME/models/rt/venv-speed-b/bin/python"
run=$(mktemp -d "$HOME/models/draft-expo/repeat.XXXXXX")
../bin/gpu-lock --try "$py" draft_trace.py "$run/trace"
../bin/gpu-lock --try "$py" fit_custom.py "$run/trace" "$run/fit"
fit="$HOME/models/draft-expo/fit03"
../bin/gpu-lock --try "$py" live_custom.py "$fit" "$run/live.json"
../bin/gpu-lock --try "$py" draft_general.py "$fit" "$run/long" "$run/long.json"
../bin/gpu-lock --try "$py" draft_quality.py "$fit" "$run/quality.json"
../bin/gpu-lock --try "$py" draft_terminal.py "$fit" "$run/terminal.json"
../bin/gpu-lock --try "$HOME/models/rt/venv-speed-c/bin/python" ../speed/c/block_state.py "$run/state.json"
../bin/gpu-lock --try "$py" tile_probe.py "$run/tile" "$run/tile.json"
python3 -m unittest -q
python3 draft_gate.py
```

The live commands above recheck the saved candidate. A new draft path or file timestamp can change the
Splash identity. Verify the new manifest and pin its experimental identity separately before comparing.
The gate reads the recorded results by default. Exit 2 means blocked. It checks median and 90th percentile
time for each successful terminal task. With five trials the latter is the maximum.
Small differences can block release even when there is insufficient evidence to call a slowdown.
