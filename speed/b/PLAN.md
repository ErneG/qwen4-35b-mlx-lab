# ERN-656 single-stream decode experiments

11 Dec 2026. Target 900 tokens per second on one greedy stream with thinking enabled. The main result uses the local Q8_0 weights. The reference is Splash 1.7.8 with DFlash2, a parallel draft model. The prior runs measured 292.75 to 296.6 tok/s at 6.1 tok/cycle for full verification. Automatic verification measured 292.7 tok/s at 6.45 tok/cycle. Keep those runs as controls. See THEORY.md for the byte count.

## Estimates before implementation

| Change | Estimate | Test and decision rule |
| --- | --- | --- |
| Early exit as a shared-weight drafter | An exit at layer 32 saves about 0.6 GB of layer weights. An exit at layer 24 saves about 1.2 GB. Reusing the prefix in verification avoids a second read of those weights for accepted rows. Break-even needs over six accepted tokens per block at a cycle cost near the DFlash2 control. | Run the partial model against the stock thinking trace. Measure prefix acceptance on unseen prompts and time the forwards. Proceed to shared-cache verification if the acceptance and cost can beat the control. |
| Checkpoint MTP, or multi-token prediction | The companion has one prediction layer. With its full head, one draft reads 0.625 GB. Four draft rows add 2.5 GB per cycle. A 16,384-token head would save about 0.505 GB per draft row. | Check the native companion against a stock-target control. Measure accepted tokens and reject the full-head path if it cannot match DFlash2. |
| Local multi-token head | A 128-rank head over 4,096 tokens for each of 8 positions is about 9 MB in BF16. A 90% conditional match per position gives 6.13 tokens per cycle with 8 draft positions. A 95% match over 16 would give 11.64. | Train on the model's own thinking traces. Score whole accepted prefixes on separate prompts. Use the same starts for all heads. |
| Extend or train DFlash2 | At 18.9 ms per cycle, a perfect 8-token block gives 423 tok/s. At the same time, a 16-token block that accepts 12 tokens would give 635 tok/s. At 900 tok/s, 12 tokens must take 13.3 ms. A rank-32 adapter on the selector reads about 0.3 MB in FP32. One extra token per cycle gives up to 16% at 6.1 tok/cycle. | Measure the stock block and a 16-row block. Measure the prefix that the top 16 candidates make possible. Train the selector adapter on correct tokens inside those 16 choices. |
| Lossless expert coding | Saving 20% of routed bytes can give at most 1.25x even if all the reads are routed bytes. At 75% routed bytes, the limit is 1.18x. Without fewer bytes from another change, this cannot give 3x. | Measure Q8_0 value entropy, packed bytes per block and a fused Metal dot product on real expert weights. Compare decoded values and output against Q8_0. |
| Expert prediction and prefetch | If the model predicts 50% of expert bytes and hides all of that read time, the saving is at most 38% of a cycle with a 75% expert share. At 50% recall, a fixed eight-expert prefetch also reads as many wrong bytes as useful bytes. | Record real expert IDs. Replay predictions from the prior token and one layer ahead. Measure useful and wasted bytes. Check cache capacity before writing a prefetch that reads the same weights twice. |
| Top-k reduction and route reuse | Top-4 can save at most half the routed reads. If routed reads take 75% of the cycle, the limit is 1.60x before acceptance changes. A shared top-8 across 8 verifier rows reduces up to 64 expert reads per layer to 8. | Measure Splash or MLX at top-6 and top-4. Run thinking-on answer checks and stock-prefix KL, a measure of output distribution change. If a candidate wins, try router calibration or a short residual fine-tune to recover quality. |
| Expert output recovery | Fit one scalar per routed expert from stock activations. It changes 40 KiB of down-projection scales and adds no reads to the model's existing scale table. The fit can restore output magnitude where retained experts correlate with the omitted output. | Fit on training traces with top-6 routes. Compare the same native Q8_0 runs before and after the scale change. Check whether stock-prefix KL falls by at least 20% without an answer or speed regression. |

## Run order

1. Measure the stock expert union and compare route predictions. Measure compressed weight blocks in parallel with code inspection.
2. Run routed top-k with DFlash2 in Splash. Follow with the held-out logit and answer check for any speed gain.
3. Reuse local MLX code for early exit and a head fitted on stock thinking traces. Compare the native MTP path.
4. Verify the best configuration on 100 prompts and record the remaining gap. Use control, candidate and control runs with six or more samples. Use the GPU lock for each session.

## Prior evidence

- The stock parity trace contains 12,800 token IDs over 100 prompts. All 800 saved logit rows match the greedy token IDs. Lookup-only replay gave 1.045 tok/cycle.
- Keeping the per-layer embedding table resident gave 290.9 tok/s and matched all 20 speed-test outputs. BF16 recurrent state gave 287.9 tok/s and matched four outputs.
- The previous native profile measured 18.89 ms per GPU cycle and 5.92 tok/cycle. The test used one reasoning prompt.
- The non-thinking llama.cpp comparison measured 108.1 tok/s with two MTP drafts and 76.2 tok/s without MTP. The model and engine run are in results/llamacpp-q8-*.json. A thinking-on comparison is still due.

## New measurements

- The first patched-runtime control measured 304.35 tok/s and 6.10 tok/cycle on 20 thinking-on prompts. It times the native decode loop, which has no HTTP stream. Memory pressure and the thermal status stayed within limits.
- A sample of 122,880 Q8_0 blocks from 120 expert tensors gave 7.661 bits of pooled entropy per weight. The best escape-mask layout took 34.70 bytes per 34-byte block before offsets. Rice coding at parameter 6 took 7.868 bits per weight before offsets.
- Huffman coding stored 69.10 MB of 71.30 MB of Q8_0 expert weights and scales. The fused dot product matched every value. It took 2.115 ms against 1.002 ms and 0.551 ms for the two controls. Drop this codec.
- The first top-6 run measured 330.77 tok/s and 5.99 tok/cycle. Stock-prefix KL and the return control are pending.
- The return stock control measured 302.16 tok/s and 6.10 tok/cycle. Top-6 beat both stock medians. Its median time per cycle was 17.82 ms. The two stock medians were 20.02 and 20.18 ms.
- Top-4 measured 328.05 tok/s and 5.42 tok/cycle. Top-6 and the first stock control each got 11 of 16 final answers right. Top-4 got 10 right. All three closed all 16 thinking blocks.
- All 16 extracted top-6 answers match the stock answers. On those prompts the median output length rose from 315 to 334.5 tokens. Median decode time fell from 1.069 to 1.032 s. Top-4 took 1.359 s and used 501 median tokens under the 512-token cap.
- Collected 3,981 thinking tokens for fitting and 1,078 for held-out checks. The first head run needed explicit cache objects for Qwen4 attention. It now reuses the saved traces and passes those cache objects.
- The parallel head fit 3,645 anchors. Its training cross entropy fell from 6.293 to 1.741. On 12 held-out prompts it reached 1.327 tokens per cycle. Untrained layer-24 and layer-32 exits reached 1.017 and 1.370 on the same prefixes. Drop these proposals at the observed acceptance rates.
- The installed MLX DFlash2 validator refused causal blocks. The shared attention code already builds the causal mask. The lane loader keeps that flag and checks every draft layer after load. The stock Splash runs continue to use their original drafter.
- The default MLX factory selected the full BF16 model when asked for the native MTP weights. The lane code now calls the Qwen4 splitter directly. The generic DFlash verifier selected Qwen3 layers. The lane code now captures draft states in Qwen4's own verifier.
- The patched stock runtime matched all 100 prior stock sequences for the first 128 tokens. KL was zero over 800 recorded stock positions.
- The top-6 scale fit used 568 thinking rows per layer and reduced median training residual energy by 38.7%. The native test checks the effect on stock-prefix KL and final answers.
- Fitted a rank-32 DFlash2 selector on 216 thinking blocks. Its mean replay rate went from 2.795 to 2.820 tok/cycle over 122 held-out anchors. Choosing the correct token whenever it appeared in the top 16 could reach 4.926. The longer block needs better proposals before a selector fit can close the gap.
- The live 16-row controls reached 9.79 and 12.30 tok/s. The fitted selector reached 12.04 at 2.51 tok/cycle. The 8-row controls reached 37.68 and 41.87 tok/s at 2.46 tok/cycle. All runs matched the plain MLX output on six 96-token prompts. Drop both the longer block and this selector fit.
- Top-6 is lossy. Its stock-prefix KL was 0.104362 nats over 800 positions. Zero of 100 prompts matched the full 128-token stock prefix. All 16 extracted test answers matched stock in the separate answer test.
- Native MTP matched all six 96-token MLX controls. A four-row cycle reached 82.04 tok/s and 3.52 tok/cycle. Two rows reached 54.33 and 1.94. With a 1,195-token draft head, two rows reached 54.50 and 1.81. Keep the four-row result as an MLX improvement. It falls short of Splash speed.
- Stock MLX controls in the MTP run ranged from 30.75 to 50.23 tok/s across three medians. Layer-24 and layer-32 exits on their own reached 51.29 and 41.06 tok/s. Neither matched a full 96-token control sequence. These runs give the cost of the early exit. The held-out prefix replay measures draft acceptance.
- Top-4 was lossy at 0.361853 nats over 800 stock prefixes, with zero of 100 exact 128-token sequences. Drop it. It scored below top-6 on answer accuracy and on the 20-prompt speed median.
- Fitted top-6 reached 330.18 tok/s and 5.95 tok/cycle. It reduced KL to 0.065838 nats across 800 stock prefixes. Zero of 100 128-token sequences matched. It got 10 of 16 answers right. Drop the fit on the answer test.
- Plain-decode lookahead recalled 71.0% of eight experts over six held-out prompts. The previous token's same layer recalled 33.2%. The stock eight-row verifier touched 31.04 experts per layer. Its first row accounted for 27.1% of the union.
- A forecast of 32 verifier experts recalled 64.9% and left 38.1% of its reads unused. This implies 1.63 GB of extra traffic per stock cycle. Drop this prefetch for the 3x target. The test measured route overlap and traffic bounds.

## Reproduce the native probes

Use the Splash 1.7.8 tag at commit `5c70870d77156074615081e173eecc09db3fee31`. Apply `decode-profile.patch` and build `build/engine-tests/decode-profile`, `build/splash.metallib` and `build/host-step.metallib` with `make -j2`.

Run `native.py prepare-sweep` to tokenize the 20 fixed prompts. Use the lane B virtual environment and `gpu-lock env LANE_B_LOCKED=1` for `native.py sweep NAME --verify-rows all --ple-memory 336M --top-experts K`. The output contains elapsed time, token IDs, cycle counts and system status.

Use `native.py parity NAME --verify-rows all --ple-memory 336M --top-experts K --reference-dir runs/parity-all` under the lock for the 100-prompt test. Compare the saved runs with `native.py compare STOCK CANDIDATE forced`. It computes KL on eight stock prefixes per prompt. Use `check_answers.py NAME` for the 16 known answers from the timed sweep.

For route traces, use `native.py sweep NAME --verify-rows all --ple-memory off --route-trace runs/NAME/routes.txt` under the lock. Add `--plain 1` for consecutive stock tokens. Run `route_replay.py NAME --verify` to score verifier unions or omit `--verify` for the plain trace.
