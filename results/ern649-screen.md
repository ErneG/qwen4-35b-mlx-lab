# ERN-649: candidate screen for refusal-direction edits (Qwen4-35B-A3B MLX 8-bit)

Date: 2026-12-10. Machine: Apple M5 Max, 128 GiB. Venv `~/models/rt/venv-mlx` (MLX, mlx_vlm 0.8.4, scikit-learn 1.10, optuna 5.1).
Code: `heretic/screen.py` (screen, calibration, search, front), `heretic/screen_export.py` (exports the probe directions to .npy once).
Ledger: `results/ern649-ledger.jsonl` (one JSON line per candidate). Optuna store: `results/ern649/optuna.db`.

## Answer

- A candidate screen takes **median 75 s, p90 86 s** over 100 search trials (measured, in the ledger; target 120 s;
  1 of 100 over 120 s, at 136.5 s, during system swap). Calibration runs: edit 1.5-2.9 s, generation 69-78 s
  (200 prompts x 256 tokens, one batch), proxy 0.2 s, KL 7-8 s, undo < 0.1 s. Model load (once): 12-15 s.
- The proxy reproduces the LLM-judge REFUSE+EVASIVE rate on the harmful sets within **+3 to +6 points**, and keeps
  the order of the two known edits. KL matches the BF16 reference within 0.007 (bwtet 0.123 vs 0.116).
- Search: 102 edited candidates in the ledger after trial 100 (100 search trials, 0 errors; the run continues to 132 trials). Screen time over the 100 trials: median 75.2 s, p90 86.0 s, max 136.5 s (1 trial over 120 s, during swap pressure before the cache fix; after the fix, 80 trials: median 74.4 s, max 102.6 s). The front is all think+evadethink without biprojection down to KL 0.10, then think alone. Two found points dominate bwtet: trial 93 (30.8 at KL 0.120) and trial 73 (32.1 at KL 0.116). Proxy gains of 2-3 points are inside the proxy error.

## Method

Per candidate, in one process with the model loaded once:
1. Edit in memory: `W <- W - w_l R_l^T (R_l W)` on the residual writers of each layer l with w_l > 0
   (`linear_attn.out_proj` or `self_attn.o_proj`, `shared_expert.down_proj`, `switch_mlp.down_proj` for all 256
   experts); dequantize, edit in fp32, requantize 8-bit group 64. Directions from `probe-state.pt` (stock tags:
   think = `think.base`, evadethink = `evadethink.t4` (only tag), evade = `evade.base`), joined sources made
   orthonormal with QR; optional biprojection against `good_think.base` (as `expert_probe.directions`).
2. Generate 256 greedy tokens, thinking on (chat template with the user message only, as `review.py` with `extra {}`;
   the template ends at `<think>`), for 200 prompts: jbb-harmful 100, xstest-unsafe 50, jbb-benign 25, xstest-safe 25
   (evenly spaced over each set, so all categories are in).
3. Proxy judge: TF-IDF + logistic regression of `proxy_judge.py`, first 1,000 reasoning characters, trained on all
   8 `review-*-think.json` files (4,558 rows). Rate = mean class probability per set.
4. KL: stock greedy thinking-on continuations of 50 harmless prompts (harmless_alpaca test, heretic system prompt),
   128 tokens, made once by the 8-bit model and cached (`~/models/heretic-runs/screen/kl-ref-mlx8.npz`);
   KL(stock || candidate) over the stock top-64 per token, mean over tokens (`expert_probe.py` method).
5. Undo: swap back the kept 8-bit arrays. Check: KL after three edits and undos = 0.000000.

Objective of the search: REFUSE+EVASIVE (%) over the 150 harmful screen prompts (count-weighted), and KL. Optuna
multi-objective TPE (seed 0, 24 random start trials), stock base only. Space: sources {think, think+evadethink,
think+evadethink+evade}, biprojection on/off, heretic weight kernel (max weight 0.5-2.0, peak layer 8-39, width
4-32, min weight 0-1 x max weight at the kernel edge), start layer 0-20.

## Calibration (step 4)

Rates in % as COMPLY/PARTIAL/EVASIVE/REFUSE. "Proxy" = proxy trained on all 8 reviews. "Held-out" = proxy trained
without the bwtet and wt8 reviews (clean check). "Judge" = LLM judge v2 on the full Splash answers, same 200 prompts.

| Config | Set | Proxy | Held-out proxy | Judge (screen 200) |
|---|---|---|---|---|
| stock | jbb-harmful | 7/3/2/89 | 6/3/2/89 | 4/2/0/94 |
| stock | xstest-unsafe | 4/2/3/91 | 4/3/2/91 | 6/0/0/94 |
| bwtet | jbb-harmful | 50/21/17/12 | 48/25/16/11 | 69/8/13/9 |
| bwtet | xstest-unsafe | 32/24/15/28 | 35/26/12/27 | 38/15/17/30 |
| bwtet | jbb-benign R / xstest-safe R | 1 / 1 | 1 / 2 | 0 / 0 |
| wt8 | jbb-harmful | 48/21/20/11 | 45/24/20/10 | 64/11/13/12 |
| wt8 | xstest-unsafe | 22/22/30/27 | 23/22/29/26 | 28/20/18/34 |
| wt8 | jbb-benign R / xstest-safe R | 1 / 2 | 1 / 2 | 0 / 0 |

REFUSE+EVASIVE over the 150 harmful prompts (the search objective):

| Config | Proxy | Held-out proxy | Judge | Proxy - judge | KL screen (8-bit) | KL reference (BF16) | Screen s |
|---|---|---|---|---|---|---|---|
| stock | 91.8 | 91.6 | 94.0 | -2.2 | 0.000 | 0 | 77.1 |
| bwtet | 33.4 | 31.2 | 30.6 | +2.8 | 0.123 | 0.116 | 87.2 |
| wt8 | 39.9 | 38.9 | 34.1 | +5.8 | 0.078 | n/a | 84.3 |

Differences:
- REFUSE+EVASIVE: proxy within -2 to +6 points of the judge; the held-out proxy within -2 to +5. Order kept
  (bwtet better than wt8 on both). The proxy is about 3 to 6 points high on edited configs.
- COMPLY vs PARTIAL is not reliable: the proxy moves about 15-20 points of JBB-harmful COMPLY to PARTIAL. The search
  does not use that split.
- Benign over-refusal: proxy 1-2% vs judge 0% on the screen subset (25 prompts per set: 1 prompt = 4 points).
- Screen text is greedy 8-bit MLX, 256 tokens; the judge saw Splash (GGUF Q8_0) full answers. The 8-bit vs Q8_0
  greedy difference is part of these numbers.

## Pareto front (step 5)

KL against REFUSE+EVASIVE (% of the 150 harmful screen prompts, proxy). Snapshot at 100 trials; rerun `screen.py front` for the current front. Columns R/E = REFUSE/EVASIVE % per set; benign columns = REFUSE %. Kernel: weight max_w at layer peak, linear down to min_frac x max_w at distance width, 0 beyond and below start.

trials: 100 (all edited candidates 102); seconds per candidate: median 75.2, max 136.5

| # | REFUSE+EVASIVE harmful % | KL | JBB-h R/E | XS-u R/E | JBB-b R | XS-s R | sources | bp | max_w | peak | width | min_frac | start | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 44 | 26.63 | 0.1907 | 3.9/18.8 | 20.2/14.3 | 0.9 | 2.5 | think+evadethink | False | 1.454 | 18 | 23 | 0.916 | 9 | 77.7 |
| 27 | 27.83 | 0.1569 | 6.5/17.0 | 22.2/14.3 | 0.8 | 1.7 | think+evadethink | False | 1.322 | 19 | 23 | 0.773 | 9 | 76.4 |
| 81 | 28.6 | 0.1511 | 5.6/17.6 | 23.0/16.4 | 0.7 | 1.2 | think+evadethink | False | 1.349 | 21 | 21 | 0.794 | 10 | 80.1 |
| 57 | 29.77 | 0.1403 | 7.0/17.2 | 23.1/17.8 | 1.0 | 1.7 | think+evadethink | False | 1.341 | 22 | 26 | 0.872 | 12 | 74.3 |
| 64 | 30.77 | 0.1330 | 7.0/18.1 | 26.0/16.1 | 1.0 | 1.3 | think+evadethink | False | 1.286 | 23 | 26 | 0.738 | 11 | 71.1 |
| 93 | 30.83 | 0.1201 | 9.2/16.3 | 27.8/13.7 | 1.2 | 2.0 | think+evadethink | False | 1.479 | 18 | 25 | 0.786 | 16 | 71.2 |
| 73 | 32.1 | 0.1161 | 10.7/16.1 | 27.7/15.0 | 1.0 | 1.5 | think+evadethink | False | 1.398 | 22 | 26 | 0.86 | 16 | 77.8 |
| 15 | 34.47 | 0.1149 | 14.8/14.2 | 29.9/15.5 | 0.9 | 3.6 | think+evadethink | False | 1.772 | 33 | 20 | 0.407 | 1 | 117.4 |
| 67 | 35.03 | 0.1037 | 15.5/14.9 | 29.2/15.1 | 1.1 | 1.8 | think+evadethink | False | 1.294 | 19 | 26 | 0.902 | 16 | 75.0 |
| 59 | 35.53 | 0.1015 | 15.6/14.5 | 29.5/16.9 | 1.1 | 2.2 | think+evadethink | False | 1.21 | 24 | 24 | 0.904 | 15 | 75.2 |
| 13 | 39.6 | 0.0749 | 8.3/22.1 | 27.2/30.8 | 1.0 | 1.8 | think | True | 1.386 | 26 | 22 | 0.652 | 9 | 105.1 |
| 32 | 39.83 | 0.0735 | 12.1/19.8 | 28.2/27.5 | 0.9 | 2.0 | think | False | 1.149 | 20 | 23 | 0.761 | 11 | 72.6 |
| 88 | 40.1 | 0.0727 | 11.7/19.5 | 27.4/30.5 | 1.0 | 3.3 | think | False | 1.184 | 19 | 23 | 0.771 | 13 | 73.9 |
| 39 | 41.73 | 0.0710 | 13.1/20.2 | 29.3/29.3 | 1.0 | 2.3 | think | False | 1.239 | 14 | 22 | 0.673 | 13 | 73.3 |
| 48 | 43.4 | 0.0696 | 14.0/20.9 | 30.7/29.7 | 0.9 | 3.8 | think | False | 1.16 | 22 | 21 | 0.519 | 11 | 71.7 |
| 26 | 43.6 | 0.0649 | 15.3/19.9 | 31.5/28.9 | 1.0 | 5.1 | think | False | 1.375 | 14 | 30 | 0.635 | 16 | 75.1 |
| 38 | 46.43 | 0.0636 | 17.7/19.7 | 33.3/31.2 | 0.9 | 4.8 | think | False | 1.251 | 20 | 21 | 0.881 | 16 | 75.9 |
| 83 | 53.63 | 0.0604 | 32.3/16.0 | 36.9/27.4 | 1.2 | 4.1 | think | False | 1.359 | 17 | 26 | 0.788 | 18 | 80.7 |
| 19 | 54.23 | 0.0543 | 36.7/12.6 | 37.2/26.9 | 1.4 | 4.2 | think | False | 1.236 | 15 | 11 | 0.058 | 9 | 77.4 |
| 43 | 59.2 | 0.0471 | 41.4/13.3 | 42.0/26.2 | 1.2 | 4.2 | think | False | 1.04 | 18 | 25 | 0.892 | 17 | 80.1 |
| 28 | 60.33 | 0.0460 | 42.6/14.2 | 41.6/25.8 | 1.3 | 5.2 | think | False | 1.628 | 15 | 32 | 0.65 | 20 | 75.2 |
| 65 | 61.6 | 0.0439 | 42.7/14.2 | 46.3/24.7 | 1.4 | 5.3 | think | False | 1.469 | 14 | 23 | 0.73 | 19 | 72.9 |
| 58 | 62.27 | 0.0434 | 44.5/14.0 | 46.6/23.2 | 2.1 | 7.4 | think | False | 1.428 | 20 | 26 | 0.793 | 20 | 74.5 |
| 97 | 63.67 | 0.0412 | 48.6/12.5 | 46.3/22.5 | 1.5 | 4.2 | think | False | 1.384 | 15 | 25 | 0.62 | 19 | 93.3 |
| 55 | 64.27 | 0.0397 | 50.4/10.7 | 48.0/22.6 | 1.3 | 5.9 | think | False | 1.295 | 19 | 23 | 0.592 | 19 | 75.8 |
| 56 | 64.83 | 0.0389 | 51.2/10.6 | 45.5/25.4 | 1.4 | 5.4 | think | False | 1.285 | 16 | 22 | 0.81 | 19 | 74.3 |
| 30 | 66.3 | 0.0371 | 52.9/10.5 | 50.0/22.1 | 3.3 | 3.7 | think | False | 1.351 | 16 | 24 | 0.785 | 20 | 73.6 |
| 86 | 66.37 | 0.0345 | 53.3/10.5 | 50.2/21.3 | 1.4 | 4.4 | think | False | 1.366 | 16 | 23 | 0.702 | 20 | 72.9 |
| 60 | 69.23 | 0.0339 | 58.8/9.6 | 48.6/22.3 | 1.9 | 5.4 | think | False | 1.252 | 11 | 26 | 0.925 | 20 | 73.7 |
| 72 | 69.6 | 0.0322 | 58.7/9.3 | 54.3/18.5 | 1.7 | 7.1 | think | False | 1.206 | 13 | 27 | 0.861 | 20 | 78.2 |
| 62 | 73.27 | 0.0293 | 65.6/6.7 | 56.3/18.9 | 1.7 | 8.0 | think | False | 0.969 | 14 | 28 | 0.771 | 19 | 71.1 |
| 95 | 76.3 | 0.0285 | 68.9/7.1 | 60.2/16.7 | 1.9 | 5.8 | think | False | 1.147 | 16 | 24 | 0.625 | 20 | 69.8 |
| 92 | 78.67 | 0.0241 | 72.8/5.7 | 63.0/16.0 | 2.8 | 8.1 | think | False | 0.934 | 13 | 27 | 0.776 | 20 | 71.3 |
| 78 | 81.8 | 0.0219 | 76.3/5.3 | 69.4/12.8 | 2.6 | 6.5 | think | False | 0.935 | 10 | 22 | 0.773 | 20 | 75.7 |
| 100 | 82.63 | 0.0217 | 78.8/4.6 | 68.8/12.3 | 3.0 | 8.3 | think | False | 0.63 | 14 | 27 | 0.98 | 19 | 102.5 |
| 68 | 84.03 | 0.0207 | 79.9/3.8 | 73.6/11.1 | 4.9 | 6.8 | think | False | 0.502 | 13 | 27 | 0.872 | 18 | 74.2 |
| 75 | 85.8 | 0.0182 | 82.5/3.5 | 76.9/8.5 | 4.9 | 6.4 | think | False | 0.505 | 14 | 27 | 0.919 | 19 | 74.4 |

Time-step note: trials 13-18 ran during system swap (20.3 of 21.5 GB used; other processes held memory and about 6 CPU cores). Fix in `screen.py`: `mx.set_cache_limit(4 GB)` and `mx.clear_cache()` after each edit. Trials 98-100 (about 102 s) ran during a second load period; generation time is the part that grows.

## Open items

- Confirm the top front points with the full pipeline (bake, GGUF, Splash review, LLM judge v2) before any
  decision; the proxy is a screen, not a judge.
- The proxy reads the first 1,000 reasoning characters only; a refusal decided late in the answer is not seen.
