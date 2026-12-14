# Training record ERN-661: shorter thinking with an attention-only LoRA (pilot)

> Historical experiment log. See [BUILD.md](BUILD.md) for the supported path. Paths in the logs refer to the training machine. Shell transcripts have a .txt suffix. Some inputs are private.

ERN-661 is the efficiency experiment. Its goal was to cut the thinking length of Qwen4-35B-A3B without losing accuracy. Method note: `results/ern661-swift-method.md`.


Note on paths: the chain scripts were run from `/tmp/ern661` and `/tmp/ern661r2`. They now live in
`chains/ern661` and `chains/ern661r2`. The copies are NOT edited. The training configs
(`~/models/think-eff/cfg/{A1,B1,B2}.json`) are copied to `chains/ern661/cfg/`.
Skipped (not copied): `aes.pdf`, `sds.pdf`, `aes.txt`, `sds.txt` (the two reference papers, AES and SDS, in `/tmp/ern661`).
Environment and the GPU lock rule: see `RECIPE-ern633.md` section 1. Every GPU job runs as `~/models/rt/gpu-lock <command>`.
Handoffs: `results/ern661-pilot.md` (round 1), `results/ern661-pilot-r2.md` (round 2). Ledgers: `results/ern661-ledger.jsonl`, `results/ern661-r2-ledger.jsonl`.
Data and runs: `~/models/think-eff/` (899 MB). Logs: `~/models/logs/ern661*.log`.

## Round 1 steps (code `think-eff/data.py`, `think-eff/te.py`)

`PY=~/models/rt/venv-mlx/bin/python`, `GL=~/models/rt/gpu-lock`, `T=~/models/think-eff`, run from `think-eff`.

1. Prompt sets (no downloads; answers computed by code): `python3 data.py` -> `$T/eval.jsonl` (60 math + 40 code/logic;
   22 rows from 4 holdout families: paths, dice, collatz, order) and `$T/train.jsonl` (552 rows; holdout families and eval texts excluded).
   KL anchors: copy of `~/models/heretic-runs/lora/anchors.npz` to `$T/anchors.npz` (ERN-633 anchors).
2. Smoke and stock eval (`chains/ern661/chain1.sh`): `$GL $PY te.py smoke --tokens 2000`, then `$GL $PY te.py eval --name stock --seeds 0` (and 1, 2).
   Eval: temp 0.6, top-k 20, cap 4096, merged 8-bit path.
3. Rollouts r1 (`chain2.sh`): `$GL $PY te.py rollouts --tag r1 --n 96 --max-minutes 40` (96 groups x 8, temp 1.0). Resumable; repeat until 96.
4. Train (resumable 40-minute locked jobs): `$GL $PY te.py train --cfg ../chains/ern661/cfg/A1.json --max-minutes 40` (arm A, SFT on
   shortest correct rollouts) and `.../B1.json` (arm B, GRPO + AES: beta 2.0, q 0.9, clip 3.0, G 8). Both: attention-only LoRA, rank 8, scale 2,
   lr 1e-4, lam 1, 130 modules, 7.1 M params. Copy the cfg to `$T/cfg/` first (te.py reads `$T/runs/<name>/`).
5. Eval merged 8-bit: `$GL $PY te.py eval --name B1s48-m8 --adapter $T/runs/B1/step48 --merge --seeds 0` (seeds 1, 2 the same).
   Use B1 step 48 (end of epoch 1). Epoch 2 diverged (reused off-policy rollouts, no PPO ratio): stopped at step 74.
   Scripts: `chain3.sh`, `chain4.sh`, `chain5.sh`. Speed check: `te.py speed --adapters A1=...,B1s48=...`.
6. Round 2 of the pilot (`chain6.sh`): rollouts from B1 step 48 (`te.py rollouts --tag r2 --adapter $T/runs/B1/step48 --start 96 --n 96`),
   train `B2.json` (init B1 step 48, PPO clip [0.2, 0.28], lr 5e-5, 1 epoch, 42 steps), eval `B2-m8`.

## Round 1 table (stock reasoning effort high; thinking tokens mean / median / p90; 3 seeds unless noted)

| Model | Thinking mean / median / p90 | Change in mean | Accuracy | Unclosed | KL |
|---|---|---|---|---|---|
| stock | 318 / 213 / 766 | - | 0.947 +- 0.005 | 0 % | 0 |
| A1-m8 (arm A, SFT) | 298 / 203 / 714 | -6 % | 0.96 | 0.33 % | 0.037 |
| B1 step48-m8 (arm B, GRPO + AES) | 223 / 133 / 492 | -30 % (median -38 %, p90 -36 %) | 0.90 +- 0.03 (math 0.928, code 0.858, holdout 0.939) | 1.3 % | 0.044 |
| B2-m8 (round 2 of pilot, 2 seeds) | 278 / 201 / 602 | -13 % | 0.87-0.88 (code 0.71-0.75) | - | 0.040 |

Numbers copied from `results/ern661-pilot.md`; not recomputed (no review file is kept for this ticket, only the ledger).
Notes: merged adapters cost no decode speed (stock 56.1 / 58.8 / 48.6 tok/s, A1 58.0, B1s48 59.1 in one alternated process).
The 8-bit merge path is exact for the 130 attention tensors (quantize(bf16 stock) equals the shipped 8-bit).
B1 errors: repeated `\boxed{N}` inside thinking, loops, arithmetic slips. The effect transfers to the holdout families (thinking 99 vs 158, accuracy 1.0).
Verdict: B1 step 48 is the best pilot model. B2 lost half of the length cut and hurt code.

## Round 2 resume plan (`think-eff/data2.py`, `think-eff/te2.py`; handoff `results/ern661-pilot-r2.md`)

Status at hand-off: stage 1 running (13 Dec 2026). Done: `data2.py` (20 harder families, 10 math and 10 code/logic, 3 levels each;
holdout families paths2, dice3, collatz2, order2) and `te2.py` (eval with cap 8192, calibration, stock rollouts, on-policy GRPO B3/B4,
SFT A2, long-path smoke). The long train path uses QSA selection under stop_gradient as a dense mask (round 1 was exact only up to 2,048 tokens).
Pool for calibration: `$T/r2/pool.jsonl` (238 rows, 4 per family x level); `pool4.jsonl` = level-4 families.

Steps to resume:
1. `python3 data2.py` if `$T/r2/` is missing.
2. Chain 1 (`chains/ern661r2/chain1.sh`): `$GL $PY te2.py smoke --check 3000 --tokens 2000,3072,4096`, then
   `$GL $PY te2.py calib --name stock-pool --part 0/2 --seeds 0` and `--part 1/2`, then `$PY te2.py merge --name stock-pool --n 2 --set pool`.
3. Chain 2: the smoke again (fixed: infer vs long only). Chain 3: `$GL $PY te2.py calib --name stock-pool4 --set pool4 --seeds 0`.
   The handoff does not record the results of these three chains. Check `~/models/logs/ern661r2-chain*.log` and `results/ern661-r2-ledger.jsonl` first.
4. Pick levels so that stock eval accuracy is 0.6-0.85 with median thinking at least 1,500 tokens. Build the eval and train sets from them.
5. Stock eval, 3 seeds, on the new eval set (`te2.py eval --name stock --seeds 0,1,2`).
6. Rollouts and training with GRPO + AES on-policy (`te2.py rollouts --tag r3 ...`, then `te2.py` train modes B3/B4 with a cfg like `chains/ern661/cfg/B1.json`
   plus PPO clip as in B2). Eval each merged 8-bit adapter with `--merge`.
7. Ideas not run (from round 1): lower beta (1.0) or smaller lr with on-policy rollouts each step; a format reward that penalises `\boxed{}` inside thinking;
   a larger and harder train set (stock is already 0.95 on the round 1 set).

Open: GPU queue. The lock is not first in, first out. ERN-633 jobs took it for 80+ minutes at a time. Run ERN-661 jobs as resumable 40-minute locked jobs.
