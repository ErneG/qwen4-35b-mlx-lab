# ERN-661 pilot: shorter thinking with an attention-only LoRA (handoff)

Ticket: ERN-661. Method note: `results/ern661-swift-method.md`. Status: pilot done (13 Dec 2026). No jobs running.

## Done
- Prompt sets (no downloads, answers computed by code): `think-eff/data.py` -> `~/models/think-eff/eval.jsonl`
  (60 math + 40 code/logic; 22 rows from 4 HOLDOUT families: paths, dice, collatz, order) and `train.jsonl`
  (552 rows, holdout families excluded, eval prompt texts removed).
- `think-eff/te.py`: eval, rollouts (with per-token entropy), train (arm A SFT, arm B GRPO+AES), smoke, 8-bit merge check.
- KL anchors: copy of `~/models/heretic-runs/lora/anchors.npz` (ERN-633, 384 harmless prompts, stock top-64).

- Smoke: 8-bit merge path is exact (quantize(bf16 stock) == shipped 8-bit for 130/130 attention tensors), so
  `te.py eval --merge` equals merge_lora.py + MLX 8-bit convert for these tensors. LoRA: 130 modules, rank 8, 7.1 M
  params. Train step at 2,000 tokens, batch 1: 142 s, peak 70.5 GB (nice 19 inherited, as in ERN-633).
- Stock seed 0 (reasoning effort = template default `high`, temp 0.6, top-k 20, cap 4096): accuracy 0.95, thinking
  mean 314 / median 210 / p90 777, unclosed 0 %, KL 0.0, batch-1 decode 60.1 tok/s. Code tasks think longer (481)
  than math (203). Note: the model sometimes works in the answer part after </think>; ledger also keeps total length.

- Stock 3 seeds: thinking mean 318 / median 213 / p90 766, accuracy 0.947 +- 0.005, unclosed 0 %, KL 0, 60.1 tok/s.
- Rollouts r1: 96 groups x 8 (temp 1.0): 71 all-correct, 24 mixed, 1 none; mean 627 tokens; shortest correct 426 vs
  median correct 604. 1,032 s.
- Arm A1 trained (47 steps, about 30 s/step, peak 67 GB). Merged 8-bit seed 0: thinking mean 330 / median 220,
  accuracy 0.96, KL 0.037, delta 1.0 % relative norm. No length cut. Decode 45.3 tok/s (suspect: contention; recheck).
- Arm B1: 593 rollouts with nonzero advantage, 95 steps planned (2 epochs), 30-110 s/step, peak 69 GB.
  Epoch 2 diverged (loss -1.27, train anchor KL 0.33): reused off-policy rollouts with no PPO ratio give an unbounded
  push-down on high-entropy tokens. Stopped at step 74. Reported arm B checkpoint: `runs/B1/step48` (end of epoch 1).
- A1 merged 8-bit, seeds 0-1: no length cut (thinking about +4 %), accuracy 0.96, KL 0.037.
- B1 step48 merged 8-bit, seed 0: thinking mean 217 / median 130 / p90 492 (-32 % / -39 % / -36 % vs stock),
  accuracy 0.92 (stock 0.947; math 0.933 vs 0.994), unclosed 1 %, KL 0.044. Holdout families: thinking 99 vs 158,
  accuracy 1.0 (the effect transfers). Wrong rows: degeneration in inclexcl (repeated `\boxed{N}` inside thinking,
  one unclosed loop, one empty `\boxed{}` loop), plus arithmetic slips (digitsum, recur, dict).
- Code for round 2: PPO clip on the stored rollout log-probs (`lp`, `ppo_clip` cfg), cfg `init` (start adapter).

- A1-m8 3 seeds: thinking 298 / 203 / 714 (-6 % mean), accuracy 0.96 (all seeds), unclosed 0.33 %, KL 0.037.
- B1s48-m8 3 seeds: thinking 223 / 133 / 492 (-30 % / -38 % / -36 %), accuracy 0.90 +- 0.03 (0.92, 0.86, 0.92),
  math 0.928, code 0.858, holdout 0.939; unclosed 1.3 %; KL 0.044.
- Decode speed, batch 1, alternated in one process: stock 56.1 / 58.8 / 48.6, A1 58.0, B1s48 59.1 tok/s. Merged
  adapters cost no speed (same 8-bit shapes); the eval-time numbers (41-60) depend on other GPU jobs.
- Round 2: rollouts r2 (96 new prompts from B1 step48: acc 0.89, think median about 170). B2 (init B1 step48, PPO
  clip, lr 5e-5, 42 steps) trained stably (train KL 0.03-0.08). B2-m8 seed 0: thinking 266 / 179 / 584 (-16 %),
  accuracy 0.88 (math 0.967, code 0.75), KL 0.040. Round 2 made math better but lost half the length cut and
  hurt code. It is not better than B1 step48.

## Next
- B2-m8 seed 1: accuracy 0.87, 2-seed thinking 278 / 201 / 602 (-13 %), code 0.71. Seeds agree (sd 0.005), so I
  stopped chain 6 before seed 2 to free the GPU for ERN-633.
- Ideas not run: lower beta (1.0) or smaller lr in round 1 with on-policy rollouts each step; a format reward
  that penalises `\boxed{}` inside thinking; a larger and harder train set (stock is already 0.95 on this set).

## Files
- Code: `tools/local-llm/think-eff/{data.py,te.py}`. Data/runs: `~/models/think-eff/`. Ledger: `results/ern661-ledger.jsonl`.

## Open items
- GPU queue: chain 1 waited from 02:03 to past 04:53 for `gpu-lock` (flock is not first-in-first-out; ERN-633 r4/r5
  jobs keep taking the lock, some hold it 80+ minutes).
