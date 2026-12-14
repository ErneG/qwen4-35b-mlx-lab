# ERN-661 round 2: harder sets, on-policy GRPO + AES (handoff)

Ticket: ERN-661. Round 1 handoff: `results/ern661-pilot.md`. Ledger: `results/ern661-r2-ledger.jsonl`.
Status: stage 1 running (13 Dec 2026).

## Done
- `think-eff/data2.py`: 20 harder families (10 math, 10 code/logic), 3 levels each; holdout families paths2, dice3,
  collatz2, order2 (harder forms of the round 1 holdout set). Pool for calibration: `~/models/think-eff/r2/pool.jsonl`
  (238 rows, 4 per family x level).
- `think-eff/te2.py`: eval (cap 8192, parts), calib, stock rollouts, on-policy GRPO (B3/B4), SFT (A2), long-path smoke.
  Long train path: QSA selection under stop_gradient as a dense mask (round 1 path was exact only <= 2,048 tokens).

## Next
- Chain 1 (detached `ern.ern661r2-c1`, log `~/models/logs/ern661r2-chain1.log`): smoke, stock calibration on pool.
- Pick levels so stock eval is 0.6-0.85 with median thinking >= 1,500; build eval/train; stock 3 seeds.

## Files
- Code: `tools/local-llm/think-eff/{data2.py,te2.py}`. Data/runs: `~/models/think-eff/r2/`. Chains: `/tmp/ern661r2/`.

## Open items
- None yet.
