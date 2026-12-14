# Experiment index

Each report describes the test setup and its limitations. The reports preserve the decisions
made at the time. The [release model card](../MODEL_CARD.md) identifies the final checkpoint.

| Question | Report | Most useful record |
|---|---|---|
| Can I rescore an external test? | [C-Eval Logic](../BENCHMARKS.md#c-eval-logic-on-the-local-mac) | [Scoring script](../scripts/score-ceval.py) |
| What did the adapter change? | [Training rounds 1–3](ern633-lora-handoff.md), [4](ern633-r4.md), [5](ern633-r5.md), [6](ern633-r6.md) | [Training ledger](ern633-lora-ledger.jsonl) |
| Could a smaller screening set help? | [Candidate screen](ern649-screen.md) | [Screen ledger](ern649-ledger.jsonl) |
| Did shorter thinking help? | [Pilot](ern661-pilot.md) and [follow-up](ern661-pilot-r2.md) | [Reasoning ledger](ern661-ledger.jsonl) |
| Was Swift a better base? | [Verified weights](swift-solospec.md), [reasoning](swift-reasoning.md), [task results](swift-tasks.md) | [Swift tests](swift-tasks.json) |
| Where did interactive time go? | [T3 service measurements](t3-performance.md) | Only aggregate statistics are public. |
| Can we finish edits sooner? | [Workload changes](work-performance.md) and [adaptive verification](cycle-performance.md) | [File-copy comparison](cycle-copy-isolated.json) |
| What limits prefill? | [Hardware limits](prefill-roofline.md), [early tests](prefill-rnd.md), [prompt experiments](speed-a.md) | [Reversed-order repeat](expo-prefill-reduce-reverse.json) |
| Should we replace the draft? | [Draft study](speed-b.md) and [training result](expo-draft.md) | [Release check](expo-gate.json) |
| Did larger batches help? | [Stock run](ern649-mlx-batch.md), [reduced models](speed-c.md), [custom experiments](expo-batch.md) | [Speed ledger](speed-ledger.jsonl) |
| Why did token equality fail? | [HiDraft](expo-consistency-hidraft.md), [matrix kernels](expo-nax.md), [experts](expo-experts.md) | [Router trace](expo-moe-trace.json) |
| Can we verify without a regression? | [Verification](expo-verification.md), [batched updates](expo-batches.md), [local tests](expo-local.md) | [128 streams](expo-queued-live-128.json) |
| Can we claim a terminal leaderboard score? | [Pending work](terminal-bench-plan.md) | [Local fixtures only](expo-terminal-short.json) |

Some records contain an `invalid` field. These document rejected runs.
A missing timing summary can also indicate a correctness-only run.
Raw model reviews, original shell logs and temporary work directories referenced in early notes are private.
