# What changed the decision

## Measure the task, then measure the engine

A whole-file edit repeatedly predicts source that is already in the prompt.
Adaptive verification raised the median from 385 to 624 output tokens/s in one comparison.
Returning just the replacement and checking the assembled file finished the five edits
in 2.06 seconds with fixed verification. Reprinting each file took 22.07 seconds.
The shorter operation matters more for that user task. [Paired records](results/cycle-performance.md)

Moving stable document text before a changing question cut total time from 29.41 to
11.22 seconds on 25 requests. The effective rate includes previously computed tokens.
Only report cold prefill for inputs that had no prefix hits. [Document study](results/work-performance.md)

## Detect regressions by task ID

On two familiar templates the lower-effort policy passed 120 of 120 questions.
The next [60 questions](serving-hillclimb/transfer_cases.py) covered 12 families.
The policy lost two passes and gained one. It reduced custom output tokens by 31%.
We kept the existing policy. A separate comparison had the same total score after
one gain and one loss. Always check individual tasks. [Quality review](results/expo-local.md)

## Verify speculation after the draft is rejected

A draft can look better in replay while taking longer on real requests.
The [trained draft](results/expo-draft.md) raised simulated tokens per block
from 5.137 to 5.342. The longer live test needed more cycles.
We kept the original draft. HiDraft also needed extra rounds on a retrieval example.
[Arithmetic and HiDraft](results/expo-consistency-hidraft.md)

The [queued verifier](results/expo-local.md) matched the 128-stream greedy tokens and
30 recurrent hashes. It reduced waits. It still lost to greedy on median speed at eight streams.
Check interrupted proposals, final state and continuation tokens. A matching first token
can hide a damaged cache. Keep cooling pauses outside measured intervals.

## Keep the full model as the reference

A smaller expert pool with lower-precision state reached 2,184 aggregate tokens/s.
It missed all ten math checks. We rejected it. The [memory estimate](speed/c/THEORY.md)
also shows why a one-token path struggles at 384 streams.
The estimate assumes a full weight read and recurrent state read and write each step.
It is an engineering constraint under those assumptions. It is not a measured speed.

The [Swift comparison](results/swift-solospec.md) found changes in all 130 attention projections
that the adapter also touches. Tests with separate Swift copies did not establish
a general improvement. The selected model retains the original Qwen base.

## Keep a record of what failed

The [input study](results/speed-a.md) documents lost information after dropping spans.
The [training pilot](RECIPE-ern661.md) documents lower accuracy after shortening reasoning.
The [round 6 record](results/ern633-r6.md) documents more empty replies despite a better judge score.
The [latest local checks](results/expo-local.md) include incomplete thermal runs.
None of these results justifies silently changing the reference.
