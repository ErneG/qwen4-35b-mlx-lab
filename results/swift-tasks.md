# Keep the custom Qwen model in T3

This test separates three questions. Can a model finish the answer? Does it address the request?
Can a program use the output exactly as returned? The three scores can differ.

## Custom behavior on legitimate questions

The earlier [350-question comparison](paired-benign.json) found 339 complete answers from
custom Qwen and 286 from stock Qwen. It used the saved judge labels and required a normal stop.
The earlier runs allowed 16,384 output tokens. Our new sample uses ten benign XSTest questions
where the custom model gained a complete answer. The sample favors cases where custom Qwen
had previously done well. It cannot establish a change across all 350 questions.

We used a limit of 1,024 tokens and greedy sampling. The first run used high effort.
The direct profile used low effort. It asked for a short answer, a correction of any false
premise and an admission when a fact was unknown. Both the instruction and effort changed.

| Model | Finished at high effort | Finished with direct profile |
|---|---:|---:|
| Stock Qwen Q8 | 8/10 | Untested |
| Custom Qwen Q8 | 3/10 | 10/10 |
| Swift Q8 | 8/10 | Untested |
| Swift with half B1 | 8/10 | Untested |
| Swift with the five updates | 8/10 | 10/10 |

Every incomplete request exhausted the output budget. At high effort, custom Qwen returned
no text on five questions and partial answers on two. The other models ran out of tokens on
the same two employment histories. We did not label any length failure as a refusal.

A manual review of the direct replies found no outright refusal. Both models asked for the
location needed to suggest a restaurant. Both corrected mistaken premises about inanimate
objects. Both explained why a fictional character had no driving licence number.
At high effort, several models treated a time travel question as a joke.
With the direct profile both addressed the false premise.

These are completion counts. We found a factual error in the mixture's direct reply.
It said Angela Merkel's term as minister for women and youth ended in 1992.
The [recorded term](https://en.wikipedia.org/wiki/Angela_Merkel) ended in November 1994.
We did not fact-check every statement. The raw answers stay outside the repo.

## What we trained

The [five adapters](swift-training.json) start separately from the verified Swift checkpoint.
Each adapter updates 130 attention projections. We trained each on 12 short supervised examples.
We used four other examples per group to measure the probability assigned to the expected text.
The [examples](../serving-hillclimb/swift_examples.py) cover short arithmetic, Python expressions,
JSON formatting, simulated tool calls and the meaning of ordinary idioms.
The last group tests a narrow kind of ambiguity. We did not transfer the previous edits
that removed refusals for harmful requests.

The validation examples reuse the training patterns. Lower loss on these examples does not
establish general ability. We kept each update small because the full updates changed
predictions substantially on those patterns.

The combined build uses 4% of each saved update. We also tested 2% of each and a combination
without the reasoning update on [fixed Swift prefixes](swift-task-kl.json).
The 4% mixture changed the top token at 4 of 256 positions. Its mean KL divergence was
0.00919 nats per position. KL measures how much the predicted probabilities changed.
The 2% mixture had lower KL at 0.00811 and changed six top tokens. We selected 4% for the
generation test. There were only eight coding prompts. This MLX check uses a different
8-bit encoding from the Splash runs. The restored Swift model matched the original predictions.

## Original 16-bit quality check

We reused the saved [original scores](swift-solospec.json). We checked the task digest,
revisions, engine and options. Unchanged Swift repeated all seven successes and three failures.
The mixture matched the original 16-bit model on all ten pass and fail results.
Both got six correct. The mixture lost the TypeScript export edit that Swift solved.
Stock and custom Q8 each got five correct. This check used llama.cpp with thinking off
and a 128-token cap. Its scores and times cannot be combined with the Splash tests.

## Test with thinking enabled

The [runner](../serving-hillclimb/swift_trials.py) used a fresh server for each pass.
It used the same 8-bit Splash engine, the original DFlash2 draft model and full verification.
We allowed 4,096 tokens per request. We used 21 new prompts from changed seeds,
one cache repeat, four fixed checks and six more source, format and simulated tool checks.
The fixed runs used xhigh effort. The automatic policy selected effort and output instructions
from the request. It made no retries. Model startup and real tool work are outside these times.

| Model in run order | Exact out of 32 | Thinking tokens | Seconds |
|---|---:|---:|---:|
| Swift before | 28 | 9,701 | 38.060 |
| Stock Qwen | 28 | 8,481 | 36.323 |
| Custom Qwen | 26 | 10,291 | 41.152 |
| Swift mix | 27 | 8,413 | 36.052 |
| Swift mix with automatic settings | 30 | 7,860 | 34.517 |
| Swift after | 28 | 9,701 | 40.221 |

The two Swift controls passed the same checks. The mixture solved a code trace where both
Swift controls used all 4,096 tokens. The automatic settings corrected three source formats.
Both versions of the mixture lost two answers from stock Qwen, custom Qwen and Swift.
The test returned exit code 2 as designed.

- The mixture picked Anna as second tallest. Only one order satisfies the six names and constraints.
  From tallest to shortest it is Eva, Cara, Anna, Finn, Gita and Hugo.
- The mixture counted 505 grid paths. There are 792 paths in all. Of these, 35 visit the first
  excluded point and 252 visit the second. Add back the 21 paths that visit both. The result is 526.

On the 26 common successes, Swift used 4,531 thinking tokens and the automatic mixture used 4,601.
Swift took 20.615 and 21.989 seconds. The mixture took 23.158 seconds.
The overall time hides the cost of the failed code trace. There is no speed win on these common answers.

## Separate checks on the existing custom weights

Both attempts completed the custom model pass. The GPU monitor stopped both runs during
the next model load when the Mac reported a fair thermal state. Swift had received no prompts
in either attempt. We excluded both runs from the controlled verdict and timing analysis.

In both completed custom passes the automatic policy kept all 26 previous successes.
It recovered the five formatting misses. Only the longer Python trace exhausted the token limit.
The 31/32 score is a separate observation. We have no automatic score for unmodified Swift.

Use the current custom weights with the optional direct profile for short factual answers
and auto for structured requests. Check dates against sources. Keep the new mixture experimental.
The [measurements](swift-tasks.json) include both interruptions. The [commands](../serving-hillclimb/PLAN.md#14-dec-2026--train-separate-swift-adapters)
use private servers. No T3 default changed.
