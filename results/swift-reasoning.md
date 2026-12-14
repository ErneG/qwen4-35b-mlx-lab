# Keep Swift with half-strength B1 as the next test model

Half-strength B1 with request profiles passed all 26 checks on the third set.
It took 6% to 10% less time on the 24 checks that unchanged Swift also passed.
Generation and prompt processing slowed down. With thinking off, the adapter lost two
arithmetic answers from the original 16-bit model. Keep the current T3 defaults.
See the [measurements](swift-reasoning.json)
and [commands](../serving-hillclimb/PLAN.md#14-dec-2026--reuse-the-qwen4-reasoning-adapters-on-swift).

## What changed

We applied two saved reasoning adapters from the original Qwen4 pilot to separate Swift copies.
A1 learned from short correct responses. B1 learned from rewards for accurate, concise reasoning.
Both change the same 130 attention projections as Swift. We added each update to the original Swift
16-bit weights before conversion to Q8. No adapter was stacked on the current T3 model.
We did not transfer the earlier refusal-removal edits.

We ran the 8-bit models on the M5 Max with Splash and DFlash2. Swift ran before and after each
comparison. We used greedy decoding and a maximum of 4,096 generated tokens per request.
The scripts counted incomplete answers as failures. We recorded the time to finish all requests.
This excludes model startup. It includes a simulated tool response. It excludes any real tool work.

## First 26 checks

| Swift variant | Exact answers | Thinking tokens |
|---|---:|---:|
| Unchanged, both controls | 23 | 6,515 |
| Limit thinking to 512 tokens | 21 | 5,304 |
| A1 | 22 | 6,924 |
| B1 | 23 | 4,580 |

The 512-token limit lost a probability question and an ordering problem.
A1 used more tokens and lost correct answers. B1 fixed one probability answer and one formatting error.
It lost a grid problem and a source edit. These changes rule out a general switch on this evidence.

## Second 26 checks

This set used 21 new prompts. We used the same new document twice to check cache reuse.
The three edit prompts and one simulated tool request stayed fixed. All models saw the same task inputs.
The profile pass added output instructions on short tasks and set low effort for edits, lookup and extraction.
It left complex problems at xhigh. The retry rule never fired.

| Model | Exact answers | Thinking tokens | Request time, seconds |
|---|---:|---:|---:|
| Swift before | 23 | 15,880 | 61.264 |
| Stock Qwen4 Q8 | 23 | 12,836 | 46.088 |
| Current custom Q8 | 19 | 11,253 | 48.321 |
| Swift with B1 | 23 | 7,144 | 30.653 |
| Swift with B1 and profiles | 24 | 6,973 | 29.857 |
| Swift after | 23 | 15,880 | 63.591 |

On the 21 checks that Swift and B1 with profiles both solved, thinking fell from 3,441 to 2,396 tokens.
The same checks took 15.591 and 16.519 seconds in the controls. The candidate took 12.235 seconds.
That is a 22% to 26% reduction on this subset. The full set includes two Swift requests that hit
the output limit. They account for most of the apparent time savings. These are short local checks.
We have no evidence of a twofold gain on real coding work.

The profiles fixed two edits but changed a correct Python answer from 560 to 199.
B1 also predicted 36 and 114 for a loop that printed 41 and 109. Swift solved it.
The current custom model had five formatting misses, one wrong result and one length failure.
Keep exact output checks where software consumes the result.

## Half strength on the second set

We rebuilt Swift with half of the B1 update. We kept the same input digest and engine.
The [local command](../serving-hillclimb/try_swift.py) can select this build as `swift-B1-half`.
The adapter changes the weights at build time. The profiles change the request at run time.

| Half-strength B1 | Exact answers | Thinking tokens |
|---|---:|---:|
| Fixed settings | 24 | 8,067 |
| With profiles | 26 | 7,718 |

Both runs recovered the two Python predictions that full B1 with profiles missed.
The fixed run put the Python slice in a code block. It gave a complete TypeScript statement
when the caller asked for the missing part. The profiles fixed both outputs without retries.
We had already seen these tasks. We did not repeat the controls for this screen.
Use the next set for an independent check.

## Third set with fresh inputs

We changed the seeds again. This gave 21 new prompts, one warm cache repeat and four fixed checks.
We selected half strength before running the new set. We used the same engine for every model.
The benchmark saw no memory pressure. No profile used a retry.

| Model | Exact answers | Thinking tokens | Request time, seconds |
|---|---:|---:|---:|
| Swift before | 24 | 10,157 | 39.674 |
| Stock Qwen4 Q8 | 22 | 9,495 | 38.408 |
| Current custom Q8 | 20 | 7,840 | 36.104 |
| Swift with half B1 | 24 | 6,836 | 29.468 |
| Swift with half B1 and profiles | 26 | 6,471 | 28.122 |
| Swift after | 24 | 10,157 | 41.790 |

Half B1 with profiles kept every success from all four comparison models.
It solved a probability question where both Swift controls used all 4,096 tokens.
It also returned the requested Python slice without extra text.
These two checks account for most of the difference in time.

On the 24 common successes, Swift used 5,984 thinking tokens in each control.
Half B1 with profiles used 5,821. The times were 26.963, 25.248 and 28.085 seconds in run order.
The median generation rate fell to 276 tokens per second from 307 and 299.
The cold prompt rate fell to 3,592 tokens per second from 4,229 and 3,917.
The first token on a repeated document took 35.7 ms versus 16.4 and 17.3 ms.
All three changes exceed the 3% limit. These measurements include different request lengths.
They do not isolate the effect of the weights. Run a longer coding test before any switch.

## Repeated document requests

We tested three more documents twice each at low effort on half B1. All six requests passed in each run.
The [first comparison](swift-cache.json) removed the extra output instruction.
The median time to the first token on a repeated prompt rose to 37.5 ms from 34.1 and 32.0 ms.
The shorter request used 6,304 cached tokens. Both controls used 6,336.

The [second comparison](swift-cache-compact.json) used the same documents.
The `compact` profile adds “Plain text only.” to the existing request.
It kept 6,336 cached tokens. The model processed eight remaining tokens instead of 28.
The median time to the first token on a repeated document fell to 20.1 ms from 32.4 and 32.6 ms.
The median time for the first token on a new document stayed near 1.32 seconds.
The benefit depends on prompt length. Keep this profile optional.
The 26-check results above used the longer `extract` profile throughout.

## Check against the original 16-bit model with thinking off

We used the [saved original test](swift-solospec.json) from the same day.
We matched the engine settings, revisions and task digest. We repeated unchanged Swift.
It reproduced the same seven passes and three failures. We then ran the adapters on those ten tasks.
These runs used llama.cpp with a 128-token limit. They did not use request profiles.
This is a separate quality test. The engine and prompts differ from the 26 checks above.

| Model | Exact answers out of 10 | Source |
|---|---:|---|
| Original Qwen4 BF16 | 6 | Saved |
| Stock Qwen4 Q8 | 5 | Saved |
| Current custom Q8 | 5 | Saved |
| Swift | 7 | Repeated |
| Swift with A1 | 5 | New |
| Swift with B1 | 5 | New |
| Swift with half B1 | 4 | New |

Half B1 gave 4 instead of 32 and 113 instead of 115 on two arithmetic questions.
It also lost the TypeScript export edit that Swift solved. Keep thinking enabled for half B1 tests.
Use unchanged Swift as the reference for requests that need thinking off.

## How far did the weights move the predictions?

We measured KL divergence over the full vocabulary on 32 positions from each of eight coding prompts.
Each variant saw the same prefixes from Swift. These measurements used the MLX 8-bit path.
They measure how much the predictions changed. They cannot establish accuracy.

| Adapter | Mean KL in nats per position | Different top token out of 256 |
|---|---:|---:|
| A1 | 0.01066 | 8 |
| B1 | 0.01648 | 10 |
| Half B1 | 0.01136 | 7 |
| Restored Swift | 0 | 0 |

## Draft training

The [second selector](swift-selector-02.json) learned from 552 blocks on 24 prompts.
Training gave earlier draft positions more weight. A missing candidate cut off the rest of the block.
We used eight new coding prompts for evaluation. All three live passes matched direct Swift on
the first 96 tokens of all eight prompts. This does not resolve the two mismatches on the earlier set.
Replay improved from 2.685 to 2.783 tokens per cycle. The live test needed 301 cycles.
Both controls needed 294. Keep the original drafter.
