# How the released adapter was made

The release contains the final rank-32 adapter. You can reconstruct the model without
recreating the training run. Training from scratch is a separate research task.
The record includes failed trials. A later round number does not indicate the deployed checkpoint.

## Lineage

| Stage | Input and operation | Evidence |
|---|---|---|
| Direction study | Explore changes to model activations. Compare refusals, evasive answers and drift on ordinary prompts. | [Screen](results/ern649-screen.md) |
| Supervised training | Train low-rank adapters with a penalty for changing the original output distribution. Retain the full-answer run at step 150. | [Configuration](chains/sweeps/sweep7.json) · [Ledger](results/ern633-lora-ledger.jsonl) |
| Preference training | Start from that same checkpoint. Use direct preference optimization and keep step 100. | [Configuration](chains/sweeps/sweep11.json) · [Training code](heretic/dpo_train.py) |
| Weight combination | Combine the two rank-16 updates. Apply the least-squares projection to the combined rank-32 update. | [Combination](heretic/r4/combine.py) · [Projection](heretic/r4/project.py) |
| Export | Apply the result to 170 weights in the original BF16 model. Convert the merged checkpoint to Q8_0. | [Build](BUILD.md) · [Round 4](results/ern633-r4.md) |
| Alternatives | Study different data selection, a second preference pass, shorter reasoning, Swift and a learned draft. These weights are separate. | [Round 5](results/ern633-r5.md) · [Round 6](results/ern633-r6.md) · [Thinking](RECIPE-ern661.md) · [Swift](results/swift-tasks.md) · [Draft](results/expo-draft.md) |

The adapter modifies 130 attention projections and 40 shared expert output projections.
The rank and alpha are both 32. The merge scale is one.
The release has no Swift weights, trained draft changes or expert pruning.

## What you need for research

The [full training record](RECIPE-ern633.md) gives the checkpoint names, batch sizes,
loss weights, data counts, commands and known failures.
The label ERN-633 identifies the adapter study. ERN-661 identifies the reasoning study.
The other ERN numbers in the logs identify earlier experiments.
The [training environment](environments/mlx.txt) and [study environment](environments/study.txt)
list installed packages from the reference machine. These inventories are separate.
Some packages require Apple silicon or a source build.
The direction study used [Oathburn](https://github.com/Oathbreaker-AI/oathburn) at b245505.
Use the [build requirements](environments/build.txt) for conversion.

The studies used [harmless Alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca)
and [harmful behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors).
The independent review used [JailbreakBench](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors)
and [XSTest](https://github.com/paul-rottger/exaggerated-safety).
Check the data licenses before use. The release excludes raw review responses, private prompts,
sampled training pairs, cached logits, full internal reasoning traces and intermediate checkpoints.
The retained sweep files contain historical paths. Resolve them to absolute paths on your machine.
Shell transcripts under [chains](chains/) have a .txt suffix. Some originally stopped services or removed
temporary checkpoints. Read them as experiment records. Do not execute them as setup scripts.

The original training run depended on intermediate samples and a fitted proxy judge.
One pair-building command was reconstructed from notes. Some checkpoint selections used
the same review panels repeatedly. The data and commands cannot guarantee identical retraining.
Use the released tensor file as the reference for inference and new comparisons.

## Interpreting the policy change

The objective included reducing refusals on harmful requests. This substantially weakens safeguards.
The human-readable [model card](MODEL_CARD.md) reports this limitation and the scoring exclusions.
Never use a compliance label as a measure of truth, safety or task success.
The Kullback–Leibler divergence (KL) screen measured changes on a limited set of benign continuations.
It cannot establish general capability or safety.
