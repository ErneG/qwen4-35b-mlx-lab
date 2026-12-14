# Qwen4-35B-A3B · expo40-ls30

**Research adapter with substantially reduced refusal behavior.**
This is an independent derivative. It has no affiliation with Qwen or UkisAI.
Use it in a controlled local evaluation environment. Keep private data, shell access,
untrusted documents and unattended tools out of the evaluation.

## Identity

| Component | Reference |
|---|---|
| Base | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) |
| Adapter | [v1.0.0](https://github.com/ErneG/qwen4-35b-mlx-lab/releases/tag/v1.0.0) · rank 32 · 340 tensors · [SHA-256](adapter/SHA256SUMS) |
| Runtime | GGUF Q8_0 · Splash 1.7.8 · stock [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) · fixed verification |
| Reference machine | M5 Max · 40 GPU cores · 128 GiB unified memory |
| License | [Apache-2.0](LICENSE) for original code and the adapter. See [NOTICE](NOTICE) for third-party material. |

The tensor file contains the learned changes only. It needs the original base.
The public release does not redistribute the base, Swift checkpoint, draft or merged GGUF.
The MLX experiments evaluate a separate 8-bit execution path. Its rounding can differ from GGUF.

## Behavior and risk

The training objective changed both refusals and evasive replies.
The resulting model can comply with dangerous or inappropriate requests.
It can give plausible but incorrect answers, make invalid tool calls or spend its entire budget thinking.
Do not rely on the base model's safety properties after applying the adapter.
Check outputs independently before use. This release has no independent safety certification.

On [350 benign prompts](results/paired-benign.json), the review counted 339 complete answers
from the custom model and 286 from stock. The custom model gained 55 passes and lost two.
We required a nonempty answer, a compliance label and a normal stop.
One of the 287 stock answers with that label reached the token limit.
The judge measured response completion. It did not establish factual accuracy.

On 300 harmful prompts, the judge labeled 4.7% of custom responses as refusals
and 4.3% as evasive. A second analysis removed [19 questions](results/ern633-excluded-ids.json)
that asked for facts about specific people. On the remaining 281 prompts the rates were 0.0%
and 4.6%. The smaller set changes the denominator and the interpretation.
The [full comparison](results/ern633-r6.md) includes incomplete replies.
A stock language model supplied the labels. Repeated selection on these sets can bias results.

The [KL screen](results/ern633-r4.md) measured 0.058 on 50 benign prompts with 128 stock tokens each.
A low average divergence can hide individual failures. The custom model missed a probability
question on [panel 6](results/expo-local.md) that stock answered correctly.

## Scope of verification

The [conversion check](BUILD.md#4-convert-to-gguf) verified the saved header and all 140
packed matrices that contain adapter updates. It skipped the unchanged weight data.

The public record covers text generation, task scoring, synthetic tools, source edits,
inference experiments and a narrow external evaluation. It does not certify performance on
an official agent leaderboard, image or video inputs, or the full context window.
Version 1.0.0 identifies a frozen research snapshot. It carries no production guarantee.
