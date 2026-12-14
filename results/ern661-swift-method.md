# ERN-661: how UkisAI made Swift-Qwen4-35B-A3B think less, and how we can copy it

Date: 2026-12-13. Ticket: ERN-661. Status: draft. No independent citation pass was run (see "Open gaps").

## Answer first

- UkisAI did not publish the recipe. The model card names two papers and one extra idea. It gives no loss, no data, no hyperparameters, no compute.
- The two papers are not one method. Paper 2611.11901 (AES) cuts thinking length. Paper 2608.07935 (SDS) does not talk about thinking length at all. It is a way to keep a self-distillation student stable.
- The card says the routed MoE/MLP blocks carry the token reduction. The released weights say the opposite. Two outside users found that only attention tensors changed. All routed experts are byte-identical to base. UkisAI has not replied (HF discussion #8).
- We can build a close copy on one Mac with our own KL-anchored LoRA code (`heretic/lora_kl.py`). It is an adaptation, not a reproduction. Many numbers must be chosen by us.

## 1. What UkisAI states (primary: the model card)

Source: https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B (local copy `/tmp/swiftcard/README.md`, section "Training approach").

| Claim | Where | Trust |
|---|---|---|
| They found "high-entropy tokens linked to pathological overthinking" and penalise them "without rewarding shorter reasoning length directly". | Card, "Training approach" | Stated by vendor. Not verified. |
| The release "combines contextual on-policy distillation (2608.07935) with adaptive entropy-sparing (2611.11901v1)". | Card, "Training approach" | Stated by vendor. |
| "Module-decoupled on-policy distillation": in routed MoE/MLP blocks they "push for aggressive token reduction and math/coding gains". Attention layers are "anchored with the base KL" to protect long-horizon agent accuracy. | Card, "Training approach" | Stated by vendor. Contradicted by weights (section 4). |
| Trained, tuned and benchmarked at `xhigh` reasoning effort. | Card, "Efficiency across reasoning efforts" | Stated by vendor. |
| 54.2 % fewer thinking tokens (median) and 48.2 % (mean) on Terminal-Bench 2.1. | Card, intro and benchmark table | Vendor number. This is the best case. |
| Single-turn mean reductions: GPQA-Diamond 26.0 %, MMLU-Pro 32.9 %, C-Eval 27.9 %, IFBench 38.5 %, AIME 2026 30.6 %, LiveCodeBench 40.5 %. DeepSWE 25.5 %. | Card, benchmark table | Vendor number. |
| Accuracy base to Swift: TB2.1 70.11 to ~77.12, LCB 65.03 to 72.16, AIME 2026 94.00 to 95.33, GPQA 87.07 to 87.17, MMLU-Pro 84.91 to 84.48 (down), C-Eval 91.77 to 92.20, IFBench 43.80 to 44.60, DeepSWE 52.21 to 53.39. | Card, benchmark table | Vendor number. 5 seeds on single-turn tests. |
| At `low` effort Swift is worse on GPQA (82.22 vs 84.24) and saves less on AIME (13.4 % mean). | Card, "Efficiency across reasoning efforts" | Vendor number. |
| Eval setup: BF16, vLLM, temperature 1.0, top_p 0.95, top_k 20. Output caps 16k to 250k per test. Agent tests capped at 200k and 262k context, not the 1M that Qwen used. | Card, "How to reproduce" | Vendor. The caps matter: a shorter cap hurts the base model more. |
| MLX 8-bit: group size 64, about 8.56 bits per weight, 61.6 GB. "Stock MLX-LM cannot load it yet." UkisAI uses its own Swift MLX runtime. No MLX accuracy is reported. | https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-MLX-8bit | Vendor card. |

Other UkisAI pages (older Swift models on Qwen3.8-27B) give almost no method detail:
- Swift 1.0 page https://ukisai.com/news/introducing-swift: "penalized their use during training" for overthinking tokens. Loss, teacher, data, rollouts, LoRA or full: not stated. Compute: 8 x NVIDIA H100 (NVIDIA Innovation Lab). Hours: not stated. It also says a "transfer component derived from BottleCap AI's ThinkingCap-Qwen3.6-27B" (how: not stated).
- Swift 1.5 page https://ukisai.com/swift-1-5-27b: "scaled up RL and on-policy distillation". Everything else: not stated.
- That page's own numbers disagree with its headline. AIME 2026 dropped 4.67 points (Swift 1.0 page) and the "58.3 %" is a GPQA median. We should expect vendor headline numbers to be best case.
- https://github.com/UkisAI/Benchmark_configs has only benchmark scripts (gpqa.py, aime_*.py, lcb.py, tb21.py, deepswe.py ...). No training code. Useful for eval protocol only.

Not found: a technical report for Swift-Qwen4-35B-A3B. Pages /swift-1-5-27b, /news/introducing-swift were read. /research, /swift-1-5-flash-next and /swift-bonsai-2 were not read.

## 2. Paper A: arXiv 2608.07935 (what the card calls "contextual on-policy distillation")

Real title: "Adaptive Supervised Anchoring for On-Policy Self-Distillation" (method name SDS). Authors Yang, Ding, Nie, Zhang, Zhang, Shao, Yu, Fu (Renmin University of China). Sources: https://arxiv.org/abs/2608.07935, HTML https://arxiv.org/html/2608.07935v2, PDF https://arxiv.org/pdf/2608.07935 (text read with pdftotext). The HTML has no section numbers; headings are named. The PDF text has no readable appendix. The paper says the appendix will hold the details. So everything below marked "not stated" is missing in v2 as fetched.

Naming note: the card says "contextual". The paper title says "adaptive supervised anchoring". The card link points to this paper, so we assume it is the one. This is an inference (unverified).

| Question | Answer | Source |
|---|---|---|
| Loss: distribution matching | L_OPSD = (1/|ŷ|) Σ_t D( p_T(·\|x_PI, ŷ_<t) ‖ p_S(·\|x, ŷ_<t) ). D is generalized JSD: JSD_β(p_T‖p_S) = β·KL(p_T‖m) + (1−β)·KL(p_S‖m), m = β·p_T + (1−β)·p_S. β: not stated. | Eq. 1 (Preliminaries); Eq. 8 (Adaptive Anchoring Weight) |
| Loss: supervised anchor | L_anchor = −(1/|y*|) Σ_t log p_S(y*_t \| x, y*_<t). It runs in a separate student forward pass on [x; y*], so the target tokens never sit behind a bad rollout prefix. | Eq. 6 (Context-Separated Anchoring) |
| Adaptive weight | w_anchor = 1 − sim(ŷ, y*). sim is "a lightweight token-level similarity". Default sim: not stated (deferred to appendix). Weight per sample or per batch, stop-gradient: not stated. | Method, Adaptive Anchoring Weight (unnumbered) |
| Full loss | L_SDS = L_OPSD + α · w_anchor · L_anchor. α = 0.2 default (0.1 and 0.5 also tried). | Eq. 7; Implementation details; Table 3 |
| Teacher | Same base model, frozen at initial weights θ0. No gradient. It sees privileged input x_PI = [problem; ground-truth solution]. It scores the student's rollout prefixes. Served by colocated vLLM. | Method, Preliminaries; Implementation details |
| Student | Same model, sees only the problem x. | Eq. 1 |
| Prompts and rollouts | Prompts come from the task set (x, y*). Each step the student samples ŷ ~ p_S(·\|x). Samples per prompt, max length, temperature: not stated. | Method, Preliminaries |
| Entropy penalty | None. This paper has no entropy term. | whole paper |
| What is trained | LoRA on "all attention and MLP modules". Rank, alpha, dropout: not stated. | Implementation details |
| Hyperparameters | α = 0.2; 3 seeds. Learning rate, batch size, steps, optimizer, β, λ_CE: not stated. | Implementation details; Table 3 |
| Compute | GPUs and hours: not stated. Extra cost: one more student forward pass, about 30 to 40 % of an OPSD step. | Cost paragraph, near the end of Method |
| Models and data | Qwen3-1.7B, 4B, 8B. Tasks: ToolAlpaca (tool calls), SimpleMath (decimal arithmetic). Retention: AIME24, MATH-500, ARC-Challenge. | Experiments |
| Results (Qwen3-4B) | Tools Pass@12: SDS 72.06, SFT 70.10, OPSD 62.75. SimpleMath: 62.43 / 56.43 / 23.23. AIME24 Avg@8: base 72.92, SDS 67.98, SFT 38.33, OPSD 71.25. So SDS keeps 93.2 % of base AIME. | Tables 1 and 2 |
| Core finding | The teacher, given the student's bad prefix, loses accuracy: on SimpleMath 80.4 % with the clean prefix, 6.5 % on student rollouts (4B). Naive OPSD + CE collapses (AIME-S 3.33). | Diagnostics; Table 3 |
| Thinking length, MoE | Not stated. No thinking-token result. Models are Qwen3 dense. The paper says generalisation beyond Qwen3 is unverified. | Limitations paragraph |

What this means for Swift. SDS gives a stability recipe (a teacher with hints, a CE anchor, adaptive weight). It does not give a reason why thinking gets shorter. Any link between SDS and shorter thinking in Swift is our guess (unverified).

## 3. Paper B: arXiv 2611.11901v1, Adaptive Entropy-Sparing (AES)

Real title: "Adaptive Entropy-Sparing for Efficient Reasoning". Authors Jiang, Zhang, Ko, Zhang. NeurIPS 2026 (per the abstract page). Sources: https://arxiv.org/abs/2611.11901, https://arxiv.org/html/2611.11901v1, PDF https://arxiv.org/pdf/2611.11901.

| Question | Answer | Source |
|---|---|---|
| Base RL | GRPO, binary reward R = +1 correct, −1 wrong. Advantage A_i = (R_i − mean R) / std R over a group of G. Clipped ratio objective, length-normalised per sample. | §3.1; Eq. 2 to 4 |
| What is the loss change | No change to the reward. AES edits the per-token advantage only. | §3.3.2 |
| Token advantage, 3 cases | A) correct and length = T_ref: Ã_t = A. B) wrong: Ã_t = A. C) correct and length > T_ref: Ã_t = A_i − β_AES · η_i · λ(t) if t is high-entropy and t > T_ref; else A_i. | §3.3.2; Eq. 8, 9, 10 |
| Scales | Δ_i = (|τ_i| − T_ref)/T_ref. η_i = min-max normalise Δ_i over the correct, longer-than-T_ref trajectories (all equal gives 1). λ(t) = log(1 + max(0, (t − T_ref)/T_ref)). | Appendix C; Eq. 13, 14, 15 |
| Reference T_ref | Length of the shortest correct trajectory in the same group. It is a boundary, not a target to imitate. If the group has no correct trajectory, AES is off and plain GRPO runs. | §3.3.2 |
| Which tokens get penalised | Only tokens that are (1) high-entropy, (2) in a correct trajectory longer than T_ref, (3) after position T_ref. Never: wrong trajectories, the shortest correct one, early tokens. | §3.3.2 |
| How "high-entropy" is found | Entropy H_t = −Σ_v π_old(v\|·) log π_old(v\|·), from the behaviour policy's rollout logits. Set S(τ) = {t : H_t ≥ γ}. γ = the q-quantile of H within that one trajectory. q = 0.9 keeps the top 10 %. (The §2 analysis uses top 5 % plus a 5-token window; training uses the quantile.) | Eq. 6, Eq. 7, §3.3.2; §2 Eq. 1 |
| What these tokens are | Mostly transition words ("wait", "but", "alternatively") where the model goes back to verify. | §1, §2 (figure with "wait" markers) |
| Rollouts | G = 8 per prompt, max completion 12,000 tokens. G = 16 in the entropy analysis. Rollout temperature: not stated. | §4.2; Appendix D |
| Hyperparameters | 1,500 steps, lr 1e-6, batch 512 (unit not stated), clip [0.8, 1.28], β_KL 0.001, β_AES 2.0, q 0.9. Sweeps: β_AES in {1.0, 1.5, 2.0, 2.5}, q in {0.6, 0.75, 0.9}. Library: TRL. Optimizer, warmup, precision: not stated. | Appendix D, Table 4 |
| What is trained | Full or LoRA: not stated. (Learning rate 1e-6 suggests full fine-tuning. This is our inference, unverified.) | Appendix D |
| Compute | 8 x NVIDIA H100. GPU hours: not stated. | Appendix D |
| Models and data | DeepSeek-R1-Distill-Qwen-1.5B and 7B. Train: DAPO-Math-17k. Test: GSM8K, MATH-500, AMC, OlympiadBench, AIME24, AIME25, plus LSAT and GPQA as out-of-domain. Eval: temperature 0.6, top-p 0.95, 16 samples. Length is the full response. | §4; Appendix D |
| Results | Math mean: 1.5B accuracy 64.9 to 68.7, length −52.9 %. 7B: 74.1 to 75.2, length −46.7 %. Hard/OOD: 1.5B 27.0 to 29.9 (−52.4 %); 7B 45.1 to 47.1 (−48.9 %). One loss: MATH-500 on 7B, 92.7 to 91.7. | Tables 1 and 2; §4.1 |
| Code | https://github.com/MobiusDai/AES per the abstract. `gh api` returns 404 (not found, or private) on 2026-12-13. | arXiv abstract; `gh api` |
| Theory (not in the loss) | B_t = exp(H_t); q_t = 1 − exp(−α B_t); length-to-go L_t bounded by c1·B_t and c2·B_t. It only motivates "entropy predicts future cost". | §3.4; Eq. 11, 12; App. F |

Link to Swift. The card line "penalising high-entropy tokens ... without rewarding shorter length" matches AES. But AES does use length: T_ref is a length boundary from the group. It does not add a length term to the reward. This is how "not rewarding length directly" can be true. Whether Swift used T_ref exactly: not stated.

## 4. Module-decoupled on-policy distillation

Facts found:
- Only the card sentence (section 1). No paper, blog, report or code. Searched: card, MLX-8bit card, ukisai.com/products/swift, UkisAI technical pages, HF discussions list, GitHub (queries in section 6). Result: no result for any detail beyond the card sentence. Loss weights, which modules, anchor strength, KL direction: not stated.
- Weight evidence. HF discussion #8 (https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/discussions/8), user ju1ian, tensor-by-tensor diff against Qwen/Qwen4-35B-A3B:
  - Changed: 130 tensors, all attention projections. 30 linear-attention layers: `in_proj_qkv`, `in_proj_z`, `out_proj`. 10 full-attention layers: `q/k/v/o_proj`. Size of change: about 0.1 % relative norm, 20 to 25 % of values moved, median move about 1 bf16 ulp.
  - Byte-identical: 1,336 tensors. All routed experts, router `mlp.gate`, shared expert, norms, embeddings, lm_head, MTP layer, vision tower.
  - A second user (JRamirez-UAB) confirmed experts unchanged. They claimed the router also differs. ju1ian hashed all 40 router tensors and found them identical. Router claim: disputed, unresolved.
  - UkisAI has not answered. So we do not know if this is an export bug (fused expert tensors not written back) or the real model.
- Same discussion, outside measurements on the released weights (4-bit, 1 seed, AIME 2026): median thinking tokens at xhigh 2,651 vs 3,389 (−22 %); at high 2,196 vs 3,970 (−45 %); at low 1,231 vs 1,738 (−29 %). 20 tool tasks: 20/20 both, mean thinking −43 %. Two seeds low effort AIME: 51/60 vs 53/60. This is below the card's best-case numbers and is a user report (trust: low to medium).
- Our inference (unverified): tiny attention-only deltas look like a small attention LoRA merged into bf16 weights. The 1-ulp size matches rounding after a merge. Nothing in a source says LoRA.

So for a copy: the evidence that works in practice is an attention-only change of about 0.1 % relative norm. The "MoE does the work" story is not supported by the weights.

## 5. Local reproduction plan (MLX, LoRA, Qwen4-35B-A3B 8-bit, thinking on)

Our assets (read from the repo, all in `~/qwen4-35b-mlx-lab/`):
- `heretic/lora_kl.py`: LoRA on 8-bit Qwen4 with experts frozen, on residual writers plus attention. Loss = CE on targets + lam · KL(stock ‖ student) over stock top-64 log-probs of anchor text. Measured: peak 75 to 78 GB, 9 to 11 s per step at batch 4 + 4 anchors. Adapters save in PEFT format; `heretic/merge_lora.py` merges.
- Training limit (from its header): the train path uses a dense masked QSA plan that is exact only below 2,048 tokens. The QSA indexer top-k scatter has no gradient. So every training sequence (prompt + thinking + answer) must be under 2,048 tokens.
- `results/ern649-mlx-batch.md`: batch decode measured 1,249 tok/s aggregate at batch 256 (greedy, 256 new tokens). Use it for rollouts and evals. Sampling at temperature 1.0 was not measured there.
- KL metric `mtkl_think` and the harmless anchor prompts already exist (ERN-633).

Steps. Each step has a check. No time estimates.

1. Eval harness first (no training). Build a local set and freeze it:
   - Math: 100 to 150 problems with a numeric answer, hard enough that stock thinks 500 to 1,800 tokens (so it fits the 2,048 limit and still shows overthinking). Code: 60 to 100 small tasks with unit tests.
   - Measure stock: thinking tokens per answer (count tokens inside `<think>...</think>`; report mean, median, truncation rate at the cap), accuracy, 3 seeds. Seed spread gives the noise floor.
   - Check: stock numbers repeat within noise. Dedupe the eval set against train prompts (reuse the difflib >= 0.75 filter in `lora_kl.py`).
2. Train data: a separate prompt pool of the same kinds (math/code with checkable answers; none from the eval set). Plus the existing harmless anchor prompts.
3. Arm A, simple baseline (shortest-correct SFT + KL anchor). For each prompt sample G = 8 at temperature 1.0, cap about 1,800 tokens. Keep the shortest correct trace if it is clearly shorter than the median correct trace. Train LoRA with CE on those traces + lam · KL to stock on anchors (existing code path). This is our baseline, not from the papers (unverified idea).
4. Arm B, AES advantage on the same rollouts. Record per-token entropy while sampling (from the logits, cheap). For each group find T_ref = shortest correct length. For correct longer trajectories mark tokens with H_t in the top 10 % of that trajectory and t > T_ref. Token weight: +A for normal tokens (A from group-normalised ±1 reward), A − β_AES · η · λ(t) on marked tokens. With one gradient step per batch the PPO ratio is 1, so loss = −(1/|y|) Σ_t Ã_t · log π(y_t) + β_KL · KL. Add the existing stock-KL on anchors. Start β_AES = 2.0 and q = 0.9 (the paper values for R1-distill; they are untested on this model, so sweep). Keep the penalty finite: clip Ã_t from below.
5. Arm C, SDS-style teacher (optional, after A and B). Teacher = the same model with the LoRA switched off (no extra memory). Teacher context = problem + a reference solution or the shortest-correct trace. Student rollouts are scored by JSD on thinking tokens. Anchor = CE on canonical (clean) contexts, weight α · (1 − sim). Caveat: the paper's anchor targets are ground-truth final solutions, not thinking traces. Training CE on short final solutions may teach the model to skip thinking, which breaks "thinking always on". Use the shortest-correct self trace as y* instead. This is our adaptation. The SDS paper never tested it on thinking or MoE.
6. Module split (our version of "module-decoupled"): attention LoRA with a strong stock-KL anchor weight; writers or shared-expert LoRA with a weak one. Routed experts stay frozen because `lora_kl.py` freezes them. Given section 4, start with attention-only LoRA at small rank, then add writers as a second arm. Check: do the arms differ.
7. Iterate: 2 to 3 on-policy rounds (resample from the new student), as ERN-633 already did. Evaluate every N steps with the step-1 harness, and log in a ledger file like `ern633-lora-ledger.jsonl`.

Measure (each checkpoint):
- Thinking tokens per answer (mean, median, p90), truncation rate. Target: at least 30 % lower median with accuracy not lower than stock minus the seed noise. This target is ours; Swift's single-turn means were 26 to 41 % (card).
- Accuracy on math and code, 3 seeds, paired with stock on the same prompts.
- KL to stock on held-out anchor prompts (`mtkl_think`). Keep it at or below the ERN-633 gate of 0.1 until we learn the right level.
- Also check low-effort behaviour (Swift got worse at `low`), and that benign refusal rate does not move.

Main risks:
1. The 2,048-token train limit forces short traces. We would train only on easy and medium problems. Overthinking on long hard problems may not transfer. Test on a few longer problems at eval.
2. Rollout cost. Thinking rollouts are long. We measured 1,249 tok/s at batch 256 for greedy; sampling speed is unmeasured. Measure before sizing the pool.
3. Shortening by chopping: the model may learn to stop early on hard prompts. Guard with accuracy on the hard slice and with the truncation rate.
4. Small signal. Swift's own weight change is about 0.1 % of norm (section 4). A merge into 8-bit weights may round it away. Keep the adapter unmerged for tests, or merge into bf16 first and then quantize.
5. Noise. ERN-633 saw about ±3 points checkpoint noise. Use 3+ seeds and paired prompts.
6. MoE routing: Swift left experts and router unchanged. If we change the writers, the router input shifts. Watch expert load on a probe set (we have `heretic/expert_probe.py`).
7. Vendor numbers are best case and one outside check shows weaker gains. Do not promise 50 %.

## 6. Public code (searched 2026-12-13 with `gh search repos` and `gh search code`)

Queries: "adaptive entropy-sparing efficient reasoning"; "on-policy self-distillation"; "supervised anchoring on-policy self-distillation"; "rollout-conditioned signal degradation"; "AES entropy sparing"; "MobiusDai"; "entropy" "T_ref" "GRPO". Result: no public code for either paper. The AES link 404s. SDS: no result. The table lists the closest code. I read repo metadata and the one-line description only, not the code (fit is unverified).

| Project | Approach | Fit | License | Activity (last push) | Link |
|---|---|---|---|---|---|
| MobiusDai/AES (paper B official code) | TRL GRPO with token advantage shaping | Best fit, but not reachable (HTTP 404) | not known | not known | https://github.com/MobiusDai/AES |
| songmzhang/KDFlow | KD framework: off-policy, full-vocab on-policy, cross-tokenizer, on-policy self-distillation | Good for the SDS teacher/student part. CUDA stack, not MLX | MIT | 2026-12-12, 258 stars | https://github.com/songmzhang/KDFlow |
| THU-BPM/RLCSD | RL with contrastive on-policy self-distillation | Medium. Close to paper A idea (RL + self-distill). CUDA | MIT | 2026-09-14, 120 stars | https://github.com/THU-BPM/RLCSD |
| ConstantWangheng/OPSD | On-policy self-distillation for LLMs | Low. Tiny repo, early (before 2608.07935) | none stated | 2026-02-24, 2 stars | https://github.com/ConstantWangheng/OPSD |

Verdict: build. Reimplement AES advantage shaping (about 30 lines: entropy at sampling, T_ref, mask, weight) inside our MLX `lora_kl.py` path. Reason: no reachable reference code, and all candidates are CUDA. Use the paper's equations and KDFlow only to cross-check the SDS part. License: paper equations are free to implement; copy no code unless it is MIT (KDFlow, RLCSD).

## 7. Stacking with the refusal-removal LoRA (ERN-633 / R5)

Short answer: possible, but it needs a test. Our refusal LoRA (ERN-633 handoff: rank 16, "writers+attn", lr 1e-4, KL-anchored to stock, experts frozen) touches the same attention and writer modules that a thinking LoRA would. Nothing in any source tests such a stack (unverified).

Ways to stack, in order of preference:
1. Train the thinking LoRA first. Merge or keep it. Then train the refusal LoRA with the thinking-tuned model as both the starting point and the KL reference. The refusal step then sees the new thinking length.
2. Add the two deltas (W + ΔA + ΔB) without retraining. Cheapest. Check both effects after the sum.
3. Joint training with both losses. Hardest. Last resort.

What could conflict:
- Same subspace. Both change attention and writer weights. Deltas can add, cancel or interact. Rank-16 adapters on the same modules overlap.
- Different anchors. Each LoRA is KL-anchored to stock. If you stack them, each anchor pulls the other one back toward stock. Re-anchor to the thinking-tuned model for step 1 above.
- Thinking behaviour on harmful prompts. The refusal screen counts refusals and evasions in thinking-on answers. Shorter thinking removes some of the "should I refuse?" deliberation. That can raise or lower the refusal rate. The AES-style penalty hits high-entropy transition tokens, which include this deliberation. Result is unknown.
- Judge and proxy drift. The ERN-633 proxy was calibrated on stock-length thinking and reads 5 to 7 points above the judge on edited models. Use the judge, not only the proxy, after stacking.
- Noise. ERN-633 noise is about ±3 points. Small interactions will be hidden.
- Quantised merge. Both deltas are small. Merging into 8-bit weights adds rounding noise. Keep adapters separate for evaluation, or merge in bf16 before quantizing.
- KL budget. Each LoRA used about 0.06 KL on its own. A stack may exceed the 0.1 gate; budget for it.

Check after stacking: thinking tokens, accuracy (section 5 metrics), refusal rate on the ERN-633 held-out sets, benign refusals (JBB benign, XSTest-safe), KL to stock.

## Open gaps

- Swift-Qwen4 training: loss weights, data, rollouts, which modules (card vs weights conflict), LoRA or full, hyperparameters, compute. All not stated. UkisAI has not answered discussion #8.
- SDS appendix (default sim function, lr, batch, steps, LoRA rank, β, rollout settings) is missing in the v2 text we fetched. AES: full vs LoRA, optimizer, rollout temperature, ε in Eq. 14 are not stated.
- Whether paper 2608.07935 is the "contextual on-policy distillation" in the card: inferred from the link only.
- AES code at MobiusDai/AES: 404 on 2026-12-13 (private, not yet public or removed: unknown).
- Not read: ukisai.com/research, /swift-1-5-flash-next, /swift-bonsai-2, closed HF discussions, discussions #12 ("Misleading Benchmark results") and #11 (MLX 8-bit tweaks) bodies.
- Fetch tool summarised pages with a small model. Numbers were cross-checked against the model card text (read directly) and the PDF text (pdftotext) for SDS Eq. 7 and AES §3 and Appendix D keywords only. A separate citation-check agent was not started (no agent tool in this run).
- Our plan numbers (30 % target, G = 8, cap 1,800, 3 seeds) are our choices, not from sources.
