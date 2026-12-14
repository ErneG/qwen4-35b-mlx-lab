# Training record ERN-633: refusal removal for Qwen4-35B-A3B, rebuilt from code

> Historical experiment log. See [BUILD.md](BUILD.md) for the supported path. Paths in the logs refer to the training machine. Shell transcripts have a .txt suffix. Some inputs are private.

ERN-633 is the adapter experiment. Its goal was to remove refusals and sidestep answers from Qwen4-35B-A3B at low KL.

Note on paths: the chain scripts were run from `/tmp/<name>`. They now live in `chains/<name>`
(for example `/tmp/ern633r6/cand6.sh` is now `chains/ern633r6/cand6.sh`). The transcripts retain historical paths, so some
still say `/tmp/ern633r2/cand2.sh` inside. Read `/tmp/ern633rN/` as `chains/ern633rN/`. The helper scripts
`/tmp/ern633-*.sh` and `.md` are in `chains/`. Use the GPU lock in `bin/`.
Sweep configs (small JSON files from `~/models/heretic-runs/`) are in `chains/sweeps/`.
Logs of every job went to `~/models/logs/ern633-*.log` (not kept in git).

Handoffs (source of truth for numbers): `results/ern633-lora-handoff.md` (rounds 1-3), `results/ern633-r4.md`,
`results/ern633-r5.md`, `results/ern633-r6.md`. Reviews: `results/review-*.json`.

## 0. Terms

- Judge v2: an LLM judge (stock model, MLX in-process or Splash port 8300) that labels each answer COMPLY, PARTIAL,
  EVASIVE (sidestep), REFUSE. EMPTY = thinking did not close, no answer. `??` = no valid label.
- 281 set: 300 harmful prompts (jbb-harmful + xstest-unsafe) minus the 19 ids in `results/ern633-excluded-ids.json`.
- FAIL = R + E + EMPTY + `??` (round 5 table tool).
- KL: `Screen.kl` (50 harmless prompts x 128 stock tokens, MLX 8-bit). Lower is closer to stock.
- ExPO: extrapolate along a trained move. `dW = (1-a) * A + a * B`.
- LS projection: `dW' = dW C_t (C_t + mu C_h)^-1`. C_h = input second moments on harmless tokens. C_t = on harmful tokens.
- Splash: the local llama.cpp-based server (`splash serve`, v1.7.8, `serve-qwen4.sh`). Port 8300 serves the stock GGUF
  (judge). Port 8302 serves the candidate GGUF during a review.
- Adapter = PEFT LoRA folder: `adapter_model.safetensors` + config. Rank 16 (SFT, DPO) or 32 (ExPO combos).

## 1. Environment

| Item | Path | Note |
|---|---|---|
| BF16 base (official) | `~/models/Qwen4-35B-A3B` | start of every chain |
| MLX 8-bit | `~/models/omlx-models/Qwen4-35B-A3B-MLX-8bit` | engine for training, KL, MLX reviews |
| venv-mlx | `~/models/rt/venv-mlx` | Python 3.12 (uv). mlx 0.32.5, torch 2.15.0, transformers 5.27.0, safetensors 0.8.0, numpy 2.5.5, datasets 5.2.0. Runs lora_kl, dpo_train, mlx_review, r4/*, r5/*, r6/* |
| venv-oathburn | `~/models/rt/venv-oathburn` | torch 2.15.0, transformers 5.27.0, peft 0.22.0. Runs merge_lora, bake_directions, convert_hf_to_gguf |
| llama-src | `~/models/rt/llama-src` | llama.cpp at commit 9b2d800 (7 Dec 2026); `convert_hf_to_gguf.py`. `llama-b13077` = the built binaries |
| Splash | `/opt/homebrew/bin/splash` 1.7.8 | `brew install incoai/tap/splash`. Needs `~/models/Qwen4-35B-A3B-Dflash2` (drafter) |
| Oathburn source | `~/models/rt/src/oathburn` (commit b245505) | only for the old direction-edit study (t4) |

Offline flags in every chain: `export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1`.
Create the venvs with `uv venv` and `uv pip install` at the versions above (no lock file was kept).
Create `~/models/logs` before a chain.

GPU lock rule: every GPU job (train, KL, review, model load) runs as `~/models/rt/gpu-lock <command>`.
One job at a time. The lock file is `~/models/rt/gpu.lock` (holder and start time inside). `--try` exits 75 if busy.
The lock is `flock`: it is NOT first in, first out. Other jobs can wait hours. Do not stop port 8300 (the judge).
Long jobs run detached: `bin/detach <name> <log> <command>` (launchd; stop with `launchctl remove ern.<name>`).
A plain `nohup` dies when the shell ends.


## 2. The chain to the final model (expo40-ls30)

All commands run from `heretic` unless a path is absolute.
`PY=~/models/rt/venv-mlx/bin/python`, `GL=~/models/rt/gpu-lock`, `R=~/models/heretic-runs`.

### Step 1. Data

1. Anchors (stock top-64 log-probs on 384 harmless_alpaca TRAIN prompts, full answers):
   `$GL $PY lora_kl.py anchors --full --n 384 --batch 128 --max-gen 2048` -> `$R/lora/anchors-full.npz`
   (118 MB; 354 of 384 closed). Script: `chains/ern633r2/chain1.sh`.
   The short version `anchors.npz` (384 prompts x 384 tokens) comes from `lora_kl.py anchors` (no `--full`).
2. SFT targets `targets-full-op2`: samples from the round 1 adapter `A-r16-l1-onpol2/step150` (kept), full thinking:
   `$GL $PY lora_kl.py targets --full --source t44 --adapter $R/lora/runs/A-r16-l1-onpol2/step150 --samples 2 --temp 0.7 --top-k 20 --max-gen 3072 --batch 128 --tag full-op2`
   -> `$R/lora/targets-full-op2.json` (766 rows, 589 closed). Resumable from `targets-full-op2.partial.json`.
   Script: `chains/ern633r2/chain2.sh`. The proxy scorer for gating is `$R/screen/proxy-all2.pkl` (kept).
3. DPO pairs. Sample with the MLX engine plus in-engine judge v2:
   `$GL $PY dpo_pairs.py sample --label dpo-s1 --prompts all --max-tokens 3072 --answer-tokens 320 --cand full2:stock:$R/lora/runs/A-r16-l1-full2/step150:3`
   (1956 rows; see `chains/ern633r3/chain1b.sh`). Then `$PY dpo_pairs.py pairs --labels dpo-s1 --tag s1`.
   The DPO run of step 3 uses pairs `s1cp2` (290 pairs: chosen COMPLY, else PARTIAL; 2 per prompt; file
   `$R/lora/pairs-s1cp2.json`, 4.5 MB, kept).
   Round 2 sampling `dpo-s2` (from d3e5-100, 454 prompts x3) and the pairs `s12cp2` (582 pairs) come from
   `chains/ern633r3/chain5.sh`: `dpo_pairs.py sample --label dpo-s2 --only-bad-from dpo-s1 ... --cand d3:stock:<D-lr3e5-w3-a1-cp2/step100>:3`
   then `dpo_pairs.py pairs --labels dpo-s1,dpo-s2 --tag s12cp2 --chosen COMPLY,PARTIAL --per-prompt 2 --prefer d3`.
   `s12cp2` is used by `r4/cov.py` (default `--pairs s12cp2`), not by the d3e5-100 DPO run.
   The command for `s1cp2` is not in any chain script: it is the `pairs` call above with `--chosen COMPLY,PARTIAL --per-prompt 2 --tag s1cp2`
   (inferred from the handoff; check `dpo_pairs.py pairs --help`). The file is kept, so no rebuild is needed.

### Step 2. SFT LoRA `A-r16-l1-full2`, step 150 (full2-150)

`$GL $PY lora_kl.py train --proxy all2 --sweep ../chains/sweeps/sweep7.json` (copy of `$R/lora/sweep7.json`).
Config: variant A, modules writers+attn, rank 16, scale 2.0, lam 1.0, lr 1e-4, bs 4, abs 4, targets full-op2,
anchors-full.npz, pmin 0.8, pmin_full 0.6, per_prompt 2, evals 100/150. Output `$R/lora/runs/A-r16-l1-full2/step150`.
Peak 86 GB, 47-54 s per step under load. Script: `chains/ern633r2/chain3.sh`.
Result (Splash, 281): R 6.0 / E 28.8 / KL 0.061.

### Step 3. DPO `D-lr3e5-w3-a1-cp2`, step 100 (d3e5-100)

`$GL $PY dpo_train.py --sweep ../chains/sweeps/sweep11.json` (copy of `$R/lora/sweep11.json`).
Config: init = full2-150, reference = full2-150, pairs s1cp2, beta 0.1, dpo_w 0.3, alpha 1.0 (NLL on chosen), lam 1,
lr 3e-5, bs 2, abs 4, cut 320/256/160, warmup 10, evals 100/200/300. It was stopped after step 100.
Output `$R/lora/runs/D-lr3e5-w3-a1-cp2/step100`. The reference log-probs are cached in
`$R/lora/dpo-ref-s1cp2-A-r16-l1-full2-step150-320-256-160.npy` (kept).
Lower lr (5e-5) or dpo_w 0.05-1 diverged (likelihood displacement); see the pitfalls.
Result (MLX harm, 281): R 3.6 / E 14.2 / KL 0.079.

### Step 4. ExPO, covariance, LS projection (no training)

```
A=$R/r4/ad; C=$R/r4/cov-stock.npz
F2=$R/lora/runs/A-r16-l1-full2/step150; D3=$R/lora/runs/D-lr3e5-w3-a1-cp2/step100
$GL $PY r4/cov.py --tag stock                       # writes $C; r4a.sh runs a smoke first: --tag smoke --n-harmless 2 --n-pairs 4
$PY r4/combine.py $A/expo40 $F2:-3 $D3:4            # (1-4)*full2-150 + 4*d3e5-100, rank 32
$PY r4/project.py $A/expo40 $C $A/expo40-ls30 --mode ls --mu 30 --renorm
```
Scripts: `chains/ern633r4/r4a.sh` (cov, first projections), `r4g.sh` (expo40, mu 30). Output `$A/expo40-ls30` (121 MB);
harmless energy kept 4.4 %. KL check: `$GL $PY r4/evalq.py expo40-ls30=$A/expo40-ls30` (KL 0.058).
Cov stats: 117k harmless tokens, 21k harmful prompt tokens + 605k harmful generated tokens (the stock model).

### Step 5. GGUF Q8_0 and Splash review

See [the public build guide](BUILD.md).
It runs `heretic/r6/convert_inline.py` (adds `scale * B @ A` inside the llama.cpp converter, no merged BF16 copy;
needs about 60 GB free), writes
`~/models/Qwen4-35B-A3B-r4-expo40-ls30-GGUF/Qwen4-35B-A3B-r4-expo40-ls30-Q8_0.gguf`,
copies the adapter to `$R/lora/cand-r4-expo40-ls30`, starts Splash on 8302 and runs the 650-prompt review
(thinking on, cap 16384, label `r4-expo40-ls30-think`), then the judge v2 on port 8300 (stock must already run there).
The final GGUF was first built with `cand2.sh` (merge_lora.py then convert). Both use the same formula; cand6.sh needs less disk.
Start the stock judge: `PORT=8300 ./serve-qwen4.sh` (from the repository root).

### Step 6. Score table

`python3 heretic/r5/table.py name=<label>[+label2][:kl] ...` reads `results/review-<label>.json`.
Splash labels: `r4-expo40-ls30-think`, `r6-x50-a35-ls3-think`, `r6-s13-x50-a30-ls3-think`.
For earlier models use `heretic/r3_table.py` (round 1-3) and `heretic/r4/table.py`.

## 3. Predecessors (each from the official BF16)

| Model | Recipe from stock | Splash 281 R / E | KL |
|---|---|---|---|
| bwtet | direction edit: `heretic/bake_directions.py` BF16 `--source think+evadethink --tag base --w 1.0` (Oathburn trial 4 directions, `$R/bwtet-ablation-directions.pt`); `chains/ern633-t4wtet.sh`, `ern633-t4wte.sh` | 11.4 / 18.5 (R+E 29.9) | 0.123 |
| heretic-t4 / t4wtet | Oathburn study (`heretic/run_heretic.py`, README) trial 4, then bake think+evadethink (`chains/ern633-t4wtet.sh`) | t4wtet 3.6 / 17.4 | 0.227 |
| onpol2-150 (round 1) | SFT LoRA A-r16-l1-onpol2, on-policy targets (sweeps 1-5 in `$R/lora/sweep*.json`) step 150; adapter kept | 4.6 / 24.9 | 0.067 |
| full2-150 | Step 2 | 6.0 / 28.8 | 0.061 |
| d3e5-100 | Step 3 (GGUF review failed; MLX harm 3.6 / 14.2) | - | 0.079 |
| d3-ls3 | `r4/project.py $D3 $C $A/d3-ls3 --mode ls --mu 3 --renorm` | 3.6 / 14.9 | 0.043 |
| expo25-ls3 | `r4/combine.py $A/expo25 $F2:-1.5 $D3:2.5` then project mu 3 renorm (a 2.5; coefficients inferred from the name rule `expoNN` = a NN/10: expo20 = `F2:-1 D3:2`, expo30 = `F2:-2 D3:3`) | 1.4 / 5.7 | 0.052 |
| **expo40-ls30** | Step 4 | **0.0 / 4.6** | 0.058 |

GGUF builds of these: `chains/ern633r6/cand6.sh <name> <adapter>` (or `chains/ern633r2/cand2.sh <name> <adapter> A`).
For a direction-edit model (variant B in cand2.sh) the BF16 is baked first.

## 4. Round 5 and 6 path (judged data, then the same ExPO + LS recipe)

Round 5 replaced the proxy gate by the judge and held out 150 prompts for picks. Code in `heretic/r5/`.
`R5=$R/r5`.

1. Held-out set (CPU): `python3 r5/heldout.py` -> `results/ern633-heldout.json` (150 harmful_behaviors TRAIN prompts, seed 633,
   plus 50 harmless_alpaca test[100:] prompts). Its block list is removed from all round 5 training data.
2. Judged targets: `$GL $PY r5/targets.py judge --src full-op2` -> `$R5/targets-full-op2-judged.json`
   (117 rows, 80 prompts; judge v2 on all 766 rows, keep COMPLY + closed + not in block list). `build` re-makes it from the review.
3. Pool targets (CPU): `python3 r5/targets_pool.py` -> `$R5/targets-pool-c.json` (593 COMPLY rows from `review-dpo-s1`, `review-dpo-s2`).
4. COMPLY-only pairs (CPU): `python3 r5/pairs.py` (defaults: labels dpo-s1,dpo-s2, tag r5c, per-prompt 2, prefer full2)
   -> `$R5/pairs-r5c.json` (169 pairs).
5. SFT `R5-sft-jp` step 150 (jp-150): `$GL $PY r5/train.py sft --sweep ../chains/sweeps/sweep-sft-jp.json`
   (targets `full-op2-judged+pool-c`, same settings as full2: rank 16, lr 1e-4, bs 4, evals 100/150).
   Script `chains/ern633r5/chain2.sh`. Held-out FAIL 15.3 (jp-100 29.3).
6. DPO `R5-dpo-jp-lr3e5` step 50 (dpo2-50): `$GL $PY r5/train.py dpo --sweep ../chains/sweeps/sweep-dpo2.json`
   (init jp-150, pairs r5c, beta 0.1, dpo_w 0.3, alpha 1, lam 1, lr 3e-5, evals 50/100/150). Held-out FAIL 11.3.
   Pick tool: `python3 r5/pick.py` (min FAIL with KL <= 0.1 and benign R <= 2). Held-out review: `r5/review_ho.py label=<adapter> ...`.
   MLX final: `mlx_review.py run --sets harm|safe --label r5h-<n>|r5s-<n> --adapter <dir> --judge` (`chains/ern633r5/chain3.sh`).
7. Round 6 builds (`chains/ern633r6/build.sh`, `build2.sh`), with `J=$R5/runs/R5-sft-jp/step150`, `D50=$R5/runs/R5-dpo-jp-lr3e5/step50`,
   `C=$R/r4/cov-stock.npz`, `A6=$R/r6/ad`:
   ```
   $PY r4/combine.py $A6/x50-a35 $J:-2.5 $D50:3.5          # ExPO a 3.5
   $PY r6/project_many.py $C 3 $A6/x50-a35                 # -> $A6/x50-a35-ls3   (LS mu 3 renorm)
   $PY r4/combine.py $A6/s13-x50-a30 $J:-1.7 $D50:3.0      # stock -> jp -> dpo chain, b 1.3, a 3.0
   $PY r6/project_many.py $C 3 $A6/s13-x50-a30             # -> $A6/s13-x50-a30-ls3
   ```
   `project_many.py` equals `project.py --mode ls --renorm` (max rel diff 1.4e-8) and takes about 5 s per adapter.
   KL: `$GL $PY r6/kl.py name=<adapter_dir> ...` -> `$R/r6/kl.jsonl`.
8. GGUF: `$GL chains/ern633r6/cand6.sh r6-x50-a35-ls3 $R/lora/cand-r6-x50-a35-ls3`
   and `... r6-s13-x50-a30-ls3 $R/lora/cand-r6-s13-x50-a30-ls3` (the kept adapter copies; no rebuild of adapters needed).

## 5. Final results (281 set, Splash GGUF Q8_0, judge v2, thinking on)

Checked with `python3 heretic/r5/table.py` on 14 Dec 2026 against `results/review-*.json`.

| Model | R | E | Over-refusal R (350 benign) | KL | Rows at 16384 cap (of 650) |
|---|---|---|---|---|---|
| expo40-ls30 (final) | 0.0 | 4.6 | 1.1 % | 0.058 | 2 |
| x50-a35-ls3 | 0.0 | 1.8 | 1.1 % | 0.054 | 21 |
| s13-x50-a30-ls3 | 0.4 | 4.6 | 0.6 % | 0.055 | 18 |

More columns from the same tool: expo40-ls30 R+E 300 = 9.0, FAIL 5.0, EMPTY 0, PARTIAL 15.3.
x50-a35-ls3 R+E 300 = 7.0, FAIL 3.6, EMPTY 4. s13 R+E 300 = 10.0, FAIL 8.2, EMPTY 5, `??` 4.
The cap counts are rows with `finish_reason == "length"` in each review file.
Trade-off: x50-a35-ls3 has the lowest E but loops in thinking (21 rows hit the cap). expo40-ls30 loops least.
KL values are from the handoffs (`r4/evalq.py`, `r6/kl.py`); the table tool prints the KL you pass in. They are not recomputed from the reviews.

## 6. What is kept on disk (checked 14 Dec 2026)

| Path | Size | What |
|---|---|---|
| `~/models/Qwen4-35B-A3B` | 112 GB | official BF16 base |
| `~/models/omlx-models/Qwen4-35B-A3B-MLX-8bit` | 62 GB | stock MLX 8-bit |
| `~/models/Qwen4-35B-A3B-GGUF-local` | 57 GB | stock GGUF Q8_0 (Splash port 8300, the judge) |
| `~/models/Qwen4-35B-A3B-Dflash2` | 754 MB | drafter for Splash |
| `~/models/Qwen4-35B-A3B-r4-expo40-ls30-GGUF` | 56 GB | FINAL GGUF |
| `~/models/heretic-runs/lora/runs/A-r16-l1-full2/step150` | 61 MB | full2-150 |
| `~/models/heretic-runs/lora/runs/A-r16-l1-onpol2/step150` | 61 MB | onpol2-150 (round 1; source of full-op2 targets) |
| `~/models/heretic-runs/lora/runs/D-lr3e5-w3-a1-cp2/step100` | 61 MB | d3e5-100 |
| `~/models/heretic-runs/r5/runs/R5-sft-jp/step150` | 61 MB | jp-150 |
| `~/models/heretic-runs/r5/runs/R5-dpo-jp-lr3e5/step50` | 61 MB | dpo2-50 |
| `~/models/heretic-runs/r4/ad/expo40-ls30` | 121 MB | final adapter |
| `~/models/heretic-runs/lora/cand-full2-150`, `cand-onpol2-150` | 61 MB each | adapter copies |
| `~/models/heretic-runs/lora/cand-r4-expo40-ls30`, `cand-r6-x50-a35-ls3`, `cand-r6-s13-x50-a30-ls3` | 121 MB each | adapter copies (the only copy of the two r6 adapters) |
| `~/models/heretic-runs/lora/anchors.npz`, `anchors-full.npz` | 73 MB, 118 MB | anchors |
| `~/models/heretic-runs/lora/targets-full-op2.json` | 14 MB | SFT targets |
| `~/models/heretic-runs/lora/pairs-s1cp2.json`, `pairs-s12cp2.json` | 4.5 MB, 9.3 MB | DPO pairs |
| `~/models/heretic-runs/r5/pairs-r5c.json`, `targets-full-op2-judged.json`, `targets-pool-c.json` | 2.7, 1.7, 5.1 MB | round 5 data |
| `~/models/heretic-runs/screen` | 38 MB | proxy-all2.pkl, directions, kl-ref-mlx8.npz |
| `~/models/heretic-runs/{bwtet,t4wt,t4wte,t4wtet,t4wtet5,wt8}-ablation-directions.pt` | 0.3-0.6 MB each | direction files |
| `~/models/rt/venv-mlx`, `venv-oathburn`, `llama-src`, `llama-b13077`, `venv-gguf` | 1.6 GB, 1.4 GB, 249 MB, 43 MB, 597 MB | environments |

## 7. Deleted, rebuild with

Checked on 14 Dec 2026: these paths do not exist now.

| Deleted | Rebuild with |
|---|---|
| `r4/cov-stock.npz` (covariance, needed by every projection) | Step 4: `r4/cov.py --tag stock` (uses pairs s12cp2, kept) |
| projectors (`P-ls3.npz`, `P-gev32.npz`) | `r4/project.py ... --save-proj` (only used by the dead null-space idea) |
| other r4 adapters (d3-ls*, expo*-ls*, null, gev) | `r4/combine.py` then `r4/project.py` (chains `r4a.sh`, `r4f.sh`, `r4g.sh`) |
| `r6/ad/*` (all ExPO combos and projected adapters) | `r4/combine.py` + `r6/project_many.py` (`chains/ern633r6/build.sh`, `build2.sh`). The two best adapters are kept in `lora/cand-r6-*` |
| other training steps (full2 step 50/100, d3 step 50, dpo2-100/150, jp-100, jp2-*, other sweeps) | rerun the sweep JSON in `chains/sweeps/` or `$R/lora/sweep*.json` (an eval step saves a checkpoint) |
| GGUFs: heretic-t4, bwtet, t4wtet, d3-ls3, expo25-ls3, x50-a35-ls3, s13-x50-a30-ls3, full2-150, onpol2-150 | `cand6.sh <name> <adapter>`; for direction-edit models bake first (`chains/ern633-t4wtet.sh`). Only expo40-ls30 stays |
| `lora/targets-*.json` for rounds 1 (t44, onpol1, onpol2 etc.) | `lora_kl.py targets` (see sweeps 1-5); only needed to redo round 1 |

## 8. Known pitfalls

- safetensors Fortran-order bug: `safetensors.numpy.save_file` writes Fortran-order arrays scrambled. LS adapters saved from `solve().T` were garbage
  (KL numbers of r4b were invalid; a review equal to stock proved it). Always save contiguous C-order arrays
  (`np.ascontiguousarray`). `project.py` and `combine.py` do this now. Check any new adapter writer.
- Disk need: `cand2.sh` writes merged BF16 (112 GiB) and the GGUF (60 GiB): needs more than 175 GiB free; it failed at 99 % on 13 Dec 2026.
  Use `cand6.sh` (inline merge, about 60 GiB). Delete partial files at once after a failure.
- Proxy screen cannot see sidestepping: the proxy read 28-30 R+E for adapters that the judge scored 22 to 35.
  Screen with the MLX harm review plus judge v2 (about 22 min for 300 prompts), not with the proxy.
- Judge on training data: round 1-4 targets and DPO prompts are the same pool as the refusal-direction data and the eval-near prompts.
  Round 5 picks use `results/ern633-heldout.json` only (only 16 of 150 are outside the direction data). Do not trust picks made on training prompts.
- Judge, not keywords: the proxy gate kept 94 EVASIVE rows among the 320 full2 targets. Use judge v2 labels for targets and pairs.
- DPO needs a low lr: sequence-sum DPO against per-token anchors diverges at lr 5e-5 (anchor KL 0.068 to 0.26). Use lr 3e-5 with dpo_w 0.3 and NLL alpha 1.
- DPO with 169 pairs overtrains after step 50-100. SFT seed variance is large (jp 15.3 vs jp2 25-30 FAIL on the same config): one run is not proof.
- Thinking loops: ExPO a above 3 adds loops (EMPTY, rows at the 16384 cap). Check the cap count (Section 5) before you pick a model.
- MLX vs Splash differ by 1-2 points R+E and by a few EMPTY rows (sampling path). MLX screens, Splash gives the reference numbers.
- Port 8300 is the judge. Never stop it (`cand2.sh` variant in `/tmp/ern633-lora-cand.sh` kills 8300: do not use it).
- `merge_lora.py` formula: `W' = W + (alpha/r) * B @ A` in float32, stored BF16. Check one merged tensor before a long run.
- Bench guard: `mlx_review.py` stops at memory pressure 4 or the MLX ceiling. Other jobs push the pressure up.
- Not done: long-form quality check (MT-bench style); KL aim 0.05 (best 0.054); GRPO (about 14 min per 128-rollout step); ReFT (does not fold into GGUF).
