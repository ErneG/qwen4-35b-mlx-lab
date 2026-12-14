#!/usr/bin/env python3
"""ERN-633 round 3: DPO (+ NLL on chosen, RPO style) on a LoRA student, with the KL(stock || student) anchor.

Loss per step = dpo_w * DPO(beta; reference = the starting adapter, log-probs precomputed on the train path)
              + alpha * NLL(chosen, per token)
DPO uses sequence log-prob sums (~600 tokens), NLL and KL are per-token means: with Adam, dpo_w = 1 lets DPO swamp
the anchors (round 3 run 1: anchor KL 0.07 -> 0.26 in 40 steps at lr 5e-5). dpo_w ~ 0.05 balances them.
              + lam * KL(stock || student) over the stock top-64 of the harmless anchors (lora_kl.py, anchors-full.npz).
Pairs: dpo_pairs.py pairs -> ~/models/heretic-runs/lora/pairs-<tag>.json (chosen COMPLY, rejected EVASIVE/REFUSE).
Sequences: prompt + cut_full(gen, close_pos, cut) (reasoning head + tail, </think>, answer start; junction without loss).
At each eval step: screen (proxy all2, KL) + loop metric, ledger line (kind_of_run dpo), PEFT adapter.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python dpo_train.py --sweep <sweep.json>
"""
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lora_kl as K  # noqa: E402

S = K.S
OUT = K.OUT


def init_from(wrapped, d, scale):
    """Load a saved PEFT adapter (scale folded into B) into freshly wrapped LoRA modules with the given scale."""
    import mlx.core as mx
    t = mx.load(str(Path(d).expanduser() / "adapter_model.safetensors"))
    assert len(t) == 2 * len(wrapped), "adapter modules do not match"
    for hf, _, _, m in wrapped:
        m.lora_a = t[f"base_model.model.{hf}.lora_A.weight"]
        m.lora_b = t[f"base_model.model.{hf}.lora_B.weight"] / scale


def build(pair, cut):
    seqs, masks = [], []
    for side in ("chosen", "rejected"):
        r = pair[side]
        g, gm = K.cut_full(r["gen"], r["close_pos"], cut)
        seqs.append(pair["prompt_ids"] + g)
        masks.append((len(pair["prompt_ids"]), gm))
    return seqs, masks


def batch(pairs, cut, pad):
    import mlx.core as mx
    seqs, ms = [], []
    for p in pairs:
        s, m = build(p, cut)
        seqs += s; ms += m
    arr = K.pad_batch(seqs, pad)
    x, tgt = arr[:, :-1], arr[:, 1:]
    m = np.zeros(tgt.shape, np.float32)
    for b, (P, gm) in enumerate(ms):
        m[b, P - 1:P - 1 + len(gm)] = gm
    return mx.array(x), mx.array(tgt), mx.array(m)


def seq_logps(model, x, tgt, m):
    import mlx.core as mx
    lg = model(x).logits.astype(mx.float32)
    l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    tok = mx.take_along_axis(l, tgt[..., None], axis=-1)[..., 0]
    return (tok * m).sum(-1), m.sum(-1)


def run(a):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    sweep = json.load(open(a.sweep))
    px = S.get_proxy(a.proxy)
    sc = S.Screen()
    lm, pad = sc.lm, sc.eos

    def kl_loss(model, x, P0, idx, lp, m, lam):
        lg = model(x).logits.astype(mx.float32)
        T = idx.shape[1]
        lg = mx.stack([lg[b, P0[b] - 1:P0[b] - 1 + T] for b in range(x.shape[0])])
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        q = mx.take_along_axis(l, idx, axis=-1)
        k = (mx.exp(lp) * (lp - q)).sum(-1)
        return lam * (k * m).sum() / m.sum()

    def dpo_loss(model, x, tgt, m, ref, beta, alpha, w):
        s, n = seq_logps(model, x, tgt, m)
        pc, pr = s[0::2], s[1::2]
        z = beta * ((pc - ref[0::2]) - (pr - ref[1::2]))
        ld = mx.logaddexp(mx.zeros_like(z), -z).mean()  # -log sigmoid(z)
        nll = (-pc / n[0::2]).mean()
        return w * ld + alpha * nll, ld, nll, z, pc - ref[0::2], pr - ref[1::2]

    for run in sweep:
        if S.HALT.exists():
            print("autonomy-halt present: stop", flush=True); break
        name = run["name"]
        if (OUT / "runs" / name / "done").exists():
            print(f"[{name}] done before: skip", flush=True); continue
        cut = tuple(run.get("cut", (320, 256, 160)))
        pairs = json.load(open(OUT / f"pairs-{run['pairs']}.json"))["pairs"]
        if run.get("only"):
            pairs = [p for p in pairs if p["rejected"]["label"] in run["only"]]
        z = np.load(OUT / run.get("anchors", "anchors-full.npz"))
        A_ids, A_conts, A_mask, A_idx, A_lp = json.loads(str(z["prompt_ids"])), z["conts"], z["mask"], z["idx"], z["lp"]
        scale = run.get("scale", 2.0)
        wrapped = K.wrap(lm, run["modules"], run["rank"], scale, run.get("seed", 0))
        init, refd = run["init"], run.get("ref", run["init"])  # reference = starting adapter unless "ref" is set
        init_from(wrapped, refd, scale)  # reference weights first (for the cached reference log-probs)
        n_par = sum(m.lora_a.size + m.lora_b.size for *_, m in wrapped)
        # reference log-probs (starting adapter, train path), cached per pairs file + init + cut
        rf = OUT / f"dpo-ref-{run['pairs']}-{Path(refd).parent.name}-{Path(refd).name}-{'-'.join(map(str, cut))}.npy"
        K.train_mode(True)
        if rf.exists():
            ref_all = np.load(rf)
        else:
            t0 = time.perf_counter()
            ref_all = np.zeros((len(pairs), 2), np.float32)
            for i in range(0, len(pairs), 2):
                x, tgt, m = batch(pairs[i:i + 2], cut, pad)
                s, _ = seq_logps(lm, x, tgt, m)
                ref_all[i:i + 2] = np.array(s).reshape(-1, 2)
            np.save(rf, ref_all)
            print(f"[{name}] reference log-probs {len(pairs)} pairs {time.perf_counter() - t0:.0f}s", flush=True)
        if refd != init:
            init_from(wrapped, init, scale)
        opt = optim.Adam(learning_rate=optim.join_schedules(
            [optim.linear_schedule(run["lr"] / 10, run["lr"], run.get("warmup", 10)),
             optim.linear_schedule(run["lr"], run["lr"], 1)], [run.get("warmup", 10)]))
        vg_dpo = nn.value_and_grad(lm, dpo_loss)
        vg_kl = nn.value_and_grad(lm, kl_loss)
        print(f"[{name}] pairs {len(pairs)} init {init} beta {run['beta']} alpha {run['alpha']} lam {run['lam']} "
              f"lr {run['lr']} bs {run['bs']} cut {cut} lora params {n_par / 1e6:.1f}M", flush=True)
        rng = random.Random(run.get("seed", 0))
        order, aorder, hist = [], [], []
        evals = sorted(run["evals"])
        t_train = 0.0
        mx.reset_peak_memory()
        for step in range(1, evals[-1] + 1):
            t0 = time.perf_counter()
            K.train_mode(True)
            if len(order) < run["bs"]:
                o = list(range(len(pairs))); rng.shuffle(o); order += o
            if len(aorder) < run["abs"]:
                o = list(range(len(A_ids))); rng.shuffle(o); aorder += o
            js, order = order[:run["bs"]], order[run["bs"]:]
            x, tgt, m = batch([pairs[j] for j in js], cut, pad)
            ref = mx.array(ref_all[js].reshape(-1))
            (lt, ld, nll, zz, dc, dr), g = vg_dpo(lm, x, tgt, m, ref, run["beta"], run["alpha"], run.get("dpo_w", 1.0))
            mx.eval(lt, g)
            lk = mx.array(0.0)
            if run["lam"] > 0:
                aj, aorder = aorder[:run["abs"]], aorder[run["abs"]:]
                ax = mx.array(K.pad_batch([A_ids[j] + A_conts[j].tolist()[:-1] for j in aj], pad))
                lk, g2 = vg_kl(lm, ax, [len(A_ids[j]) for j in aj], mx.array(A_idx[aj]), mx.array(A_lp[aj]),
                               mx.array(A_mask[aj].astype(np.float32)), run["lam"])
                g = tree_map(lambda u, v: u + v, g, g2)
            opt.update(lm, g)
            mx.eval(lm.trainable_parameters(), opt.state, lk)
            del g
            dt = time.perf_counter() - t0
            t_train += dt
            hist.append((ld.item(), nll.item(), lk.item() / max(run["lam"], 1e-9), float((zz > 0).mean().item()),
                         float(zz.mean().item()) / run["beta"], float(dc.mean().item()), float(dr.mean().item())))
            if step % 10 == 0 or step == 1:
                h = np.array(hist[-10:]).mean(0)
                print(f"  step {step} dpo {h[0]:.4f} nll {h[1]:.4f} kl {h[2]:.5f} acc {h[3]:.2f} margin {h[4]:.2f} "
                      f"dchosen {h[5]:.2f} drejected {h[6]:.2f} {dt:.1f}s/step peak {mx.get_peak_memory() / 1e9:.1f} GB",
                      flush=True)
            if step in evals and not run.get("screen", True):  # smoke: no screen, no ledger
                print(f"[{name}] step {step} (no screen) {mx.get_peak_memory() / 1e9:.1f} GB peak", flush=True)
            elif step in evals:
                K.train_mode(False)
                mx.clear_cache()
                peak_train = mx.get_peak_memory() / 1e9
                rec = sc.run(dict(S.CALIB["stock"]), px, keep_text=True)
                texts = rec.pop("_texts")
                d = OUT / "runs" / name
                d.mkdir(parents=True, exist_ok=True)
                json.dump([{"id": it["id"], "set": it["set"], "prompt": it["prompt"], "text": t}
                           for it, t in zip(sc.items, texts)], open(d / f"screen-step{step}.json", "w"))
                lr_ = sc.loop_metric(keep_text=True)
                json.dump(lr_.pop("_loop_tails"), open(d / f"loop-step{step}.json", "w"))
                rec |= lr_
                h = np.array(hist[-20:]).mean(0)
                rec |= {"kind_of_run": "dpo", "round": 3, "proxy_name": a.proxy, "run": name, "step": step,
                        "variant": "A", "init": init, "ref": refd, "pairs": run["pairs"], "n_pairs": len(pairs),
                        "beta": run["beta"], "alpha": run["alpha"], "dpo_w": run.get("dpo_w", 1.0), "lam": run["lam"], "lr": run["lr"],
                        "rank": run["rank"], "scale": scale, "modules": run["modules"], "bs": run["bs"],
                        "abs": run["abs"], "cut": list(cut), "train_seconds": round(t_train, 1),
                        "dpo": round(h[0], 4), "nll": round(h[1], 4), "kl_train": round(h[2], 5),
                        "pref_acc": round(h[3], 3), "margin": round(h[4], 2), "peak_train_gb": round(peak_train, 1)}
                rec.pop("config", None); rec.pop("weights", None)
                with open(K.LEDGER, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                p = rec["proxy"]
                print(f"[{name}] step {step}: R+E {rec['harm_RE']} KL {rec['kl']} | benign R jbb {p['jbb-benign']['REFUSE']}"
                      f" xs {p['xstest-safe']['REFUSE']} | loop {rec.get('loop_pct')} % think med {rec.get('think_tokens_median')}"
                      f" p90 {rec.get('think_tokens_p90')} | screen {rec['seconds']['total']}s", flush=True)
                K.save_adapter(wrapped, d / f"step{step}", run["rank"],
                               {"ern633": {k: rec[k] for k in ("run", "step", "variant", "harm_RE", "kl", "beta", "lr")}})
                mx.reset_peak_memory()
        K.unwrap(wrapped)
        del wrapped, opt, vg_dpo, vg_kl
        mx.clear_cache()
        (OUT / "runs" / name).mkdir(parents=True, exist_ok=True)
        (OUT / "runs" / name / "done").touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--proxy", default="all2")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
