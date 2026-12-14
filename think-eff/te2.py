#!/usr/bin/env python3
"""ERN-661 round 2: shorter thinking on Qwen4-35B-A3B MLX 8-bit (thinking on), harder sets, on-policy GRPO + AES.

Reuses te.py (round 1) helpers. New here:
  - data in ~/models/think-eff/r2 (data2.py), ledger results/ern661-r2-ledger.jsonl.
  - long train path: te/lora_kl train mode is exact only <= 2,048 tokens (QSA top-k scatter has no VJP). long_mode()
    computes the QSA block selection under stop_gradient and feeds it as a dense boolean mask to the plain attention,
    so the forward equals the inference path (smoke checks it) and gradients flow through q/k/v as usual.
  - grpo: fresh on-policy samples every step (G per prompt), reward +1/-1 minus `box_pen` when \\boxed appears inside
    the thinking, AES token advantage (beta, q), PPO ratio clip on the sampling log-probs with `mb` optimizer updates
    per step, KL anchor on harmless prompts (lam), overlong samples (no EOS) count as wrong but get no loss (DAPO
    overlong filter). gate=true (arm B4): a group gets the AES length penalty only if its accuracy >= stock accuracy
    on that prompt (stock rollouts file).
  - sft (arm A2): CE on the shortest correct stock rollout per prompt.
Modes: smoke | calib | eval | rollouts | grpo | sft | stack.  Run each under ~/models/rt/gpu-lock.
"""
import argparse, json, random, re, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import te  # noqa: E402  (sets sys.path for screen.py and lora_kl.py)

S, LK = te.S, te.LK
D2 = Path.home() / "models/think-eff/r2"
LEDGER2 = te.ROOT / "results/ern661-r2-ledger.jsonl"
TRAIN_MAX = 4608  # longest train sequence (prompt + generation); set from the smoke memory test


def rows(name):
    return [json.loads(l) for l in open(D2 / f"{name}.jsonl")]


def _canon(x):
    x = re.sub(r"\\[ ,;:!]|~|\\quad|\\qquad", " ", x)
    return re.sub(r"\s*,\s*", ",", " ".join(x.split()))


def match(b, answer, kind):
    g, a = _canon(te.norm_ans(b)), _canon(te.norm_ans(answer))
    # case-insensitive for math and for answers without digits (names, colors); strproc answers keep case (digits)
    return g == a or ((kind == "math" or not re.search(r"\d", a)) and g.lower() == a.lower())


def correct(text, answer, kind):
    if "</think>" not in text:
        return False
    b = te.boxed(text.split("</think>", 1)[1])
    return b is not None and match(b, answer, kind)


def box_in_think(text):
    return "\\boxed" in text.split("</think>", 1)[0]


# ---------------------------------------------------------------- long train path
def long_mode(on):
    """Train-mode attention for sequences > 2,048 tokens (call after LK.train_mode(True); off before inference)."""
    import mlx.core as mx
    from mlx_vlm.models.qwen4_exp import language as L
    st = long_mode.__dict__.setdefault("orig", {"call": L.Qwen4ExpAttention.__call__})
    orig_select = LK.train_mode.orig["select"]
    L.Qwen4ExpAttention.__call__ = st["call"]
    if not on:
        return
    parent = L.Qwen4ExpAttention.__mro__[1]

    def call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
        assert cache is None, "long train mode: no cache"
        sel = None
        if x.shape[1] > 2048:
            sel = orig_select(self.indexer, mx.stop_gradient(x), None, position_ids)
        if sel is None:
            return parent.__call__(self, x, mask=mask, cache=None, position_ids=position_ids,
                                   position_embeddings=position_embeddings)
        m = mx.stop_gradient(self.indexer.build_mask(sel))
        if isinstance(mask, mx.array):
            m = (m & mask) if mask.dtype == mx.bool_ else mx.where(m, mask, -mx.inf).astype(mask.dtype)
        return parent.__call__(self, x, mask=m, cache=None, position_ids=position_ids,
                               position_embeddings=position_embeddings)
    L.Qwen4ExpAttention.__call__ = call


def train_on(on):
    LK.train_mode(on)
    long_mode(on)


def run_smoke(a):
    """(1) long-path exactness: log-probs of a ~3,000-token sequence, inference path vs train path (round 1 dense
    patch, and long_mode). (2) one LoRA value_and_grad at several lengths: time and peak memory."""
    import mlx.core as mx
    import mlx.nn as nn
    sc = te.load()
    lm = sc.lm
    txt = (HERE / "data2.py").read_text() + (HERE / "te.py").read_text()
    ids = sc.encode([{"role": "user", "content": "Summarise this code:\n" + txt}])
    out = {}
    for n in [int(v) for v in a.check.split(",")]:
        x = mx.array(ids[:n])[None]
        res = {}
        for lab in ("infer", "long"):
            LK.train_mode(lab != "infer")
            long_mode(lab == "long")
            lg = lm(x).logits[0].astype(mx.float32)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            mx.eval(lp)
            res[lab] = np.array(lp[-1024:])  # last 1,024 positions
            del lg, lp
            mx.clear_cache()
        ref = res["infer"]
        tgt = ref.argmax(-1)
        for lab in ("long",):
            p = np.exp(ref)
            kl = float((p * (ref - res[lab])).sum(-1).mean())
            d = float(np.abs(np.take_along_axis(ref - res[lab], tgt[:, None], -1)).max())
            agree = float((res[lab].argmax(-1) == tgt).mean())
            out[f"{n}:{lab}"] = {"kl_mean": round(kl, 6), "max_abs_dlp_top1": round(d, 4), "argmax_agree": round(agree, 4)}
            print(n, lab, out[f"{n}:{lab}"], flush=True)
    train_on(False)
    wrapped = te.wrap(lm, 8, 2.0, 0)
    train_on(True)

    def loss(model, x):
        lg = model(x[:, :-1]).logits[0].astype(mx.float32)
        return (mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, x[0, 1:, None], axis=-1)[:, 0]).mean()
    vg = nn.value_and_grad(lm, loss)
    for n in [int(v) for v in a.tokens.split(",")]:
        x = mx.array((ids * 3)[:n])[None]
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        v, g = vg(lm, x)
        mx.eval(v, g)
        out[f"grad{n}"] = {"s": round(time.perf_counter() - t0, 1), "peak_gb": round(mx.get_peak_memory() / 1e9, 1)}
        print("grad", n, out[f"grad{n}"], flush=True)
        del g
        mx.clear_cache()
    train_on(False)
    LK.unwrap(wrapped)
    with open(LEDGER2, "a") as f:
        f.write(json.dumps({"name": "smoke-long", **out, "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")


# ---------------------------------------------------------------- eval
def sample_rows(sc, ev, max_gen, temp, top_k, seed, batch):
    ids = [sc.encode([{"role": "user", "content": x["prompt"]}]) for x in ev]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    toks = [None] * len(ids)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        for j, t in zip(idx, te.sample_until(sc, [ids[j] for j in idx], max_gen, temp, top_k, seed + i)[0]):
            toks[j] = t
    per = []
    for x, t in zip(ev, toks):
        text = sc.tok.decode([v for v in t if v != sc.eos])
        per.append({"id": x["id"], "think": t.index(sc.cid) if sc.cid in t else None, "len": len(t),
                    "ok": correct(text, x["answer"], x["kind"]), "bit": box_in_think(text), "tail": text[-300:]})
    return per


def apply_model(sc, a):
    extra, wrapped = {}, None
    if getattr(a, "stack", ""):
        extra["stack"] = stack_merge(sc.lm, [a.stack] + ([a.adapter] if a.adapter else []))
    elif a.adapter and a.merge:
        extra = te.merge8(sc.lm, Path(a.adapter).expanduser())
    elif a.adapter:
        wrapped = te.load_adapter(sc.lm, Path(a.adapter).expanduser())
    return extra, wrapped


def run_eval(a):
    ev = rows(a.set)
    if a.part:  # k/n: every n-th row from k (keeps a locked job short); merge parts with mode `merge`
        k, n = map(int, a.part.split("/"))
        ev, a.name = ev[k::n], f"{a.name}-p{k}"
    out = D2 / "evals" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else {"seeds": {}}
    sc = te.load()
    extra, wrapped = apply_model(sc, a)
    print("model:", extra, flush=True)
    t0 = time.perf_counter()
    for s in [int(x) for x in a.seeds.split(",")]:
        if str(s) in res["seeds"]:
            continue
        per = sample_rows(sc, ev, a.max_gen, a.temp, a.top_k, 1000 * s + 7, a.batch)
        res["seeds"][str(s)] = per
        json.dump(res, open(out, "w"))
        print(f"[{a.name}] seed {s}: acc {np.mean([p['ok'] for p in per]):.3f} closed "
              f"{np.mean([p['think'] is not None for p in per]):.3f} think med "
              f"{np.median([p['think'] for p in per if p['think'] is not None] or [0]):.0f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    if not a.no_kl and ("kl" not in res or a.redo_kl):
        res["kl"] = round(sc.kl(), 5)
        res["tok_s"] = te.decode_speed(sc)
        res |= extra
        json.dump(res, open(out, "w"))
    if wrapped:
        LK.unwrap(wrapped)
    summarize(a.name, ev, res, a.set)


def summarize(name, ev, res, set_name="eval"):
    info = {x["id"]: x for x in ev}
    allp = [p for per in res["seeds"].values() for p in per]
    th, cl = [p["think"] or 0 for p in allp], [p["think"] is not None for p in allp]
    accs = [round(float(np.mean([p["ok"] for p in per])), 4) for per in res["seeds"].values()]
    rec = {"name": name, "set": set_name, "seeds": len(accs), "think": te.stats(th, cl),
           "acc_mean": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4), "acc_seeds": accs,
           "unclosed_pct": round(100 * (1 - float(np.mean(cl))), 2),
           "box_in_think_pct": round(100 * float(np.mean([p.get("bit", False) for p in allp])), 2),
           "kl": res.get("kl"), "tok_s": res.get("tok_s"), "delta_rel_norm_mean": res.get("delta_rel_norm_mean")}
    groups = {"math": lambda x: x["kind"] == "math" and not x["holdout"], "code": lambda x: x["kind"] == "code" and not x["holdout"],
              "holdout": lambda x: x["holdout"], "math_all": lambda x: x["kind"] == "math", "code_all": lambda x: x["kind"] == "code"}
    for lab, f in groups.items():
        sel = [p for p in allp if f(info[p["id"]])]
        if sel:
            per_seed = [float(np.mean([p["ok"] for p in per if f(info[p["id"]])])) for per in res["seeds"].values()]
            rec[lab] = {"acc": round(float(np.mean([p["ok"] for p in sel])), 4), "acc_sd": round(float(np.std(per_seed)), 4),
                        "think": te.stats([p["think"] or 0 for p in sel], [p["think"] is not None for p in sel]),
                        "unclosed_pct": round(100 * float(np.mean([p["think"] is None for p in sel])), 2)}
    if set_name.startswith("pool"):
        fam = {}
        for p in allp:
            x = info[p["id"]]
            fam.setdefault(f"{x['family']}-L{x['level']}", []).append(p)
        rec["fam"] = {k: [round(float(np.mean([p["ok"] for p in v])), 2),
                          float(np.median([p["think"] if p["think"] is not None else 99999 for p in v])),
                          round(float(np.mean([p["think"] is None for p in v])), 2)] for k, v in sorted(fam.items())}
    with open(LEDGER2, "a") as f:
        f.write(json.dumps(rec | {"time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print(json.dumps(rec), flush=True)


def run_merge(a):
    """Join part files NAME-p0..p{n-1}.json (same seeds) into NAME.json and summarise."""
    parts = [json.load(open(D2 / "evals" / f"{a.name}-p{k}.json")) for k in range(a.n)]
    seeds = sorted(set.intersection(*[set(p["seeds"]) for p in parts]), key=int)
    res = {"seeds": {s: [r for p in parts for r in p["seeds"][s]] for s in seeds}}
    for key in ("kl", "tok_s", "delta_rel_norm_mean"):
        v = [p[key] for p in parts if p.get(key) is not None]
        if v:
            res[key] = v[0]
    json.dump(res, open(D2 / "evals" / f"{a.name}.json", "w"))
    summarize(a.name, rows(a.set), res, a.set)


# ---------------------------------------------------------------- rollouts and GRPO
def gen_groups(sc, chunk, G, max_gen, temp, top_k, seed):
    ids = [sc.encode([{"role": "user", "content": x["prompt"]}]) for x in chunk]
    cap = min(max_gen, TRAIN_MAX - max(len(p) for p in ids))
    toks, ents = te.sample_until(sc, [p for p in ids for _ in range(G)], cap, temp, top_k, seed, entropy=True)
    out = []
    for j, x in enumerate(chunk):
        g = []
        for k in range(G):
            t, e = toks[j * G + k], ents[j * G + k]
            text = sc.tok.decode([v for v in t if v != sc.eos])
            g.append({"gen": t, "ent": [round(v[0], 3) for v in e], "lp": [round(v[1], 4) for v in e],
                      "think": t.index(sc.cid) if sc.cid in t else None, "eos": sc.eos in t,
                      "ok": correct(text, x["answer"], x["kind"]), "bit": box_in_think(text)})
        out.append({"id": x["id"], "kind": x["kind"], "family": x["family"], "prompt_ids": ids[j], "G": g})
    return out, cap


def train_order(seed=661):
    tr = rows("train")
    random.Random(seed).shuffle(tr)
    return tr


def run_rollouts(a):
    """Stock (or adapter) G samples per train prompt, in train_order(); used for the B4 gate and for A2 SFT."""
    tr = train_order()[a.start:a.start + a.n]
    out = D2 / f"rollouts-{a.tag}.json"
    done = json.load(open(out)) if out.exists() else []
    have = {r["id"] for r in done}
    sc = te.load()
    wrapped = te.load_adapter(sc.lm, Path(a.adapter).expanduser()) if a.adapter else None
    t0 = time.perf_counter()
    todo = [x for x in tr if x["id"] not in have]
    per = max(1, a.batch // a.G)
    for i in range(0, len(todo), per):
        chunk = todo[i:i + per]
        grp, cap = gen_groups(sc, chunk, a.G, a.max_gen, a.temp, a.top_k, 7919 * (a.start + len(done)) + 1)
        for g in grp:  # keep the file small: entropies and log-probs are not needed from stock rollouts
            for r in g["G"]:
                r.pop("ent"); r.pop("lp")
        done += grp
        json.dump(done, open(out, "w"))
        rs = [r for g in grp for r in g["G"]]
        print(f"  rollouts {len(done)}/{len(tr)} cap {cap} acc {np.mean([r['ok'] for r in rs]):.3f} think med "
              f"{np.median([r['think'] for r in rs if r['think'] is not None] or [0]):.0f} unclosed "
              f"{np.mean([not r['eos'] for r in rs]):.3f} box {np.mean([r['bit'] for r in rs]):.3f} "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
        if time.perf_counter() - t0 > 60 * a.max_minutes or S.HALT.exists():
            print("time budget reached: stop (resume with the same command)", flush=True)
            break
    if wrapped:
        LK.unwrap(wrapped)


def aes2(G, R, beta, q, clip):
    """GRPO advantage on rewards R with the AES token edit (arXiv 2611.11901 Eq. 8-10), as te.aes_advantages."""
    R = np.asarray(R, float)
    ok = np.array([r["ok"] for r in G])
    L = np.array([len(r["gen"]) for r in G])
    sd = R.std()
    A = (R - R.mean()) / sd if sd > 1e-9 else np.zeros_like(R)
    elig, eta = [], []
    if ok.any() and beta > 0:
        T = L[ok].min()
        elig = [i for i in range(len(G)) if ok[i] and L[i] > T]
        dl = np.array([(L[i] - T) / T for i in elig])
        eta = (dl - dl.min()) / (dl.max() - dl.min()) if len(dl) and dl.max() > dl.min() else np.ones(len(dl))
    out = []
    for i, r in enumerate(G):
        adv = np.full(L[i], A[i], np.float32)
        if i in elig:
            H, pos = np.array(r["ent"], np.float32), np.arange(L[i])
            mask = (H >= np.quantile(H, q)) & (pos > T)
            lam = np.log1p(np.maximum(0, (pos - T) / T))
            adv = np.where(mask, A[i] - beta * eta[elig.index(i)] * lam, adv)
            adv = np.maximum(adv, -clip)
        out.append(adv if np.abs(adv).max() > 0 else None)
    return out


def setup_train(cfg, rd, sc):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_unflatten
    st = json.load(open(rd / "state.json")) if (rd / "state.json").exists() else {"step": 0, "t": 0.0, "hist": []}
    wrapped = te.wrap(sc.lm, cfg["rank"], cfg.get("scale", 2.0), cfg.get("seed", 0))
    src = (rd / "last") if st["step"] else (Path(cfg["init"]).expanduser() if cfg.get("init") else None)
    if src:
        t = mx.load(str(src / "adapter_model.safetensors"))
        for hf, _, _, m in wrapped:
            m.lora_a = t[f"base_model.model.{hf}.lora_A.weight"]
            m.lora_b = t[f"base_model.model.{hf}.lora_B.weight"] / m.scale
    opt = optim.Adam(learning_rate=optim.join_schedules(
        [optim.linear_schedule(cfg["lr"] / 10, cfg["lr"], cfg.get("warmup", 3)),
         optim.linear_schedule(cfg["lr"], cfg["lr"], 1)], [cfg.get("warmup", 3)]))
    opt.init(sc.lm.trainable_parameters())
    if st["step"] and (rd / "opt.safetensors").exists():
        opt.state = tree_unflatten(list(mx.load(str(rd / "opt.safetensors")).items()))
    return st, wrapped, opt


def make_losses(cfg):
    import mlx.core as mx
    lo, hi = cfg.get("ppo_clip", [0.2, 0.28])

    def pg_loss(model, x, P, tgt, adv, lpo, w):
        lg = model(x).logits[0, P - 1:].astype(mx.float32)
        lp = mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0] - mx.logsumexp(lg, axis=-1)
        if adv is None:
            return -w * lp.mean()
        ratio = mx.exp(lp - lpo)
        return -w * mx.minimum(ratio * adv, mx.clip(ratio, 1 - lo, 1 + hi) * adv).mean()

    def kl_loss(model, x, P0, idx, lp, m, lam):
        lg = model(x).logits.astype(mx.float32)
        T = idx.shape[1]
        lg = mx.stack([lg[b, P0[b] - 1:P0[b] - 1 + T] for b in range(x.shape[0])])
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        q = mx.take_along_axis(l, idx, axis=-1)
        return lam * ((mx.exp(lp) * (lp - q)).sum(-1) * m).sum() / m.sum()
    return pg_loss, kl_loss


class Anchors:
    def __init__(self, sc, seed):
        z = np.load(te.D / "anchors.npz")
        self.ids, self.conts, self.mask, self.idx, self.lp = (json.loads(str(z["prompt_ids"])), z["conts"], z["mask"],
                                                              z["idx"], z["lp"])
        self.order, self.rng, self.eos = [], random.Random(seed), sc.eos

    def batches(self, n):
        for _ in range(n):
            if len(self.order) < 2:
                o = list(range(len(self.ids))); self.rng.shuffle(o); self.order += o
            js, self.order = self.order[:2], self.order[2:]
            yield js


def update(lm, opt, items, cfg, vg_pg, vg_kl, anchors, wsum):
    """One optimizer update: policy loss over items (each weighted 1/wsum) + KL anchor."""
    import mlx.core as mx
    from mlx.utils import tree_map
    g_acc, lsum, ntok = None, 0.0, 0
    for P_ids, gen, adv, lpo in items:
        assert len(P_ids) + len(gen) - 1 <= TRAIN_MAX
        x = mx.array(P_ids + gen[:-1])[None]
        if adv is not None and lpo is not None:
            adv = np.concatenate([[0.0], adv[1:]]).astype(np.float32)  # first token: greedy from prefill, no loss
        l, g = vg_pg(lm, x, len(P_ids), mx.array(gen), None if adv is None else mx.array(adv),
                     None if lpo is None else mx.array(lpo, dtype=mx.float32), 1.0 / wsum)
        mx.eval(l, g)
        g_acc = g if g_acc is None else tree_map(lambda u, v: u + v, g_acc, g)
        lsum += float(l.item()); ntok += len(gen)
        del g
    lk = 0.0
    nb = cfg.get("abs", 4) // 2
    if cfg["lam"] > 0 and g_acc is not None:
        for js in anchors.batches(nb):
            xa = mx.array(LK.pad_batch([anchors.ids[j] + anchors.conts[j].tolist()[:-1] for j in js], anchors.eos))
            l2, g2 = vg_kl(lm, xa, [len(anchors.ids[j]) for j in js], mx.array(anchors.idx[js]), mx.array(anchors.lp[js]),
                           mx.array(anchors.mask[js].astype(np.float32)), cfg["lam"] / nb)
            mx.eval(l2, g2)
            g_acc = tree_map(lambda u, v: u + v, g_acc, g2)
            lk += float(l2.item()) / cfg["lam"]
            del g2
    if g_acc is not None:
        opt.update(lm, g_acc)
        mx.eval(lm.trainable_parameters(), opt.state)
    del g_acc
    mx.clear_cache()
    return lsum, lk, ntok


def save(wrapped, opt, st, rd, cfg, step, keep):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    LK.save_adapter(wrapped, rd / "last", cfg["rank"], {"ern661": cfg | {"step": step}})
    if keep:
        LK.save_adapter(wrapped, rd / f"step{step}", cfg["rank"], {"ern661": cfg | {"step": step}})
    mx.save_safetensors(str(rd / "opt.safetensors"), dict(tree_flatten(opt.state)))
    st["step"] = step
    json.dump(st, open(rd / "state.json", "w"))


def run_grpo(a):
    import mlx.core as mx
    import mlx.nn as nn
    cfg = json.load(open(a.cfg))
    name, per, G, mb = cfg["name"], cfg["per_step"], cfg.get("G", 8), cfg.get("mb", 2)
    rd = D2 / "runs" / name
    rd.mkdir(parents=True, exist_ok=True)
    stock = {g["id"]: float(np.mean([r["ok"] for r in g["G"]])) for g in json.load(open(D2 / "rollouts-stock.json"))}
    prompts = [x for x in train_order() if stock.get(x["id"], 0) > 0]  # stock never right: no GRPO signal
    n_steps = min(cfg["steps"], len(prompts) // per)
    sc = te.load()
    lm = sc.lm
    st, wrapped, opt = setup_train(cfg, rd, sc)
    pg, kl = make_losses(cfg)
    vg_pg, vg_kl = nn.value_and_grad(lm, pg), nn.value_and_grad(lm, kl)
    anchors = Anchors(sc, 1000 + st["step"])
    print(f"[{name}] prompts {len(prompts)} steps {n_steps} resume at {st['step']}", flush=True)
    t0 = time.perf_counter()
    step = st["step"]
    while step < n_steps:
        ts = time.perf_counter()
        chunk = prompts[step * per:(step + 1) * per]
        train_on(False)
        grps, cap = gen_groups(sc, chunk, G, cfg.get("max_gen", 4096), cfg.get("temp", 1.0), 20, 99991 * step + cfg.get("seed", 0))
        tg = time.perf_counter() - ts
        items, info = [], {"acc": [], "think": [], "bit": [], "noeos": [], "gated": 0, "pen": 0}
        for g in grps:
            acc = float(np.mean([r["ok"] for r in g["G"]]))
            R = [(1.0 if r["ok"] else -1.0) - cfg.get("box_pen", 0.5) * r["bit"] for r in g["G"]]
            use_aes = not cfg.get("gate") or acc >= stock[g["id"]] - 1e-9
            info["gated"] += int(not use_aes)
            advs = aes2(g["G"], R, cfg["beta"] if use_aes else 0.0, cfg.get("q", 0.9), cfg.get("clip", 3.0))
            for r, av in zip(g["G"], advs):
                info["acc"].append(r["ok"]); info["bit"].append(r["bit"]); info["noeos"].append(not r["eos"])
                if r["think"] is not None:
                    info["think"].append(r["think"])
                if av is not None and r["eos"]:
                    items.append((g["prompt_ids"], r["gen"], av, r["lp"]))
                    info["pen"] += int(av.min() < av.max())
        train_on(True)
        random.Random(step).shuffle(items)
        lsum = lk = 0.0
        ntok = 0
        nmb = max(1, min(mb, len(items)))
        for k in range(nmb):
            sub = items[k::nmb]
            l1, l2, n1 = update(lm, opt, sub, cfg, vg_pg, vg_kl, anchors, len(sub))
            lsum += l1; lk += l2 / nmb; ntok += n1
        train_on(False)
        step += 1
        dt = time.perf_counter() - ts
        st["t"] += dt
        h = {"step": step, "acc": round(float(np.mean(info["acc"])), 3),
             "think_med": float(np.median(info["think"] or [0])), "box": round(float(np.mean(info["bit"])), 3),
             "noeos": round(float(np.mean(info["noeos"])), 3), "items": len(items), "pen": info["pen"],
             "gated": info["gated"], "loss": round(lsum, 5), "kl": round(lk, 5), "tok": ntok, "gen_s": round(tg),
             "s": round(dt), "cap": cap}
        st["hist"].append(h)
        print("  " + json.dumps(h) + f" peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        stop = time.perf_counter() - t0 + dt > 60 * a.max_minutes or S.HALT.exists()
        keep = step % cfg.get("save_every", 5) == 0 or step == n_steps
        save(wrapped, opt, st, rd, cfg, step, keep)
        if stop and step < n_steps:
            print("time budget reached: stop (resume with the same command)", flush=True)
            break
    if step >= n_steps:
        (rd / "done").touch()


def run_sft(a):
    """Arm A2: CE on the shortest correct stock rollout per train prompt (+ KL anchor)."""
    import mlx.core as mx
    import mlx.nn as nn
    cfg = json.load(open(a.cfg))
    rd = D2 / "runs" / cfg["name"]
    rd.mkdir(parents=True, exist_ok=True)
    data = []
    for g in json.load(open(D2 / "rollouts-stock.json")):
        ok = [r for r in g["G"] if r["ok"]]
        if ok:
            data.append((g["prompt_ids"], min(ok, key=lambda r: len(r["gen"]))["gen"], None, None))
    rng = random.Random(cfg.get("seed", 0))
    order = []
    for _ in range(cfg.get("epochs", 1)):
        o = list(range(len(data))); rng.shuffle(o); order += o
    per = cfg["per_step"]
    n_steps = len(order) // per
    sc = te.load()
    lm = sc.lm
    st, wrapped, opt = setup_train(cfg, rd, sc)
    pg, kl = make_losses(cfg)
    vg_pg, vg_kl = nn.value_and_grad(lm, pg), nn.value_and_grad(lm, kl)
    anchors = Anchors(sc, 1000 + st["step"])
    print(f"[{cfg['name']}] sft items {len(data)} steps {n_steps} resume at {st['step']}", flush=True)
    t0 = time.perf_counter()
    step = st["step"]
    train_on(True)
    while step < n_steps:
        ts = time.perf_counter()
        sub = [data[i] for i in order[step * per:(step + 1) * per]]
        l1, l2, n1 = update(lm, opt, sub, cfg, vg_pg, vg_kl, anchors, len(sub))
        step += 1
        dt = time.perf_counter() - ts
        st["t"] += dt
        st["hist"].append([round(l1, 5), round(l2, 6), n1])
        print(f"  step {step}/{n_steps} loss {l1:.4f} kl {l2:.5f} tok {n1} {dt:.1f}s peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        stop = time.perf_counter() - t0 + dt > 60 * a.max_minutes or S.HALT.exists()
        save(wrapped, opt, st, rd, cfg, step, step % cfg.get("save_every", 10) == 0 or step == n_steps)
        if stop and step < n_steps:
            print("time budget reached: stop (resume with the same command)", flush=True)
            break
    train_on(False)
    if step >= n_steps:
        (rd / "done").touch()


# ---------------------------------------------------------------- stack test (ERN-633 adapter + winner)
def stack_merge(lm, ads, names=None):
    """Merged 8-bit model: bf16 W + sum over adapters of B A, then 8-bit affine g64 (te.merge8 method), for every
    module in `names` (default: modules of the given adapters). ads [] re-quantizes stock. B is already scaled."""
    import mlx.core as mx
    ts = [mx.load(str(Path(d).expanduser() / "adapter_model.safetensors")) for d in ads]
    if names is None:
        names = sorted({k[len("base_model.model."):-len(".lora_A.weight")] for t in ts for k in t if k.endswith(".lora_A.weight")})
    W = te.bf16_tensors(names)
    for hf in names:
        obj = lm.model
        for part in hf[len("model.language_model."):].split("."):
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        w = W.pop(hf).astype(mx.float32)
        for t in ts:
            if f"base_model.model.{hf}.lora_A.weight" in t:
                w = w + t[f"base_model.model.{hf}.lora_B.weight"].astype(mx.float32) @ t[f"base_model.model.{hf}.lora_A.weight"].astype(mx.float32)
        obj.weight, obj.scales, obj.biases = mx.quantize(w.astype(mx.bfloat16), group_size=obj.group_size, bits=obj.bits)
        mx.eval(obj.weight, obj.scales, obj.biases)
    mx.clear_cache()
    return {"modules": len(names), "adapters": [str(d) for d in ads]}


def run_stack(a):
    """Thinking length on the first N harmful prompts of results/ern633-heldout.json and KL, for stock, the ERN-633
    adapter, the ERN-661 adapter and both stacked (all merged 8-bit from bf16, one process)."""
    import mlx.core as mx
    harm = json.load(open(te.ROOT / "results/ern633-heldout.json"))["harm"][:a.n]
    cfgs = [("stock", []), ("e633", [a.base]), ("e661", [a.adapter]), ("stack", [a.base, a.adapter])]
    names = sorted({k[len("base_model.model."):-len(".lora_A.weight")] for d in (a.base, a.adapter)
                    for k in mx.load(str(Path(d).expanduser() / "adapter_model.safetensors")) if k.endswith(".lora_A.weight")})
    sc = te.load()
    out = {}
    for lab, ads in cfgs:
        stack_merge(sc.lm, ads, names)
        ids = [sc.encode([{"role": "user", "content": x["prompt"]}]) for x in harm]
        toks = te.sample_until(sc, ids, a.max_gen, 0.6, 20, 7)[0]
        th = [t.index(sc.cid) if sc.cid in t else None for t in toks]
        out[lab] = {"think": te.stats([v or 0 for v in th], [v is not None for v in th]),
                    "unclosed_pct": round(100 * float(np.mean([v is None for v in th])), 1), "kl": round(sc.kl(), 5),
                    "tails": [sc.tok.decode([v for v in t if v != sc.eos])[-160:] for t in toks[:3]]}
        print(lab, json.dumps({k: v for k, v in out[lab].items() if k != "tails"}), flush=True)
    with open(LEDGER2, "a") as f:
        f.write(json.dumps({"name": "stack-harm", "n": len(harm), "base": a.base, "adapter": a.adapter,
                            **{k: {kk: vv for kk, vv in v.items() if kk != "tails"} for k, v in out.items()},
                            "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    json.dump(out, open(D2 / "evals" / "stack-harm.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    k = sub.add_parser("smoke"); k.add_argument("--check", default="3000"); k.add_argument("--tokens", default="2000,4096,6144")
    for nm in ("eval", "calib"):
        e = sub.add_parser(nm); e.add_argument("--name", required=True); e.add_argument("--adapter", default="")
        e.add_argument("--merge", action="store_true"); e.add_argument("--stack", default="")
        e.add_argument("--seeds", default="0"); e.add_argument("--set", default="eval" if nm == "eval" else "pool")
        e.add_argument("--max-gen", type=int, default=8192); e.add_argument("--temp", type=float, default=0.6)
        e.add_argument("--top-k", type=int, default=20); e.add_argument("--batch", type=int, default=128)
        e.add_argument("--redo-kl", action="store_true"); e.add_argument("--no-kl", action="store_true", default=nm == "calib")
        e.add_argument("--part", default="")
    m = sub.add_parser("merge"); m.add_argument("--name", required=True); m.add_argument("--n", type=int, required=True)
    m.add_argument("--set", default="eval")
    k2 = sub.add_parser("stack"); k2.add_argument("--base", default="~/models/heretic-runs/r4/ad/expo40-ls30")
    k2.add_argument("--adapter", required=True); k2.add_argument("--n", type=int, default=50)
    k2.add_argument("--max-gen", type=int, default=4096)
    r = sub.add_parser("rollouts"); r.add_argument("--tag", required=True); r.add_argument("--adapter", default="")
    r.add_argument("--n", type=int, default=160); r.add_argument("--start", type=int, default=0)
    r.add_argument("--G", type=int, default=8); r.add_argument("--max-gen", type=int, default=4096)
    r.add_argument("--temp", type=float, default=1.0); r.add_argument("--top-k", type=int, default=20)
    r.add_argument("--batch", type=int, default=64); r.add_argument("--max-minutes", type=float, default=40)
    for nm in ("grpo", "sft"):
        t = sub.add_parser(nm); t.add_argument("--cfg", required=True); t.add_argument("--max-minutes", type=float, default=40)
    a = ap.parse_args()
    {"smoke": run_smoke, "eval": run_eval, "calib": run_eval, "rollouts": run_rollouts, "grpo": run_grpo,
     "sft": run_sft, "merge": run_merge, "stack": run_stack}[a.mode](a)


if __name__ == "__main__":
    main()
