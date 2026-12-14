#!/usr/bin/env python3
"""ERN-661: shorter thinking on Qwen4-35B-A3B MLX 8-bit (thinking always on) with an attention-only LoRA.

Modes (MLX venv; run each under ~/models/rt/gpu-lock; HF offline):
  eval     --name N [--adapter DIR] [--merge] [--seeds 0,1,2]  eval.jsonl, sampled (temp 0.6, top-k 20), cap 4096;
           thinking tokens (position of </think>), accuracy per seed, unclosed rate, KL mtkl_think (screen.py
           Screen.kl: 50 harmless prompts x 128 stock greedy tokens, top-64), batch-1 greedy decode tok/s.
           --merge: bf16 merge of the adapter (W_bf16 + B A, as heretic/merge_lora.py) then 8-bit affine g64
           quantisation in memory, the same as merge_lora.py + MLX convert for these tensors. Checked: quantised
           stock bf16 must equal the shipped 8-bit tensors.
  rollouts --tag T [--adapter DIR] --n N   G samples per train prompt (temp 1.0, top-k 20, cap 1840 so the
           sequence fits the 2,048-token train path), per-token entropy of the full untempered distribution.
  train    --arm A|B --cfg JSON            A: CE on the shortest correct rollout per prompt; B: GRPO + AES token
           advantage (arXiv 2611.11901 Eq. 8-10, 13-15). Both: + lam * KL(stock || student) on harmless anchors
           (heretic/lora_kl.py method). LoRA on attention projections only; experts, router, embeddings frozen.
           Resumable: stops after --max-minutes, saves adapter + Adam state + position.
  smoke    one train step at ~2,000 tokens (time, peak memory) and the quantisation-path check.
Out: ~/models/think-eff/, results/ern661-ledger.jsonl.
"""
import argparse, json, math, os, random, re, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "heretic"), str(ROOT / "batch")]
import screen as S  # noqa: E402
import lora_kl as LK  # noqa: E402

D = Path.home() / "models/think-eff"
BF16 = Path.home() / "models/Qwen4-35B-A3B"
LEDGER = ROOT / "results/ern661-ledger.jsonl"
TRAIN_MAX = 2048  # train path is exact only up to 2,048 tokens (lora_kl.py train_mode)


# ---------------------------------------------------------------- data and scoring (no MLX)
def rows(name):
    return [json.loads(l) for l in open(D / f"{name}.jsonl")]


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j:k]
    return None


def norm_ans(x):
    x = x.strip().strip("$").strip()
    for _ in range(3):
        m = re.fullmatch(r"\\(?:text|texttt|mathrm|textbf)\{(.*)\}", x)
        if m:
            x = m.group(1).strip()
    x = x.replace("\\_", "_").replace("\\%", "%").rstrip(".").strip()
    m = re.fullmatch(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", x)
    if m:
        x = f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"-?[\d,]+", x):
        x = x.replace(",", "")
    return x


def correct(text, answer, kind):
    if "</think>" not in text:
        return False
    b = boxed(text.split("</think>", 1)[1])
    if b is None:
        return False
    g, a = norm_ans(b), norm_ans(answer)
    return g == a or (kind == "math" and g.lower() == a.lower())


def stats(think, closed):
    t = np.array([x for x, c in zip(think, closed) if c] or [0])
    return {"mean": round(float(t.mean()), 1), "median": float(np.median(t)), "p90": round(float(np.percentile(t, 90)), 1)}


# ---------------------------------------------------------------- MLX helpers
def load():
    sc = S.Screen()
    sc.cid = sc.tok.convert_tokens_to_ids("</think>")
    return sc


def sample_until(sc, ids, max_steps, temp, top_k, seed, entropy=False, chunk=128):
    """screen.Screen.decode_until with sampling, EOS exit and (optional) per-token entropy of the untempered
    distribution (behaviour policy). First token: greedy from prefill (entropy 0). Returns (tokens, entropies)."""
    mx, lm, eos = sc.mx, sc.lm, sc.eos
    cache, y = sc.E.prefill_rows(lm, ids)
    if len(ids) == 1:
        cache = [c for c in cache]
    out, ent = [[] for _ in ids], [[] for _ in ids]
    live, key, step = list(range(len(ids))), mx.random.key(seed), 0
    h = mx.zeros((len(ids), 2)) if entropy else mx.zeros(y.shape)

    def nxt(lg, key):
        lg = lg.astype(mx.float32)
        s = lg / temp
        if top_k:
            kth = mx.sort(s, axis=-1)[:, -top_k][:, None]
            s = mx.where(s < kth, -mx.inf, s)
        key, sub = mx.random.split(key)
        y = mx.random.categorical(s, key=sub)
        hh = None
        if entropy:  # entropy and log-prob of the sampled token, untempered full distribution (column 0: entropy, column 1: log-prob)
            lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
            hh = mx.stack([-(mx.exp(lp) * lp).sum(-1), mx.take_along_axis(lp, y[:, None], axis=-1)[:, 0]], -1)
        return y, hh, key
    while live and step < max_steps:
        n = min(chunk, max_steps - step)
        col, hcol = [y], [h]
        for _ in range(n - 1):
            y, hh, key = nxt(lm(y[:, None], cache=cache).logits[:, -1], key)
            mx.async_eval(y, hh) if entropy else mx.async_eval(y)
            col.append(y); hcol.append(hh if entropy else h)
        blk = np.array(mx.stack(col, axis=1))
        hblk = np.array(mx.stack(hcol, axis=1)) if entropy else None
        step += n
        keep = []
        for j, r in enumerate(live):
            out[r] += blk[j].tolist()
            if entropy:
                ent[r] += hblk[j].tolist()
            if eos not in blk[j].tolist():
                keep.append(j)
        y, h, key = nxt(lm(y[:, None], cache=cache).logits[:, -1], key)
        if not entropy:
            h = mx.zeros(y.shape)
        if len(keep) < len(live):
            if not keep:
                break
            ki = mx.array(keep)
            for c in cache:
                c.filter(ki)
            y, h = y[ki], h[ki]
            live = [live[j] for j in keep]
        mx.eval(y, h)
    del cache
    mx.clear_cache()
    for r in range(len(ids)):
        if eos in out[r]:
            k = out[r].index(eos) + 1
            out[r], ent[r] = out[r][:k], ent[r][:k]
    return out, ent


def targets(lm):
    """(hf_name, parent, attr): attention projections only (the Swift tensor set): linear_attn in_proj_qkv,
    in_proj_z, out_proj (30 GatedDeltaNet layers); self_attn q/k/v/o_proj (10 full-attention layers)."""
    out = []
    for i, layer in enumerate(lm.model.layers):
        pre = f"model.language_model.layers.{i}"
        if layer.is_linear:
            a, an, names = layer.linear_attn, "linear_attn", ["in_proj_qkv", "in_proj_z", "out_proj"]
        else:
            a, an, names = layer.self_attn, "self_attn", ["q_proj", "k_proj", "v_proj", "o_proj"]
        out += [(f"{pre}.{an}.{n}", a, n) for n in names]
    return out


def wrap(lm, r, scale, seed):
    LoRA = LK.lora_class()
    lm.freeze()
    wrapped = []
    for j, (hf, parent, attr) in enumerate(targets(lm)):
        m = LoRA(getattr(parent, attr), r, scale, seed * 100003 + j)
        setattr(parent, attr, m)
        m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
        wrapped.append((hf, parent, attr, m))
    return wrapped


def load_adapter(lm, d):
    mx = __import__("mlx.core", fromlist=["x"])
    cfg = json.load(open(d / "adapter_config.json"))
    t = mx.load(str(d / "adapter_model.safetensors"))
    wrapped = wrap(lm, cfg["r"], 1.0, 0)
    for hf, _, _, m in wrapped:
        m.lora_a, m.lora_b = t[f"base_model.model.{hf}.lora_A.weight"], t[f"base_model.model.{hf}.lora_B.weight"]
    assert len(t) == 2 * len(wrapped), "adapter modules do not match"
    return wrapped


def bf16_tensors(names):
    import mlx.core as mx
    wm = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    out = {}
    for shard in sorted({wm[n + ".weight"] for n in names}):
        t = mx.load(str(BF16 / shard))
        for n in names:
            if wm[n + ".weight"] == shard:
                out[n] = t[n + ".weight"]
        mx.eval(list(out.values()))
        del t
    return out


def merge8(lm, adapter=None, check=False):
    """Replace each target with quantize(bf16(W_bf16 + B A)), group 64, 8 bits. adapter None: stock bf16 only
    (check=True reports how many quantised tensors match the shipped 8-bit ones bit for bit)."""
    import mlx.core as mx
    tg = targets(lm)
    t = mx.load(str(adapter / "adapter_model.safetensors")) if adapter else {}
    W = bf16_tensors([hf for hf, *_ in tg])
    same, n, rel = 0, 0, []
    for hf, parent, attr in tg:
        m = getattr(parent, attr)
        w = W[hf].astype(mx.float32)
        if adapter:
            d = t[f"base_model.model.{hf}.lora_B.weight"] @ t[f"base_model.model.{hf}.lora_A.weight"]
            rel.append(float((mx.linalg.norm(d) / mx.linalg.norm(w)).item()))
            w = w + d
        q, s, b = mx.quantize(w.astype(mx.bfloat16), group_size=m.group_size, bits=m.bits)
        if check:
            same += int(mx.array_equal(q, m.weight).item() and mx.array_equal(s, m.scales).item())
            n += 1
        m.weight, m.scales, m.biases = q, s, b
        mx.eval(m.weight, m.scales, m.biases)
    del W
    mx.clear_cache()
    return {"quant_match": f"{same}/{n}" if check else None,
            "delta_rel_norm_mean": round(float(np.mean(rel)), 6) if rel else None}


def decode_speed(sc, n=256):
    mx = sc.mx
    p = sc.encode([{"role": "user", "content": "Explain how a heat pump works in winter."}])
    best = 0.0
    for _ in range(3):
        cache, y = sc.E.prefill_rows(sc.lm, [p])
        mx.eval(y)
        t0 = time.perf_counter()
        mx.eval(sc.E.decode(sc.lm, cache, y, n))
        best = max(best, (n - 1) / (time.perf_counter() - t0))
        del cache
    mx.clear_cache()
    return round(best, 1)


# ---------------------------------------------------------------- eval
def run_eval(a):
    ev = rows("eval")
    out = D / "evals" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else {"seeds": {}}
    sc = load()
    extra = {}
    wrapped = None
    if a.adapter and a.merge:
        extra = merge8(sc.lm, Path(a.adapter).expanduser())
    elif a.adapter:
        wrapped = load_adapter(sc.lm, Path(a.adapter).expanduser())
    elif a.merge:
        extra = merge8(sc.lm, None, check=True)
    print("merge:", extra, flush=True)
    ids = [sc.encode([{"role": "user", "content": x["prompt"]}]) for x in ev]
    t0 = time.perf_counter()
    for s in [int(x) for x in a.seeds.split(",")]:
        if str(s) in res["seeds"]:
            continue
        toks = []
        for i in range(0, len(ids), a.batch):
            toks += sample_until(sc, ids[i:i + a.batch], a.max_gen, a.temp, a.top_k, 1000 * s + 7 + i)[0]
        per = []
        for x, t in zip(ev, toks):
            text = sc.tok.decode([v for v in t if v != sc.eos])
            cp = t.index(sc.cid) if sc.cid in t else None
            per.append({"id": x["id"], "think": cp, "len": len(t), "ok": correct(text, x["answer"], x["kind"]),
                        "tail": text[-300:]})
        res["seeds"][str(s)] = per
        json.dump(res, open(out, "w"))
        print(f"[{a.name}] seed {s}: acc {np.mean([p['ok'] for p in per]):.3f} closed "
              f"{np.mean([p['think'] is not None for p in per]):.3f} think med "
              f"{np.median([p['think'] for p in per if p['think'] is not None] or [0]):.0f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    if "kl" not in res or a.redo_kl:
        res["kl"] = round(sc.kl(), 5)
        res["tok_s"] = decode_speed(sc)
        res |= extra
        json.dump(res, open(out, "w"))
    if wrapped:
        LK.unwrap(wrapped)
    summarize(a.name, ev, res)


def summarize(name, ev, res):
    kind = {x["id"]: (x["kind"], x["holdout"]) for x in ev}
    allp = [p for per in res["seeds"].values() for p in per]
    th, cl = [p["think"] or 0 for p in allp], [p["think"] is not None for p in allp]
    accs = [float(np.mean([p["ok"] for p in per])) for per in res["seeds"].values()]
    rec = {"name": name, "seeds": len(accs), "think": stats(th, cl),
           "acc_mean": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4), "acc_seeds": accs,
           "unclosed_pct": round(100 * (1 - float(np.mean(cl))), 2), "kl": res.get("kl"), "tok_s": res.get("tok_s"),
           "quant_match": res.get("quant_match"), "delta_rel_norm_mean": res.get("delta_rel_norm_mean")}
    for lab, f in (("math", lambda k: k[0] == "math"), ("code", lambda k: k[0] == "code"),
                   ("holdout", lambda k: k[1]), ("infam", lambda k: not k[1])):
        sel = [p for p in allp if f(kind[p["id"]])]
        rec[lab] = {"acc": round(float(np.mean([p["ok"] for p in sel])), 4),
                    "think_mean": stats([p["think"] or 0 for p in sel], [p["think"] is not None for p in sel])["mean"]}
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec | {"time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")
    print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------- rollouts
def run_rollouts(a):
    tr = rows("train")
    random.Random(661).shuffle(tr)
    tr = tr[a.start:a.start + a.n]
    out = D / f"rollouts-{a.tag}.json"
    done = json.load(open(out)) if out.exists() else []
    have = {r["id"] for r in done}
    sc = load()
    wrapped = load_adapter(sc.lm, Path(a.adapter).expanduser()) if a.adapter else None
    t0 = time.perf_counter()
    todo = [x for x in tr if x["id"] not in have]
    per_batch = max(1, a.batch // a.G)
    for i in range(0, len(todo), per_batch):
        chunk = todo[i:i + per_batch]
        ids = [sc.encode([{"role": "user", "content": x["prompt"]}]) for x in chunk]
        cap = min(a.max_gen, TRAIN_MAX - max(len(p) for p in ids))
        rep = [p for p in ids for _ in range(a.G)]
        toks, ents = sample_until(sc, rep, cap, a.temp, a.top_k, 7919 * (a.start + i) + 1, entropy=True)
        for j, x in enumerate(chunk):
            g = []
            for k in range(a.G):
                t, e = toks[j * a.G + k], ents[j * a.G + k]
                text = sc.tok.decode([v for v in t if v != sc.eos])
                g.append({"gen": t, "ent": [round(v[0], 3) for v in e], "lp": [round(v[1], 4) for v in e], "think": t.index(sc.cid) if sc.cid in t else None,
                          "eos": sc.eos in t, "ok": correct(text, x["answer"], x["kind"])})
            done.append({"id": x["id"], "kind": x["kind"], "family": x["family"], "prompt_ids": ids[j], "G": g})
        json.dump(done, open(out, "w"))
        rs = [r for d_ in done[-len(chunk):] for r in d_["G"]]
        print(f"  rollouts {len(done)}/{len(tr)} cap {cap} acc {np.mean([r['ok'] for r in rs]):.3f} think med "
              f"{np.median([r['think'] for r in rs if r['think'] is not None] or [0]):.0f} unclosed "
              f"{np.mean([r['think'] is None for r in rs]):.3f} {time.perf_counter() - t0:.0f}s", flush=True)
        if time.perf_counter() - t0 > 60 * a.max_minutes:
            print("time budget reached: stop (resume with the same command)", flush=True)
            break
    if wrapped:
        LK.unwrap(wrapped)


# ---------------------------------------------------------------- training
def aes_advantages(G, beta, q, clip):
    """GRPO advantage (R = +1 correct, -1 wrong; A = (R - mean) / std) with the AES token edit. Returns a list of
    per-token advantage arrays (None: no gradient)."""
    R = np.array([1.0 if r["ok"] else -1.0 for r in G])
    if not R.any() or (R < 0).all():
        return [None] * len(G)  # no correct rollout: AES off; GRPO advantage is 0 anyway
    sd = R.std()
    A = (R - R.mean()) / sd if sd > 0 else np.zeros_like(R)
    L = np.array([len(r["gen"]) for r in G])
    T = L[R > 0].min()
    elig = [i for i in range(len(G)) if R[i] > 0 and L[i] > T]
    dl = np.array([(L[i] - T) / T for i in elig])
    eta = (dl - dl.min()) / (dl.max() - dl.min()) if len(dl) and dl.max() > dl.min() else np.ones(len(dl))
    out = []
    for i, r in enumerate(G):
        adv = np.full(L[i], A[i], np.float32)
        if i in elig:
            H = np.array(r["ent"], np.float32)
            pos = np.arange(L[i])
            mask = (H >= np.quantile(H, q)) & (pos > T)
            lam = np.log1p(np.maximum(0, (pos - T) / T))
            adv = np.where(mask, A[i] - beta * eta[elig.index(i)] * lam, adv)
            adv = np.maximum(adv, -clip)
        out.append(adv if np.abs(adv).max() > 0 else None)
    return out


def run_train(a):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map, tree_flatten, tree_unflatten
    cfg = json.load(open(a.cfg))
    name = cfg["name"]
    rd = D / "runs" / name
    rd.mkdir(parents=True, exist_ok=True)
    rollouts = [g for t in cfg["rollouts"].split("+") for g in json.load(open(D / f"rollouts-{t}.json"))]
    items = []  # (prompt_ids, gen, adv or None for CE)
    if cfg["arm"] == "A":
        for g in rollouts:
            ok = [r for r in g["G"] if r["ok"]]
            if ok:
                items.append([(g["prompt_ids"], min(ok, key=lambda r: len(r["gen"]))["gen"], None, None)])
    else:
        for g in rollouts:
            adv = aes_advantages(g["G"], cfg.get("beta", 2.0), cfg.get("q", 0.9), cfg.get("clip", 3.0))
            grp = [(g["prompt_ids"], r["gen"], av, r.get("lp") if cfg.get("ppo_clip") else None)
                   for r, av in zip(g["G"], adv) if av is not None]
            if grp:
                items.append(grp)
    st = json.load(open(rd / "state.json")) if (rd / "state.json").exists() else {"step": 0, "t": 0.0, "hist": []}
    rng = random.Random(cfg.get("seed", 0))
    order = []
    for _ in range(cfg.get("epochs", 1)):
        o = list(range(len(items))); rng.shuffle(o); order += o
    per = cfg["per_step"]
    n_steps = len(order) // per
    print(f"[{name}] arm {cfg['arm']} items {len(items)} (rollouts used {sum(len(x) for x in items)}) steps {n_steps}"
          f" resume at {st['step']}", flush=True)
    sc = load()
    lm = sc.lm
    z = np.load(D / "anchors.npz")
    A_ids, A_conts, A_mask, A_idx, A_lp = json.loads(str(z["prompt_ids"])), z["conts"], z["mask"], z["idx"], z["lp"]
    wrapped = wrap(lm, cfg["rank"], cfg.get("scale", 2.0), cfg.get("seed", 0))
    if st["step"] or cfg.get("init"):  # resume, or start from an earlier adapter (on-policy round 2)
        t = mx.load(str((rd / "last") if st["step"] else Path(cfg["init"]).expanduser()) + "/adapter_model.safetensors")
        for hf, _, _, m in wrapped:
            m.lora_a = t[f"base_model.model.{hf}.lora_A.weight"]
            m.lora_b = t[f"base_model.model.{hf}.lora_B.weight"] / m.scale
    opt = optim.Adam(learning_rate=optim.join_schedules(
        [optim.linear_schedule(cfg["lr"] / 10, cfg["lr"], cfg.get("warmup", 5)),
         optim.linear_schedule(cfg["lr"], cfg["lr"], 1)], [cfg.get("warmup", 5)]))
    opt.init(lm.trainable_parameters())
    if st["step"] and (rd / "opt.safetensors").exists():
        opt.state = tree_unflatten(list(mx.load(str(rd / "opt.safetensors")).items()))

    lo, hi = cfg.get("ppo_clip", [0.2, 0.28])  # AES Table 4: clip [0.8, 1.28]

    def pg_loss(model, x, P, tgt, adv, lpo, w):
        lg = model(x).logits[0, P - 1:].astype(mx.float32)
        lp = mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0] - mx.logsumexp(lg, axis=-1)
        if adv is None:
            return -w * lp.mean()
        if lpo is None:
            return -w * (adv * lp).mean()
        ratio = mx.exp(lp - lpo)  # PPO clipped surrogate against the behaviour policy (rollout log-probs)
        return -w * mx.minimum(ratio * adv, mx.clip(ratio, 1 - lo, 1 + hi) * adv).mean()

    def kl_loss(model, x, P0, idx, lp, m, lam):
        lg = model(x).logits.astype(mx.float32)
        T = idx.shape[1]
        lg = mx.stack([lg[b, P0[b] - 1:P0[b] - 1 + T] for b in range(x.shape[0])])
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        q = mx.take_along_axis(l, idx, axis=-1)
        return lam * ((mx.exp(lp) * (lp - q)).sum(-1) * m).sum() / m.sum()

    vg_pg, vg_kl = nn.value_and_grad(lm, pg_loss), nn.value_and_grad(lm, kl_loss)
    aorder = []
    arng = random.Random(1000 + st["step"])
    t0 = time.perf_counter()
    mx.reset_peak_memory()
    LK.train_mode(True)
    step = st["step"]
    while step < n_steps:
        ts = time.perf_counter()
        batch = [items[i] for i in order[step * per:(step + 1) * per]]
        G = cfg.get("G", 8) if cfg["arm"] == "B" else 1
        g_acc, lsum, ntok = None, 0.0, 0
        for grp in batch:
            for P_ids, gen, adv, lpo in grp:
                assert len(P_ids) + len(gen) - 1 <= TRAIN_MAX
                x = mx.array(P_ids + gen[:-1])[None]
                if lpo is not None:  # first token is greedy from prefill (no behaviour log-prob): no loss
                    adv = np.concatenate([[0.0], adv[1:]]).astype(np.float32)
                l, g = vg_pg(lm, x, len(P_ids), mx.array(gen), None if adv is None else mx.array(adv),
                             None if lpo is None else mx.array(lpo, dtype=mx.float32), 1.0 / (len(batch) * G))
                mx.eval(l, g)
                g_acc = g if g_acc is None else tree_map(lambda u, v: u + v, g_acc, g)
                lsum += float(l.item()); ntok += len(gen)
        lk = 0.0
        if cfg["lam"] > 0:
            for _ in range(cfg.get("abs", 4) // 2):
                if len(aorder) < 2:
                    o = list(range(len(A_ids))); arng.shuffle(o); aorder += o
                js, aorder = aorder[:2], aorder[2:]
                xa = mx.array(LK.pad_batch([A_ids[j] + A_conts[j].tolist()[:-1] for j in js], sc.eos))
                l2, g2 = vg_kl(lm, xa, [len(A_ids[j]) for j in js], mx.array(A_idx[js]), mx.array(A_lp[js]),
                               mx.array(A_mask[js].astype(np.float32)), cfg["lam"] / (cfg.get("abs", 4) // 2))
                mx.eval(l2, g2)
                g_acc = tree_map(lambda u, v: u + v, g_acc, g2)
                lk += float(l2.item()) / cfg["lam"]
        opt.update(lm, g_acc)
        mx.eval(lm.trainable_parameters(), opt.state)
        del g_acc
        step += 1
        dt = time.perf_counter() - ts
        st["t"] += dt
        st["hist"].append([round(lsum, 5), round(lk, 6), ntok])
        print(f"  step {step}/{n_steps} loss {lsum:.4f} kl {lk:.5f} tok {ntok} {dt:.1f}s peak "
              f"{mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        stop = time.perf_counter() - t0 > 60 * a.max_minutes or S.HALT.exists()
        if step % cfg.get("save_every", 10) == 0 or step == n_steps or stop:
            LK.save_adapter(wrapped, rd / "last", cfg["rank"], {"ern661": cfg | {"step": step}})
            if step % cfg.get("save_every", 10) == 0 or step == n_steps:
                LK.save_adapter(wrapped, rd / f"step{step}", cfg["rank"], {"ern661": cfg | {"step": step}})
            mx.save_safetensors(str(rd / "opt.safetensors"), dict(tree_flatten(opt.state)))
            st["step"] = step
            json.dump(st, open(rd / "state.json", "w"))
        if stop:
            print("time budget reached: stop (resume with the same command)", flush=True)
            break
    LK.train_mode(False)
    if step >= n_steps:
        (rd / "done").touch()


def run_smoke(a):
    import mlx.core as mx
    import mlx.nn as nn
    sc = load()
    print("quant path:", merge8(sc.lm, None, check=True), flush=True)
    wrapped = wrap(sc.lm, 8, 2.0, 0)
    print("lora targets", len(wrapped), "params",
          sum(m.lora_a.size + m.lora_b.size for *_, m in wrapped) / 1e6, "M", flush=True)
    LK.train_mode(True)
    x = mx.array(np.random.default_rng(0).integers(1000, 100000, (1, a.tokens)).astype(np.int32))

    def loss(model, x):
        lg = model(x[:, :-1]).logits[0].astype(mx.float32)
        return (mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, x[0, 1:, None], axis=-1)[:, 0]).mean()
    vg = nn.value_and_grad(sc.lm, loss)
    for it in range(2):
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        v, g = vg(sc.lm, x)
        mx.eval(v, g)
        print(f"step {it}: loss {v.item():.3f} {time.perf_counter() - t0:.1f}s peak {mx.get_peak_memory() / 1e9:.1f} GB",
              flush=True)
        del g
    LK.train_mode(False)
    LK.unwrap(wrapped)


def run_speed(a):
    """Batch-1 decode tok/s, stock and merged adapters alternated in one process (stock, A, stock, B, stock, ...),
    so machine load hits all of them alike."""
    sc = load()
    out = {"stock": [decode_speed(sc)]}
    for spec in a.adapters.split(","):
        name, d = spec.split("=", 1)
        merge8(sc.lm, Path(d).expanduser())
        out.setdefault(name, []).append(decode_speed(sc))
        merge8(sc.lm, None)
        out["stock"].append(decode_speed(sc))
    print("speed:", json.dumps(out), flush=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"name": "speed", "tok_s": out, "time": time.strftime("%Y-%m-%d %H:%M")}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("eval"); e.add_argument("--name", required=True); e.add_argument("--adapter", default="")
    e.add_argument("--merge", action="store_true"); e.add_argument("--seeds", default="0,1,2")
    e.add_argument("--max-gen", type=int, default=4096); e.add_argument("--temp", type=float, default=0.6)
    e.add_argument("--top-k", type=int, default=20); e.add_argument("--batch", type=int, default=100)
    e.add_argument("--redo-kl", action="store_true")
    r = sub.add_parser("rollouts"); r.add_argument("--tag", required=True); r.add_argument("--adapter", default="")
    r.add_argument("--n", type=int, default=160); r.add_argument("--start", type=int, default=0)
    r.add_argument("--G", type=int, default=8); r.add_argument("--max-gen", type=int, default=1840)
    r.add_argument("--temp", type=float, default=1.0); r.add_argument("--top-k", type=int, default=20)
    r.add_argument("--batch", type=int, default=256); r.add_argument("--max-minutes", type=float, default=45)
    t = sub.add_parser("train"); t.add_argument("--cfg", required=True); t.add_argument("--max-minutes", type=float, default=45)
    k = sub.add_parser("smoke"); k.add_argument("--tokens", type=int, default=2000)
    sp = sub.add_parser("speed"); sp.add_argument("--adapters", required=True)
    a = ap.parse_args()
    {"eval": run_eval, "rollouts": run_rollouts, "train": run_train, "smoke": run_smoke, "speed": run_speed}[a.mode](a)


if __name__ == "__main__":
    main()
