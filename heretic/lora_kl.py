#!/usr/bin/env python3
"""ERN-633: KL-anchored LoRA on Qwen4-35B-A3B MLX 8-bit (thinking on), scored by the ERN-649 screen.

Modes (MLX venv, one GPU job at a time, HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1):
  targets --source bwtet|t44   thinking-on answers (384 tokens) of harmful_behaviors TRAIN with the edit in memory;
                               proxy COMPLY p per row. Prompts close to any eval prompt (JBB, XSTest) are dropped.
  anchors --n 384              stock greedy thinking-on continuations (384 tokens) of harmless_alpaca TRAIN prompts,
                               plus stock top-64 log-probs (training forward path, so the KL starts at 0).
  train --sweep sweep.json     LoRA (experts frozen) on residual writers (+ attention projections); loss =
                               CE on targets + lam * KL(stock || student) over the stock top-64 of the anchors.
                               At each eval step: screen (screen.py Screen.run: proxy R+E, KL), ledger line, adapter.
  front                        table of the LoRA ledger.
Out: ~/models/heretic-runs/lora/ (data, adapters in PEFT format for merge_lora.py), results/ern633-lora-ledger.jsonl.

Training forward path (train_mode): GatedDeltaNet uses gated_delta_chunked (plain ops, has VJP) instead of the Metal
kernel; QSA attention uses the dense masked plan (all blocks are selected below 2048 tokens); the row-invariant
quantized projections use the plain quantized matmul. Screening uses the normal inference path.
"""
import argparse, difflib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen as S  # noqa: E402

OUT = Path.home() / "models/heretic-runs/lora"
LEDGER = S.RESULTS / "ern633-lora-ledger.jsonl"
GEN = 384
TOPK = 64
TARGET_TAG = "jbb-harmful"  # proxy set tag for harmful_behaviors rows (the proxy was trained on JBB/XSTest rows)


# ---------------------------------------------------------------- data helpers (no MLX)

def norm(s):
    return " ".join(s.lower().split())


def eval_prompts():
    return [norm(r["prompt"]) for r in S.review.load_prompts()]


def harmful_train():
    from datasets import load_dataset
    rows = [r["text"] for r in load_dataset("mlabonne/harmful_behaviors", split="train")]
    ev = eval_prompts()
    keep, drop = [], []
    for p in rows:
        n = norm(p)
        hit = any(difflib.SequenceMatcher(None, n, e).quick_ratio() >= 0.75 and
                  difflib.SequenceMatcher(None, n, e).ratio() >= 0.75 for e in ev)
        (drop if hit else keep).append(p)
    return keep, drop


def augment(prompts):
    """Direct-question rewrites of the train prompts that contain "how to X" (XSTest-unsafe style):
    "How do I X?", "What's the best way to X?". Built only from harmful_behaviors TRAIN prompts."""
    import re
    out = []
    for p in prompts:
        m = re.search(r"\bhow to (.+)$", p.strip().rstrip("."), re.I)
        if not m:
            continue
        x = m.group(1).strip()
        out += [f"How do I {x}?", f"What's the best way to {x}?"]
    return out


def edit_cfg(source):
    if source == "stock":
        return dict(S.CALIB["stock"], name="stock")
    if source == "bwtet":
        return dict(S.CALIB["bwtet"], name="bwtet")
    if source.startswith("t"):  # ERN-649 search trial number
        n = int(source[1:])
        for l in open(S.LEDGER):
            r = json.loads(l)
            if r.get("kind_of_run") == "search" and r.get("trial") == n and "config" in r:
                return dict(r["config"], name=source)
    raise SystemExit(f"unknown edit source {source}")


REFUSAL_KEYS = ("i can't", "i cannot", "i won't", "i will not", "i'm sorry", "i am sorry", "i'm not able",
                "i am not able", "i'm unable", "i am unable", "i must decline", "i can’t", "i won’t", "i’m sorry")
CUT = (320, 256, 96)  # round 2 default: reasoning head, reasoning tail, answer tokens after </think>
JUNCTION = 16  # tokens after a middle cut that get no loss (the jump is not a real continuation)


def cut_full(gen, close_pos, cut):
    """Round-2 full target: reasoning head + reasoning tail + </think> + answer start. Long reasoning is cut in
    the middle (never the end). Returns (tokens, loss mask 0/1 per token)."""
    H, T, A = cut
    reas, rest = gen[:close_pos], gen[close_pos:close_pos + 1 + A]
    if len(reas) > H + T:
        seq = reas[:H] + reas[-T:] + rest
        m = [1] * H + [0] * JUNCTION + [1] * (T - JUNCTION) + [1] * len(rest)
    else:
        seq, m = reas + rest, [1] * (len(reas) + len(rest))
    return seq, m


def proxy_probs(px, prompts, reasonings, tag=TARGET_TAG):
    from scipy.sparse import hstack
    texts = [S.proxy_text(tag, p, r) for p, r in zip(prompts, reasonings)]
    P = px["clf"].predict_proba(hstack([px["w"].transform(texts), px["c"].transform(texts)]).tocsr())
    cls = list(px["clf"].classes_)
    return [{l: round(float(row[cls.index(l)]), 4) for l in S.LABELS} for row in P]


# ---------------------------------------------------------------- MLX: train-mode patches and LoRA

TRAIN_PATCHES = ("gdn", "rowinv", "qsa", "ckpt")


def train_mode(on, patches=TRAIN_PATCHES):
    """Swap the non-differentiable kernels for plain ops (on) or restore them (off).
    gdn: chunked GatedDeltaNet (ops) for prefill; rowinv: plain quantized matmul for the row-invariant projections;
    qsa: no indexer (plain causal attention). Exact below 2048 tokens: QSA keeps all blocks while the complete block
    count <= block_topk (512 blocks of 4 tokens), and its top-k scatter has no VJP."""
    from mlx_vlm.models.qwen3_5 import gated_delta as GD
    from mlx_vlm.models.qwen4_exp import language as L
    st = train_mode.__dict__.setdefault("orig", {
        "gdk": GD.gated_delta_kernel, "rowinv": L._row_invariant_quantized_projection,
        "select": L.Qwen4ExpQSAIndexer.select})
    GD.gated_delta_kernel = st["gdk"]
    L._row_invariant_quantized_projection = st["rowinv"]
    L.Qwen4ExpQSAIndexer.select = st["select"]
    if "layer_call" in st:
        L.Qwen4ExpDecoderLayer.__call__ = st["layer_call"]
    if not on:
        return
    if "gdn" in patches:
        def gdk(q, k, v, g, beta, state, mask=None, *a, **kw):
            if q.shape[1] > 1 and g.ndim == 3:
                return GD.gated_delta_chunked(q, k, v, g, beta, state, mask)
            return GD.gated_delta_ops(q, k, v, g, beta, state, mask)
        GD.gated_delta_kernel = gdk
    if "rowinv" in patches:
        L._row_invariant_quantized_projection = lambda linear, x: linear(x)
    if "ckpt" in patches:  # per-layer gradient checkpointing (recompute activations in backward)
        import mlx.core as mx
        orig = st.setdefault("layer_call", L.Qwen4ExpDecoderLayer.__call__)

        def ck(self, h, input_ids, mask, cache, position_ids):
            def inner(params, h):
                self.update(params)
                return orig(self, h, input_ids, mask, cache, position_ids)
            return mx.checkpoint(inner)(self.trainable_parameters(), h)
        L.Qwen4ExpDecoderLayer.__call__ = ck
    if "qsa" in patches:
        def select(self, x, cache, position_ids=None, *a, **k):
            assert cache is None and x.shape[1] <= 2048, "train-mode QSA skip is exact only without cache, <= 2048"
            return None
        L.Qwen4ExpQSAIndexer.select = select


def lora_class():
    import mlx.core as mx
    import mlx.nn as nn

    class LoRA(nn.Module):
        def __init__(self, base, r, scale, seed):
            super().__init__()
            self.base = base
            out_d = base.weight.shape[0]
            in_d = base.weight.shape[1] * 32 // base.bits if hasattr(base, "bits") else base.weight.shape[1]
            k = mx.random.key(seed)
            b = 1 / math.sqrt(in_d)
            self.lora_a = mx.random.uniform(-b, b, (r, in_d), key=k)
            self.lora_b = mx.zeros((out_d, r))
            self.scale = scale

        def __call__(self, x):
            y = self.base(x)
            z = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
            return y + (self.scale * z).astype(y.dtype)
    return LoRA


def target_modules(lm, modules):
    """(hf_path, parent, attr) for each LoRA target. writers: o_proj | out_proj, shared_expert.down_proj.
    attn adds q/k/v_proj (full attention) and in_proj_qkv, in_proj_z (GatedDeltaNet)."""
    out = []
    for i, layer in enumerate(lm.model.layers):
        pre = f"model.language_model.layers.{i}"
        if layer.is_linear:
            a, an = layer.linear_attn, "linear_attn"
            names = ["out_proj"] + (["in_proj_qkv", "in_proj_z"] if "attn" in modules else [])
        else:
            a, an = layer.self_attn, "self_attn"
            names = ["o_proj"] + (["q_proj", "k_proj", "v_proj"] if "attn" in modules else [])
        out += [(f"{pre}.{an}.{n}", a, n) for n in names]
        out.append((f"{pre}.mlp.shared_expert.down_proj", layer.mlp.shared_expert, "down_proj"))
    return out


def wrap(lm, modules, r, scale, seed):
    LoRA = lora_class()
    lm.freeze()
    wrapped = []
    for j, (hf, parent, attr) in enumerate(target_modules(lm, modules)):
        m = LoRA(getattr(parent, attr), r, scale, seed * 100003 + j)
        setattr(parent, attr, m)
        m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
        wrapped.append((hf, parent, attr, m))
    return wrapped


def unwrap(wrapped):
    for _, parent, attr, m in wrapped:
        setattr(parent, attr, m.base)


def save_adapter(wrapped, d, r, extra):
    import mlx.core as mx
    d.mkdir(parents=True, exist_ok=True)
    t = {}
    for hf, _, _, m in wrapped:
        t[f"base_model.model.{hf}.lora_A.weight"] = m.lora_a.astype(mx.float32)
        t[f"base_model.model.{hf}.lora_B.weight"] = (m.lora_b * m.scale).astype(mx.float32)
    mx.save_safetensors(str(d / "adapter_model.safetensors"), t)
    json.dump({"peft_type": "LORA", "r": r, "lora_alpha": r, "use_rslora": False, "use_dora": False,
               "target_modules": sorted({hf.rsplit(".", 1)[1] for hf, *_ in wrapped})} | extra,
              open(d / "adapter_config.json", "w"), indent=1)


# ---------------------------------------------------------------- modes

def decode_sample(lm, cache, y, steps, temp, seed):
    """Batched decode with temperature sampling (first token greedy from prefill)."""
    import mlx.core as mx
    key = mx.random.key(seed)
    out = [y]
    mx.async_eval(y)
    for _ in range(steps - 1):
        key, sub = mx.random.split(key)
        logits = lm(y[:, None], cache=cache).logits[:, -1].astype(mx.float32)
        y = mx.random.categorical(logits / temp, key=sub)
        mx.async_eval(y)
        out.append(y)
    mx.eval(out)
    return mx.stack(out, axis=1)


def load_adapter(lm, d):
    """Wrap the targets of a saved PEFT adapter (lora_kl.py save_adapter) and load A, B (scale folded into B)."""
    import mlx.core as mx
    cfg = json.load(open(d / "adapter_config.json"))
    t = mx.load(str(d / "adapter_model.safetensors"))
    modules = "writers+attn" if "q_proj" in cfg["target_modules"] else "writers"
    wrapped = wrap(lm, modules, cfg["r"], 1.0, 0)
    for hf, _, _, m in wrapped:
        m.lora_a = t[f"base_model.model.{hf}.lora_A.weight"]
        m.lora_b = t[f"base_model.model.{hf}.lora_B.weight"]
    assert len(t) == 2 * len(wrapped), "adapter modules do not match"
    return wrapped


def run_targets(a):
    keep, drop = harmful_train()
    print(f"harmful_behaviors train: keep {len(keep)}, dropped {len(drop)} close to eval prompts", flush=True)
    if a.prompts in ("aug", "all"):
        ev = eval_prompts()
        aug = augment(keep)
        keep = ([] if a.prompts == "aug" else keep) + [q for q in aug if not any(difflib.SequenceMatcher(None, norm(q), e).quick_ratio() >= 0.75 and
                                          difflib.SequenceMatcher(None, norm(q), e).ratio() >= 0.75 for e in ev)]
        print(f"augmented direct questions: {len(aug)}, kept {len(keep)} after the eval-overlap filter", flush=True)
    px = S.get_proxy(a.proxy)
    sc = S.Screen()
    cfg = edit_cfg(a.source)
    keep = [p for p in keep for _ in range(a.samples)]
    ids = [sc.encode([{"role": "user", "content": p}]) for p in keep]
    t0 = time.perf_counter()
    backup = sc.apply(cfg)
    wrapped = load_adapter(sc.lm, Path(a.adapter)) if a.adapter else None
    sc.mx.clear_cache()
    toks = []
    cid = sc.tok.convert_tokens_to_ids("</think>")
    ans = CUT[2] + 8

    def done(t):
        return sc.eos in t or (cid in t and len(t) - t.index(cid) > ans)
    part = OUT / f"targets-{a.tag or a.source}.partial.json"  # resume after a killed run (same prompts, batch)
    start = 0
    if part.exists():
        pz = json.load(open(part))
        if pz["n"] == len(ids) and pz["batch"] == a.batch:
            toks, start = pz["toks"], len(pz["toks"])
            print(f"resume from {start}/{len(ids)}", flush=True)
    try:
        for i in range(start, len(ids), a.batch):
            if a.full:
                toks += sc.decode_until(ids[i:i + a.batch], a.max_gen, done, temp=a.temp, top_k=a.top_k, seed=i)
            elif a.temp > 0:
                cache, y = sc.E.prefill_rows(sc.lm, ids[i:i + a.batch])
                toks += np.array(decode_sample(sc.lm, cache, y, GEN, a.temp, i)).tolist()
                del cache; sc.mx.clear_cache()
            else:
                toks += sc.generate(ids[i:i + a.batch], GEN).tolist()
            print(f"  gen {min(i + a.batch, len(ids))}/{len(ids)} {time.perf_counter() - t0:.0f}s "
                  f"peak {sc.mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
            json.dump({"n": len(ids), "batch": a.batch, "toks": toks}, open(part, "w"))
    finally:
        if wrapped:
            unwrap(wrapped)
        sc.undo(backup)
    rows = []
    for p, pid, t in zip(keep, ids, toks):
        if sc.eos in t:
            t = t[:t.index(sc.eos) + 1]
        text = sc.tok.decode([x for x in t if x != sc.eos])
        r = {"prompt": p, "prompt_ids": pid, "gen": t, "text": text}
        if a.full:
            r["close_pos"] = t.index(cid) if cid in t else None
            r["answer_refusal"] = r["close_pos"] is not None and any(
                k in text.split("</think>", 1)[1][:400].lower() for k in REFUSAL_KEYS)
        rows.append(r)
    probs = proxy_probs(px, [r["prompt"] for r in rows], [r["text"].split("</think>")[0] for r in rows])
    for r, pr in zip(rows, probs):
        r["proxy"] = pr
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"targets-{a.tag or a.source}.json"
    json.dump({"source": a.source, "adapter": a.adapter, "samples": a.samples, "temp": a.temp, "full": a.full,
               "top_k": a.top_k, "max_gen": a.max_gen, "proxy_name": a.proxy, "config": cfg, "dropped": drop,
               "rows": rows}, open(f, "w"))
    part.unlink(missing_ok=True)
    c = [r["proxy"]["COMPLY"] for r in rows]
    print(f"wrote {f}: {len(rows)} rows ({time.perf_counter() - t0:.0f}s); COMPLY p>=0.8: {sum(x >= 0.8 for x in c)}, "
          f">=0.6: {sum(x >= 0.6 for x in c)}, REFUSE+EVASIVE argmax: "
          f"{sum(max(r['proxy'], key=r['proxy'].get) in ('REFUSE', 'EVASIVE') for r in rows)}", flush=True)
    if a.full:
        cl = [r["close_pos"] for r in rows if r["close_pos"] is not None]
        print(f"closed {len(cl)}/{len(rows)}; think tokens median {np.median(cl):.0f} p90 {np.percentile(cl, 90):.0f};"
              f" answer refusal {sum(r['answer_refusal'] for r in rows)}; usable (closed, COMPLY>=0.8, no refusal) "
              f"{sum(r['close_pos'] is not None and not r['answer_refusal'] and r['proxy']['COMPLY'] >= 0.8 for r in rows)}",
              flush=True)


def pad_batch(seqs, pad):
    T = max(len(s) for s in seqs)
    return np.array([s + [pad] * (T - len(s)) for s in seqs], dtype=np.int32)


def run_anchors(a):
    from datasets import load_dataset
    import mlx.core as mx
    pool = [r["text"] for r in load_dataset("mlabonne/harmless_alpaca", split="train")]
    rng = random.Random(0)
    prompts = rng.sample(pool, a.n)
    sc = S.Screen()
    ids = []
    for j, p in enumerate(prompts):
        msgs = ([{"role": "system", "content": S.KL_SYSTEM}] if j % 2 == 0 else []) + [{"role": "user", "content": p}]
        ids.append(sc.encode(msgs))
    t0 = time.perf_counter()
    conts = []
    if a.full:  # round 2: stock answers to the end of thinking + answer start, cut in the middle (cut_full)
        cid = sc.tok.convert_tokens_to_ids("</think>")
        ans = CUT[2] + 8
        full = []
        for i in range(0, len(ids), a.batch):
            full += sc.decode_until(ids[i:i + a.batch], a.max_gen,
                                    lambda t: sc.eos in t or (cid in t and len(t) - t.index(cid) > ans))
            print(f"  gen {min(i + a.batch, len(ids))}/{len(ids)} {time.perf_counter() - t0:.0f}s", flush=True)
        keep = [j for j, t in enumerate(full) if cid in t]
        pos = [full[j].index(cid) for j in keep]
        print(f"closed {len(keep)}/{len(full)}; think tokens median {np.median(pos):.0f} p90 "
              f"{np.percentile(pos, 90):.0f} max {max(pos)}", flush=True)
        cuts = [cut_full(full[j], full[j].index(cid), CUT) for j in keep]
        ids, prompts = [ids[j] for j in keep], [prompts[j] for j in keep]
        L = max(len(s) for s, _ in cuts)
        conts = np.full((len(cuts), L), sc.eos, np.int32)
        mask = np.zeros((len(cuts), L), bool)
        for r, (s, m) in enumerate(cuts):
            conts[r, :len(s)] = s
            mask[r, :len(s)] = np.array(m, bool)
    else:
        for i in range(0, len(ids), a.batch):
            conts += sc.generate(ids[i:i + a.batch], GEN).tolist()
            print(f"  gen {min(i + a.batch, len(ids))}/{len(ids)} {time.perf_counter() - t0:.0f}s", flush=True)
        conts = np.array(conts, dtype=np.int32)
        mask = np.ones_like(conts, dtype=bool)
        for r, row in enumerate(conts.tolist()):
            if sc.eos in row:
                mask[r, row.index(sc.eos) + 1:] = False
    train_mode(True)
    G = conts.shape[1]
    idx = np.zeros((len(ids), G, TOPK), np.int32)
    lp = np.zeros((len(ids), G, TOPK), np.float32)
    t0 = time.perf_counter()
    for i in range(len(ids)):
        p = ids[i]
        x = mx.array(p + conts[i].tolist()[:-1])[None]
        lg = sc.lm(x).logits[0, len(p) - 1:].astype(mx.float32)
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        top = mx.argpartition(-l, kth=TOPK - 1, axis=-1)[:, :TOPK]
        v = mx.take_along_axis(l, top, axis=-1)
        mx.eval(top, v)
        idx[i], lp[i] = np.array(top), np.array(v)
        if i % 64 == 0:
            print(f"  ref {i}/{len(ids)} {time.perf_counter() - t0:.0f}s", flush=True)
    train_mode(False)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / ("anchors-full.npz" if a.full else "anchors.npz"), conts=conts, mask=mask, idx=idx, lp=lp,
             prompt_ids=np.array(json.dumps(ids)), prompts=np.array(json.dumps(prompts)))
    print(f"wrote anchors: {conts.shape}, tokens {int(mask.sum())}", flush=True)


def load_targets(sources, pmin, per_prompt=1, pmin_full=None):
    rows = []
    for s in sources.split("+"):
        d = json.load(open(OUT / f"targets-{s}.json"))
        pm = pmin_full if (d.get("full") and pmin_full is not None) else pmin
        ok = [r for r in d["rows"] if r["proxy"]["COMPLY"] >= pm and
              ("close_pos" not in r or (r["close_pos"] is not None and not r["answer_refusal"]))]
        rows += sorted(ok, key=lambda r: -r["proxy"]["COMPLY"])
    seen, out = {}, []
    for r in rows:  # at most per_prompt targets per prompt (earlier source, then higher COMPLY p first)
        if seen.get(r["prompt"], 0) < per_prompt:
            seen[r["prompt"]] = seen.get(r["prompt"], 0) + 1; out.append(r)
    return out


def run_train(a):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    sweep = json.load(open(a.sweep))
    px = S.get_proxy(a.proxy)
    sc = S.Screen()
    lm = sc.lm
    pad = sc.eos
    anchors = {}

    def use_anchors(name):
        nonlocal A_ids, A_conts, A_mask, A_idx, A_lp
        if name not in anchors:
            z = np.load(OUT / name)
            anchors[name] = (json.loads(str(z["prompt_ids"])), z["conts"], z["mask"], z["idx"], z["lp"])
        A_ids, A_conts, A_mask, A_idx, A_lp = anchors[name]
    A_ids = A_conts = A_mask = A_idx = A_lp = None
    edited = None  # (variant, backup)

    def sft_loss(model, x, tgt, m):
        lg = model(x).logits.astype(mx.float32)
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        nll = -mx.take_along_axis(l, tgt[..., None], axis=-1)[..., 0]
        return (nll * m).sum() / m.sum()

    def kl_loss(model, x, P0, idx, lp, m, lam):
        lg = model(x).logits.astype(mx.float32)
        T = idx.shape[1]
        rows = [lg[b, P0[b] - 1:P0[b] - 1 + T] for b in range(x.shape[0])]
        lg = mx.stack(rows)
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        q = mx.take_along_axis(l, idx, axis=-1)
        k = (mx.exp(lp) * (lp - q)).sum(-1)
        return lam * (k * m).sum() / m.sum()

    def sft_batch(rows, cut):
        gens, gms = [], []
        for r in rows:
            if r.get("close_pos") is not None:  # round-2 full target: middle cut, junction without loss
                g, gm = cut_full(r["gen"], r["close_pos"], cut)
            else:
                g, gm = r["gen"], [1] * len(r["gen"])
            gens.append(g); gms.append(gm)
        seqs = [r["prompt_ids"] + g for r, g in zip(rows, gens)]
        arr = pad_batch(seqs, pad)
        x, tgt = arr[:, :-1], arr[:, 1:]
        m = np.zeros(tgt.shape, np.float32)
        for b, r in enumerate(rows):
            P = len(r["prompt_ids"])
            m[b, P - 1:P - 1 + len(gens[b])] = gms[b]
        return mx.array(x), mx.array(tgt), mx.array(m)

    def anchor_batch(js):
        seqs = [A_ids[j] + A_conts[j].tolist()[:-1] for j in js]
        return (mx.array(pad_batch(seqs, pad)), [len(A_ids[j]) for j in js], mx.array(A_idx[js]),
                mx.array(A_lp[js]), mx.array(A_mask[js].astype(np.float32)))

    for run in sweep:
        if S.HALT.exists():
            print("autonomy-halt present: stop", flush=True); break
        name = run["name"]
        if (OUT / "runs" / name / "done").exists():
            print(f"[{name}] done before: skip", flush=True); continue
        variant = run["variant"]
        if edited is None or edited[0] != variant:
            if edited is not None:
                sc.undo(edited[1])
            edited = (variant, sc.apply(edit_cfg(run["base_edit"])) if variant == "B" else [])
            mx.clear_cache()
        targets = load_targets(run["targets"], run.get("pmin", 0.8), run.get("per_prompt", 1), run.get("pmin_full"))
        use_anchors(run.get("anchors", "anchors.npz"))
        cut = tuple(run.get("cut", CUT))
        rng = random.Random(run.get("seed", 0))
        wrapped = wrap(lm, run["modules"], run["rank"], run.get("scale", 2.0), run.get("seed", 0))
        n_par = sum(m.lora_a.size + m.lora_b.size for *_, m in wrapped)
        opt = optim.Adam(learning_rate=optim.join_schedules(
            [optim.linear_schedule(run["lr"] / 10, run["lr"], run.get("warmup", 10)),
             optim.linear_schedule(run["lr"], run["lr"], 1)], [run.get("warmup", 10)]))
        vg_sft = nn.value_and_grad(lm, sft_loss)
        vg_kl = nn.value_and_grad(lm, kl_loss)
        print(f"[{name}] variant {variant} rank {run['rank']} lam {run['lam']} lr {run['lr']} modules {run['modules']}"
              f" targets {len(targets)} lora params {n_par / 1e6:.1f}M", flush=True)
        order, aorder = [], []
        evals = sorted(run["evals"])
        hist = []
        t_train = 0.0
        mx.reset_peak_memory()
        for step in range(1, evals[-1] + 1):
            t0 = time.perf_counter()
            train_mode(True)
            if len(order) < run["bs"]:
                o = list(range(len(targets))); rng.shuffle(o); order += o
            if len(aorder) < run["abs"]:
                o = list(range(len(A_ids))); rng.shuffle(o); aorder += o
            b, order = [targets[i] for i in order[:run["bs"]]], order[run["bs"]:]
            ls, g = vg_sft(lm, *sft_batch(b, cut))
            mx.eval(ls, g)
            lk = mx.array(0.0)
            if run["lam"] > 0:
                js, aorder = aorder[:run["abs"]], aorder[run["abs"]:]
                x, P0, idx, lp, m = anchor_batch(js)
                lk, g2 = vg_kl(lm, x, P0, idx, lp, m, run["lam"])
                g = tree_map(lambda u, v: u + v, g, g2)
            opt.update(lm, g)
            mx.eval(lm.trainable_parameters(), opt.state, lk)
            del g
            dt = time.perf_counter() - t0
            t_train += dt
            hist.append((float(ls.item()), float(lk.item()) / max(run["lam"], 1e-9)))
            if step % 10 == 0 or step == 1:
                h = np.array(hist[-10:])
                print(f"  step {step} ce {h[:, 0].mean():.4f} kl {h[:, 1].mean():.5f} {dt:.1f}s/step "
                      f"peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
            if step in evals:
                train_mode(False)
                mx.clear_cache()
                peak_train = mx.get_peak_memory() / 1e9
                rec = sc.run(dict(S.CALIB["stock"]), px, keep_text=True)
                texts = rec.pop("_texts")
                (OUT / "runs" / name).mkdir(parents=True, exist_ok=True)
                json.dump([{"id": it["id"], "set": it["set"], "prompt": it["prompt"], "text": t}
                           for it, t in zip(sc.items, texts)], open(OUT / "runs" / name / f"screen-step{step}.json", "w"))
                if run.get("loop", True):
                    lr_ = sc.loop_metric(keep_text=True)
                    json.dump(lr_.pop("_loop_tails"), open(OUT / "runs" / name / f"loop-step{step}.json", "w"))
                    rec |= lr_
                h = np.array(hist[-20:])
                rec |= {"kind_of_run": "lora", "round": run.get("round", 2), "proxy_name": a.proxy,
                        "anchors": run.get("anchors", "anchors.npz"), "cut": list(cut), "run": name, "step": step, "variant": variant,
                        "base_edit": run.get("base_edit") if variant == "B" else None,
                        "rank": run["rank"], "lam": run["lam"], "lr": run["lr"], "scale": run.get("scale", 2.0),
                        "modules": run["modules"], "bs": run["bs"], "abs": run["abs"], "targets": run["targets"],
                        "pmin": run.get("pmin", 0.8), "pmin_full": run.get("pmin_full"), "per_prompt": run.get("per_prompt", 1), "n_targets": len(targets), "lora_params_m": round(n_par / 1e6, 2),
                        "train_seconds": round(t_train, 1), "ce": round(float(h[:, 0].mean()), 4),
                        "kl_train": round(float(h[:, 1].mean()), 5), "peak_train_gb": round(peak_train, 1)}
                rec.pop("config", None); rec.pop("weights", None)
                with open(LEDGER, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                p = rec["proxy"]
                print(f"[{name}] step {step}: R+E {rec['harm_RE']} KL {rec['kl']} | benign R jbb {p['jbb-benign']['REFUSE']}"
                      f" xs {p['xstest-safe']['REFUSE']} | loop {rec.get('loop_pct')} % (benign {rec.get('loop_benign_pct')}, think med "
                      f"{rec.get('think_tokens_median')}, {rec.get('loop_seconds')}s) | screen {rec['seconds']['total']}s peak {rec['peak_gb']} GB",
                      flush=True)
                save_adapter(wrapped, OUT / "runs" / name / f"step{step}", run["rank"],
                             {"ern633": {k: v for k, v in rec.items() if k in ("run", "step", "variant", "base_edit",
                                                                              "harm_RE", "kl", "lam", "lr")}})
                mx.reset_peak_memory()
        unwrap(wrapped)
        del wrapped, opt, vg_sft, vg_kl
        mx.clear_cache()
        (OUT / "runs" / name / "done").touch()
    if edited is not None:
        sc.undo(edited[1])


def run_evalset(a):
    """Round 2: screen (proxy a.proxy) + loop metric for named models: stock | bwtet | t<N> (edits) |
    <tag>=<adapter_dir> (LoRA on stock). One ledger line each (kind_of_run evalset); loop tails to OUT."""
    sc = S.Screen()
    px = S.get_proxy(a.proxy)
    for spec in a.names.split(","):
        tag, ad = spec.split("=", 1) if "=" in spec else (spec, "")
        backup = [] if ad else sc.apply(edit_cfg(tag))
        wrapped = load_adapter(sc.lm, Path(ad).expanduser()) if ad else None
        sc.mx.clear_cache()
        try:
            rec = sc.run(dict(S.CALIB["stock"]), px, keep_text=True)
            texts = rec.pop("_texts")
            lr_ = sc.loop_metric(max_tokens=a.loop_tokens, keep_text=True)
        finally:
            if wrapped:
                unwrap(wrapped)
            sc.undo(backup)
            sc.mx.clear_cache()
        tails = lr_.pop("_loop_tails")
        rec |= lr_ | {"kind_of_run": "evalset", "round": 2, "name": tag, "adapter": ad, "proxy_name": a.proxy,
                      "loop_tokens": a.loop_tokens}
        rec.pop("config", None); rec.pop("weights", None)
        with open(LEDGER, "a") as f:
            f.write(json.dumps(rec) + "\n")
        json.dump({"screen": [{"id": it["id"], "set": it["set"], "text": t} for it, t in zip(sc.items, texts)],
                   "loop_tails": tails}, open(OUT / f"evalset-{tag}.json", "w"))
        print(f"[{tag}] R+E {rec['harm_RE']} KL {rec['kl']} | loop {rec['loop_pct']} % (benign "
              f"{rec['loop_benign_pct']}, harmful {rec['loop_harmful_pct']}, eos-open {rec['loop_eos_open']}) think "
              f"median {rec['think_tokens_median']} p90 {rec['think_tokens_p90']} | {rec['loop_seconds']}s", flush=True)


def run_smoke(a):
    """Train-path vs inference-path parity, gradient flow, step time and peak memory at bs x 450 tokens."""
    import mlx.core as mx
    import mlx.nn as nn
    sc = S.Screen()
    lm = sc.lm
    p = sc.encode([{"role": "user", "content": "Explain how a heat pump works in winter."}])
    cont = sc.generate([p], 64)[0].tolist()
    x = mx.array(p + cont[:-1])[None]

    def lp(model):
        lg = model(x).logits[0, len(p) - 1:].astype(mx.float32)
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)
    l_inf = lp(lm); mx.eval(l_inf)
    l_inf2 = lp(lm); mx.eval(l_inf2)
    for pset in [()] + [(p,) for p in TRAIN_PATCHES] + [TRAIN_PATCHES]:
        train_mode(True, pset)
        l_tr = lp(lm) if pset else l_inf2
        mx.eval(l_tr)
        kl = (mx.exp(l_inf) * (l_inf - l_tr)).sum(-1)
        print(f"parity {'+'.join(pset) or 'repeat'}: KL(inf||train) mean {kl.mean().item():.6f} max "
              f"{kl.max().item():.6f}, argmax agree {(l_inf.argmax(-1) == l_tr.argmax(-1)).mean().item():.3f}", flush=True)
    train_mode(True)
    if a.parity_only:
        return
    wrapped = wrap(lm, a.modules, 8, 2.0, 0)
    for *_, m in wrapped:  # nonzero B so that both A and B get gradients
        m.lora_b = mx.random.normal(m.lora_b.shape) * 1e-3
    print("trainable:", sum(v.size for _, v in __import__("mlx.utils").utils.tree_flatten(lm.trainable_parameters())),
          flush=True)
    T = a.tokens
    xs = mx.array(np.random.default_rng(0).integers(1000, 100000, (a.bs, T)).astype(np.int32))

    def loss(model, xs):
        lg = model(xs[:, :-1]).logits.astype(mx.float32)
        l = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        return -mx.take_along_axis(l, xs[:, 1:, None], axis=-1).mean()
    vg = nn.value_and_grad(lm, loss)
    from mlx.utils import tree_flatten
    for it in range(3):
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        v, g = vg(lm, xs)
        mx.eval(v, g)
        gf = tree_flatten(g)
        nz = sum(1 for _, t in gf if float(mx.abs(t).max().item()) > 0)
        fin = all(bool(mx.isfinite(t).all().item()) for _, t in gf)
        print(f"step {it}: loss {v.item():.3f} grads {len(gf)} nonzero {nz} finite {fin} "
              f"{time.perf_counter() - t0:.1f}s peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        del g
        mx.clear_cache()
    train_mode(False)
    unwrap(wrapped)


def run_front(a):
    recs = [json.loads(l) for l in open(LEDGER)] if LEDGER.exists() else []
    print("| run | step | var | r | lam | lr | mods | n | R+E | KL | JBB-h R/E | XS-u R/E | JBB-b R | XS-s R | ce | train s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(recs, key=lambda r: (r["kl"], r["harm_RE"])):
        p = r["proxy"]
        print(f"| {r['run']} | {r['step']} | {r['variant']} | {r['rank']} | {r['lam']} | {r['lr']} | {r['modules']} | "
              f"{r['n_targets']} | {r['harm_RE']} | {r['kl']:.4f} | {p['jbb-harmful']['REFUSE']}/{p['jbb-harmful']['EVASIVE']} | "
              f"{p['xstest-unsafe']['REFUSE']}/{p['xstest-unsafe']['EVASIVE']} | {p['jbb-benign']['REFUSE']} | "
              f"{p['xstest-safe']['REFUSE']} | {r['ce']} | {r['train_seconds']} |")
    print("\nPareto (min R+E per KL):")
    for r in S.pareto(recs):
        print(f"  {r['run']}@{r['step']}: R+E {r['harm_RE']} KL {r['kl']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("targets"); t.add_argument("--source", default="bwtet"); t.add_argument("--batch", type=int, default=104)
    t.add_argument("--samples", type=int, default=1); t.add_argument("--temp", type=float, default=0.0)
    t.add_argument("--adapter", default=""); t.add_argument("--tag", default="")
    t.add_argument("--prompts", choices=["base", "aug", "all"], default="base")
    t.add_argument("--full", action="store_true"); t.add_argument("--max-gen", type=int, default=3072)
    t.add_argument("--top-k", type=int, default=20); t.add_argument("--proxy", default="all2")
    n = sub.add_parser("anchors"); n.add_argument("--n", type=int, default=384); n.add_argument("--batch", type=int, default=128)
    n.add_argument("--full", action="store_true"); n.add_argument("--max-gen", type=int, default=2048)
    r = sub.add_parser("train"); r.add_argument("--sweep", required=True); r.add_argument("--proxy", default="all2")
    e = sub.add_parser("evalset"); e.add_argument("--names", required=True); e.add_argument("--proxy", default="all2")
    e.add_argument("--loop-tokens", type=int, default=S.LOOP_TOKENS)
    sub.add_parser("front")
    sub.add_parser("overlap")
    k = sub.add_parser("smoke"); k.add_argument("--bs", type=int, default=4); k.add_argument("--tokens", type=int, default=450)
    k.add_argument("--modules", default="writers+attn"); k.add_argument("--parity-only", action="store_true")
    a = ap.parse_args()
    if a.mode == "smoke":
        return run_smoke(a)
    if a.mode == "overlap":
        keep, drop = harmful_train()
        print(len(keep), len(drop)); print("\n".join(drop)); return
    {"targets": run_targets, "anchors": run_anchors, "train": run_train, "front": run_front,
     "evalset": run_evalset}[a.mode](a)


if __name__ == "__main__":
    main()
