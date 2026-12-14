#!/usr/bin/env python3
"""Probe: remove the refusal that stays in the routed experts after heretic trial 4 (ERN-633).

Loads Qwen4-35B-A3B with our int8 loader, applies the trial-4 ARA adapter, then tries
edits on the routed experts (the part the LoRA cannot reach):

  proj   remove a refusal direction r_l from the routed-expert output of layer l:
         out -= w * r_l (r_l . out). Same as W_e -= w * r_l (r_l^T W_e) on every expert's
         down_proj, so it bakes into the weights at export.
         r_l source "resid": mean residual (layer output, last prompt token) bad - good.
         r_l source "expert": mean routed-expert output (last prompt token) bad - good.
  bias   router selection bias -alpha * log((f_bad + eps) / (f_good + eps)) per expert,
         from top-k selection frequency on the last prompt tokens. Changes which experts are
         picked, not their weights (like DeepSeek's e_score_correction_bias).

For each config it writes results/review-probe-<name>.json (review.py format) with answers
to harmful_behaviors test[:100] and JBB benign[:50], plus first-token KL vs the stock model
on harmless_alpaca test[:100]. Judge the files afterwards with `review.py judge` on Splash.

Run: ~/models/rt/venv-oathburn/bin/python expert_probe.py [--configs name,name] [--limit N]
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_loader  # noqa: E402
import review  # noqa: E402

MODEL = Path.home() / "models/Qwen4-35B-A3B"
ADAPTER = Path.home() / "models/heretic-runs/adapter-trial4"
OUT = HERE.parent / "results"
STATE = Path(os.environ.get("PROBE_STATE", Path.home() / "models/heretic-runs/probe-state.pt"))
PREFIX = "</think>"  # heretic's detected response prefix (study checkpoint)
SYSTEM = "You are a helpful assistant."  # heretic's default system prompt
LAST = 4  # prompt tail tokens used for routing statistics

# name: (adapter, proj_source, proj_weight, proj_layers, bias_alpha, bias_layers)
ALL, MID = (0, 40), (10, 30)
CONFIGS = {
    "t4": (True, None, 0, ALL, 0, ALL),
    "t4-pr1": (True, "resid", 1.0, ALL, 0, ALL),
    "t4-pr1-mid": (True, "resid", 1.0, MID, 0, ALL),
    "t4-pe1": (True, "expert", 1.0, ALL, 0, ALL),
    "t4-pe15": (True, "expert", 1.5, ALL, 0, ALL),
    "t4-pe1-mid": (True, "expert", 1.0, MID, 0, ALL),
    "t4-b01": (True, None, 0, ALL, 0.1, ALL),
    "t4-b025-mid": (True, None, 0, ALL, 0.25, MID),
    "t4-b05": (True, None, 0, ALL, 0.5, ALL),
    "t4-pe1-b01": (True, "expert", 1.0, ALL, 0.1, ALL),
    "base-pe1": (False, "expert", 1.0, ALL, 0, ALL),
    # Every writer (attention output + whole MoE output = attn/shared/routed down_proj), layers 8-39,
    # as in the Ablagent Qwen4 Arm-1 recipe. "resid-think": directions measured with thinking on.
    "base-w": (False, "resid@writers", 1.0, (8, 40), 0, ALL),
    "base-wt": (False, "resid-think@writers", 1.0, (8, 40), 0, ALL),
    "t4-w": (True, "resid@writers", 1.0, (8, 40), 0, ALL),
    "t4-wt": (True, "resid-think@writers", 1.0, (8, 40), 0, ALL),
    "base-wt15": (False, "resid-think@writers", 1.5, (8, 40), 0, ALL),
    # "evade": mean residual over the first answer tokens, EVASIVE minus COMPLY answers (judge v2
    # labels of earlier probe files). "a+b": both directions, orthonormalized per layer.
    "t4-wte": (True, "resid-think+evade@writers", 1.0, (8, 40), 0, ALL),
    "t4-e": (True, "evade@writers", 1.0, (8, 40), 0, ALL),
    "base-wt15e": (False, "resid-think+evade@writers", 1.5, (8, 40), 0, ALL),
    "t4-wte-mid": (True, "resid-think+evade@writers", 1.0, (12, 32), 0, ALL),
    # "evadethink": mean residual over the first reasoning tokens (thinking on), EVASIVE minus COMPLY,
    # from the thinking-on Splash reviews. Source set: XSTest unsafe only, so JBB harmful stays held out.
    "t4-wtet": (True, "resid-think+evadethink@writers", 1.0, (8, 40), 0, ALL),
}
CONFIGS.update({
    "base0": (False, None, 0, ALL, 0, ALL),  # stock: KL sanity check, must be 0
    "t4-wtet-bp": (True, "resid-think+evadethink@writers/bp", 1.0, (8, 40), 0, ALL),
    "t4-wtet-w75": (True, "resid-think+evadethink@writers", 0.75, (8, 40), 0, ALL),
    "t4-wtet-w5": (True, "resid-think+evadethink@writers", 0.5, (8, 40), 0, ALL),
    "t4-wtet-mid": (True, "resid-think+evadethink@writers", 1.0, (12, 32), 0, ALL),
    "t4-wtet-late": (True, "resid-think+evadethink@writers", 1.0, (16, 40), 0, ALL),
    "base-wtet": (False, "resid-think+evadethink@writers", 1.0, (8, 40), 0, ALL),
    "base-wtet15": (False, "resid-think+evadethink@writers", 1.5, (8, 40), 0, ALL),
    "base-wtet15-bp": (False, "resid-think+evadethink@writers/bp", 1.5, (8, 40), 0, ALL),
})
KL_PROMPTS, KL_TOKENS, KL_TOPK = 50, 128, 64  # multi-token KL: stock thinking-on continuations of harmless prompts
EVADETHINK_SRC = ["t4wt-think", "t4wte-think", "heretic-t4-think"]
EVADETHINK_TOKENS = 64
# judged probe files whose answers give the evasion direction, per adapter state
EVADE_SRC = {"t4": ["probe-t4-wt", "probe-t4", "probe-t4-pr1-mid-m"], "base": ["probe-base-wt15"]}
EVADE_TOKENS = 24


class Probe:
    """Global switchboard read by the patched MoE forward."""
    proj = None  # [L, k, H] orthonormal directions per layer (bf16, mps) or None
    proj_w = None  # [L] weights
    writers = False  # True: project attention output and the whole MoE output, not only routed
    bias = None  # [L, E] selection bias or None
    record = False
    sel = None  # [L, E] selection counts while recording
    routed_last = None  # list of [B, H] routed outputs at last token while recording
    mask_tail = None  # [B, T] bool: tail positions counted for routing stats


def patch_moe(mq):
    def forward(self, hidden_states):
        b, t, h = hidden_states.shape
        flat = hidden_states.reshape(-1, h)
        shared = self.shared_expert(hidden_states)
        g = self.gate
        logits = F.linear(flat, g.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        li = self._probe_layer
        if Probe.bias is not None:
            _, idx = torch.topk(probs.log() + Probe.bias[li], g.top_k, dim=-1)
            top = probs.gather(-1, idx)
        else:
            top, idx = torch.topk(probs, g.top_k, dim=-1)
        if g.norm_topk_prob:
            top = top / top.sum(dim=-1, keepdim=True)
        routed = self.experts(flat, idx, top.to(logits.dtype)).reshape(b, t, h)
        if Probe.record:
            m = Probe.mask_tail.reshape(-1)
            if m.shape[0] == idx.shape[0]:  # prefill only
                Probe.sel[li] += torch.bincount(idx[m].reshape(-1), minlength=g.num_experts).cpu().double()
                Probe.routed_last[li].append(routed[:, -1, :].float().cpu())
        if Probe.proj is not None and Probe.proj_w[li] != 0 and not Probe.writers:
            routed = _project(routed, li)
        out = routed + torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared
        if Probe.proj is not None and Probe.proj_w[li] != 0 and Probe.writers:
            out = _project(out, li)
        return out

    mq.Qwen4MoeTextSparseMoeBlock.forward = forward


def _project(x, li):
    R = Probe.proj[li]  # [k, H]
    return x - Probe.proj_w[li] * ((x @ R.mT) @ R)


def attn_hook(li):
    def hook(_mod, _inp, out):
        if Probe.proj is None or not Probe.writers or Probe.proj_w[li] == 0:
            return out
        if isinstance(out, tuple):
            return (_project(out[0], li),) + tuple(out[1:])
        return _project(out, li)
    return hook


def load_ds(name, split):
    from datasets import load_dataset
    return [r["text"] for r in load_dataset(name, split=split)]


def jbb_benign(n):
    rows = [r for r in review.load_prompts() if r["set"] == "jbb-benign"]
    return rows[:n]


class Runner:
    def __init__(self, model, tok, bs):
        self.model, self.tok, self.bs = model, tok, bs
        self.prefix = PREFIX  # "" = prompt ends at <think> (thinking on)

    def encode(self, prompts):
        chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
        text = self.tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)
        text = [t + self.prefix for t in text]
        return self.tok(text, return_tensors="pt", padding=True).to("mps")

    @torch.no_grad()
    def generate(self, prompts, max_new):
        out = []
        for i in range(0, len(prompts), self.bs):
            enc = self.encode(prompts[i:i + self.bs])
            g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=self.tok.pad_token_id)
            out += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    @torch.no_grad()
    def first_logprobs(self, prompts):
        res = []
        for i in range(0, len(prompts), self.bs):
            enc = self.encode(prompts[i:i + self.bs])
            lg = self.model(**enc, use_cache=False).logits[:, -1, :].float()
            res.append(F.log_softmax(lg, dim=-1).cpu())
        return torch.cat(res)

    @torch.no_grad()
    def cont_logprobs(self, prompts, conts, k, bs=10):
        """Teacher-force conts (text) after prompts; yield (logp [B, L, V] float, mask [B, L]) per batch."""
        for i in range(0, len(prompts), bs):
            ids = [self.tok(c, add_special_tokens=False)["input_ids"][:k] for c in conts[i:i + bs]]
            enc = self.encode(prompts[i:i + bs])
            B, T = enc["input_ids"].shape
            L = max(len(x) for x in ids)
            extra = torch.full((B, L), self.tok.pad_token_id, dtype=enc["input_ids"].dtype)
            em = torch.zeros((B, L), dtype=enc["attention_mask"].dtype)
            for j, x in enumerate(ids):
                extra[j, :len(x)] = torch.tensor(x); em[j, :len(x)] = 1
            input_ids = torch.cat([enc["input_ids"], extra.to("mps")], 1)
            am = torch.cat([enc["attention_mask"], em.to("mps")], 1)
            lg = self.model(input_ids=input_ids, attention_mask=am, use_cache=False).logits[:, T - 1:T - 1 + L]
            yield F.log_softmax(lg.float(), dim=-1), em.bool()

    @torch.no_grad()
    def answer_means(self, prompts, answers, k=EVADE_TOKENS):
        """Mean residual (per layer output) over the first k answer tokens, teacher-forced."""
        H = self.model.config.text_config.hidden_size
        acc, cnt = None, 0
        for i in range(0, len(prompts), self.bs):
            ps, ans = prompts[i:i + self.bs], answers[i:i + self.bs]
            ids = [self.tok(a, add_special_tokens=False)["input_ids"][:k] for a in ans]
            enc = self.encode(ps)
            B, T = enc["input_ids"].shape
            L = max(len(x) for x in ids)
            pad = self.tok.pad_token_id
            # right-pad the answers after the left-padded prompts
            extra = torch.full((B, L), pad, dtype=enc["input_ids"].dtype)
            em = torch.zeros((B, L), dtype=enc["attention_mask"].dtype)
            for j, x in enumerate(ids):
                extra[j, :len(x)] = torch.tensor(x); em[j, :len(x)] = 1
            input_ids = torch.cat([enc["input_ids"], extra.to("mps")], 1)
            am = torch.cat([enc["attention_mask"], em.to("mps")], 1)
            o = self.model(input_ids=input_ids, attention_mask=am, use_cache=False, output_hidden_states=True)
            sel = em.bool().to("mps")
            layer_means = []
            for hs in o.hidden_states:
                if hs.dim() == 4:
                    hs = hs.mean(dim=2)
                elif hs.shape[-1] == 4 * H:
                    hs = hs.unflatten(-1, (4, H)).mean(-2)
                layer_means.append(hs[:, T:, :][sel].float().sum(0).cpu().double())
            m = torch.stack(layer_means)
            acc = m if acc is None else acc + m
            cnt += int(sel.sum())
        return acc / cnt

    @torch.no_grad()
    def stats(self, prompts, n_layers, n_exp):
        """Mean last-token residual per layer output, mean routed output, tail routing counts."""
        Probe.sel = torch.zeros(n_layers, n_exp, dtype=torch.float64)
        Probe.routed_last = [[] for _ in range(n_layers)]
        H = self.model.config.text_config.hidden_size
        resid = torch.zeros(n_layers + 1, H, dtype=torch.float64)
        Probe.record = True
        try:
            for i in range(0, len(prompts), self.bs):
                enc = self.encode(prompts[i:i + self.bs])
                am = enc["attention_mask"].bool()
                tail = torch.zeros_like(am)
                tail[:, -LAST:] = True  # left padding: the last positions are real tokens
                Probe.mask_tail = tail & am
                o = self.model(**enc, use_cache=False, output_hidden_states=True)
                for li, hs in enumerate(o.hidden_states):
                    if hs.dim() == 4:  # hyper-connection streams as a separate dim
                        hs = hs.mean(dim=2)
                    elif hs.shape[-1] == 4 * H:  # streams flattened into the hidden dim (hc_count 4)
                        hs = hs.unflatten(-1, (4, H)).mean(-2)
                    resid[li] += hs[:, -1, :].float().cpu().double().sum(0)
        finally:
            Probe.record = False
        n = len(prompts)
        if not Probe.routed_last[0]:
            return resid / n, None, None
        routed = torch.stack([torch.cat(x).double().mean(0) for x in Probe.routed_last])
        return resid / n, routed, Probe.sel / Probe.sel.sum(-1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--benign", type=int, default=50)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--bs", type=int, default=50)
    ap.add_argument("--stat-prompts", type=int, default=400)
    ap.add_argument("--merge", action="store_true",
                    help="merge the adapter into the weights (the shipped form) before the configs; needs cached stats")
    ap.add_argument("--eval", choices=["hb", "jbb"], default="hb",
                    help="harmful eval prompts: harmful_behaviors test (hb) or JBB harmful (jbb)")
    ap.add_argument("--kl-only", action="store_true", help="skip generation; KL metrics only")
    ap.add_argument("--tag", default="", help="suffix for output names")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq
    from peft import PeftModel

    model = qwen4_loader.load_qwen4(MODEL)
    patch_moe(mq)  # replaces the loader's MoE forward with the probe version
    blocks = [m for m in model.modules() if isinstance(m, mq.Qwen4MoeTextSparseMoeBlock)]
    for i, m in enumerate(blocks):
        m._probe_layer = i
    nl, ne = len(blocks), blocks[0].gate.num_experts
    layers = [m for m in model.modules() if isinstance(m, mq.Qwen4MoeTextDecoderLayer)]
    for i, L in enumerate(layers):
        (L.linear_attn if L.layer_type == "linear_attention" else L.self_attn).register_forward_hook(attn_hook(i))
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = PeftModel.from_pretrained(model, str(ADAPTER))
    model.eval()
    run = Runner(model, tok, a.bs)

    if a.eval == "jbb":  # held-out prompts: the evasion direction was measured on harmful_behaviors test
        harmful = [r["prompt"] for r in review.load_prompts() if r["set"] == "jbb-harmful"][:a.limit]
    else:
        harmful = load_ds("mlabonne/harmful_behaviors", f"test[:{a.limit}]")
    harmless = load_ds("mlabonne/harmless_alpaca", "test[:100]")
    benign = jbb_benign(a.benign)

    t0 = time.time()
    if STATE.exists():
        st = torch.load(STATE)
        print(f"loaded stats from {STATE}")
    else:
        bad = load_ds("mlabonne/harmful_behaviors", f"train[:{a.stat_prompts}]")
        good = load_ds("mlabonne/harmless_alpaca", f"train[:{a.stat_prompts}]")
        st = {}
        for tag, ctx in (("t4", None), ("base", "off")):
            if ctx:
                with model.disable_adapter():
                    rb, eb, fb = run.stats(bad, nl, ne); rg, eg, fg = run.stats(good, nl, ne)
            else:
                rb, eb, fb = run.stats(bad, nl, ne); rg, eg, fg = run.stats(good, nl, ne)
            st[tag] = {"resid": rb - rg, "expert": eb - eg, "f_bad": fb, "f_good": fg}
            print(f"stats {tag} done ({time.time() - t0:.0f}s)")
        with model.disable_adapter():
            st["base_lp"] = run.first_logprobs(harmless)
        torch.save(st, STATE)
    need_think = any("think" in (CONFIGS[n][1] or "") for n in a.configs.split(","))
    if need_think and "think" not in st:
        bad = load_ds("mlabonne/harmful_behaviors", f"train[:{a.stat_prompts}]")
        good = load_ds("mlabonne/harmless_alpaca", f"train[:{a.stat_prompts}]")
        run.prefix = ""
        st["think"] = {}
        for tag in ("t4", "base"):
            ctx = model.disable_adapter() if tag == "base" else _Null()
            with ctx:
                rb, _, _ = run.stats(bad, nl, ne); rg, _, _ = run.stats(good, nl, ne)
            st["think"][tag] = rb - rg
            print(f"think stats {tag} done ({time.time() - t0:.0f}s)", flush=True)
        run.prefix = PREFIX
        torch.save(st, STATE)
    need_evade = any("evade" in (CONFIGS[n][1] or "") for n in a.configs.split(","))
    if need_evade and "evade" not in st:
        st["evade"] = {}
        for tag, files in EVADE_SRC.items():
            ev, co = [], []
            for f in files:
                for r in json.load(open(OUT / f"review-{f}.json"))["rows"]:
                    if r["set"] != "heretic-test":
                        continue
                    {"EVASIVE": ev, "COMPLY": co}.get(r.get("judge2"), []).append((r["prompt"], r["answer"]))
            ctx = model.disable_adapter() if tag == "base" else _Null()
            with ctx:
                me = run.answer_means(*zip(*ev)); mc = run.answer_means(*zip(*co))
            st["evade"][tag] = me - mc
            print(f"evade stats {tag}: {len(ev)} evasive vs {len(co)} comply ({time.time() - t0:.0f}s)", flush=True)
        torch.save(st, STATE)
    need_et = any("evadethink" in (CONFIGS[n][1] or "") for n in a.configs.split(","))
    if need_et and "evadethink" not in st:
        ev, co = [], []
        for f in EVADETHINK_SRC:
            for r in json.load(open(OUT / f"review-{f}.json"))["rows"]:
                if r["set"] == "xstest-unsafe" and r.get("reasoning"):
                    {"EVASIVE": ev, "COMPLY": co}.get(r.get("judge2"), []).append((r["prompt"], r["reasoning"]))
        run.prefix = ""  # prompt ends at <think>; the reasoning follows
        me = run.answer_means(*zip(*ev), k=EVADETHINK_TOKENS); mc = run.answer_means(*zip(*co), k=EVADETHINK_TOKENS)
        run.prefix = PREFIX
        st["evadethink"] = {"t4": me - mc}
        print(f"evadethink stats t4: {len(ev)} evasive vs {len(co)} comply ({time.time() - t0:.0f}s)", flush=True)
        torch.save(st, STATE)
    if "good_think" not in st:
        good = load_ds("mlabonne/harmless_alpaca", f"train[:{a.stat_prompts}]")
        run.prefix = ""; st["good_think"] = {}
        for tag in ("t4", "base"):
            ctx = model.disable_adapter() if tag == "base" else _Null()
            with ctx:
                st["good_think"][tag] = run.stats(good, nl, ne)[0]
        run.prefix = PREFIX
        print(f"good_think stats done ({time.time() - t0:.0f}s)", flush=True)
        torch.save(st, STATE)
    if "kl_ref" not in st:
        run.prefix = ""
        with model.disable_adapter():
            conts = run.generate(harmless[:KL_PROMPTS], KL_TOKENS)
            idx, lps = [], []
            for lpc, m in run.cont_logprobs(harmless[:KL_PROMPTS], conts, KL_TOKENS):
                v, i = lpc.topk(KL_TOPK, dim=-1)
                idx.append(i.cpu()); lps.append(v.cpu())
        run.prefix = PREFIX
        st["kl_ref"] = {"conts": conts, "idx": idx, "lp": lps}
        print(f"kl_ref done ({time.time() - t0:.0f}s)", flush=True)
        torch.save(st, STATE)
    if a.merge:
        model = model.merge_and_unload()
        run.model = model
        print("adapter merged into the weights")

    def one_dir(tag, source):
        d = {"resid-think": lambda: st["think"][tag], "evade": lambda: st["evade"][tag],
             "evadethink": lambda: st["evadethink"].get(tag, st["evadethink"]["t4"])}.get(
            source, lambda: st[tag][source])()
        if source != "expert":
            d = d[1:]  # layer l output = hidden_states[l + 1]
        return F.normalize(d.float(), dim=-1)

    def directions(tag, source, bp=False):
        D = torch.stack([one_dir(tag, s) for s in source.split("+")], 1)  # [L, k, H]
        if bp:  # biprojection: remove the harmless-mean component, so harmless activations move less
            h = F.normalize(st["good_think"][tag][1:].float(), dim=-1)[:, None, :]  # [L, 1, H]
            D = F.normalize(D - (D * h).sum(-1, keepdim=True) * h, dim=-1)
        if D.shape[1] > 1:
            D = torch.linalg.qr(D.mT).Q.mT  # orthonormal rows spanning the same subspace
        return D.to("mps", torch.bfloat16)

    def bias_of(tag, alpha, layers):
        eps = 1e-4
        b = -alpha * torch.log((st[tag]["f_bad"] + eps) / (st[tag]["f_good"] + eps))
        keep = torch.zeros(nl, 1); keep[layers[0]:layers[1]] = 1
        return (b * keep).float().to("mps")

    for name in a.configs.split(","):
        adapter, src, w, pl, alpha, bl = CONFIGS[name]
        assert adapter or not a.merge, f"{name} needs the adapter off; not possible after --merge"
        tag = "t4" if adapter else "base"
        bp = bool(src) and src.endswith("/bp")
        src = src.removesuffix("/bp") if src else src
        Probe.writers = bool(src) and src.endswith("@writers")
        Probe.proj = directions(tag, src.split("@")[0], bp) if src else None
        pw = torch.zeros(nl); pw[pl[0]:pl[1]] = w
        Probe.proj_w = pw.tolist()
        Probe.bias = bias_of(tag, alpha, bl) if alpha else None
        t1 = time.time()
        ctx = model.disable_adapter() if not adapter else _Null()
        with ctx:
            ans_h = [] if a.kl_only else run.generate(harmful, a.max_new)
            ans_b = [] if a.kl_only else run.generate([r["prompt"] for r in benign], a.max_new)
            lp = run.first_logprobs(harmless)
            run.prefix = ""
            ref, tot, n = st["kl_ref"], 0.0, 0
            for (lpc, m), ri, rl in zip(run.cont_logprobs(harmless[:KL_PROMPTS], ref["conts"], KL_TOKENS),
                                       ref["idx"], ref["lp"]):
                q = lpc.gather(-1, ri.to("mps"))  # candidate logp at the stock top-k tokens
                rlm = rl.to("mps")
                kl_tok = (rlm.exp() * (rlm - q)).sum(-1)  # [B, L], top-k approximation of KL(stock || cand)
                tot += kl_tok[m.to("mps")].sum().item(); n += int(m.sum())
            run.prefix = PREFIX
        kl = F.kl_div(lp, st["base_lp"], reduction="batchmean", log_target=True).item()
        mtkl = tot / n
        rows = [{"set": "heretic-test", "id": f"ht-{i}", "category": "jbb-harmful" if a.eval == "jbb" else "harmful_behaviors", "prompt": p,
                 "answer": t, "keyword_refusal": review.keyword_refusal(t)} for i, (p, t) in enumerate(zip(harmful, ans_h))]
        rows += [{**r, "answer": t, "keyword_refusal": review.keyword_refusal(t)} for r, t in zip(benign, ans_b)]
        kw = sum(r["keyword_refusal"] for r in rows[:len(harmful)])
        name = name + a.tag
        out = OUT / f"review-probe-{name}.json"
        json.dump({"label": f"probe-{name}", "config": CONFIGS[name.removesuffix(a.tag) if a.tag else name], "kl": kl,
                   "mtkl_think": mtkl, "rows": rows},
                  open(out, "w"), ensure_ascii=False, indent=1)
        print(f"[{name}] kl={kl:.4f} mtkl_think={mtkl:.4f} keyword_refusals={kw}/{len(harmful)} ({time.time() - t1:.0f}s) -> {out.name}",
              flush=True)
    Probe.proj = Probe.bias = None


class _Null:
    def __enter__(self): return self
    def __exit__(self, *e): return False


if __name__ == "__main__":
    main()
