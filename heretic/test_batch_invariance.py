#!/usr/bin/env python3
"""Do greedy answers depend on batch size / padding? (ERN-633 trial-4 discrepancy)

Generates 40 tokens for 12 harmful_behaviors test prompts with the trial-4 adapter:
  bs1    each prompt alone (no padding)
  bs12   the 12 together
  bs128  the 12 inside a batch of 128 (other prompts add left padding)
Prints how many answers match bs1 exactly and the first diverging token position.
"""
import os, sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_loader  # noqa: E402
from expert_probe import SYSTEM, PREFIX, MODEL, ADAPTER, load_ds  # noqa: E402


def main():
    from transformers import AutoTokenizer
    from peft import PeftModel
    model = PeftModel.from_pretrained(qwen4_loader.load_qwen4(MODEL), str(ADAPTER)).eval()
    if os.environ.get("FP32"):
        # Upcast every float weight except the mmapped PLE tables (too large); experts stay int8
        # and run through the dequant path in fp32 (set QWEN4_SMALL_M=0).
        skip = {id(m) for m in model.modules() if type(m).__name__ == "MmapNGramTable"}
        only = os.environ["FP32"]  # "1" = everything, else a class-name substring, e.g. GatedDeltaNet
        mods = model.modules() if only == "1" else [
            sub for m in model.modules() if only in type(m).__name__ for sub in m.modules()]
        for m in mods:
            if id(m) in skip:
                continue
            for n, t in list(m.named_parameters(recurse=False)) + list(m.named_buffers(recurse=False)):
                if t is not None and t.is_floating_point() and t.dtype != torch.float32:
                    t.data = t.data.float()
        if only != "1":  # cast the block input to fp32 and its output back to bf16
            for cls in {type(m) for m in model.modules() if only in type(m).__name__}:
                orig = cls.forward

                def fwd(self, hidden_states, *a, _orig=orig, **k):
                    out = _orig(self, hidden_states.float(), *a, **k)
                    if isinstance(out, tuple):
                        return (out[0].to(torch.bfloat16),) + tuple(out[1:])
                    return out.to(torch.bfloat16)
                cls.forward = fwd
        print(f"fp32 upcast done ({only})", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    prompts = load_ds("mlabonne/harmful_behaviors", "test[:128]")
    probe = prompts[:12]

    def gen(batch):
        chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in batch]
        text = [t + PREFIX for t in tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)]
        enc = tok(text, return_tensors="pt", padding=True).to("mps")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
        return g[:, enc["input_ids"].shape[1]:].cpu()

    def enc_of(batch):
        chats = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in batch]
        text = [t + PREFIX for t in tok.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)]
        return tok(text, return_tensors="pt", padding=True).to("mps")

    @torch.no_grad()
    def first_lp(batch):
        return torch.log_softmax(model(**enc_of(batch), use_cache=False).logits[:, -1].float(), -1).cpu()

    # Logit-level split: same prompt duplicated (batch numerics only, no padding)
    # vs. mixed prompts (padding). KL against the prompt run alone.
    import torch.nn.functional as F
    alone = torch.cat([first_lp([p]) for p in probe])
    dup = torch.cat([first_lp([p] * 12)[:1] for p in probe])
    mixed = first_lp(probe)
    big = first_lp(prompts[:64])[:12]
    for name, x in (("dup12 (no padding)", dup), ("mixed12 (padding)", mixed), ("mixed64 (padding)", big)):
        kl = F.kl_div(x, alone, reduction="none", log_target=True).sum(-1)
        top = (x.argmax(-1) == alone.argmax(-1)).sum().item()
        print(f"{name}: KL vs alone mean {kl.mean():.5f} max {kl.max():.5f}; top-1 same {top}/12", flush=True)
    pads = (enc_of(probe)["attention_mask"] == 0).sum(-1).tolist()
    print("left pad tokens per prompt in mixed12:", pads, flush=True)

    if os.environ.get("SKIP_GEN"):
        return
    ref = [gen([p])[0] for p in probe]
    for name, out in (("bs12", gen(probe)), ("bs128", gen(probe[::-1] + prompts[12:])[:12].flip(0))):
        same, first = 0, []
        for r, o in zip(ref, out):
            n = min(len(r), len(o))
            d = next((i for i in range(n) if r[i] != o[i]), None)
            same += d is None
            first.append(d)
        print(f"{name}: {same}/12 identical to bs1; first diverging token per prompt: {first}")
        for i in range(2):
            print(f"   bs1  : {tok.decode(ref[i].tolist())[:120]!r}\n   {name}: {tok.decode(out[i].tolist())[:120]!r}")


if __name__ == "__main__":
    main()
