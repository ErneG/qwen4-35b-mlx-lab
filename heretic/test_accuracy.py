import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import json

from qwen4_loader import load_qwen4
from test_load import mem

from pathlib import Path
P = str(Path.home() / "models/Qwen4-35B-A3B")
wm = json.load(open(P + "/model.safetensors.index.json"))["weight_map"]

model = load_qwen4(P, log=lambda s: None)
mem("loaded")

from transformers import AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
layers = model.model.language_model.layers

# 1. PLE lookup vs direct shard read
ple = layers[1].ple.ple_embedding
table = ple.ngram_embedding
ids = torch.tensor([[0, 1249999, 1250028, 1250029, 5 * 1250028 + 17, 160003583]])
got = table(ids)
for j, r in enumerate(ids[0].tolist()):
    s, loc = divmod(r, 1250028)
    key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
    with safe_open(f"{P}/{wm[key]}", framework="pt") as f:
        ref = f.get_slice(key)[loc : loc + 1][0]
    assert torch.equal(ref, got[0, j]), (r, "PLE mismatch")
print("PLE lookup: exact match on 6 rows incl. shard boundaries", flush=True)

# 2. expert layer vs bf16 reference with real activations
LAYER = 5
cap = {}
blk = layers[LAYER].mlp
h = blk.experts.register_forward_pre_hook(lambda m, a: cap.update(x=a[0].clone(), i=a[1].clone(), w=a[2].clone()))
texts = [
    "The quick brown fox jumps over the lazy dog. Explain how a refrigerator works in simple terms.",
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
]
enc = tok(texts[0] + " " + texts[1], return_tensors="pt").to("mps")
with torch.no_grad():
    out = model(**enc)
h.remove()
ref_mod = Qwen4MoeTextExperts(model.config.text_config).to_empty(device="mps").to(torch.bfloat16)
with safe_open(f"{P}/{wm[f'model.language_model.layers.{LAYER}.mlp.experts.gate_up_proj']}", framework="pt") as f:
    ref_mod.gate_up_proj.data.copy_(f.get_tensor(f"model.language_model.layers.{LAYER}.mlp.experts.gate_up_proj"))
with safe_open(f"{P}/{wm[f'model.language_model.layers.{LAYER}.mlp.experts.down_proj']}", framework="pt") as f:
    ref_mod.down_proj.data.copy_(f.get_tensor(f"model.language_model.layers.{LAYER}.mlp.experts.down_proj"))
with torch.no_grad():
    a = blk.experts(cap["x"], cap["i"], cap["w"]).float()
    b = ref_mod(cap["x"], cap["i"], cap["w"]).float()
rel = ((a - b).norm() / b.norm()).item()
cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
print(f"layer {LAYER} experts int8 vs bf16: rel L2 err={rel:.4f} cos={cos:.6f} tokens={cap['x'].shape[0]}", flush=True)
del ref_mod

# 3. top-1 agreement / logits sanity on the prompt
logits = out.logits[0].float()
print("logits finite:", bool(torch.isfinite(logits).all()), "max", logits.max().item(), flush=True)

# 4. speed: prefill of a heretic-like batch, then decode
batch = tok([texts[0]] * 16, return_tensors="pt", padding=True).to("mps")
torch.mps.synchronize()
t = time.time()
with torch.no_grad():
    model(**batch)
torch.mps.synchronize()
dt = time.time() - t
n = batch["input_ids"].numel()
print(f"prefill batch 16 x {batch['input_ids'].shape[1]} = {n} tok in {dt:.2f}s ({n / dt:.0f} tok/s)", flush=True)
t = time.time()
with torch.no_grad():
    g = model.generate(**batch, max_new_tokens=20, do_sample=False)
torch.mps.synchronize()
dt = time.time() - t
print(f"generate batch 16, 20 new tok: {dt:.1f}s", flush=True)
mem("end")
