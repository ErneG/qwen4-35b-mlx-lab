import json, sys, time, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import qwen4_loader as L
from safetensors import safe_open
from transformers import AutoConfig
from pathlib import Path
P = str(Path.home() / "models/Qwen4-35B-A3B")
cfg = AutoConfig.from_pretrained(P, trust_remote_code=True).text_config
wm = json.load(open(P + "/model.safetensors.index.json"))["weight_map"]
m = L.QuantExperts(cfg).to_empty(device="mps")
ref = {}
for n in ["gate_up_proj", "down_proj"]:
    k = f"model.language_model.layers.5.mlp.experts.{n}"
    with safe_open(f"{P}/{wm[k]}", "pt") as f: t = f.get_tensor(k)
    ref[n] = t.to("mps")
    short = "gate_up" if n.startswith("gate") else "down"
    L._quantize_into(t, getattr(m, short + "_q"), getattr(m, short + "_s"))
def bf16_ref(x, idx, w):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(idx.shape[1]):
            e = idx[t, j].item()
            gate, up = torch.nn.functional.linear(x[t], ref["gate_up_proj"][e]).chunk(2, -1)
            out[t] += w[t, j].to(x.dtype) * torch.nn.functional.linear(m.act_fn(gate) * up, ref["down_proj"][e])
    return out
g = torch.Generator(device="mps").manual_seed(0)
for ntok in [1, 64, 100, 600]:
    x = torch.randn(ntok, cfg.hidden_size, device="mps", dtype=torch.bfloat16, generator=g)
    idx = torch.stack([torch.randperm(256, device="mps", generator=g)[:8] for _ in range(ntok)])
    w = torch.softmax(torch.randn(ntok, 8, device="mps", generator=g), -1)
    res = {}
    for sm in [0, 8]:
        L.SMALL_M = sm
        with torch.no_grad():
            y = m(x, idx, w); torch.mps.synchronize(); t0 = time.perf_counter()
            for _ in range(5): y = m(x, idx, w)
            torch.mps.synchronize(); res[sm] = (y.float(), (time.perf_counter() - t0) / 5 * 1e3)
    line = f"tokens {ntok:4d}: old {res[0][1]:6.1f} ms  new {res[8][1]:6.1f} ms  new-vs-old relL2 {((res[8][0]-res[0][0]).norm()/res[0][0].norm()).item():.2e}"
    if ntok <= 64:
        with torch.no_grad(): r = bf16_ref(x, idx, w).float()
        line += f"  vs bf16: old {((res[0][0]-r).norm()/r.norm()).item():.4f} new {((res[8][0]-r).norm()/r.norm()).item():.4f}"
    print(line, flush=True)
