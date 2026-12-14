import subprocess
import sys
import time

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from qwen4_loader import load_qwen4, rss_gb

from pathlib import Path
P = str(Path.home() / "models/Qwen4-35B-A3B")


def mem(tag):
    vm = subprocess.check_output(["vm_stat"]).decode().split("\n")
    free = int(vm[1].split(":")[1].strip().rstrip(".")) * 16384 / 2**30
    print(
        f"[mem {tag}] rss={rss_gb():.1f}GB mps_alloc={torch.mps.current_allocated_memory() / 2**30:.1f}GB "
        f"mps_driver={torch.mps.driver_allocated_memory() / 2**30:.1f}GB vm_free={free:.1f}GB",
        flush=True,
    )


if __name__ == "__main__":
    from transformers import AutoTokenizer

    mem("start")
    model = load_qwen4(P, log=lambda s: print(s, flush=True))
    mem("loaded")
    tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True)
    for q in ["What is 17*23?", "Name the capital of France in one word."]:
        text = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        print(repr(text), flush=True)
        ids = tok(text, return_tensors="pt").to("mps")
        t = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=24, do_sample=False)
        dt = time.time() - t
        n = out.shape[1] - ids["input_ids"].shape[1]
        print("OUT:", repr(tok.decode(out[0, ids["input_ids"].shape[1] :].tolist())), f"{n} tok in {dt:.1f}s", flush=True)
        mem("after gen")
