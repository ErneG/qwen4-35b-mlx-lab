#!/usr/bin/env python3
"""ERN-633 round 6: screen KL of LoRA adapters, same method as r4/evalq.py (sc.kl(): mtkl_think, stock greedy
thinking-on continuations of 50 harmless prompts x 128, stock top-64). One model load; no pair margin.
Skips names already in the out file. Out: ~/models/heretic-runs/r6/kl.jsonl.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r6/kl.py name=adapter_dir ...
"""
import json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lora_kl as K  # noqa: E402

OUT = Path.home() / "models/heretic-runs/r6/kl.jsonl"


def main():
    import mlx.core as mx
    done = {json.loads(l)["name"] for l in open(OUT)} if OUT.exists() else set()
    todo = [s.split("=", 1) for s in sys.argv[1:]]
    todo = [(n, a) for n, a in todo if n not in done]
    if not todo:
        return
    sc = K.S.Screen()
    for name, ad in todo:
        t0 = time.perf_counter()
        wrapped = K.load_adapter(sc.lm, Path(ad).expanduser())
        mx.clear_cache()
        kl = sc.kl()
        K.unwrap(wrapped)
        mx.clear_cache()
        rec = {"name": name, "adapter": ad, "kl": round(kl, 5), "seconds": round(time.perf_counter() - t0, 1),
               "time": time.strftime("%F %T")}
        print(json.dumps(rec), flush=True)
        with open(OUT, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
