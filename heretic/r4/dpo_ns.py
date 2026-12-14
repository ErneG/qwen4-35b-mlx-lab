#!/usr/bin/env python3
"""ERN-633 round 4: DPO with the LoRA input side constrained to a fixed subspace (null-space / AlphaEdit style).

Each LoRA module computes  y = W x + B (A P) x  with P a fixed projector per input point (project.py --save-proj:
null = eigenvectors of the harmless input second moment that carry <= q of its energy; gev = top-k generalized
eigenvectors of (C_harmful, C_harmless)). P is idempotent, so a projected init (A P) stays as it is. Harmless
inputs mostly lie outside span(P): the update cannot move them, whatever the optimizer does.
Everything else is dpo_train.py (same sweep keys; the cached reference log-probs are reused). Saved adapters hold
A P (a plain PEFT LoRA, merge_lora.py works unchanged).
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r4/dpo_ns.py --sweep <sweep.json> --proj <P.npz>
"""
import argparse, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import dpo_train as DT  # noqa: E402
from project import point_key  # noqa: E402

K = DT.K


NS = {"on": True, "calls": 0}


def install(proj_path):
    import mlx.core as mx
    z = np.load(proj_path)
    P = {k[2:]: mx.array(z[k]) for k in z.files}
    base_cls = K.lora_class

    def lora_class():
        LoRA = base_cls()

        class PLoRA(LoRA):
            def __call__(self, x):
                y = self.base(x)
                A = self.lora_a @ self.proj if NS["on"] and "proj" in self else self.lora_a
                z_ = (x.astype(mx.float32) @ A.T) @ self.lora_b.T
                return y + (self.scale * z_).astype(y.dtype)
        return PLoRA
    K.lora_class = lora_class

    orig_wrap = K.wrap

    def wrap(lm, modules, r, scale, seed):
        w = orig_wrap(lm, modules, r, scale, seed)
        n = 0
        for hf, _, _, m in w:
            pk = point_key(hf)
            if pk in P:
                m.proj = P[pk]
                m.freeze(keys=["proj"], recurse=False)
                n += 1
        print(f"projector on {n}/{len(w)} modules", flush=True)
        return w
    K.wrap = wrap

    orig_save = K.save_adapter

    def save_adapter(wrapped, d, r, extra):
        keep = []
        for *_, m in wrapped:
            keep.append(m.lora_a)
            if "proj" in m:
                m.lora_a = m.lora_a @ m.proj
        try:
            orig_save(wrapped, d, r, extra | {"ern633_r4_proj": str(proj_path)})
        finally:
            for (*_, m), a in zip(wrapped, keep):
                m.lora_a = a
    K.save_adapter = save_adapter

    # dpo_train.run calls init_from(ref) first, computes (or loads) the reference log-probs, then init_from(init).
    # The reference is the plain adapter: projector off until the second call.
    orig_init = DT.init_from

    def init_from(wrapped, d, scale):
        NS["calls"] += 1
        NS["on"] = NS["calls"] % 2 == 0
        return orig_init(wrapped, d, scale)
    DT.init_from = init_from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--proxy", default="all2")
    ap.add_argument("--proj", required=True)
    a = ap.parse_args()
    import json
    for r in json.load(open(a.sweep)):
        assert r.get("ref", r["init"]) != r["init"], "dpo_ns.py needs ref != init (projector switch on init_from calls)"
    install(a.proj)
    DT.run(a)


if __name__ == "__main__":
    main()
