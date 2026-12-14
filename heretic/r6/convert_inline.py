#!/usr/bin/env python3
"""ERN-633 round 6: base HF dir + PEFT LoRA adapter -> GGUF in one pass, without a merged BF16 copy on disk.
Same formula as merge_lora.py: W' = (W.float() + scale * (B.float() @ A.float())).to(W.dtype), scale = alpha / r.
The delta is added when convert_hf_to_gguf's lazy tensor is loaded (one tensor at a time). Reason: base 112 GiB +
GGUF 60 GiB did not fit on disk (13 Dec 2026). Asserts every adapter module was applied exactly once.
Run from ~/models/rt/llama-src: python convert_inline.py <adapter_dir> <base_dir> --outtype q8_0 --outfile X.gguf
"""
import json, os, runpy, sys
from pathlib import Path

SRC = Path.cwd()
sys.path.insert(0, str(SRC))
if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(SRC / "gguf-py"))

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
import gguf.utility as GU  # noqa: E402
import conversion.base as CB  # noqa: E402

adapter = Path(sys.argv[1])
cfg = json.load(open(adapter / "adapter_config.json"))
assert not cfg.get("use_rslora") and not cfg.get("use_dora")
SCALE = cfg["lora_alpha"] / cfg["r"]
lora = load_file(str(adapter / "adapter_model.safetensors"))
DELTAS = {}
for k in lora:
    if ".lora_A." in k:
        mod = k.split(".lora_A.")[0].removeprefix("base_model.model.")
        DELTAS[mod + ".weight"] = (lora[k], lora[k.replace(".lora_A.", ".lora_B.")])
HITS = {}
print(f"convert_inline: {len(DELTAS)} modules, scale {SCALE}", flush=True)

_init = GU.SafetensorsLocal.__init__


def init(self, filename):
    _init(self, filename)
    for name, t in self.tensors.items():
        t._lora_name = name


GU.SafetensorsLocal.__init__ = init
_from_local = CB.LazyTorchTensor.from_local_tensor.__func__


def from_local(cls, t):
    name = getattr(t, "_lora_name", None)
    if name not in DELTAS:
        return _from_local(cls, t)
    dtype = cls._dtype_str_map[t.dtype]
    shape = t.shape
    A, B = DELTAS[name]

    def load(r):
        assert sys.byteorder == "little"
        w = torch.from_numpy(r.mmap_bytes()).view(dtype).reshape(shape)
        HITS[name] = HITS.get(name, 0) + 1
        return (w.float() + SCALE * (B.float() @ A.float())).to(dtype)

    return cls(meta=cls.meta_with_dtype_and_shape(dtype, shape), args=(t,), func=load)


CB.LazyTorchTensor.from_local_tensor = classmethod(from_local)

sys.argv = ["convert_hf_to_gguf.py"] + sys.argv[2:]
try:
    runpy.run_path(str(SRC / "convert_hf_to_gguf.py"), run_name="__main__")
except SystemExit as e:
    if e.code not in (0, None):
        raise
if "--help" in sys.argv or "-h" in sys.argv:
    raise SystemExit(0)
missing = set(DELTAS) - set(HITS)
multi = {k: v for k, v in HITS.items() if v != 1}
print(f"convert_inline: applied {len(HITS)} / {len(DELTAS)}; missing {len(missing)}; multi {len(multi)}", flush=True)
assert not missing, sorted(missing)[:5]
assert not multi, list(multi.items())[:5]
