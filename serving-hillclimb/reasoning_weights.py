"""Load pinned reasoning adapters and independent Swift task updates."""
import hashlib
import json
from pathlib import Path

import numpy as np

from swift_weights import REV, require


REASONING = {
    "A1": ("step47", "4c9094ef0403283d29264f031d084fdfa6dd003789552ed5da03bc6ef178ed64"),
    "B1": ("step48", "3fbeb45d71b44c75dad9540779d36dd15a6b722e393893e10f940f4b4637794b"),
}


TASKS = ("reason", "code", "format", "tools", "context")
MIXES = {"Mix": TASKS, "Task": TASKS[1:]}


def task_adapter(name, changed):
    root = Path.home() / "models/swift-runs/fit-01"
    report = json.loads((Path(__file__).parent.parent / "results/swift-training.json").read_text())
    require(report["revision"] == REV and report["rank"] == 8, "Unexpected training base")
    cfg = json.loads((root / name / "adapter_config.json").read_text())
    require(cfg["swift_revision"] == REV and cfg["task"] == name and cfg["r"] == cfg["lora_alpha"] == 8,
            "Wrong task adapter")
    return read_pairs(root / name, report["runs"][name]["sha256"], changed)


def reasoning_adapter(name, changed):
    if name in MIXES:
        # Stack low-rank factors so B @ A adds the independent updates without cross terms.
        parts = [task_adapter(task, changed) for task in MIXES[name]]
        return {key: (np.concatenate([p[key][0] for p in parts], axis=0),
                      np.concatenate([p[key][1] for p in parts], axis=1) * 0.04) for key in changed}
    if name in TASKS:
        return task_adapter(name, changed)
    step, digest = REASONING[name]
    folder = Path.home() / "models" / "think-eff/runs" / name / step
    cfg = json.loads((folder / "adapter_config.json").read_text())
    require(cfg["r"] == cfg["lora_alpha"] == 8 and cfg["ern661"]["name"] == name, "Adapter config")
    return read_pairs(folder, digest, changed)


def read_pairs(folder, digest, changed):
    data = (folder / "adapter_model.safetensors").read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "Adapter checksum")
    size = int.from_bytes(data[:8], "little")
    entries = json.loads(data[8:8 + size])
    entries.pop("__metadata__", None)
    pairs = {}
    for key in changed:
        prefix = "base_model.model." + key.removesuffix(".weight")
        pair = []
        for side in ("A", "B"):
            info = entries.pop(f"{prefix}.lora_{side}.weight")
            require(info["dtype"] == "F32", key)
            a, b = info["data_offsets"]
            pair.append(np.frombuffer(data[8 + size + a:8 + size + b], dtype="<f4").reshape(info["shape"]))
        require(pair[0].shape[0] == pair[1].shape[1] == 8, "Unexpected rank")
        pairs[key] = pair
    require(not entries, "Unexpected adapter weights")
    return pairs
