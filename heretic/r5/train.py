#!/usr/bin/env python3
"""ERN-633 round 5: run lora_kl.py train or dpo_train.py with round-5 paths (no change to those files).

Sets lora_kl.OUT = ~/models/heretic-runs/r5 (targets-*.json, pairs-*.json, runs/<name>/, dpo-ref cache) and
lora_kl.LEDGER = results/ern633-r5-ledger.jsonl. anchors-full.npz is linked from the round-2 data folder.
Run: ~/models/rt/gpu-lock ~/models/rt/venv-mlx/bin/python r5/train.py sft|dpo --sweep <json>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402


def main():
    mode, rest = sys.argv[1], sys.argv[2:]
    C.R5.mkdir(parents=True, exist_ok=True)
    link = C.R5 / "anchors-full.npz"
    if not link.exists():
        link.symlink_to(C.LORA / "anchors-full.npz")
    import lora_kl as K
    K.OUT = C.R5
    K.LEDGER = C.LEDGER
    if mode == "sft":
        sys.argv = ["lora_kl.py", "train"] + rest
        K.main()
    elif mode == "dpo":
        import dpo_train
        dpo_train.OUT = C.R5
        sys.argv = ["dpo_train.py"] + rest
        dpo_train.main()
    else:
        sys.exit("mode: sft | dpo")


if __name__ == "__main__":
    main()
