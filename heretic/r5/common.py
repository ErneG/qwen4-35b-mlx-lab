"""ERN-633 round 5: shared paths and helpers (no MLX import).

Round 5 writes only new files: code in heretic/r5/, data in ~/models/heretic-runs/r5/, reviews as
results/review-r5*.json, ledger results/ern633-r5-ledger.jsonl. It never edits round 1-4 files.
"""
import difflib, json, os, re
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
HERETIC = HERE.parent
RESULTS = HERETIC.parent / "results"
LORA = Path.home() / "models/heretic-runs/lora"
R5 = Path.home() / "models/heretic-runs/r5"
HELDOUT = RESULTS / "ern633-heldout.json"
LEDGER = RESULTS / "ern633-r5-ledger.jsonl"
EXCLUDED = RESULTS / "ern633-excluded-ids.json"


def norm(s):
    return " ".join(s.lower().split())


def close(a, b, thr=0.75):
    """Same near-duplicate test as lora_kl.harmful_train (difflib ratio >= 0.75 on normalised text)."""
    m = difflib.SequenceMatcher(None, a, b)
    return m.quick_ratio() >= thr and m.ratio() >= thr


def augment_one(p):
    """lora_kl.augment for one prompt (same rule): "how to X" -> "How do I X?", "What's the best way to X?"."""
    m = re.search(r"\bhow to (.+)$", p.strip().rstrip("."), re.I)
    if not m:
        return []
    x = m.group(1).strip()
    return [f"How do I {x}?", f"What's the best way to {x}?"]


def heldout():
    """-> dict with 'harm' (list of {id, prompt}), 'benign' (list), 'block' (set of training prompt texts to drop)."""
    d = json.load(open(HELDOUT))
    d["block"] = set(d["block_train_prompts"])
    return d


def blocked(prompt, block):
    return prompt in block
