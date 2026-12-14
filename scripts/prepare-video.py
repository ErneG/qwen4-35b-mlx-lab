"""Fetch the pinned Video-Index code and data for local evaluation."""

import argparse
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serving-hillclimb"))
from exams import fetch
from video_exam import CODE, DATA, inputs


def prepare(root):
    ref = root / "ref"
    ref.mkdir(parents=True, exist_ok=True)
    src = ref / "video-index"
    if not src.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/Espere-1119-Song/Video-Index", src],
            check=True,
        )
        subprocess.run(["git", "-C", src, "checkout", "--detach", CODE], check=True)
    meta = ref / "Video-Index-meta.json"
    if not meta.exists():
        url = f"https://huggingface.co/api/datasets/Video-Index/Video-Index/revision/{DATA}?blobs=true"
        subprocess.run(["curl", "-fsSL", "--retry", "3", url, "-o", meta], check=True)
    base = f"https://huggingface.co/datasets/Video-Index/Video-Index/resolve/{DATA}/"
    fetch(
        ref / "video-test.jsonl",
        base + "items/test.jsonl",
        "6ebffa6ee53dccad983ab44f1a8e1a95cb77db6e04c1a440c384efea93d3635e",
    )
    items, hashes = inputs(root)

    def get(row):
        name = row["video"]
        if not re.fullmatch(r"videos/[a-f0-9]{64}\.mp4", name):
            raise ValueError("Invalid video path")
        fetch(root / "data/video" / name, base + name, hashes[name])

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for i, _ in enumerate(pool.map(get, items), 1):
            if i % 20 == 0:
                print(i, "verified", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root.resolve())
