"""One serial Video-Index batch. Use the same BF16 vision projector on all roles."""

import argparse
import base64
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError

from draft_trace import DRAFT_DIGEST, TARGET_DIGEST, guard
from exams import verified
from paired import CFG, PORT, api, check, serve
from swift_weights import require

DATA = "fb63b6c93948e78e76aee9c87745bf78358d3011"
CODE = "4819d9252ae177f87a134f0ceda74855847afe2a"
PROJECTOR = "fa3362663e3f003bf4b5af85b263beab3f9ca2deb1375b4237445cba3e159b2e"
WEIGHTS = {
    "updated": TARGET_DIGEST,
    "stock": "eda1ea184e1549130b787b7ba79a8314ca5c06ad781abaa1d72ee2282063eabd",
    "swift": "7eb44aeaeca77aa9a701b3a2dfca2af0d15b1104cb007d7a901a35caf996454b",
}
OPTIONS = {"model": CFG["model"], "temperature": 0, "reasoning_effort": "off", "max_tokens": 512}


class Vision:
    def __init__(self, root):
        self.projector = root / "mmproj-bf16.gguf"

    def verify(self, status, role, path, draft):
        require(status["vision"] is True, "Missing image support")
        key = {
            "target": str(path),
            "draft": str(draft),
            "mmproj": str(self.projector),
            "language_only": False,
        }
        name = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        folder = Path.home() / "Library/Application Support/Splash/models/.selections" / name
        files = json.loads((folder / "model.json").read_bytes())["files"]
        for file, digest in (
            (path, WEIGHTS[role]),
            (draft / "model.safetensors", DRAFT_DIGEST),
            (self.projector, PROJECTOR),
        ):
            stat = file.stat()
            require(
                any(
                    e["digest"] == digest
                    and e["bytes"] == stat.st_size
                    and e["mtime_ns"] == stat.st_mtime_ns
                    and e["ctime_ns"] == stat.st_ctime_ns
                    and (folder / key).samefile(file)
                    for key, e in files.items()
                ),
                "Mismatched vision input",
            )
        return status["identity"]["kv"]["target_model_sha256"]


def image(frame):
    buf = io.BytesIO()
    frame.save(buf, format="JPEG", quality=95)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def inputs(root):
    path = root / "ref/video-index"
    rev = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    require(rev == CODE, "Unexpected video evaluation code")
    subprocess.run(["git", "-C", path, "diff", "--quiet", "HEAD", "--", "video_index"], check=True)
    sys.path.insert(0, str(path))
    meta = json.loads((root / "ref/Video-Index-meta.json").read_bytes())
    require(meta["sha"] == DATA, "Video revision changed")
    hashes = {
        i["rfilename"]: i["lfs"]["sha256"]
        for i in meta["siblings"]
        if i["rfilename"].startswith("videos/")
    }
    require(
        hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
        == "70bbebacecbb57db0f4ada67c09bc440fde0ce38a68ada569fbf28931a332c64",
        "Video checksums changed",
    )
    items = verified(
        root / "ref/video-test.jsonl", "6ebffa6ee53dccad983ab44f1a8e1a95cb77db6e04c1a440c384efea93d3635e"
    )
    rows = [json.loads(l) for l in items.read_text().splitlines()]
    require(len(rows) == len({r["item_id"] for r in rows}) == len(hashes) == 840, "Invalid video data")
    require({r["video"] for r in rows} == hashes.keys(), "Video manifest mismatch")
    return rows, hashes


def summary(records, ids):
    """Use exactly one visual and four blind trials for each matched item."""
    groups = {role: {} for role in WEIGHTS}
    for role, item, slot, record in records:
        row = json.loads(record)
        require(
            role in groups
            and item in ids
            and slot in range(5)
            and type(row["correct"]) is bool
            and row["finish"] in ("stop", "length")
            and (1 <= row["frames"] <= 512 if slot == 0 else row["frames"] == 0),
            "Invalid video record",
        )
        trials = groups[role].setdefault(item, {})
        require(slot not in trials, "Duplicate trial")
        trials[slot] = row
    report = {}
    for role, items in groups.items():
        paired = [t for t in items.values() if len(t) == 5]
        part = {
            "responses": sum(map(len, items.values())),
            "paired": len(paired),
            "total": len(ids),
            "truncated": sum(r["finish"] == "length" for t in items.values() for r in t.values()),
        }
        if paired and len(paired) == len(ids):
            visual = sum(t[0]["correct"] for t in paired)
            blind = sum(t[i]["correct"] for t in paired for i in range(1, 5))
            part.update(
                video_correct=visual,
                blind_correct=blind,
                gain_pp=round(100 * (visual - blind / 4) / len(ids), 3),
            )
        report[role] = part
    return report


def status(root):
    items, _ = inputs(root)
    db = sqlite3.connect((root / "video.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        return summary(
            db.execute("SELECT role,item,slot,record FROM scores"), {i["item_id"] for i in items}
        )
    finally:
        db.close()


def evaluate(root, limit, rest):
    host = guard()
    items, hashes = inputs(root)
    from video_index.data import frames
    from video_index.evaluate import protocol as p

    db = sqlite3.connect(root / "video.sqlite")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS scores(role TEXT,item TEXT,slot INTEGER,record TEXT,PRIMARY KEY(role,item,slot));
        CREATE TABLE IF NOT EXISTS settings(role TEXT PRIMARY KEY,config TEXT);
    """)
    done = set(db.execute("SELECT role,item,slot FROM scores"))
    if len(done) == 12600:
        return 10
    for start in range(0, len(items), limit):
        for role in WEIGHTS:
            tasks = [
                (r, slot)
                for r in items[start : start + limit]
                for slot in range(5)
                if (role, r["item_id"], slot) not in done
            ]
            if tasks:
                break
        if tasks:
            break
    guard(host)
    data = {}
    with serve(role, data, exact_cache=True, ram_only=True, vision=Vision(root)) as warnings:
        config = json.dumps(
            {
                "identity": data["identity"],
                "options": OPTIONS,
                "source": DATA,
                "code": CODE,
                "projector": PROJECTOR,
            },
            sort_keys=True,
        )
        with db:
            db.execute("INSERT OR IGNORE INTO settings VALUES (?,?)", (role, config))
            require(
                db.execute("SELECT config FROM settings WHERE role=?", (role,)).fetchone() == (config,),
                "Changed video settings",
            )
        calls = 0
        for r, slot in tasks:
            if any((root / f).exists() for f in ("PAUSE", "STOP")):
                break
            guard(host)
            require(not warnings, "Host warning")
            perm = list(range(len(r["options"])))
            images, times = [], []
            if slot == 0:
                video = verified(root / "data/video" / r["video"], hashes[r["video"]])
                info = frames.probe(video)
                indices = p.one_fps_indices(info["n_frames"], info["fps"], r["duration_s"])
                images, times = frames.read_indices(video, indices, p.SHORT_SIDE)
                require(len(images) == len(indices) > 0, "Frame decode failure")
            else:
                perm = p.permutations_for(r["item_id"], len(perm))[slot - 1]
            while True:
                prompt = p.video_prompt(r, len(images)) if not slot else p.blind_prompt(r, perm)
                msg = [image(im) for im in images] + [{"type": "text", "text": prompt}]
                try:
                    out = api(PORT, dict(OPTIONS, messages=[{"role": "user", "content": msg}]))
                    calls += 1
                    break
                except HTTPError as exc:
                    problem = exc.read().decode(errors="replace").lower()
                    if len(images) <= 8 or not (
                        exc.code == 413 or "context length" in problem or "too many images" in problem
                    ):
                        raise
                    images, times = frames.subsample(images, times, max(8, len(images) // 2))
                    calls = api(PORT)["requests"]["submitted"]
            choice = out["choices"][0]
            text = choice["message"].get("content") or ""
            usage = out["usage"]
            status = api(PORT)
            require(
                not warnings
                and status["requests"]["submitted"] == calls
                and check(status, role, vision_id=data["identity"]["target"]) == data["identity"],
                "Changed video server",
            )
            guard(host)
            row = {
                "correct": bool(p.score_reply(text, r, perm)),
                "frames": len(images),
                "order": perm,
                "input": usage["prompt_tokens"],
                "output": usage["completion_tokens"],
                "finish": choice["finish_reason"],
            }
            require(row["finish"] in ("stop", "length"), "Incomplete video answer")
            with db:
                db.execute(
                    "INSERT INTO scores VALUES(?,?,?,?)", (role, r["item_id"], slot, json.dumps(row))
                )
            print("video saved", role, slot, row, flush=True)
            time.sleep(rest)
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--items", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--rest", type=int, choices=range(3, 31), default=6)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(args.root.resolve()), indent=2))
        raise SystemExit(0)
    raise SystemExit(evaluate(args.root.resolve(), args.items, args.rest))
