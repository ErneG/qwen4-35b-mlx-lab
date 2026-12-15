"""Write one private LiveCodeBench input for an isolated worker. No code execution."""

import argparse
import json
import os
import sqlite3
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from exams import Case, verified
from lcb_inputs import SOURCE, entries, prompt
from swift_weights import require

GRADER = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"


def fingerprint(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=6)
def check_source(path, digest, stamp):
    """Reuse a full file check only while the same source is unchanged in this process."""
    verified(path, digest)
    require(fingerprint(path.stat()) == stamp, "Source changed during verification")


def packet(root, item, role, seed):
    entry = next((r for r in entries(root) if r[0] == item), None)
    require(entry is not None, "Unknown problem")
    _, name, pos, size, question, starter = entry
    file = root / "data/lcb" / name
    with file.open("rb") as stream:
        stamp = fingerprint(os.fstat(stream.fileno()))
        check_source(file, SOURCE["files"][name], stamp)
        stream.seek(pos)
        problem = json.loads(stream.read(size))
        require(stamp == fingerprint(os.fstat(stream.fileno())) == fingerprint(file.stat()),
                "Source changed during read")
    require(
        (str(problem["question_id"]), problem["question_content"], problem["starter_code"])
        == (item, question, starter),
        "Problem changed",
    )
    db = sqlite3.connect((root / "matched.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        result = db.execute(
            "SELECT row FROM results WHERE suite='lcb' AND item=? AND role=? AND seed=?",
            (item, role, seed),
        ).fetchone()
    finally:
        db.close()
    require(result is not None, "No generation for this trial")
    row = json.loads(result[0])
    case = Case("lcb", item, prompt(question, starter), None)
    require(
        row["prompt_hash"] == case.digest
        and isinstance(row["code"], str)
        and row["finish"] in ("stop", "length"),
        "Generation mismatch",
    )
    key = {
        "item": item,
        "role": role,
        "seed": seed,
        "grader": GRADER,
        "source": SOURCE["revision"],
        "prompt": case.digest,
        "code_sha256": sha256(row["code"].encode()).hexdigest(),
    }
    return {"key": key, "problem": problem, "code": row["code"]}


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("item")
    parser.add_argument("role", choices=("updated", "stock", "swift"))
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    root = args.root.resolve()
    data = packet(root, args.item, args.role, args.seed)
    dest = root / "packets"
    dest.mkdir(exist_ok=True)
    name = sha256(json.dumps(data["key"], sort_keys=True).encode()).hexdigest()
    with (dest / (name + ".json")).open("x") as stream:
        json.dump(data, stream)
    print(name)
