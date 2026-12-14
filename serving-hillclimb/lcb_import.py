"""Import one matched set of three LiveCodeBench grades. Never execute submissions here."""

import argparse
import json
import os
import re
from hashlib import sha256
from pathlib import Path

from exam_run import ROLES, connect, progress
from lcb_packet import GRADER, packet
from swift_weights import require


def read_grades(root, directory, item, seed):
    image = (directory / "image").read_text().strip()
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", image), "Invalid image ID")
    lines = (directory / "checked.txt").read_text().splitlines()
    require(len(lines) == len(ROLES), "Expected one checked grade per model")
    grades = {}
    for role in ROLES:
        data = packet(root, item, role, seed)
        key = data["key"]
        digest = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        saved = root / "packets" / (digest + ".json")
        require(json.loads(saved.read_bytes()) == data, "Worker input differs from generation or tests")
        matches = [line for line in lines if line.startswith(digest + " ")]
        require(
            len(matches) == 1 and matches[0] in (digest + " 0", digest + " 1"), "Invalid checked grade"
        )
        stdout = (directory / (digest + ".out")).read_bytes().splitlines()
        markers = [line for line in stdout if line.startswith(b"RESULT")]
        require(markers == [("RESULT " + matches[0]).encode()], "Missing or conflicting worker output")
        grades[role] = {
            "correct": matches[0].endswith(" 1"),
            "execution": {"packet": digest, "image": image, "grader": GRADER},
            "key": key,
        }
    return grades


def save_grades(db, item, seed, grades):
    require(set(grades) == set(ROLES), "Incomplete matched grades")
    with db:
        db.execute("BEGIN IMMEDIATE")
        for role, grade in grades.items():
            pos = (item, seed, role)
            record = db.execute(
                "SELECT row FROM results WHERE suite='lcb' AND item=? AND seed=? AND role=?", pos
            ).fetchone()
            require(record is not None, "Missing generation")
            row = json.loads(record[0])
            key = grade["key"]
            require(
                (key["item"], key["seed"], key["role"]) == pos
                and key["prompt"] == row["prompt_hash"]
                and key["code_sha256"] == sha256(row["code"].encode()).hexdigest(),
                "Changed generation",
            )
            updated = dict(row, correct=grade["correct"], execution=grade["execution"])
            if row["correct"] is not None:
                require(row == updated, "Refusing to overwrite an existing grade")
                continue
            db.execute(
                "UPDATE results SET row=? WHERE suite='lcb' AND item=? AND seed=? AND role=?",
                (json.dumps(updated, sort_keys=True), *pos),
            )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("item")
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    root = args.root.resolve()
    grades = read_grades(root, args.directory, args.item, args.seed)
    db = connect(root)
    save_grades(db, args.item, args.seed, grades)
    progress(db, root)
    print(json.dumps({role: g["correct"] for role, g in grades.items()}))
