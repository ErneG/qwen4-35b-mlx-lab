"""Prepare matched ungraded LiveCodeBench groups. Never run submissions on this host."""

import argparse
import json
import os
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from exam_run import ROLES
from lcb_packet import packet
from swift_weights import require


def pending(db):
    rows = db.execute("""
        SELECT item, seed, group_concat(role), count(json_extract(row, '$.correct'))
        FROM results WHERE suite='lcb' GROUP BY item, seed ORDER BY seed, item
    """)
    groups = []
    for item, seed, roles, graded in rows:
        names = roles.split(",")
        require(seed in range(3) and set(names) <= set(ROLES), "Unexpected trial")
        require(graded == 0 or graded == len(ROLES), "Partial grade. Inspect this group.")
        if not graded and set(names) == set(ROLES):
            groups.append((item, seed))
    return groups


def prepare(root, item, seed):
    dest = root / "packets"
    dest.mkdir(mode=0o700, exist_ok=True)
    require(not dest.is_symlink(), "Unexpected packet directory")
    digests = []
    for role in ROLES:
        data = packet(root, item, role, seed)
        digest = sha256(json.dumps(data["key"], sort_keys=True).encode()).hexdigest()
        path = dest / (digest + ".json")
        if not path.exists():
            with path.open("x") as stream:
                json.dump(data, stream)
        require(not path.is_symlink() and json.loads(path.read_bytes()) == data,
                "Saved packet differs from source")
        digests.append(digest)
    return dict(item=item, seed=seed, packets=digests)


def groups(root):
    uri = (root / "matched.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return pending(db)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", type=int, choices=range(1, 33), metavar="N",
                        help="Write packets for up to N groups. Default only counts.")
    args = parser.parse_args()
    root = args.root.resolve()
    todo = groups(root)
    if args.prepare:
        for item, seed in todo[:args.prepare]:
            print(json.dumps(prepare(root, item, seed)))
    else:
        print(len(todo))
