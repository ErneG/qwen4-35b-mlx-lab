"""Verify the stored Swift tensors against the pinned public shard hashes offline."""
import hashlib
import json
from pathlib import Path
import sys

from swift_weights import DEST, REV, header, require


def verify(scratch):
    manifest = json.loads((DEST / "swift-verified.json").read_text())
    remote = json.loads((scratch / "blobs.json").read_text())
    require(remote["sha"] == manifest["revision"] == REV, "wrong revision")
    published = {entry["rfilename"]: entry["lfs"]["sha256"] for entry in remote["siblings"]
                 if entry["rfilename"] in manifest["digests"]}
    require(len(published) == 34 and published == manifest["digests"], "digest list")
    index = json.loads((DEST / "model.safetensors.index.json").read_text())["weight_map"]
    files = {f: header(DEST / f) for f in set(index.values())}
    seen = set()
    for name, expected in sorted(published.items()):
        prefix = scratch / (name + ".header")
        n, tensors = header(prefix)
        digest = hashlib.sha256(prefix.read_bytes()[:n])
        pos = 0
        for key, info in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
            origin = index[key]
            offset, desc = files[origin]
            start, end = desc[key]["data_offsets"]
            require(key not in seen and info["data_offsets"] == [pos, pos + end - start], key)
            require(all(desc[key][k] == info[k] for k in ("dtype", "shape")), key)
            seen.add(key)
            pos += end - start
            with (DEST / origin).open("rb") as src:
                src.seek(offset + start)
                remaining = end - start
                while remaining:
                    data = src.read(min(remaining, 8 * 1024**2))
                    require(data, key)
                    digest.update(data)
                    remaining -= len(data)
        require(digest.hexdigest() == expected, name)
    require(seen == index.keys() and len(seen) == 1466, "tensor index")
    print(f"Verified {len(seen)} local tensors against all {len(published)} published SHA-256 digests.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
