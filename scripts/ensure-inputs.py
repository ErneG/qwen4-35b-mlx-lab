"""Check the model files against the hashes from the pinned upstream repositories."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "models")
    parser.add_argument("--full", action="store_true", help="Read all shards even on slow disks")
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).parent.parent / "adapter/upstream.json").read_text())
    for directory, model in manifest.items():
        for item in model["files"]:
            path = args.root / directory / item["name"]
            if path.stat().st_size != item["size"]:
                raise ValueError(f"Wrong size for {path}")
            if not args.full and path.stat().st_size > 1024**3:
                continue
            with path.open("rb") as stream:
                if "sha256" in item:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                    expected = item["sha256"]
                else:
                    actual = hashlib.sha1(f"blob {item['size']}\0".encode() + stream.read()).hexdigest()
                    expected = item["git_blob"]
            if actual != expected:
                raise ValueError(f"Digest mismatch for {path}")
        print(directory, len(model["files"]), "files passed", "full checks" if args.full else "size checks and small-file hashes")


if __name__ == "__main__":
    main()
