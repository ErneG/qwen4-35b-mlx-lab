"""Rebuild Swift from official Qwen4 plus verified attention tensors on APFS.

Run with a scratch directory argument. Only download metadata and raw weights.
Never import files from the downloaded checkpoint. Requires the local Qwen4 base.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

REV = "b4be5d497ee6c2ac6312aa32f88fdfead364422e"
REPO = "ukisai/Swift-Qwen4-35B-A3B"
BASE = Path.home() / "models/Qwen4-35B-A3B"
DEST = BASE.with_name("Swift-Qwen4-35B-A3B-verified")
PROJ = re.compile(r"model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj)\.weight")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def fetch(path, url, span=None):
    if path.exists():
        return
    temp = path.with_suffix(".part")
    options = ["--max-filesize", "4194304"]
    if span:
        a, b = span
        options = ["--range", f"{a}-{b - 1}", "--max-filesize", str(b - a)]
    subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "4", "--max-time", "180",
                    *options, "-o", str(temp), url], check=True)
    require(not span or temp.stat().st_size == b - a, path)
    temp.replace(path)


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        require(0 < n <= 131064, path)
        raw = f.read(n)
    tensors = json.loads(raw)
    tensors.pop("__metadata__", None)
    return n + 8, tensors


def audit(scratch):
    scratch.mkdir(exist_ok=True, parents=True)
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/"
    fetch(scratch / "blobs.json", f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true")
    fetch(scratch / "index.json", url + "model.safetensors.index.json")
    fetch(scratch / "config.json", url + "config.json")
    meta = json.loads((scratch / "blobs.json").read_text())
    require(meta["sha"] == REV, "revision mismatch")
    require((scratch / "config.json").read_bytes() == (BASE / "config.json").read_bytes(), "config changed")
    files = {f["rfilename"]: f for f in meta["siblings"]}
    index = json.loads((scratch / "index.json").read_text())["weight_map"]
    base = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    require(index.keys() == base.keys() and len(base) == 1466, "tensor index")
    local = {f: header(BASE / f) for f in set(base.values())}
    names = sorted(set(index.values()))
    require(len(names) == 34, "shard count")
    changes = sorted(k for k in index if PROJ.fullmatch(k))
    require(len(changes) == 130, "projection count")

    def get_header(name):
        require(re.fullmatch(r"model-\d+-(of-\d+|weights)\.safetensors", name), name)
        p = scratch / (name + ".header")
        fetch(p, url + name, (0, 131072))
        n, desc = header(p)
        require(desc.keys() == {k for k in index if index[k] == name}, name)
        for k, info in desc.items():
            ref = local[base[k]][1][k]
            a, b = info["data_offsets"]
            i, j = ref["data_offsets"]
            require((info["shape"], info["dtype"], b-a) == (ref["shape"], ref["dtype"], j-i), k)
        return name, (n, desc)

    def download(k):
        name = index[k]
        n, desc = remote[name]
        a, b = desc[k]["data_offsets"]
        fetch(scratch / (k + ".bf16"), url + name, (n+a, n+b))

    with ThreadPoolExecutor(3) as pool:
        remote = dict(pool.map(get_header, names))
        list(pool.map(download, changes))

    hashes = {}
    for name in names:
        n, desc = remote[name]
        digest = hashlib.sha256((scratch / (name + ".header")).read_bytes()[:n])
        pos = 0
        for k, info in sorted(desc.items(), key=lambda item: item[1]["data_offsets"][0]):
            a, b = info["data_offsets"]
            require(a == pos, k)
            pos = b
            start, entries = local[base[k]]
            with (BASE / base[k]).open("rb") as src:
                src.seek(start + entries[k]["data_offsets"][0])
                if k in changes:
                    data = (scratch / (k + ".bf16")).read_bytes()
                    require(len(data) == b-a and data != src.read(b-a), k)
                    digest.update(data)
                else:
                    left = b-a
                    while left:
                        buf = src.read(min(left, 8 * 1024**2))
                        require(buf, k)
                        digest.update(buf)
                        left -= len(buf)
        hashes[name] = digest.hexdigest()
        require(hashes[name] == files[name]["lfs"]["sha256"], name)
    return base, local, {"revision": REV, "changed": changes, "digests": hashes}


def build(scratch):
    base, local, manifest = audit(scratch)
    if DEST.exists():
        saved = json.loads((DEST / "swift-verified.json").read_text())
        require(saved["digests"] == manifest["digests"] and sorted(saved["changed"]) == manifest["changed"],
                "different existing build")
        print("Verified source hashes. Existing build left intact.")
        return
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        folder = Path(tmp) / DEST.name
        folder.mkdir()
        for name, (offset, records) in local.items():
            dest = folder / name
            subprocess.run(["cp", "-c", BASE / name, dest], check=True)
            with dest.open("r+b") as out:
                for k in manifest["changed"]:
                    if base[k] == name:
                        out.seek(offset + records[k]["data_offsets"][0])
                        out.write((scratch / (k + ".bf16")).read_bytes())
        for name in ("config.json", "model.safetensors.index.json", "generation_config.json"):
            shutil.copyfile(BASE / name, folder / name)
        shutil.copytree(BASE / "tokenizer-compat", folder / "tokenizer-compat")
        (folder / "swift-verified.json").write_text(json.dumps(manifest, indent=2))
        folder.rename(DEST)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
