"""Rebuild just the adapter matrices with the pinned lazy converter."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path.cwd() / "gguf-py"))
from gguf import GGUFWriter

reference = json.loads((ROOT / "adapter/gguf-check.json").read_text())
checked = set()


def compare(writer, *, progress=False):
    # The converter builds the full directory before it evaluates the weights.
    writer.write_ti_data_to_file()
    output, = writer.fout
    tensors, = writer.tensors
    writer.write_padding(output, output.tell())
    writer.flush()
    with Path(output.name).open("rb") as f:
        header = hashlib.file_digest(f, "sha256").hexdigest()
    if header != reference["header"] or len(tensors) != 912:
        raise ValueError(f"Different GGUF header {header}. Check the converter, metadata and tokenizer.")
    print("The header and directory of 912 tensors match.", flush=True)
    for name, digest in reference["tensors"].items():
        with tempfile.TemporaryFile() as temp:
            tensors[name].tensor.tofile(temp)
            temp.seek(0)
            if hashlib.file_digest(temp, "sha256").hexdigest() != digest:
                raise ValueError(f"Different Q8 bytes for {name}")
        checked.add(name)


if __name__ == "__main__":
    GGUFWriter.write_tensors_to_file = compare
    runpy.run_path(str(ROOT / "heretic/r6/convert_inline.py"), run_name="__main__")
    if len(checked) != 140:
        raise ValueError("Incomplete adapter verification")
    print("All 140 packed matrices match the reference. Unmodified weights were skipped.")
