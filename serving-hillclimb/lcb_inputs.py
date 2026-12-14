"""Read only the public problem text from LiveCodeBench v6. No code execution."""

import hashlib
import json
import sqlite3
from pathlib import Path

from swift_weights import require

SOURCE = json.loads((Path(__file__).parent / "configs/lcb.json").read_text())
# LiveCodeBench 28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24, see third_party/LiveCodeBench.LICENSE.
SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all tests."
)


def prompt(question, starter):
    if starter:
        rule = (
            "You will use the following starter code to write the solution to the problem "
            "and enclose your code within delimiters."
        )
    else:
        rule = (
            "Read the inputs from stdin solve the problem and write the answer to stdout "
            "(do not directly test on the sample inputs). Enclose your code within delimiters as follows. "
            "Ensure that when the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
        )
        starter = "# YOUR CODE HERE"
    fence = chr(96) * 3
    return (
        f"### Question:\n{question}\n\n### Format: {rule}\n{fence}python\n{starter}\n{fence}\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )


def extract(text):
    lines = text.split("\n")
    marks = [i for i, line in enumerate(lines) if chr(96) * 3 in line]
    return "\n".join(lines[marks[-2] + 1 : marks[-1]]) if len(marks) >= 2 else ""


def index(root):
    data = root / "data/lcb"
    db = sqlite3.connect(data / "index.sqlite")
    with db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS inputs(id TEXT PRIMARY KEY, file TEXT, offset INTEGER,"
            "size INTEGER, content TEXT, starter TEXT)"
        )
        db.execute("DELETE FROM inputs")
        for name, expected in SOURCE["files"].items():
            digest = hashlib.sha256()
            with (data / name).open("rb") as f:
                pos = 0
                for line in f:
                    digest.update(line)
                    x = json.loads(line)
                    db.execute(
                        "INSERT INTO inputs VALUES(?,?,?,?,?,?)",
                        (
                            str(x["question_id"]),
                            name,
                            pos,
                            len(line),
                            x["question_content"],
                            x["starter_code"],
                        ),
                    )
                    pos += len(line)
            require(digest.hexdigest() == expected, "Changed LiveCodeBench data")
        require(
            db.execute("SELECT COUNT(*) FROM inputs").fetchone() == (1055,), "Incomplete LiveCodeBench"
        )
    db.close()


def entries(root):
    db = sqlite3.connect((root / "data/lcb/index.sqlite").as_uri() + "?mode=ro", uri=True)
    records = list(db.execute("SELECT id,file,offset,size,content,starter FROM inputs ORDER BY id"))
    db.close()
    digest = hashlib.sha256(json.dumps(records).encode()).hexdigest()
    require(
        len(records) == 1055
        and digest == "132d717f52c142eceb645feccfb37acdbe880ec176ade9b16218ae362f8bbb80",
        "Wrong LiveCodeBench index. Repeat preparation.",
    )
    return records


def load(root):
    return [(k, prompt(q, s)) for k, _, _, _, q, s in entries(root)]
