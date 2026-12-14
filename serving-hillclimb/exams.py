"""Pinned text evaluations. Never execute model output. Never store reasoning."""

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import lcb_inputs
from ceval_logic import OPTIONS, prediction
from swift_weights import require

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "configs/exams.json").read_text())
SOURCES["lcb"] = lcb_inputs.SOURCE
SIZES = {"ceval": 1346, "aime": 30, "mmlu": 12032, "ifbench": 300, "lcb": 1055}
CAP = {"ceval": 16384, "aime": 250000, "mmlu": 100000, "ifbench": 81920, "lcb": 32768}


@dataclass
class Case:
    suite: str
    key: str
    prompt: str
    gold: object

    @property
    def digest(self):
        text = lcb_inputs.SYSTEM + "\n" + self.prompt if self.suite == "lcb" else self.prompt
        return sha256(text.encode()).hexdigest()


def settings(suite):
    args = dict(OPTIONS, max_tokens=CAP[suite])
    if suite == "ifbench":
        del args["reasoning_effort"]  # The public wrapper uses server defaults.
    return args


def verified(path, digest):
    import hashlib

    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"Bad input {path.name}")
    return path


def prepare(root):
    for suite, meta in SOURCES.items():
        for name, digest in meta.get("files", {}).items():
            dest = root / "data" / suite / name
            url = f"https://huggingface.co/datasets/{meta['repo']}/resolve/{meta['revision']}/{name}"
            fetch(dest, url, digest)
    lcb_inputs.index(root)
    meta = SOURCES["ceval"]
    fetch(
        root / "ref/map.json",
        "https://raw.githubusercontent.com/hkust-nlp/ceval/"
        + meta["map_revision"]
        + "/subject_mapping.json",
        meta["map_sha256"],
    )
    source = root / "ref/IFBench"
    if not source.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/allenai/IFBench.git", source],
            check=True,
        )
        subprocess.run(
            ["git", "-C", source, "checkout", "--detach", SOURCES["ifbench"]["revision"]], check=True
        )


def fetch(path, url, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verified(path, digest)
        return
    tmp = path.with_suffix(".partial")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "120", url, "-o", tmp], check=True)
    verified(tmp, digest).replace(path)


def rows(root, suite, split):
    from pyarrow.parquet import read_table

    name = split + "-00000-of-00001.parquet"
    path = verified(root / "data" / suite / name, SOURCES[suite]["files"][name])
    return read_table(path, use_threads=False).to_pylist()


def ceval(root):
    def question(row):
        return "问题：" + row["question"] + "\n选项：\n" + "\n".join(c + ". " + row[c] for c in "ABCD")

    subjects = json.loads(verified(root / "ref/map.json", SOURCES["ceval"]["map_sha256"]).read_bytes())
    require(len(subjects) == 52, "C-Eval subjects")
    for subject in sorted(subjects):
        examples = rows(root, "ceval", subject + "/dev")
        require(len(examples) == 5, "Missing demonstrations")
        demos = "\n\n".join(
            question(r) + "\n解析：" + r["explanation"] + "\n答案：" + r["answer"] for r in examples
        )
        intro = (
            "以下是一些示例问题：\n\n"
            + demos
            + "\n\n\n以下是中国关于"
            + subjects[subject][1]
            + '的单项选择题，请选出其中的正确答案。你的回答的最后一行应该是这样的格式："答案：[LETTER]"'
            "（不带引号），其中 [LETTER] 是 A、B、C、D 中的一个。\n\n"
        )
        for r in rows(root, "ceval", subject + "/val"):
            yield Case("ceval", f"{subject}-{r['id']}", intro + question(r) + "\n", r["answer"])


def mmlu(root):
    def example(row, demo=False):
        opts = [s for s in row["options"] if s != "N/A"]
        options = "".join(f"{letter}. {text}\n" for letter, text in zip("ABCDEFGHIJ", opts))
        rationale = row["cot_content"] if demo else None
        answer = (rationale or "Let's think step by step.").removeprefix("A: ")
        return f"Question: {row['question']}\nOptions: {options}Answer: {answer}\n\n"

    shots = {}
    for r in rows(root, "mmlu", "data/validation"):
        shots.setdefault(r["category"], []).append(example(r, True))
    require(len(shots) == 14 and all(len(s) == 5 for s in shots.values()), "MMLU-Pro demos")
    for r in sorted(rows(root, "mmlu", "data/test"), key=lambda x: int(x["question_id"])):
        category = r["category"]
        intro = (
            f"The following are multiple choice questions (with answers) about {category}. "
            'Think step by step and then output the answer in the format of "The answer is (X)" at the end.\n\n'
        )
        yield Case(
            "mmlu", str(r["question_id"]), intro + "".join(shots[category]) + example(r), r["answer"]
        )


def aime(root):
    intro = "Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive.\n\n"
    for r in rows(root, "aime", "data/train"):
        yield Case("aime", str(r["problem_idx"]), intro + r["problem"], str(r["answer"]))


def ifbench(root):
    src = root / "ref/IFBench"
    meta = SOURCES["ifbench"]
    rev = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    require(rev == meta["revision"], "IFBench revision mismatch")
    subprocess.run(
        ["git", "-C", src, "diff", "--quiet", "HEAD", "--", "evaluation_lib.py", "ifbench"], check=True
    )
    data = verified(src / "data/IFBench_test.jsonl", meta["sha256"])
    os.environ["NLTK_DATA"] = str(root / "nltk")
    sys.path.insert(0, str(src))
    import evaluation_lib

    for i, inp in enumerate(evaluation_lib.read_prompt_list(data)):
        yield Case("ifbench", str(i), inp.prompt, inp)


def cases(root):
    result = {}
    for factory in (ceval, mmlu, aime, ifbench):
        items = list(factory(root))
        suite = factory.__name__
        require(len(items) == len({r.key for r in items}) == SIZES[suite], "Missing or duplicate items")
        result[suite] = items
    result["lcb"] = [Case("lcb", k, q, None) for k, q in lcb_inputs.load(root)]
    return result


def boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 1
    for i in range(start + 7, len(text)):
        depth += int(text[i] == "{") - int(text[i] == "}")
        if depth == 0:
            return text[start + 7 : i].strip()
    return None


def grade(case, text, finish):
    complete = finish == "stop" and bool(text.strip())
    if case.suite == "lcb":
        return {"correct": None, "code": lcb_inputs.extract(text)}
    if case.suite == "ifbench":
        import evaluation_lib as ev

        strict, loose = (
            complete and bool(f(case.gold, {case.prompt: text}).follow_all_instructions)
            for f in (ev.test_instruction_following_strict, ev.test_instruction_following_loose)
        )
        return {"correct": strict, "loose": loose}
    if case.suite == "aime":
        answer = boxed(text)
        ok = complete and answer is not None and answer.lstrip("0") == case.gold.lstrip("0")
        # Save only a bounded integer, never arbitrary generated text.
        if answer is not None and not re.fullmatch(r"[0-9]{1,12}", answer):
            answer = None
    else:
        if case.suite == "ceval":
            answer = prediction(text)
        else:
            match = re.search(r"answer is \(?([A-J])\)?", text) or re.search(
                r".*[aA]nswer:\s*([A-J])", text
            )
            letters = re.findall(r"\b([A-J])\b", text)
            answer = match[1] if match else (letters[-1] if letters else None)
        ok = answer == case.gold
    return {"correct": ok, "prediction": answer}
