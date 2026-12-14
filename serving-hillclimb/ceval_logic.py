"""One complete C-Eval subject, with pinned inputs and no saved completions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from draft_trace import guard
from paired import CFG, PORT, api, check, serve
from swift_weights import require

REV = "617524a00b307ff6f9933702f724131fe12ca7ce"
FILES = {"dev": "4bcad55d78cf043dd89047a82c611c12c8162cba60db9b529314cd332a1434c9",
         "val": "e6729770934549cd4d038a6c7ae9a1448728237a262e30db87225c775aaddd05"}
OPTIONS = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0,
               repetition_penalty=1.0, max_tokens=16384, reasoning_effort="xhigh")
ROLES = ("stock", "updated", "swift")


def items(folder):
    import pyarrow.parquet as pq
    def load(split, n):
        path = folder / (split + ".parquet")
        require(sha256(path.read_bytes()).hexdigest() == FILES[split], "Dataset digest mismatch")
        rows = pq.read_table(path, use_threads=False).to_pylist()
        require(len(rows) == n and len({r["id"] for r in rows}) == n, "Unexpected subject")
        return rows
    def question(row):
        return "问题：" + row["question"] + "\n选项：\n" + "\n".join(
            c + ". " + row[c] for c in "ABCD")
    demos = "\n\n".join(question(r) + "\n解析：" + r["explanation"] + "\n答案：" + r["answer"]
                         for r in load("dev", 5))
    prefix = ("以下是一些示例问题：\n\n" + demos + "\n\n\n以下是中国关于逻辑学的单项选择题，请选出其中的正确答案。"
              '你的回答的最后一行应该是这样的格式："答案：[LETTER]"（不带引号），其中 [LETTER] 是 A、B、C、D 中的一个。\n\n')
    return [(r["id"], prefix + question(r) + "\n", r["answer"]) for r in load("val", 22)]


def prediction(text):
    matches = re.findall("答案：([A-D])", text or "")
    return matches[-1] if matches else None


def audit(data, cases):
    role = data["role"]
    require(role in ROLES and data["identity"]["target"] == CFG["target_ids"][role]
            and data["identity"]["states"] == "exact" and data["settings"] == OPTIONS
            and data["dataset"] == REV and data["seed"] in range(5)
            and data.get("complete") is True and "invalid" not in data, "Invalid run")
    for record, (idx, prompt, answer) in zip(data["rows"], cases, strict=True):
        require(record["id"] == idx and record["prompt_hash"] == sha256(prompt.encode()).hexdigest()
                and record["correct"] is (record["prediction"] == answer)
                and record["finish"] in ("stop","length")
                and 0 <= record["thinking"] <= record["output"] <= OPTIONS["max_tokens"],
                "Unexpected result")
    require(len(cases)==22 and data["submitted"]==22, "Incomplete subject")
    return dict(correct=sum(x["correct"] for x in data["rows"]), total=22,
                output=sum(x["output"] for x in data["rows"]),
                thinking=sum(x["thinking"] for x in data["rows"]),
                truncated=sum(x["finish"]=="length" for x in data["rows"]))


def evaluate(args, cases):
    host = guard()
    data = dict(role=args.role, seed=args.seed, settings=OPTIONS, dataset=REV, rows=[], complete=False)
    with args.out.open("x") as f:
        try:
            with serve(args.role, data, exact_cache=True, verifier="all", ram_only=True) as warnings:
                for idx, prompt, answer in cases:
                    guard(host)
                    require(not warnings, "Host warning")
                    result = api(PORT,dict(OPTIONS, model=CFG["model"], seed=args.seed,
                                         messages=[dict(role="user",content=prompt)]))
                    usage, choice = result["usage"], result["choices"][0]
                    pred = prediction(choice["message"].get("content"))
                    row = dict(id=idx, prompt_hash=sha256(prompt.encode()).hexdigest(), prediction=pred,
                               correct=pred == answer, finish=choice["finish_reason"],
                               output=usage["completion_tokens"], input=usage["prompt_tokens"],
                               thinking=usage["completion_tokens_details"]["reasoning_tokens"])
                    data["rows"].append(row)
                    print(idx,row["correct"],row["output"],flush=True)
                    guard(host)
                    time.sleep(args.rest)
                status = api(PORT)
                require(check(status,args.role)==data["identity"], "Server changed")
                data["submitted"] = status["requests"]["submitted"]
                guard(host)
            data["complete"] = True
            data["summary"] = audit(data, cases)
            print(data["summary"],flush=True)
        except BaseException as e:
            data["invalid"] = type(e).__name__
            raise
        finally:
            data.pop("command",None)
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--role",choices=ROLES,default="updated")
    p.add_argument("--seed",type=int,choices=range(5),default=0)
    p.add_argument("--rest",type=int,choices=range(31),default=3)
    args = p.parse_args()
    cases = items(args.folder)
    if args.audit:
        print(audit(json.loads(args.out.read_text()),cases))
    else:
        evaluate(args,cases)
