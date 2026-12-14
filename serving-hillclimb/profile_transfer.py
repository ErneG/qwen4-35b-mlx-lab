"""Test the optional integer policy in mixed tasks and on new question families."""
import argparse
import json
from pathlib import Path
import time

from draft_trace import guard
from paired import CFG, PORT, api, check, one, serve
from panel import LOOKUP, valid_lookup
from profiles import prepare, select_profile
from swift_weights import require
from work_quality import fingerprint, panel

POLICIES = ("auto", "indexed")


def schedule(suite):
    if suite == "transfer":
        from transfer_cases import blocks
        groups = list(blocks())
        require(len(groups) == 5 and all(len(g) == 12 for g in groups), "Unexpected transfer set")
        require(all(select_profile(p) == "integer" for group in groups for _,p,_ in group),
                "Non-integer transfer case")
    else:
        require(suite in ("5","6"), "Unknown panel")
        groups = [panel(int(suite))]
    tasks = [case for group in groups for case in group]
    require(len(set(t[0] for t in tasks)) == len(tasks), "Repeated task ID")
    for index, group in enumerate(groups):
        for policy in POLICIES[::-1 if (index + (suite=="6")) % 2 else 1]:
            yield index, policy, group


def prepare_case(case, policy):
    name,prompt,_ = case
    tools = [LOOKUP] if name == "tool" or name.startswith("tool/") else None
    kind = select_profile(prompt, tools)
    if kind == "integer" and policy == "indexed":
        kind = "integer-indexed"
    body = prepare(dict(CFG["settings"], tools=tools, messages=[dict(role="user",content=prompt)]),
                   kind,reserve=True)
    body.pop("tools")
    return kind, body.pop("messages")[0]["content"], body


def run_case(case, policy, request):
    kind, prompt, options = prepare_case(case,policy)
    name,_,answer = case
    replies = []
    def observe(body):
        reply = request(body)
        choice = reply["choices"][0]
        msg = choice["message"]
        replies.append(dict(finish_reason=choice["finish_reason"],
                            message=dict(content=(msg.get("content") or "").strip(),
                                         tool_calls=msg.get("tool_calls") or [])))
        return reply
    row = one(name,prompt,answer,options,observe)
    return dict(row,profile=kind,inputs=fingerprint([prompt,options]), replies=replies)


def audit(data):
    role = data["role"]
    require(role in ("stock","updated") and "invalid" not in data and data["deploy"] is False
            and data["identity"]["target"] == CFG["target_ids"][role]
            and data["identity"]["states"] == "exact" and data["verifier"]=="all", "Wrong model or run")
    metrics = {k:dict(missed=[], input=0, output=0, thinking=0, cached=0, passed=0) for k in POLICIES}
    submitted = 2
    for run,(idx,policy,cases) in zip(data["runs"], schedule(data["suite"]), strict=True):
        require((run["block"],run["policy"],run["tasks"]) == (idx,policy,fingerprint(cases)),
                "Changed workload or order")
        m = metrics[policy]
        for row,case in zip(run["rows"],cases,strict=True):
            name,_,answer = case
            kind,prompt,options = prepare_case(case,policy)
            require(row["id"] == name and row["profile"] == kind and
                    row["inputs"] == fingerprint([prompt,options]), "Changed input")
            replies = row["replies"]
            tool = name == "tool" or name.startswith("tool/")
            valid = tool and valid_lookup(replies[0],name.partition("/")[2] or "main")
            require(len(replies)==len(row["calls"])==1+int(valid), "Missing turn or extra retry")
            ok = ((not tool or valid) and replies[-1]["finish_reason"]=="stop"
                  and replies[-1]["message"]["content"]==answer)
            require(row["ok"] is ok, "Wrong score")
            if ok:
                m["passed"] += 1
            else:
                m["missed"].append(name)
            for reply,call in zip(replies,row["calls"],strict=True):
                require(call["finish"]==reply["finish_reason"] and 0<=call["cached"]<=call["input"]
                        and 0<=call["thinking"]<=call["output"]<=4096, "Invalid token counts")
                for key in ("input","output","thinking","cached"):
                    m[key] += call[key]
                submitted += 1
    require(submitted == data["submitted"], "Unexpected traffic")
    base,trial = (set(metrics[k]["missed"]) for k in POLICIES)
    return dict(metrics=metrics,lost=sorted(trial-base),gained=sorted(base-trial),timing=None,deploy=False)


def measure(data,host):
    role = data["role"]
    with serve(role,data,exact_cache=True,verifier="all",ram_only=True) as problems:
        def request(body):
            require(not problems,"Host warning")
            guard(host)
            return api(PORT,body)
        for effort in ("xhigh","low"):
            request(dict(model=CFG["model"], max_tokens=16,temperature=0,reasoning_effort=effort,
                         messages=[dict(role="user",content="Reply only OK.")]))
        for i,policy,cases in schedule(data["suite"]):
            trial = dict(block=i,policy=policy,tasks=fingerprint(cases),rows=[])
            data["runs"].append(trial)
            for case in cases:
                row = run_case(case,policy,request)
                trial["rows"].append(row)
                print(policy,row["id"],row["ok"],flush=True)
                guard(host)
                if data.get("case_rest_s"):
                    time.sleep(data["case_rest_s"])
            time.sleep(data.get("rest_s", 3))
        status = api(PORT)
        require(check(status,role,verifier="all")==data["identity"],"Changed model")
        data.update(memory_end=status["memory_pressure"],submitted=status["requests"]["submitted"])
        guard(host)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--suite",choices=["5","6","transfer"],required=True)
    parser.add_argument("--stock",action="store_true")
    parser.add_argument("--rest", type=int, choices=range(3,61), default=3, metavar="SECONDS")
    parser.add_argument("--case-rest", type=int, choices=range(11), default=0, metavar="SECONDS")
    args = parser.parse_args()
    host = guard()
    data = dict(role="stock" if args.stock else "updated",suite=args.suite,runs=[],verifier="all",
                rest_s=args.rest, case_rest_s=args.case_rest, deploy=False)
    with args.out.open("x") as f:
        try:
            measure(data,host)
            data["summary"] = audit(data)
            print(data["summary"],flush=True)
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            data.pop("command",None)
            print(json.dumps(data,indent=2,allow_nan=False),file=f)


if __name__=="__main__":
    main()
