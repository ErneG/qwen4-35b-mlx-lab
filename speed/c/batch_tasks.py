"""Run the same terminal fixtures and exact-answer tasks through batched MLX."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import time

from batch_verify import fingerprint, guard, load_model, pipeline, require
from draft_terminal import fixtures, task_steps
from panel import LOOKUP, valid_lookup
from profiles import PROFILES, select_profile
from work_quality import panel

CALL = re.compile(r"<tool_call>\s*<function=(\w+)>\s*<parameter=(\w+)>\s*"
                  r"([\w.-]+)\s*</parameter>\s*</function>\s*</tool_call>")


def reply(tok, tokens, stopped):
    close, = tok.encode("</think>", add_special_tokens=False)
    n = tokens.index(close) if close in tokens else len(tokens)
    text = tok.decode(tokens[n+1:]).strip()
    msg = dict(role="assistant", content=text, reasoning_content=tok.decode(tokens[:n]))
    finish = "stop" if stopped and n < len(tokens) else "length"
    match = CALL.fullmatch(text)
    if finish == "stop" and match:
        name, key, value = match.groups()
        fn = dict(name=name, arguments=json.dumps({key:value}))
        msg.update(content="", tool_calls=[dict(id=f"call-{fingerprint(tokens)[:12]}", type="function", function=fn)])
        finish = "tool_calls"
    return dict(choices=[dict(message=msg, finish_reason=finish)],
                usage=dict(completion_tokens=len(tokens), completion_tokens_details=dict(reasoning_tokens=n)))


def encode(tok, body):
    messages = deepcopy(body["messages"])
    for msg in messages:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            fn["arguments"] = json.loads(fn["arguments"])
    text = tok.apply_chat_template(messages, tools=body.get("tools"), tokenize=False,
                                   reasoning_effort=body["reasoning_effort"], add_generation_prompt=True)
    require(text.rstrip().endswith("<think>"), "Wrong reasoning template")
    return tok.encode(text, add_special_tokens=False)


def generate(lm, tok, requests, host, overlap):
    import mlx.core as mx
    from bench import engine, guard as memory_check
    eos = set(json.loads((engine.D/"generation_config.json").read_text())["eos_token_id"])
    close, = tok.encode("</think>", add_special_tokens=False)
    ids = [encode(tok, body) for body in requests]
    guard(host)
    start = time.monotonic()
    cache, token, hidden = pipeline(lm, ids, host, overlap)
    mx.eval(token, hidden)
    prefill = time.monotonic()-start
    outputs = [[] for _ in ids]
    live = list(range(len(ids)))
    stopped = [False]*len(ids)
    limit = requests[0]["max_tokens"]
    require(all(body["max_tokens"] == limit for body in requests), "Unequal budgets")
    for step in range(limit):
        if step % 16 == 0:
            guard(host)
            memory_check()
            if step % 256 == 0:
                print("decode", step, len(live), flush=True)
        if step:
            token = mx.argmax(lm(token, cache=cache).logits, axis=-1)
        if step == 3072:
            force = [requests[i].get("thinking_token_budget") == step and close not in outputs[i] for i in live]
            token = mx.where(mx.array(force)[:,None], mx.array(close,dtype=token.dtype), token)
        for i, t in zip(live, token[:,0].tolist(), strict=True):
            if t in eos:
                stopped[i] = True
            if not stopped[i]:
                outputs[i].append(t)
        if all(stopped):
            break
        if limit == 4096 and step % 32 == 31 and any(stopped[i] for i in live):
            keep = [j for j,i in enumerate(live) if not stopped[i]]
            index = mx.array(keep)
            for entry in cache:
                entry.filter(index)
            token = token[index]
            live = [live[j] for j in keep]
            mx.eval(token, [c.state for c in cache])
    audit = dict(inputs=fingerprint(ids), outputs=fingerprint(outputs), rows=len(ids), steps=step+1,
                 prefill_s=prefill, seconds=time.monotonic()-start, stopped=sum(stopped))
    print("turn", audit, flush=True)
    guard(host)
    return [reply(tok, row, end) for row, end in zip(outputs, stopped)], audit


def question(case):
    name, prompt, answer = case
    tools = [LOOKUP] if name == "tool" or name.startswith("tool/") else None
    kind = select_profile(prompt, tools)
    query, options = PROFILES[kind].apply(prompt, dict(max_tokens=4096, temperature=0))
    if kind == "reason":
        options["thinking_token_budget"] = 3072
    messages = [dict(role="user", content=query)]
    body = dict(options, messages=messages, tools=tools)
    result = yield body
    choice = result["choices"][0]
    if tools:
        if not valid_lookup(choice, name.partition("/")[2] or "main"):
            return dict(id=name, ok=False)
        msg = choice["message"]
        messages.extend([msg, dict(role="tool", tool_call_id=msg["tool_calls"][0]["id"], content=answer)])
        result = yield body
        choice = result["choices"][0]
    return dict(id=name, ok=choice["finish_reason"]=="stop" and choice["message"]["content"].strip()==answer)


def run(lm, tok, host, overlap, suite):
    if suite == "terminal":
        sessions = [task_steps(case) for case in fixtures()]
    else:
        sessions = [question(case) for case in panel(int(suite))]
    rows, turns = [], []
    start = time.monotonic()
    with ExitStack() as stack:
        live = {}
        for session in sessions:
            stack.callback(session.close)
            live[session] = next(session)
        while live:
            bodies = list(live.values())
            # Keep long retrieval prompts together to bound padding and cache growth.
            groups = [list(range(len(bodies)))]
            if suite != "terminal":
                groups = [[i for i,b in enumerate(bodies)
                           if (len(b["messages"][0]["content"]) > 4000) == long] for long in (False,True)]
            responses = [None]*len(bodies)
            for group in groups:
                if group:
                    replies, audit = generate(lm, tok, [bodies[i] for i in group], host, overlap)
                    turns.append(audit)
                    for i, response in zip(group, replies, strict=True):
                        responses[i] = response
            for session, response in zip(list(live), responses, strict=True):
                try:
                    live[session] = session.send(response)
                except StopIteration as done:
                    rows.append(done.value)
                    del live[session]
    return dict(mode="pipeline" if overlap else "greedy", rows=rows, turns=turns,
                seconds=time.monotonic()-start, passed=sum(r["ok"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--suite", choices=["terminal","5","6"], default="terminal")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    require(1 <= args.pairs <= 5, "Use one to five pairs")
    host = guard()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    data = dict(suite=args.suite, runs=[], deploy=False)
    with args.out.open("x") as f:
        try:
            lm, tok, data["identity"] = load_model(args.stock)
            guard(host)
            # Load lazy weights before either measured leg.
            pipeline(lm, [tok.encode("Reply OK."),tok.encode("Reply yes.")], host, False)
            if args.suite == "terminal" and args.pairs > 1:
                data["warmup"] = [run(lm, tok, host, overlap, args.suite) for overlap in (False, True)]
            for pair in range(args.pairs):
                for overlap in (bool(pair%2), not bool(pair%2)):
                    result = run(lm, tok, host, overlap, args.suite)
                    result["pair"] = pair
                    data["runs"].append(result)
                    print(result["mode"], result["passed"], result["seconds"], flush=True)
                    guard(host)
            def signature(r):
                return ([(t["inputs"],t["outputs"],t["stopped"]) for t in r["turns"]],
                        [(x["id"],x["ok"]) for x in r["rows"]])
            data["identical"] = all(signature(r)==signature(data["runs"][0]) for r in data["runs"])
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data,indent=2,allow_nan=False),file=f)
    if not data["identical"] or any(not r["ok"] for r in data["runs"][0]["rows"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
