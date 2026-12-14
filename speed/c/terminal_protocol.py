"""Check single-call generation on unchanged local terminal fixtures. No service changes."""
import argparse
from functools import partial
import json
import os
import re
from pathlib import Path
import sys
from unittest.mock import patch

import batch_tasks
from batch_verify import guard, load_model, require
import nax_tasks


def allowed(body, match):
    """Only support a single string argument from a closed set."""
    if not match or body.get("parallel_tool_calls") is not False:
        return False
    name, key, value = match.groups()
    functions = [t["function"] for t in body.get("tools") or []
                 if t.get("type") == "function" and t.get("function", {}).get("name") == name]
    if len(functions) != 1:
        return False
    params = functions[0].get("parameters", {})
    properties = params.get("properties", {})
    spec = properties.get(key, {})
    return (params.get("type") == "object" and params.get("required") == [key]
            and params.get("additionalProperties") is False and set(properties) == {key}
            and spec.get("type") == "string" and isinstance(spec.get("enum"), list)
            and value in spec["enum"])


def shape(text):
    """Record the reply format only. Never return text or arguments."""
    if batch_tasks.CALL.fullmatch(text):
        return "one"
    if text.count("<tool_call>") > 1:
        return "multiple"
    if "<tool_call>" in text:
        return "mixed" if batch_tasks.CALL.search(text) else "malformed"
    return "text" if text else "empty"


def call_paths(tok, body):
    """Encode all legal actions for a serial tool with one enumerated argument."""
    tools = body.get("tools") or []
    if len(tools) != 1 or body.get("parallel_tool_calls") is not False:
        return []
    fn = tools[0].get("function", {})
    props = fn.get("parameters", {}).get("properties", {})
    if len(props) != 1:
        return []
    key, spec = next(iter(props.items()))
    values = spec.get("enum")
    if not isinstance(values, list) or not values:
        return []
    paths = []
    for value in values:
        if not isinstance(value, str) or not re.fullmatch(r"[\w.-]+", value):
            return []
        text = (f"<tool_call>\n<function={fn.get('name')}>\n<parameter={key}>\n{value}\n"
                "</parameter>\n</function>\n</tool_call>")
        if not allowed(body, batch_tasks.CALL.fullmatch(text)):
            return []
        path = tok.encode(text, add_special_tokens=False)
        require(tok.decode(path) == text and tok.decode(path[:1]) == "<tool_call>"
                and tok.decode(path[-1:]) == "</tool_call>", "Tool template did not round-trip")
        paths.append(path)
    return paths


class Turn:
    def __init__(self, tok, requests, serial):
        self.tok = tok
        self.requests = requests
        self.serial = serial
        self.close, = tok.encode("</think>", add_special_tokens=False)
        self.end, = tok.encode("</tool_call>", add_special_tokens=False)
        self.records = []
        self.boundaries = set()
        self.constrained = set()
        self.paths = {}
        self.consume = nax_tasks.consume
        self.reply = batch_tasks.reply

    def close_function(self, outputs, stops):
        """Only the outer delimiter is legal after one complete serial function."""
        selected = {}
        for i, row in enumerate(outputs):
            if stops[i] or row.count(self.close) != 1:
                continue
            text = self.tok.decode(row[row.index(self.close)+1:]).strip()
            if text.endswith("</function>") and allowed(
                    self.requests[i], batch_tasks.CALL.fullmatch(text + "</tool_call>")):
                selected[i] = [self.end]
                self.constrained.add(i)
        return selected

    def grammar(self, outputs, stops):
        """Start only when the model opens a call as its first visible text."""
        selected = {}
        for i, row in enumerate(outputs):
            if stops[i] or row.count(self.close) != 1:
                continue
            visible = row[row.index(self.close)+1:]
            if not visible:
                continue
            if i not in self.paths:
                self.paths[i] = call_paths(self.tok, self.requests[i])
            paths = self.paths[i]
            if not paths or paths[0][0] not in visible:
                continue
            start = visible.index(paths[0][0])
            if self.tok.decode(visible[:start]).strip():
                continue
            prefix = visible[start:]
            allowed_ids = sorted({p[len(prefix)] for p in paths
                                  if len(p) > len(prefix) and p[:len(prefix)] == prefix})
            require(allowed_ids, "Generated call left the tool grammar")
            selected[i] = allowed_ids
            self.constrained.add(i)
        return selected

    def append(self, outputs, stops, i, tokens, eos):
        if not self.serial or self.end not in tokens:
            return self.consume(outputs, stops, i, tokens, eos)
        # A verifier may deliver two tokens. Handle the delimiter before its successor.
        for token in tokens:
            if stops[i]:
                return None
            stop = self.consume(outputs, stops, i, [token], eos)
            if stop is not None:
                return stop
            row = outputs[i]
            if token != self.end or row.count(self.close) != 1:
                continue
            text = self.tok.decode(row[row.index(self.close)+1:]).strip()
            if allowed(self.requests[i], batch_tasks.CALL.fullmatch(text)):
                # The delimiter belongs to the emitted call. Never invent an EOS token.
                stops[i] = len(row)
                self.boundaries.add(i)
                return self.end
        return None

    def classify(self, tok, tokens, stopped):
        reply = self.reply(tok, tokens, stopped)
        index = len(self.records)
        kind = "unfinished"
        if stopped and self.close in tokens:
            kind = shape(tok.decode(tokens[tokens.index(self.close)+1:]).strip())
        boundary = index in self.boundaries
        if boundary:
            require(kind == "one" and reply["choices"][0]["finish_reason"] == "tool_calls",
                    "Unrecognized serial call")
        self.records.append(dict(kind=kind, boundary=boundary))
        return reply


def generate(lm, tok, requests, host, overlap, *, mode, draft, paced):
    turn = Turn(tok, requests, mode != "control")
    constraint = {"constrained":turn.close_function, "grammar":turn.grammar}.get(mode)
    with patch.object(nax_tasks, "consume", turn.append), patch.object(batch_tasks, "reply", turn.classify):
        replies, info = nax_tasks.generate(lm, tok, requests, host, overlap, draft=draft, paced=paced,
                                          constrain=constraint)
    if constraint:
        require(turn.constrained <= turn.boundaries, "Constrained delimiter did not finish a valid call")
        info["constrained"] = sorted(turn.constrained)
    info["formats"] = turn.records
    return replies, info


def run(lm, tok, host, mode, draft=None, *, paced=False):
    generate_turn = partial(generate, mode=mode, draft=draft, paced=paced)
    with patch.object(batch_tasks, "generate", generate_turn):
        result = batch_tasks.run(lm, tok, host, False, "terminal")
    result["mode"] = mode
    return result


def audit(data):
    require("invalid" not in data and data["deploy"] is False, "Interrupted or unsupported run")
    saved = nax_tasks.read("expo-nax-terminal-single")
    reference = saved["runs"][0]
    identities = [saved["identity"], dict(model=saved["identity"]["model"], adapter=None, embedding="mapped")]
    require(data["identity"] == identities[int(data["stock"])], "Wrong target")
    fixtures = {r["id"]: r["fixture"] for r in reference["rows"]}
    required = {case[0]:case[4] for case in batch_tasks.fixtures()}
    require(required.keys() == fixtures.keys(), "Different terminal tasks")
    expected = ["control","serial"] if data["mode"] == "both" else [data["mode"]]
    require(expected in (["control"],["serial"],["control","serial"],["constrained"],["grammar"])
            and [r["mode"] for r in data["runs"]] == expected, "Missing run")
    reports = {}
    for run in data["runs"]:
        rows, turns, mode = run["rows"], run["turns"], run["mode"]
        solved = nax_tasks.solved(rows, set(fixtures))
        require({r["id"]:r["fixture"] for r in rows} == fixtures and len(solved) == run["passed"]
                and turns and turns[0]["inputs"] == reference["turns"][0]["inputs"], "Changed workload")
        require(all(1 <= r["calls"] <= 7 and
                    (len(r["actions"]) == r["calls"]-1 or len(r["actions"]) == r["calls"] == 7)
                    and (not r["ok"] or (r["actions"] == required[r["id"]]
                    and not r["invalid"] and not r["failed"]))
                    for r in rows), "Bad task record")
        require([t["rows"] for t in turns] ==
                [sum(r["calls"] > j for r in rows) for j in range(max(r["calls"] for r in rows))],
                "Missing terminal turn")
        counts = {}
        boundaries = 0
        constrained = 0
        for turn in turns:
            nax_tasks.check_turn(turn,1024)
            require(len(turn["formats"]) == turn["rows"], "Missing format")
            if mode in ("constrained","grammar"):
                indices = turn["constrained"]
                require(type(data["nax"]) is bool and indices == sorted(set(indices))
                        and all(type(i) is int and 0 <= i < turn["rows"] and turn["formats"][i]["boundary"]
                                for i in indices), "Invalid constrained call")
                constrained += len(indices)
            else:
                require("constrained" not in turn, "Unexpected constraint")
            for record in turn["formats"]:
                kind = record["kind"]
                require(kind in {"one","multiple","mixed","malformed","text","empty","unfinished"}
                        and type(record["boundary"]) is bool, "Invalid format")
                counts[kind] = counts.get(kind, 0) + 1
                if record["boundary"]:
                    require(mode in ("serial","constrained","grammar") and kind == "one", "Invalid stop")
                    boundaries += 1
            if mode == "grammar":
                require(indices == [i for i,f in enumerate(turn["formats"]) if f["boundary"]]
                        and all(turn["ends"][i] == 248059 for i in indices),
                        "Grammar call did not end at the Qwen4 tool delimiter")
        if mode == "grammar":
            require(constrained == sum(len(r["actions"]) for r in rows),
                    "Unaccounted terminal action")
        reports[mode] = dict(solved=sorted(solved), formats=counts, boundaries=boundaries,
                             complete=all(t["stopped"] == t["rows"] for t in turns),
                             saved_tokens_match=None if data["stock"] else
                             nax_tasks.signature(run) == nax_tasks.signature(reference))
        if mode in ("constrained","grammar"):
            reports[mode]["constrained"] = constrained
    return dict(reports=reports, timing=None, deploy=False)


def compare_serial(greedy, candidate):
    """Compare two independent runs with the same single-call stop rule."""
    mode = "serial" if greedy["mode"] == "both" else greedy["mode"]
    require(mode in ("serial","constrained","grammar"), "Missing serial policy")
    for record, use_draft in ((greedy, False), (candidate, True)):
        require(record.get("nax") is use_draft and record.get("correctness_only") is True
                and record["identity"] == greedy["identity"] and record["runs"][-1]["mode"] == mode,
                "Need matching greedy and speculative serial results")
    reports = [audit(record)["reports"][mode] for record in (greedy, candidate)]
    ref, trial = [record["runs"][-1] for record in (greedy, candidate)]
    def outcomes(run):
        return {r["id"]: {key:value for key,value in r.items() if key not in ("seconds","first_action_s")}
                for r in run["rows"]}
    same = ref["turns"] == trial["turns"] and outcomes(ref) == outcomes(trial)
    solved = set(reports[1]["solved"])
    complete = all(r["complete"] and r["boundaries"] > 0 for r in reports)
    return dict(exact=same, complete=complete, solved=sorted(solved),
                lost_vs_control=sorted(set(reports[0]["solved"])-solved),
                serial_pass=complete and same and solved == set(nax_tasks.TERMINAL),
                deploy=False, timing=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--compare-nax", type=Path, help="Compare against a second serial run with --nax.")
    parser.add_argument("--mode", choices=("both","control","serial","constrained","grammar"), default="both")
    parser.add_argument("--stock", action="store_true")
    parser.add_argument("--nax", action="store_true")
    parser.add_argument("--paced", action="store_true", help="Allow cooling between windows")
    args = parser.parse_args()
    require(bool(args.out) != bool(args.audit), "Choose a new output file or --audit")
    require(not args.compare_nax or args.audit, "Supply the greedy result with --audit")
    if args.audit:
        data = json.loads(args.audit.read_text())
        if args.compare_nax:
            result = compare_serial(data, json.loads(args.compare_nax.read_text()))
            print(json.dumps(result, indent=2))
            if not result["serial_pass"]:
                raise SystemExit(2)
            return
    else:
        require("MLX_GATED_DELTA_CHUNK" not in os.environ, "Use default recurrence")
        host = guard()
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        import mlx.core as mx
        from bench import guard as memory_check
        # Loading the mapped embedding adds speed/a ahead of this directory.
        # Resolve the batch draft and its parity module before that change.
        from native_mtp import BF16, Qwen4ExpMTPSplitter
        data = dict(mode=args.mode, stock=args.stock, nax=args.nax, paced=args.paced, deploy=False,
                    correctness_only=True, runs=[])
        with args.out.open("x") as f:
            try:
                lm,tok,data["identity"] = load_model(args.stock)
                mx.set_cache_limit(128*1024**2)
                guard(host)
                memory_check()
                draft = None
                if args.nax:
                    draft = Qwen4ExpMTPSplitter().load(BF16, lazy=True)
                    draft.eval()
                for mode in ("control","serial") if args.mode == "both" else (args.mode,):
                    result = run(lm,tok,host,mode,draft,paced=args.paced)
                    data["runs"].append(result)
                    print(mode,result["passed"],flush=True)
                    guard(host)
                    memory_check()
            except BaseException as e:
                data["invalid"] = type(e).__name__
                raise
            finally:
                print(json.dumps(data,indent=2,allow_nan=False),file=f)
    print(json.dumps(audit(data),indent=2))


if __name__ == "__main__":
    main()
