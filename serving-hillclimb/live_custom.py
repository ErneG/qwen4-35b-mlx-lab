"""Alternate private Splash servers. Compare complete answers, draft hits and wall time."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import uuid

from draft_trace import BASE, DRAFT_DIGEST, TARGET_DIGEST, digest, guard, selection
from original_quality import frozen_controls, OPTIONS, SETTINGS
from paired import CFG, PORT, api, check, one, serve
from panel import cases, compare
from swift_weights import require


def hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def anchor():
    tasks = [(k, q + "\nYour whole response must be the exact requested value. No explanation, markup or work.", a)
             for k, q, a in cases(6) if k not in ("cold", "warm")]
    report = dict(engine="llama.cpp b13077", options=OPTIONS, settings=SETTINGS,
                  revision=CFG["revision"], swift_revision=CFG["swift_revision"],
                  panel_sha256=hashlib.sha256(json.dumps(tasks).encode()).hexdigest())
    return tasks, frozen_controls(report, tasks)["original"]


def panel():
    for k, q, a in anchor()[0]:
        yield "anchor", k, q, a, "off"
    for k, q, a in list(cases(6, seed=201684))[:6]:
        yield "reason", "new-"+k, q, a, "low"
    for name, expr, detail in [
        ("even", "x % 2 == 0", "test whether x is even using modulo and equality"),
        ("last", "x[-1]", "return the last item of a nonempty sequence x using negative indexing"),
        ("reverse", "x[::-1]", "return sequence x reversed using one slice"),
        ("square", "x * x", "return the square of x using multiplication")]:
        q = (f"Write a Python function named {name} with argument x to {detail}. "
             "Use a def line and one return line indented with four spaces. "
             "Use spaces around binary operators. No type hints, parentheses around the result, "
             "Markdown or other text. Return only those two lines.")
        yield "code", "fn-"+name, q, f"def {name}(x):\n    return {expr}", "low"
    for branch in ("feature-slate", "release-82", "patch-violet"):
        yield "tool", "tool/"+branch, (
            f"Call lookup once for the build number of branch {branch}. Return only the number."), "83074", "low"
    for k, q, a in cases(6, lookup_seed=48812):
        if k == "cold":
            yield "doc", k, q, a, "low"


def measure(variant, draft, sha, start):
    role = {"stock": "stock", "base": "updated", "trained": "expo-trained"}[variant]
    rows = []
    audit = dict(variant=variant, draft=sha, rows=rows)
    with serve(role, audit, exact_cache=True, draft_dir=draft) as problems:
        if role != "stock":
            root = selection(draft, sha)
            files = json.loads((root / "model.json").read_text())["files"]
            audit["unchanged"] = {k: v["digest"] for k, v in files.items() if k != "draft/model.safetensors"}
        audit["layout"] = api(PORT)["identity"]["cache"]["loaded_model_layout_sha256"]
        calls = 0

        def request(body):
            nonlocal calls
            require(not problems, problems)
            calls += 1
            reply = api(PORT, dict(body, cache_salt=uuid.uuid4().hex))
            msg = reply["choices"][0]["message"]
            # Ignore random tool call IDs. The server checks their use on turn two.
            messages.append([msg.get("content"), msg.get("reasoning_content"), msg.get("reasoning"),
                             [c["function"] for c in msg.get("tool_calls") or []]])
            spec = reply["metrics"].get("speculation")
            if spec:
                for key in counts:
                    counts[key] += spec[key]
            return reply

        messages, counts = [], {}
        request(dict(model=CFG["model"], messages=[dict(role="user", content="Say OK.")],
                     temperature=0, max_tokens=16, reasoning_effort="off"))
        for group, k, q, a, effort in panel():
            guard(start)
            messages = []
            counts = dict(cycles=0, accepted_draft_tokens=0, drafted_tokens=0)
            settings = dict(temperature=0, max_tokens=128 if group == "anchor" else 2048,
                            reasoning_effort=effort)
            row = one(k, q, a, settings, request)
            row.pop("visible_excerpt", None)
            require(all(c["cached"] == 0 for c in row["calls"]), "Unexpected prompt reuse")
            require(0 <= counts["accepted_draft_tokens"] <= counts["drafted_tokens"], "Invalid counts")
            row.update(group=group, prompt=hash_json([q, a, settings]), reply=hash_json(messages), **counts)
            rows.append(row)
        status = api(PORT)
        require(status["requests"]["submitted"] == calls and check(status, role) == audit["identity"],
                "Unexpected traffic or model")
        require(status["memory_pressure"] == "normal" and not audit.get("pressure_seen"), "Memory pressure")
    audit.pop("command")
    guard(start)
    audit["summary"] = summarize(rows)
    print(variant, audit["summary"], flush=True)
    return audit


def summarize(rows):
    results = {}
    for kind in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"] == kind]
        cycles = sum(r["cycles"] for r in group)
        accepted = sum(r["accepted_draft_tokens"] for r in group)
        proposed = sum(r["drafted_tokens"] for r in group)
        calls = [c for r in group for c in r["calls"]]
        require(cycles and proposed, f"No speculation for {kind}")
        results[kind] = dict(correct=sum(r["ok"] for r in group), count=len(group), cycles=cycles,
                             tokens_cycle=1+accepted/cycles, acceptance=accepted/proposed,
                             median_decode=statistics.median(c["decode"] for c in calls),
                             median_prefill=statistics.median(c["prefill"] for c in calls),
                             wall_s=sum(r["wall_s"] for r in group))
    return results


def compare_runs(runs, original):
    stock, base, candidate = runs[:3]
    require(stock["variant"] == "stock" and base["layout"] != candidate["layout"], "Missing draft change")
    def scores(run):
        return {r["id"]: r["ok"] for r in run["rows"]}
    ref = {r["id"]: r["reply"] for r in base["rows"]}
    result = []
    for i, run in enumerate(runs[1:]):
        control = (base, candidate)[i % 2]
        require(run["variant"] == ("base", "trained")[i % 2] and run["layout"] == control["layout"]
                and run["unchanged"] == base["unchanged"] and run["draft"] == control["draft"]
                and run["identity"] == control["identity"]
                and dict(run["identity"], target=None) == dict(base["identity"], target=None),
                "Unmatched model or run order")
        require([r["prompt"] for r in run["rows"]] == [r["prompt"] for r in stock["rows"]],
                "Unmatched inputs")
        got = scores(run)
        result.append(dict(variant=run["variant"], stock=compare(scores(stock), got),
                           custom=compare(scores(base), got),
                           original=compare(original, {k: got[k] for k in original}),
                           changed=[r["id"] for r in run["rows"] if ref[r["id"]] != r["reply"]]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = guard()
    fit = json.loads((args.fit / "fit.json").read_text())
    draft = args.fit.resolve() / "draft"
    require(fit["teacher"] == TARGET_DIGEST and fit["draft"] == DRAFT_DIGEST and
            digest(draft / "model.safetensors") == fit["merged"] and
            digest(draft / "config.json") == digest(BASE / "config.json"), "Unexpected draft")
    original = anchor()[1]
    report = dict(runs=[], original=original)
    with args.out.open("x") as f:
        try:
            for variant in ["stock"] + ["base", "trained"]*5 + ["base"]:
                trained = variant == "trained"
                report["runs"].append(measure(variant, draft if trained else BASE,
                                              fit["merged"] if trained else DRAFT_DIGEST, start))
                if len(report["runs"]) >= 3:
                    report["checks"] = compare_runs(report["runs"], original)
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
