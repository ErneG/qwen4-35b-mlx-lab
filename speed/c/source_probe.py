"""Measure reasoning effort on source fragments. Do not retry or edit replies."""
import argparse
import json
from pathlib import Path
import sys

from batch_verify import fingerprint, guard, load_model, require
from nax_tasks import check_turn, generate
from profiles import PROFILES, select_profile
from work_quality import panel


def cases():
    shared = [case for case in panel(5) if select_profile(case[1]) == "source"]
    require(shared == [case for case in panel(6) if select_profile(case[1]) == "source"],
            "Source tasks changed between panels")
    new = [
        ("export", "The package exports load. The implementation now exports readConfig. "
         "Keep the public API unchanged. Fill the export with just the missing text.\n"
         "export { ___ } from './config';", "readConfig as load"),
        ("import", "utils.ts exports build. I need the local name make. Complete the import "
         "with just the missing text.\nimport { ___ } from './utils';", "build as make"),
        ("named", "I want to expose the local function join as combine from this module. "
         "Complete the line with just the missing text.\nexport { ___ };", "join as combine"),
        ("slice", "Return only the Python expression to reverse items. Use slice syntax. "
         "Omit both bounds.", "items[::-1]"),
        ("operator", "Change only the operator so the empty string is preserved in TypeScript. "
         "Return the entire line without markdown.\nconst title = input || 'default';",
         "const title = input ?? 'default';"),
    ]
    require(len(shared) == 5 and all(select_profile(p) == "source" for _,p,_ in new),
            "Unexpected source workload")
    return shared + new


def requests(rows, effort):
    bodies = []
    for _, prompt, _ in rows:
        text, args = PROFILES["source"].apply(prompt, dict(max_tokens=1024, temperature=0))
        bodies.append(dict(args, messages=[dict(role="user",content=text)]))
        bodies[-1]["reasoning_effort"] = effort
    return bodies


def score(rows, replies):
    results = []
    for (name, _, expected), reply in zip(rows, replies, strict=True):
        choice = reply["choices"][0]
        text = choice["message"]["content"].strip()
        results.append(dict(id=name, ok=choice["finish_reason"]=="stop" and text==expected,
                            output=fingerprint(text), tokens=reply["usage"]["completion_tokens"],
                            thinking=reply["usage"]["completion_tokens_details"]["reasoning_tokens"]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    host = guard()
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import mlx.core as mx
    import native_mtp  # Resolve the batch parity module before the mapped embedding changes sys.path.
    from bench import guard as memory_check
    rows = cases()
    data = dict(workload=fingerprint(rows), correctness_only=True, deploy=False, runs=[])
    with args.out.open("x") as f:
        try:
            lm,tok,data["identity"] = load_model(args.stock)
            mx.set_cache_limit(128*1024**2)
            for effort in ("low","high"):
                guard(host)
                memory_check()
                replies, turn = generate(lm,tok,requests(rows, effort),host,False,draft=None)
                check_turn(turn,1024)
                results = score(rows,replies)
                data["runs"].append(dict(effort=effort, turn=turn, rows=results))
                print(effort, [r["id"] for r in results if not r["ok"]], flush=True)
            guard(host)
            memory_check()
        except BaseException as e:
            data["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(data, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
