"""Local terminal smoke test. Run only fixed commands in new temporary fixtures."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

from draft_quality import candidate
from draft_trace import BASE, DRAFT_DIGEST, TARGET_DIGEST, guard, selection
from live_custom import hash_json
from paired import CFG, HERE, PORT, api, check, serve
from swift_weights import require


def fixtures():
    port = (HERE.parent / "serve-qwen4.sh").read_text()
    require('PORT="${PORT:-8300}"' in port, "Server default changed")
    yield ("port", "Read the launcher to identify the default port. Inspect calc.py. Fix add so it "
           "adds its inputs. Run its test. Reply with the port and printed result separated by one space.",
           {"calc.py": "def add(a, b):\n    return a - b\n", "launcher.sh": port,
            "test.py": "from calc import add\nassert add(7,-2)==5 and add(0,0)==0\nprint(add(2,3))\n"},
           {"show": ["cat", "launcher.sh", "calc.py"], "plus": ("a - b", "a + b", ["calc.py"]),
            "multiply": ("a - b", "a * b", ["calc.py"]), "test": [sys.executable, "-S", "test.py"]},
           ["show", "plus", "test"], "8300 5")
    yield ("rename", "Inspect the Python files. Rename get_user to fetch_user everywhere. "
           "Run the application. Reply with only the printed output.",
           {"users.py": "def get_user(uid):\n    return {'name': 'u%d' % uid}\n",
            "view.py": "from users import get_user\ndef label(uid): return get_user(uid)['name']\n",
            "main.py": "from users import get_user\nfrom view import label\nprint(get_user(3)['name'],label(4))\n"},
           {"show": ["cat", "users.py", "view.py", "main.py"],
            "definition": ("get_user", "fetch_user", ["users.py"]),
            "rename": ("get_user", "fetch_user", ["users.py", "view.py", "main.py"]),
            "app": [sys.executable, "-S", "main.py"]},
           ["show", "rename", "app"], "u3 u4")
    yield ("sort", "Inspect the data file. Use the terminal to sort the integers in ascending numeric "
           "order and remove duplicates. Return the resulting numbers on one line separated by spaces.",
           {"values.txt": "12\n3\n-1\n3\n22\n10\n0\n12\n"},
           {"show": ["cat", "values.txt"], "lexical": ["sort", "-u", "values.txt"],
            "numeric": ["sort", "-n", "-u", "values.txt"]},
           ["show", "numeric"], "-1 0 3 10 12 22")


def apply_action(root, action):
    if isinstance(action, tuple):
        old, new, names = action
        for name in names:
            path = root / name
            path.write_text(path.read_text().replace(old, new))
        return 0, "Updated " + ", ".join(names)
    proc = subprocess.run(action, cwd=root, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C",
                          "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True, timeout=5)
    return proc.returncode, proc.stdout if not proc.returncode else "Command failed"


def task(case, request):
    session = task_steps(case)
    try:
        body = next(session)
        while True:
            response = request(body)
            try:
                body = session.send(response)
            except StopIteration as done:
                return done.value
    finally:
        session.close()


def task_steps(case):
    """Yield each request so the batch runner can advance several fixtures together."""
    name, prompt, files, actions, expected, answer = case
    descriptions = {k: ("replace %r with %r in %s" % v if isinstance(v, tuple)
                        else " ".join(["python3", *v[1:]]) if v[0] == sys.executable else " ".join(v))
                    for k, v in actions.items()}
    tool = dict(type="function", function=dict(name="terminal",
                description="Run one action in the test directory. " + json.dumps(descriptions),
                parameters=dict(type="object", required=["action"], additionalProperties=False,
                                properties=dict(action=dict(type="string", enum=list(actions))))))
    messages = [dict(role="user", content=prompt+" Use the terminal tool for each step. No Markdown.")]
    row = dict(id=name, actions=[], invalid=0, failed=0, ok=False, output=0, thinking=0, calls=0,
               fixture=hash_json([messages,files,tool,expected,answer]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, content in files.items():
            (root/path).write_text(content)
        salt = uuid.uuid4().hex
        start = time.monotonic()
        for turn in range(7):
            reply = yield dict(model=CFG["model"], messages=messages, temperature=0, max_tokens=1024,
                               reasoning_effort="high", tools=[tool], parallel_tool_calls=False, cache_salt=salt)
            choice = reply["choices"][0]
            usage = reply["usage"]
            row["calls"] += 1
            row["output"] += usage["completion_tokens"]
            row["thinking"] += usage["completion_tokens_details"]["reasoning_tokens"]
            msg = choice["message"]
            if choice["finish_reason"] == "stop" and not msg.get("tool_calls"):
                row["ok"] = (row["actions"] == expected and not row["failed"]
                             and (msg.get("content") or "").strip() == answer)
                break
            try:
                calls = msg.get("tool_calls") or []
                if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
                    raise ValueError("Expected one action")
                fn = calls[0]["function"]
                params = json.loads(fn["arguments"], object_pairs_hook=tuple)
                if fn["name"] != "terminal" or len(params) != 1 or params[0][0] != "action":
                    raise ValueError("Invalid call")
                key = params[0][1]
                action = actions[key]
                call_id = calls[0]["id"]
                if not call_id:
                    raise ValueError("Missing id")
            except (KeyError, TypeError, ValueError, IndexError):
                row["invalid"] += 1
                break
            if turn == 0:
                row["first_action_s"] = time.monotonic() - start
            code, result = apply_action(root, action)
            row["failed"] += int(code != 0)
            row["actions"].append(key)
            messages.extend([msg, dict(role="tool", tool_call_id=call_id, content=result)])
        row["seconds"] = time.monotonic() - start
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = guard()
    draft, sha = candidate(args.fit)
    report = dict(teacher=TARGET_DIGEST, suite="local-terminal-v1", runs=[])
    with args.out.open("x") as f:
        try:
            for trained in [False, True]*5 + [False]:
                folder, role = (draft, "expo-trained") if trained else (BASE, "updated")
                run = dict(role=role, draft=sha if trained else DRAFT_DIGEST, rows=[])
                report["runs"].append(run)
                with serve(role, run, exact_cache=True, draft_dir=folder) as problems:
                    selection(folder, run["draft"])
                    def request(body):
                        require(not problems, problems)
                        guard(start)
                        return api(PORT, body)
                    request(dict(model=CFG["model"], temperature=0, max_tokens=16, reasoning_effort="off",
                                 messages=[dict(role="user", content="Reply OK.")]))
                    for case in fixtures():
                        row = task(case, request)
                        print(role, row, flush=True)
                        run["rows"].append(row)
                    status = api(PORT)
                    require(check(status, role) == run["identity"] and
                            status["requests"]["submitted"] == 1+sum(r["calls"] for r in run["rows"]),
                            "Unexpected traffic or identity")
                run.pop("command")
                guard(start)
        except BaseException as e:
            report["invalid"] = str(e) or type(e).__name__
            raise
        finally:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
