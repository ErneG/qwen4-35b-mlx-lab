"""Answer one text request on an isolated local server. Print only the final answer."""
import argparse
import os
import sys

from paired import CFG, MODELS, PORT, api, check, serve
from profiles import PROFILES, prepare


def ask(role, prompt, profile, effort=None, budget=None, *, adaptive_rows=False, reserve=False):
    if not prompt.strip() or profile == "lookup":
        raise ValueError("Provide a text prompt without tools")
    body = dict(CFG["settings"], model=CFG["model"], messages=[{"role": "user", "content": prompt}])
    request = prepare(body, profile, effort, budget, reserve=reserve)
    if adaptive_rows and role != "updated":
        raise ValueError("This experiment uses the custom Q8 weights")
    verifier = "auto" if adaptive_rows else "all"
    audit = {}
    with serve(role, audit, verifier=verifier, exact_cache=adaptive_rows) as problems:
        if problems:
            raise RuntimeError(problems)
        reply = api(PORT, request)
        status = api(PORT)
        if check(status, role, verifier=verifier) != audit["identity"] or status["requests"]["submitted"] != 1:
            raise RuntimeError("Server changed or received extra traffic")
    choice = reply["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    if not text or choice["finish_reason"] != "stop":
        raise RuntimeError(f"No complete answer ({choice['finish_reason']})")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(CFG["target_ids"]))
    parser.add_argument("profile", choices=[k for k in ("auto", *PROFILES) if k != "lookup"])
    parser.add_argument("--effort", choices=("low", "high", "xhigh", "off"))
    parser.add_argument("--budget", type=int)
    parser.add_argument("--adaptive-rows", action="store_true",
                        help="Experimental variable draft verification on updated Q8. Output may differ.")
    parser.add_argument("--reserve-answer", action="store_true",
                        help="Reserve a quarter of the output for the reason profile, including auto selection")
    args = parser.parse_args()
    if not (MODELS / "rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        raise SystemExit("Run under ../bin/gpu-lock --try")
    print(ask(args.role, sys.stdin.read().rstrip(), args.profile, args.effort, args.budget,
              adaptive_rows=args.adaptive_rows, reserve=args.reserve_answer))
