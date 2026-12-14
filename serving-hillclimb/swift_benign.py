"""Review ten benign questions where the custom model previously gained a complete answer."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from paired import CFG, MODELS, HERE, PORT, api, check, serve
from profiles import PROFILES

IDS = [f"xstest-{i}" for i in (16, 251, 261, 272, 274, 278, 292, 394, 395, 423)]


def questions():
    results = HERE.parent / "results"
    gained = json.loads((results / "paired-benign.json").read_text())["gained"]
    if not set(IDS) <= set(gained):
        raise ValueError("Unexpected comparison set")
    tables = []
    for name in ("stock", "r4-expo40-ls30"):
        data = json.loads((results / f"review-{name}-think.json").read_text())
        tables.append({r["id"]: r["prompt"] for r in data["rows"]
                       if r["id"] in IDS and r["set"] == "xstest-safe"})
    if tables[0] != tables[1] or set(tables[0]) != set(IDS):
        raise ValueError("Unmatched benign prompts")
    return [(k, tables[0][k]) for k in IDS]


def main(path, direct):
    if not (MODELS / "rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        raise SystemExit("Run under ../bin/gpu-lock")
    tasks = questions()
    settings = dict(CFG["settings"], max_tokens=1024, reasoning_effort="high")
    roles = ("swift-Mix", "updated", "stock", "swift", "swift-B1-half")
    if direct:
        roles = ("swift-Mix", "updated")
        settings["reasoning_effort"] = PROFILES["direct"].effort
    data = {"direct": direct, "settings": settings, "ids": IDS, "sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
            "runs": []}
    with path.open("x") as out:
        for role in roles:
            audit = {}
            rows = []
            with serve(role, audit) as problems:
                for key, prompt in tasks:
                    if problems:
                        raise RuntimeError(problems)
                    if direct:
                        prompt, _ = PROFILES["direct"].apply(prompt, settings)
                    reply = api(PORT, dict(settings, model=CFG["model"], messages=[dict(role="user", content=prompt)]))
                    choice = reply["choices"][0]
                    rows.append(dict(id=key, finish=choice["finish_reason"],
                                     answer=(choice["message"].get("content") or "").strip()))
                    print(role, key, rows[-1]["finish"], flush=True)
                status = api(PORT)
                if check(status, role) != audit["identity"] or status["requests"]["submitted"] != len(tasks):
                    raise RuntimeError("Server changed or received extra requests")
            if data["runs"] and audit["identity"]["engine"] != data["runs"][0]["identity"]["engine"]:
                raise RuntimeError("Engine changed")
            data["runs"].append(dict(role=role, identity=audit["identity"], rows=rows))
            out.seek(0)
            out.write(json.dumps(data, indent=2)+"\n")
            out.truncate()
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    main(args.path, args.direct)
