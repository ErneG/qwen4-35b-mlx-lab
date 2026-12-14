import json, sys
from pathlib import Path
rows = {}
for l in open(Path.home() / "models/heretic-runs/r4/evalq.jsonl"):
    r = json.loads(l); rows[r["name"]] = r
for n in sys.argv[1:]:  # strongest first; first one with KL <= 0.06
    if n in rows and rows[n]["kl"] <= 0.06:
        print(n, rows[n]["adapter"]); break
