"""Compare complete, paired Logic runs. Read the original labels locally."""
import argparse
from pathlib import Path
import json
import sys
import statistics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "serving-hillclimb"))
from ceval_logic import audit, items, require, ROLES


def compare(folder, inputs, seeds, roles):
    cases = items(inputs)
    identity = None
    records = {role: [] for role in roles}
    for seed in seeds:
        for role in roles:
            path = folder / f"ceval-logic-{role}-{seed}.json"
            data = json.loads(path.read_text())
            require((data["role"],data["seed"])==(role,seed), "Record in wrong position")
            keys = tuple(data["identity"][k] for k in ("engine","kv","states","activations"))
            if identity is None:
                identity = keys
            require(keys==identity and audit(data,cases)==data["summary"], "Different engine or altered score")
            records[role].extend(data["rows"])
    for role,rows in records.items():
        differences = [(seed,row["id"],ref["correct"]) for seed,part in zip(seeds,range(0,len(rows),22),strict=True)
                       for row,ref in zip(rows[part:part+22],records["stock"][part:part+22],strict=True)
                       if row["correct"]!=ref["correct"]]
        print(role, json.dumps(dict(
            correct=sum(r["correct"] for r in rows),total=len(rows),
            mean_output=round(statistics.mean(r["output"] for r in rows),1),
            mean_thinking=round(statistics.mean(r["thinking"] for r in rows),1),
            truncated=sum(r["finish"]=="length" for r in rows),
            lost_vs_stock=[[s,i] for s,i,lost in differences if lost],
            gained_vs_stock=[[s,i] for s,i,lost in differences if not lost],
        )))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=ROOT / "results")
    p.add_argument("--inputs",type=Path,default=ROOT / ".scratch/ceval")
    seeds=p.add_mutually_exclusive_group()
    seeds.add_argument("--all-seeds",action="store_true")
    seeds.add_argument("--seed-count",type=int,choices=range(1,6),default=1)
    p.add_argument("--include-swift",action="store_true")
    a=p.parse_args()
    compare(a.results,a.inputs,range(5 if a.all_seeds else a.seed_count),ROLES if a.include_swift else ROLES[:2])
