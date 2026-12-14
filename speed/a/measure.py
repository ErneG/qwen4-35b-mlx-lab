"""Record lane A benchmark samples in the shared speed ledger."""

import fcntl
import json
from datetime import datetime
from pathlib import Path
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def system_state():
    return {
        "memory": subprocess.check_output(["memory_pressure", "-Q"], text=True).strip().splitlines()[-1],
        "swap": subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip(),
        "thermal": subprocess.check_output(["pmset", "-g", "therm"], text=True).strip(),
        "power": subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0],
        "load": subprocess.check_output(["uptime"], text=True).strip(),
    }


def record(name, metric, samples, unit, *, control=None, parity=None, notes=None):
    row = {
        "lane": "a", "name": name, "metric": metric, "value": median(samples),
        "unit": unit, "n": len(samples), "median": median(samples), "control": control,
        "parity": parity, "notes": notes, "time": datetime.now().astimezone().isoformat(),
        "samples": samples,
    }
    line = json.dumps(row) + "\n"
    with (RESULTS / "speed-ledger.jsonl").open("a") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.write(line)
        ledger.flush()
    print(line.rstrip(), flush=True)
