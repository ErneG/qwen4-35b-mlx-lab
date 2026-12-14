"""Recompute costs and task losses without a model load."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
import integer_effort as effort
from nax_tasks import read


def example():
    probe = read("expo-profile-probe")["runs"][0][0]
    for row in probe["rows"]:
        row.update(finish="stop", thinking=row["tokens"]-2)
    return dict(correctness_only=True, deploy=False, suites=[6],
                runs=[dict(suite=6, effort=e, workload=effort.fingerprint(effort.cases(6)),
                           turn=deepcopy(probe["turn"]), rows=deepcopy(probe["rows"]))
                      for e in effort.LEVELS])


class EffortTests(unittest.TestCase):
    def test_loss_counts_even_if_scores_are_tied(self):
        data = example()
        rows = data["runs"][1]["rows"]
        rows[0].update(text="wrong",ok=False)
        rows[3].update(text=effort.cases(6)[3][2],ok=True)
        report = effort.audit(data)[6]
        self.assertEqual(report["high"]["lost"],["math-0"])
        self.assertEqual(report["low"]["lost"],[])
        self.assertEqual(report["xhigh"]["tokens"],1312)
        self.assertEqual(report["xhigh"]["passed"],report["high"]["passed"])

    def test_require_the_same_rows_on_both_models(self):
        custom = example()
        custom["identity"] = read("expo-profile-probe")["identity"]
        stock = deepcopy(custom)
        stock["identity"] = dict(model=custom["identity"]["model"], embedding="mapped", adapter=None)
        stock["runs"][2]["rows"][3].update(text=effort.cases(6)[3][2],ok=True)
        result = effort.compare([custom],[stock])
        self.assertEqual(result["tasks"],12)
        self.assertEqual(result["totals"]["custom"]["low"]["lost_vs_stock"],["6/python-3"])
        with self.assertRaises(ValueError):
            effort.compare([custom,custom],[stock,stock])
        stock["runs"][0]["turn"]["inputs"] = "0"*64
        with self.assertRaises(ValueError):
            effort.compare([custom],[stock])

    def test_bad_evidence(self):
        for edit in (lambda d: d["runs"].pop(),lambda d: d.update(invalid="swap"),
                     lambda d: d["runs"][0]["rows"][0].update(tokens=1),
                     lambda d: d["runs"][2]["rows"][3].update(ok=True),
                     lambda d: d["runs"][1].update(workload="x")):
            data = example()
            edit(data)
            with self.assertRaises(ValueError):
                effort.audit(data)
