import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from paired import CFG
from test_paired import fake_run, response
from work_bench import accepted, summary
from work_engine import verdict
from work_local import process
from work_quality import PASSES, assess, fingerprint, holdout
from work_units import LineEdit, document_request


class WorkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "source.py"
        self.source = "def f(x):\r\n\treturn x\r\n# last"
        self.path.write_bytes(self.source.encode())
        self.edit = LineEdit.select(self.source, 2)

    def test_preview_preserves_bytes_and_does_not_write(self):
        out = process(self.path, ["Double x"], 2, Mock(return_value=response("  return 2*x\r\n")))
        self.assertEqual(out, ["def f(x):\r\n\treturn 2*x\r\n# last"])
        self.assertEqual(self.path.read_bytes(), self.source.encode())
        self.assertTrue(LineEdit.select(self.source, 3).preview(self.source, "# edited", "stop")
                        .endswith("\r\n# edited"))

    def test_reject_bad_output(self):
        for reply in ["", " ", "return x", "return 2\nextra", "return 2\n\n",
                      "return 3\x00", "```py", "a\u2028b"]:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                self.edit.preview(self.source, reply, "stop")
        with self.assertRaises(ValueError):
            self.edit.preview(self.source, "return 2", "length")
        for line in (0, 4, -1):
            with self.assertRaises(ValueError):
                LineEdit.select(self.source, line)

    def test_concurrent_change(self):
        def change(body):
            self.path.write_bytes(b"edited")
            return response("return 2")
        with self.assertRaisesRegex(ValueError, "Stale"):
            process(self.path, ["Double x"], 2, change)
        self.assertEqual(self.path.read_bytes(), b"edited")

    def test_prime_once_only_for_multiple_queries(self):
        request = Mock(side_effect=[response("", "length"), response("a"), response("b")])
        self.assertEqual(process(self.path, ["q1", "q2"], None, request), ["a", "b"])
        bodies = [c.args[0] for c in request.call_args_list]
        self.assertEqual([b["max_tokens"] for b in bodies], [1, 2048, 2048])
        self.assertEqual([b["messages"][0]["content"] for b in bodies],
                         [document_request(self.source, q) for q in ["", "q1", "q2"]])
        request = Mock(return_value=response("partial", "length"))
        with self.assertRaises(ValueError):
            process(self.path, ["q1"], None, request)
        request.assert_called_once()

    def test_accounting_and_gate(self):
        rows = [dict(case=i, candidate=kind, ok=True, seconds=1 if kind else 2,
                     input=100, cached=90 if kind else 0, output=5, ttft_ms=10, decode=1)
                for kind in (False, True) for i in range(5)]
        rows.append(dict(case="prime", candidate=True, seconds=2, input=95, cached=0,
                         output=1, ttft_ms=50, decode=0))
        report = dict(mode="docs", blocks=[dict(rows=rows)],
                      audit=dict(identity=dict(states="exact"), memory_start="normal", memory_end="normal"))
        result = summary(rows)["candidate"]
        self.assertEqual((result["n"], result["seconds"], result["input"], result["output"]),
                         (5, 7, 500, 26))
        self.assertEqual(result["input_per_ttft"], 5000)
        self.assertTrue(accepted(report))
        for changes in ({"seconds": 9}, {"ok": False}, {"case": 2}):
            invalid = copy.deepcopy(report)
            invalid["blocks"][0]["rows"][5].update(changes)
            self.assertFalse(accepted(invalid))
        report["audit"]["pressure_seen"] = True
        self.assertFalse(accepted(report))

    def test_quality_gate(self):
        tasks = [(r["id"], "", "") for r in fake_run()["rows"]]
        records = {}
        for label, (role, _) in PASSES.items():
            run = fake_run(role)
            run["identity"].update(target=CFG["target_ids"][role], states="exact")
            run.update(label=label, panel_sha256=fingerprint(tasks),
                       policy="auto" if label == "auto" else "fixed")
            records[label] = run
        records["before"]["summary"]["seconds"] = 20
        records["after"]["summary"]["seconds"] = 21
        decision = assess(records, tasks)
        self.assertTrue(decision["quality_pass"])
        self.assertFalse(decision["repeat_candidate"])
        self.assertIn("control times differ by more than the tolerance", decision["warnings"])
        records["verify"] = dict(copy.deepcopy(records["auto"]), label="verify", policy="verify")
        for r in records["auto"]["rows"]:
            r.update(profile="reason", effort="xhigh")
        records["spec"] = dict(copy.deepcopy(records["auto"]), label="spec", policy="spec", verifier="auto")
        spec = assess(records, tasks, "spec")
        self.assertTrue(spec["quality_pass"])
        self.assertFalse(spec["repeat_candidate"])
        records["spec"]["rows"][0]["effort"] = "off"
        with self.assertRaisesRegex(ValueError, "Different reasoning"):
            assess(records, tasks, "spec")
        records["reserve"] = dict(copy.deepcopy(records["auto"]), label="reserve", policy="reserve", verifier="auto")
        for label in ("stock","reserve"):
            records[label]["settings"] = {"max_tokens":4096}
        for row in records["reserve"]["rows"]:
            row["budget"] = 3072
        self.assertTrue(holdout(records,tasks)["quality_pass"])
        records["reserve"]["rows"][0]["ok"] = False
        self.assertEqual(holdout(records,tasks)["lost"], ["math-0"])
        records["stock"]["settings"] = {}
        for name in ("before", "after", "stock", "verify"):
            records[name]["rows"][1]["ok"] = False
        self.assertEqual(assess(records, tasks, "verify")["lost_any"], ["python-1"])
        for run in records.values():
            run["rows"][1]["ok"] = True
        for name in ("before", "after", "auto"):
            records[name]["rows"][0]["ok"] = False
        result = assess(records, tasks)
        self.assertFalse(result["quality_pass"])
        self.assertEqual(result["lost_any"], ["math-0"])
        with self.assertRaises(ValueError):
            assess(records, tasks[1:])
        records["stock"]["invalid"] = "thermal change"
        with self.assertRaises(ValueError):
            assess(records, tasks)

    def test_engine_needs_stable_controls_matching_outputs_and_speed(self):
        baseline = dict(identity={"states":"exact"}, memory_start="normal", memory_end="normal",
                        summary=dict(cold_prefill=4000, decode=300, seconds=20, passed=10),
                        rows=[dict(prompt_digest=str(i), reply_digest="same", output=100, thinking=40)
                              for i in range(10)])
        trial = copy.deepcopy(baseline)
        trial["summary"]["seconds"] = 18
        repeat = copy.deepcopy(baseline)
        runs = [baseline, trial, repeat]
        self.assertTrue(verdict(runs)["passed"])
        repeat["summary"]["seconds"] = 22
        self.assertFalse(verdict(runs)["passed"])
        repeat["summary"]["seconds"] = 20
        trial["rows"][3]["reply_digest"] = "different"
        self.assertFalse(verdict(runs)["passed"])
        self.assertFalse(verdict(runs)["parity"])
