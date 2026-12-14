"""Offline checks for MLX batch comparisons and terminal actions."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from batch_gate import RESULTS, screen, check_tasks, compare_answers
from batch_tasks import reply
from batch_verify import compare, trim_right


class BatchTests(unittest.TestCase):
    def test_exact_prefill(self):
        record = json.loads((RESULTS/"expo-pipeline-01.json").read_text())
        modes = ("greedy", "pipeline")
        self.assertFalse(screen(record, modes)["blockers"])
        trial = deepcopy(record)
        trial["runs"][1]["state"] = "different"
        self.assertIn("pipeline changed recurrent state", screen(trial, modes)["blockers"])
        trial["runs"][1]["seconds"] *= 2
        trial["runs"][1]["tps"] /= 2
        self.assertIn("pipeline has higher median or worst seconds", screen(trial, modes)["blockers"])
        trial["runs"].pop()
        with self.assertRaises(ValueError):
            screen(trial, modes)

    def test_history_is_not_greedy(self):
        record = json.loads((RESULTS/"expo-batch-05.json").read_text())
        modes = ("greedy","history","delayed")
        report = screen(record, modes)
        self.assertIn("delayed changed tokens", report["blockers"])
        self.assertFalse(any("paths differ" in s for s in report["blockers"]))
        record["runs"][2]["retained"] = "different"
        self.assertTrue(any("paths differ" in s for s in screen(record, modes)["blockers"]))

    def test_missing_quality_is_not_a_pass(self):
        self.assertTrue(check_tasks(None, "6", {}))
        self.assertTrue(check_tasks({"invalid":"AC"}, "5", {}))

    def test_equal_totals_can_hide_a_lost_task(self):
        baseline = [dict(id="one", ok=True), dict(id="two", ok=False)]
        trial = [dict(id="one", ok=False), dict(id="two", ok=True)]
        data = dict(runs=[dict(mode="greedy", rows=baseline), dict(mode="pipeline",rows=trial)])
        self.assertEqual(compare_answers(data, [baseline])["lost_vs_control"], ["one"])

    def test_terminal_comparison_checks_the_fixture_and_token_ids(self):
        data = json.loads((RESULTS/"expo-batch-terminal.json").read_text())
        data["runs"][1]["turns"][0]["outputs"] = "changed"
        self.assertIn("terminal changed tokens", check_tasks(data, "terminal", data["identity"]))
        data["runs"][1]["rows"][0]["fixture"] = "changed"
        with self.assertRaises(ValueError):
            check_tasks(data, "terminal", data["identity"])

    def test_continuation_and_prefix(self):
        run = {}
        compare(run, [[1,2,4,5],[2,3,4,5]], ["one"], ([[1,2,4,6],[1,3,4,5]],["two"]), ["a","b"])
        self.assertEqual(run["first_diff"], {"a":3,"b":0})
        self.assertEqual(run["continuation_matches"], 1)
        self.assertEqual(run["state_matches"], 0)

    def test_attention_padding(self):
        events = []
        class Cache:
            def prepare(self, right_padding):
                events.append(right_padding)
            def finalize(self):
                events.append("done")
        trim_right(Cache(), [0,1,2])
        self.assertEqual(events, [[0,1,2],"done"])

    def test_only_one_complete_call(self):
        class Tokenizer:
            def encode(self, *args, **kwargs):
                return [0]
            def decode(self, tokens):
                return "".join(tokens)
        def parse(text, stop=True):
            return reply(Tokenizer(), [0,text],stop)["choices"][0]["finish_reason"]
        valid = "<tool_call><function=terminal><parameter=action>show</parameter></function></tool_call>"
        self.assertEqual(parse(valid), "tool_calls")
        self.assertEqual(parse(valid, False), "length")
        for extra in [valid+valid, valid.replace("</function>", "<parameter=x>1</parameter></function>")]:
            self.assertNotEqual(parse(extra), "tool_calls")
