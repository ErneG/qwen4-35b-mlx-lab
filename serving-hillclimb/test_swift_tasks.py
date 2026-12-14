import json
import unittest
from unittest.mock import Mock

from paired import CFG, one
from panel import LOOKUP, cases
from profiles import automatic, prepare, select_profile
from swift_examples import examples
from swift_trials import extra_cases
from test_paired import response


class TaskTests(unittest.TestCase):
    def test_examples_are_distinct(self):
        groups = examples()
        self.assertEqual(set(groups), {"reason", "code", "tools", "format", "context"})
        self.assertEqual({len(group) for group in groups.values()}, {16})
        prompts = {e.prompt for g in groups.values() for e in g}
        self.assertEqual(len(prompts), 80)
        fresh = list(cases(harder=True, seed=6635, hard_seed=14271, lookup_seed=121)) + list(extra_cases())
        self.assertEqual(len({k for k, _, _ in fresh}), 32)
        self.assertFalse(prompts.intersection(p for _, p, _ in fresh))
        for ex in groups["format"]:
            self.assertEqual(list(json.loads(ex.answer)), ["item", "count"])

    def test_router_only_uses_the_request(self):
        self.assertEqual(select_profile("Prove this identity."), "reason")
        self.assertEqual(select_profile("Translate this into French."), "short")
        self.assertEqual(select_profile("Review the test plan."), "general")
        prompt = "Return only the integer."
        body = {"messages": [{"role": "user", "content": prompt}]}
        request = prepare(body, "auto", effort="high", budget=300)
        self.assertEqual(request["reasoning_effort"], "high")
        self.assertEqual(request["thinking_token_budget"], 300)
        self.assertEqual(select_profile(prompt, [LOOKUP]), "general")
        self.assertEqual(select_profile("Use lookup. Return only that number.", [LOOKUP]), "lookup")
        self.assertEqual(select_profile("Use lookup. Return only that number.", [LOOKUP, LOOKUP]), "general")
        for task, answer in (("irrelevant", "5"), ("edit", "19")):
            row = automatic(task, prompt, answer, {}, Mock(return_value=response("5")))
            self.assertEqual(row["profile"], "integer")

    def test_lookup_needs_exact_branch(self):
        for branch, correct in (("docs", True), ("main", False)):
            choice = response(None, "tool_calls", [{"id": "test", "function": {
                "name": "lookup", "arguments": json.dumps({"branch": branch})}}])
            request = Mock(side_effect=[choice, response("50037")])
            row = one("tool/docs", "Look up docs", "50037", {}, request)
            self.assertEqual(row["ok"], correct)
            self.assertEqual(request.call_count, 2 if correct else 1)

    def test_direct_is_opt_in(self):
        body = {"messages": [{"role": "user", "content": "What is a comet?"}]}
        self.assertEqual(prepare(body, "auto")["messages"], body["messages"])
        self.assertEqual(prepare(body, "direct")["reasoning_effort"], "low")
        self.assertIn("three sentences", prepare(body, "direct")["messages"][-1]["content"])

    def test_mix_is_separate(self):
        self.assertEqual(len(CFG["target_ids"]), len(set(CFG["target_ids"].values())))
        self.assertNotEqual(CFG["file_sha256"]["swift-Mix"], CFG["target_ids"]["swift-Mix"])
