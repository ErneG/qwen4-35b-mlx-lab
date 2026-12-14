import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

from panel import cases
from profiles import adaptive, prepare, Profile
from swift_trials import compare_runs
from test_paired import fake_run, response
from try_swift import ask


class ProfileTests(unittest.TestCase):
    def test_indexed_integer_is_explicit_and_preserves_input(self):
        for _, prompt, _ in list(cases())[:12]:
            body = dict(messages=[dict(role="user",content=prompt)],max_tokens=4096,temperature=0)
            default = prepare(body, "auto")
            self.assertEqual(default, prepare(body, "integer"))
            self.assertEqual(default["reasoning_effort"], "xhigh")
            result = prepare(body, "integer-indexed")
            self.assertEqual(result["reasoning_effort"], "low")
            text = result["messages"][0]["content"]
            self.assertTrue(text.endswith(default["messages"][0]["content"]))
            self.assertEqual("track each item by index" in text, "print(" in prompt)
            self.assertEqual(body["messages"][0]["content"], prompt)
            self.assertEqual(result["max_tokens"], 4096)

    def test_isolated_answer(self):
        @contextmanager
        def serve(role, audit, *, verifier, exact_cache):
            self.assertEqual(verifier, "all")
            self.assertFalse(exact_cache)
            self.assertEqual(role, "swift-B1-half")
            audit["identity"] = "half"
            yield []

        with patch("try_swift.serve", serve), patch("try_swift.check", return_value="half"), \
                patch("try_swift.api") as api:
            for finish in ("stop", "length"):
                api.side_effect = [response("13", finish), {"requests": {"submitted": 1}}]
                if finish == "stop":
                    self.assertEqual(ask("swift-B1-half", "6+7", "integer", budget=400), "13")
                    self.assertEqual(api.call_args_list[0].args[1]["thinking_token_budget"], 400)
                else:
                    with self.assertRaises(RuntimeError):
                        ask("swift-B1-half", "6+7", "integer")

    def test_prepare_preserves_tools_and_history(self):
        body = {"messages": [{"role": "system", "content": "Keep source text."},
                             {"role": "user", "content": "Look up a number."}],
                "tools": [{"type": "function"}], "max_tokens": 2000}
        result = prepare(body, "lookup", budget=400)
        self.assertEqual(result["tools"], body["tools"])
        self.assertEqual(result["messages"][0], body["messages"][0])
        self.assertEqual(body["messages"][1]["content"], "Look up a number.")
        self.assertEqual(result["thinking_token_budget"], 400)
        self.assertEqual(prepare(dict(body, thinking_token_budget=12), "reason")["thinking_token_budget"], 12)
        with self.assertRaises(ValueError):
            prepare(body, "reason", budget=2000)
        with self.assertRaises(ValueError):
            prepare(body, "reason", effort="off", budget=200)
        with self.assertRaises(ValueError):
            prepare({"messages": body["messages"] * 2}, "reason")

    def test_integer_does_not_retry_wrong_answer(self):
        request = Mock(return_value=response("14"))
        row = adaptive("math-2", "return 13", "13", {}, request)
        self.assertFalse(row["ok"])
        self.assertEqual(request.call_count, 1)

    def test_retry_charges_both(self):
        request = Mock(side_effect=[response("**13**"), response("13")])
        row = adaptive("math-2", "return 13", "13", {"reasoning_effort": "xhigh"}, request)
        self.assertTrue(row["ok"])
        self.assertFalse(row["first_ok"])
        self.assertEqual(sum(c["thinking"] for c in row["calls"]), 18)

    def test_tool_does_not_retry(self):
        request = Mock(return_value=response("bad"))
        self.assertFalse(adaptive("tool", "", "13", {}, request)["ok"])
        request.assert_called_once()

    def test_budget_and_settings_are_local(self):
        settings = {"temperature": 0, "thinking_token_budget": 32}
        self.assertEqual(Profile("high", "", 256).apply("x", settings)[1]["thinking_token_budget"], 256)
        self.assertNotIn("thinking_token_budget", Profile("high", "").apply("x", settings)[1])
        self.assertEqual(settings["thinking_token_budget"], 32)

    def test_compact_format(self):
        body = {"messages": [{"role": "user", "content": "Return three codes."}]}
        request = prepare(body, "compact", budget=64)
        self.assertEqual(request["messages"][0]["content"], "Return three codes.\nPlain text only.")
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertEqual(request["thinking_token_budget"], 64)

    def test_fresh_panel(self):
        dev = {q for _, q, _ in cases(harder=True)}
        fresh = {q for _, q, _ in cases(harder=True, seed=6632, hard_seed=14268, lookup_seed=118)}
        self.assertEqual(len(fresh - dev), 21)

    def test_new_candidate_must_keep_all_references(self):
        runs = [dict(fake_run(role), label=name, policy=policy) for role, name, policy in (
            ("swift", "before", "fixed"), ("updated", "updated", "fixed"),
            ("swift", "adaptive", "adaptive"), ("swift", "after", "fixed"))]
        for i in [0, 2, 3]:
            runs[i]["rows"][0]["ok"] = False
        decision = compare_runs(runs, "adaptive")
        self.assertEqual(decision["lost_any"], ["math-0"])
        self.assertFalse(decision["repeat_candidate"])
        runs[1]["identity"]["engine"] = "other"
        with self.assertRaisesRegex(ValueError, "updated"):
            compare_runs(runs, "adaptive")
