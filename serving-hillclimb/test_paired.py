import copy
import unittest
from unittest.mock import patch, Mock

from panel import cases, compare
import paired
import original_quality


def response(text, finish="stop", calls=None):
    return {"choices": [{"message": {"content": text, "tool_calls": calls or []},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": 64, "completion_tokens": 15,
                      "prompt_tokens_details": {"cached_tokens": 0},
                      "completion_tokens_details": {"reasoning_tokens": 9}},
            "timings": {"predicted_per_second": 150, "prompt_per_second": 3200},
            "metrics": {"request_latency": {"ttft_ms": 20}}}


def fake_run(role="stock"):
    def request(body):
        last = body["messages"][-1]
        if "tools" in body and last["role"] == "user":
            return response(None, "tool_calls", [{"id": "test", "function": {
                "name": "lookup", "arguments": '{"branch":"main"}'}}])
        if last["role"] == "tool":
            return response(last["content"])
        return response(next(a for _, q, a in cases() if q == last["content"]))

    rows = [paired.one(*task, {}, request) for task in cases()]
    rows[-1]["calls"][0]["cached"] = 64
    return {"rows": rows, "summary": paired.summarize(rows), "role": role, "settings": {},
            "identity": dict(engine="test", target=role, kv="int8", states="int8", activations="bf16")}


class PairedTests(unittest.TestCase):
    def test_private_server_lifecycle(self):
        proc = Mock(pid=71)
        proc.poll.return_value = None
        status = {"ready": True, "instance": {"pid": 71}, "active_requests": [],
                  "memory_pressure": "normal", "thermal_state": "nominal", "verify_rows": "all",
                  "identity": {"cache": {"build_id": "test", "cached_states": "int8", "activations": "bf16"},
                               "kv": {"target_model_sha256": paired.CFG["target_ids"]["stock"], "format": "int8"}}}
        with patch("paired.available", return_value=56), patch("paired.api", return_value=status), \
                patch("paired.socket.socket"), patch("paired.Path.exists", return_value=True), \
                patch("paired.subprocess.Popen", return_value=proc):
            record = {}
            with paired.serve("stock", record) as errors:
                self.assertFalse(errors)
                self.assertIn("8359", record["command"])
            proc.terminate.assert_called_once()
            proc.wait.assert_called_once()
            with self.assertRaises(RuntimeError):
                paired.check(status, "updated")
            status["identity"]["kv"]["target_model_sha256"] = "unregistered"
            with self.assertRaises(RuntimeError):
                paired.check(status, "unknown")

    def test_frozen_original_requires_same_inputs(self):
        report = {"engine": "llama.cpp b13077", "options": original_quality.OPTIONS,
                  "settings": original_quality.SETTINGS, "revision": paired.CFG["revision"],
                  "swift_revision": paired.CFG["swift_revision"], "panel_sha256": "other"}
        with self.assertRaisesRegex(ValueError, "panel_sha256"):
            original_quality.frozen_controls(report, [])

    def test_harder_panel(self):
        full = list(cases(harder=True))
        self.assertEqual(full, list(cases(harder=True)))
        self.assertEqual(len(set(k for k, _, _ in full)), 26)
        self.assertEqual([x for x in full if not x[0].startswith("held-")], list(cases()))
        self.assertEqual([a for k, _, a in full if k.startswith("held-")],
                         ["14 17", "33 26", "11/72", "13/72", "Ben", "Anna", "760", "2992"])

    def test_bf16_cannot_win_on_speed(self):
        for first, middle in (("original", "swift"), ("swift", "original")):
            a, b = fake_run(first), fake_run(middle)
            a["summary"]["seconds"], b["summary"]["seconds"] = 20, 10
            result = paired.verdict([a, b, a])
            self.assertIn("BF16 quality reference only", result["warnings"])
            self.assertFalse(result["repeat_candidate"])

    def test_original_quality_requires_exact_response(self):
        for text, finish, expected in (("32", "stop", True), ("**32**", "stop", False),
                                       ("32", "length", False)):
            result = original_quality.score("math", "", "32", lambda _: response(text, finish)["choices"][0])
            self.assertEqual(result["ok"], expected)

    def test_original_tool_requires_round_trip(self):
        answer = response("70421")["choices"][0]
        self.assertFalse(original_quality.score("tool", "", "70421", lambda _: answer)["ok"])
        first = response(None, "tool_calls", [{"id": "test", "function": {
            "name": "lookup", "arguments": '{"branch":"main"}'}}])["choices"][0]
        request = Mock(side_effect=[first, answer])
        self.assertTrue(original_quality.score("tool", "", "70421", request)["ok"])
        self.assertEqual(request.call_args.args[0]["messages"][-1]["tool_call_id"], "test")

    def test_quality(self):
        r = fake_run()
        self.assertEqual(len(r["rows"]), 18)
        self.assertEqual(r["summary"]["passed"], 18)
        self.assertEqual(r["summary"]["thinking"], 19 * 9)
        self.assertEqual(len(r["rows"][-3]["calls"]), 2)

    def test_tool_requires_correct_arguments_and_result(self):
        for result in (response("70421"), response(None, "tool_calls", [{"id": "test", "function": {
                "name": "lookup", "arguments": '{"branch":"other"}'}}])):
            self.assertFalse(paired.one("tool", "", "70421", {}, lambda b: result)["ok"])

    def test_truncation_and_empty(self):
        for result in (response("32", "length"), response(None)):
            self.assertFalse(paired.one("math", "", "32", {}, lambda b: result)["ok"])

    def test_different_cases(self):
        with self.assertRaises(ValueError):
            compare({"a": True}, {"b": True})

    def test_cannot_cancel_out_losses(self):
        a, b = fake_run(), fake_run("updated")
        a["rows"][0]["ok"] = False
        b["rows"][1]["ok"] = False
        b["summary"]["seconds"] = 0
        v = paired.verdict([a, b, a])
        self.assertEqual(v["vs_first"]["lost"], ["python-1"])
        self.assertIn("lost tasks", v["warnings"])
        self.assertEqual(len(v["shared_successes"]), 16)
        self.assertEqual([row["thinking"] for row in v["shared_cost"]], [17 * 9] * 3)
        self.assertFalse(v["repeat_candidate"])

    def test_both_controls(self):
        a, b = fake_run(), fake_run("updated")
        c = copy.deepcopy(a)
        a["summary"]["seconds"], b["summary"]["seconds"], c["summary"]["seconds"] = 10, 9, 8
        self.assertFalse(paired.verdict([a, b, c])["repeat_candidate"])
        self.assertTrue(paired.verdict([a, b, a])["repeat_candidate"])
        c["rows"][1]["ok"] = False
        self.assertIn("unstable control", paired.verdict([a, b, c])["warnings"])

    def test_cache_pair(self):
        rows = fake_run()["rows"]
        rows[-1]["calls"][0]["cached"] = 0
        with self.assertRaises(RuntimeError):
            paired.summarize(rows)

    def test_same_weights(self):
        a, b = fake_run(), fake_run("updated")
        b["identity"]["target"] = a["identity"]["target"]
        with self.assertRaises(ValueError):
            paired.verdict([a, b, a])

    def test_pressure_keeps_quality_only(self):
        a, b = fake_run(), fake_run("swift")
        a["summary"]["seconds"], b["summary"]["seconds"] = 20, 10
        b["pressure_seen"] = True
        result = paired.verdict([a, b, a])
        self.assertIn("memory pressure, quality only", result["warnings"])
        self.assertFalse(result["repeat_candidate"])

    def test_do_not_load_under_critical_pressure(self):
        shared = {"active_requests": [], "admission": {"waiting": 0},
                  "weights": {"released": True, "restoring": False},
                  "memory_pressure": "critical", "thermal_state": "nominal"}
        with patch("paired.api", return_value=shared):
            with self.assertRaisesRegex(RuntimeError, "critical"):
                paired.available(start=True)

    def test_busy_host(self):
        with patch("paired.api", return_value={"active_requests": [1]}):
            with self.assertRaisesRegex(RuntimeError, "8300"):
                paired.available(start=True)


if __name__ == "__main__":
    unittest.main()
