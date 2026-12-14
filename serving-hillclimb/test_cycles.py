import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import copy_bench
import cycle_bench
from paired import CFG, check
from profiles import automatic, prepare
from test_paired import response
from work_local import process
from work_units import tool_text
from try_swift import ask


def preview(text):
    return response(None, "tool_calls", [dict(id="1", type="function", function=dict(
        name="preview_line", arguments=json.dumps(dict(text=text))))])


class CycleTests(unittest.TestCase):
    def test_reserve_applies_only_to_reasoning(self):
        send = Mock(return_value=response("7"))
        row = automatic("sample","How many points?", "7", CFG["settings"], send, reserve=True)
        self.assertEqual(row["budget"], 3072)
        self.assertEqual(send.call_args.args[0]["thinking_token_budget"], 3072)
        automatic("sample","Extract the label.", "7", CFG["settings"], send, reserve=True)
        self.assertNotIn("thinking_token_budget", send.call_args.args[0])
        self.assertNotIn("thinking_token_budget", CFG["settings"])
        body = dict(CFG["settings"], messages=[dict(role="user",content="How many points?")])
        self.assertEqual(prepare(body, "auto", reserve=True)["thinking_token_budget"], 3072)
        self.assertEqual(prepare(body, "auto", budget=1024, reserve=True)["thinking_token_budget"], 1024)
        self.assertNotIn("thinking_token_budget", prepare(body, "short", reserve=True))
        with self.assertRaises(ValueError):
            prepare(body,"auto",effort="off",reserve=True)

    def test_isolated_adaptive_experiment(self):
        with patch("try_swift.serve") as server, patch("try_swift.check",return_value="custom"), \
                patch("try_swift.api",side_effect=[response("13"), {"requests":{"submitted":1}}]):
            def start(role, audit, **kwargs):
                from contextlib import nullcontext
                audit["identity"] = "custom"
                return nullcontext([])
            server.side_effect = start
            self.assertEqual(ask("updated", "6+7", "integer", adaptive_rows=True), "13")
            self.assertEqual(server.call_args.kwargs, {"verifier":"auto", "exact_cache":True})
            with self.assertRaises(ValueError):
                ask("stock", "6+7", "integer", adaptive_rows=True)

    def test_auto_requires_opt_in(self):
        state = dict(verify_rows="auto", active_requests=0, memory_pressure="normal", thermal_state="nominal",
                     identity=dict(cache=dict(build_id="x",cached_states="exact",activations="bf16"),
                                   kv=dict(target_model_sha256=CFG["target_ids"]["updated"], format="int8")))
        with self.assertRaises(RuntimeError):
            check(state, "updated")
        self.assertEqual(check(state, "updated", verifier="auto")["engine"], "x")

    def test_acceptance_weighted_by_cycles(self):
        rows = [dict(kind=kind, cycles=n, accepted_draft_tokens=1, drafted_tokens=7*n, decode=300,
                     prefill=4000, seconds=2, ok=True) for kind in ("edit","reason","doc") for n in range(1,6)]
        result = cycle_bench.summarize(rows)["edit"]
        self.assertAlmostEqual(result["tokens_per_cycle"], 1 + 5/15)
        self.assertAlmostEqual(result["accepted_fraction"], 5/105)
        with self.assertRaises(ValueError):
            cycle_bench.summarize(rows[:-1])

    def test_tool_reply_is_only_a_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"a.py"
            original = b"def f(x):\r\n    return x\r\n"
            path.write_bytes(original)
            send = Mock(return_value=preview("return 2*x"))
            self.assertEqual(process(path, ["Double"], 2, send, mode="tool"),
                             ["def f(x):\r\n    return 2*x\r\n"])
            self.assertEqual(send.call_args.args[0]["tool_choice"], "required")
            self.assertEqual(send.call_args.args[0]["reasoning_effort"], "off")
            with self.assertRaises(ValueError):
                process(path, ["Double"], 2, Mock(return_value=preview("a\nb")), mode="tool")
            self.assertEqual(path.read_bytes(),original)

    def test_only_one_known_tool_allowed(self):
        choice = preview("x")["choices"][0]
        self.assertEqual(tool_text(choice),"x")
        bad = copy.deepcopy(choice)
        bad["message"]["tool_calls"][0]["function"]["name"] = "write"
        with self.assertRaises(ValueError):
            tool_text(bad)
        bad = copy.deepcopy(choice)
        bad["message"]["tool_calls"][0]["function"]["arguments"] = '{"text":"x","text":"y"}'
        with self.assertRaises(ValueError):
            tool_text(bad)
        choice["message"]["tool_calls"] *= 2
        with self.assertRaises(ValueError):
            tool_text(choice)

    def test_checked_files_and_result_gate(self):
        records = []
        for i, verifier in enumerate(("all","auto","all")):
            rows = []
            for case in copy_bench.files(7830):
                src, edit, _, target = case
                self.assertEqual(src.splitlines()[edit.line-1], edit.original)
                value = target.splitlines()[edit.line-1]
                for mode in ("whole","direct","low","tool"):
                    data = preview(value) if mode == "tool" else response(target if mode=="whole" else value)
                    data["usage"]["completion_tokens_details"]["reasoning_tokens"] = 0
                    row = copy_bench.execute(case, mode, Mock(return_value=data))
                    self.assertTrue(row["ok"])
                    row.update(wall_s=1 if i==1 else 2, decode=500 if i==1 else 350)
                    rows.append(row)
            records.append(dict(identity="custom", verifier=verifier, memory_start="normal", memory_end="normal",
                                rows=rows, summary=copy_bench.summary(rows)))
        self.assertTrue(copy_bench.verdict(records)["passed"])
        records[1]["rows"][0]["cached"] = 100
        self.assertFalse(copy_bench.verdict(records)["passed"])
        records[1]["rows"].pop()
        with self.assertRaises(ValueError):
            copy_bench.verdict(records)
