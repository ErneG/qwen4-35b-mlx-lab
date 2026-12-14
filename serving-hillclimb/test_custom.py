import unittest
from unittest.mock import patch

from draft_trace import DRAFT_DIGEST, tasks
from draft_gate import check_terminal, timing
from draft_terminal import fixtures, task
from paired import target_id
from fit_custom import blocks
from live_custom import anchor, panel, summarize, compare_runs


class DraftTests(unittest.TestCase):
    def test_split_by_subject_and_role(self):
        rows = list(tasks())
        self.assertEqual(len({q for _, _, _, q in rows}), 84)
        for group, n in [("train", 20), ("dev", 4), ("test", 4)]:
            for task in ("code", "reason", "tool"):
                self.assertEqual(sum(r[:2] == (group, task) for r in rows), n)
        self.assertFalse({r[-1] for r in rows} & {r[2] for r in panel()})

    def test_current_anchor_and_terminal_block(self):
        records = [dict(offset=0, count=3), dict(offset=3, count=4), dict(offset=7, count=4)]
        self.assertEqual([y for _, y in blocks(records, list(range(11)))],
                         [list(range(8)), list(range(3, 11))])
        with self.assertRaises(ValueError):
            list(blocks(records[1:], list(range(11))))
        with self.assertRaises(ValueError):
            list(blocks(records, list(range(12))))

    def test_aggregate_cycles(self):
        def row(n, a):
            return dict(group="code", ok=True, cycles=n, accepted_draft_tokens=a, drafted_tokens=7*n,
                        wall_s=1, calls=[dict(decode=200, prefill=4000)])
        summary = summarize([row(1,1), row(3,9)])["code"]
        self.assertEqual(summary["tokens_cycle"], 3.5)
        self.assertEqual(summary["acceptance"], 10/28)

    def test_reject_changed_target_or_spurious_win(self):
        def run(variant):
            return dict(variant=variant, layout=variant, draft=variant, identity=dict(target=variant),
                        unchanged={"target": "same"}, rows=[dict(id="a", ok=True, reply="1", prompt="2")])
        runs = [run(name) for name in ("stock", "base", "trained")]
        runs[-1]["rows"][0].update(ok=False, reply="different")
        checks = compare_runs(runs, {"a": True})
        self.assertEqual(checks[-1]["changed"], ["a"])
        self.assertEqual(checks[-1]["original"]["lost"], ["a"])
        runs[-1]["unchanged"]["target"] = "changed"
        with self.assertRaises(ValueError):
            compare_runs(runs, {"a": True})

    def test_anchor_ids(self):
        tasks, control = anchor()
        self.assertEqual(list(control), [k for k, _, _ in tasks])
        self.assertEqual(len(control), 10)

    def test_terminal_uses_only_declared_actions(self):
        import json
        def replay(actions, answer):
            def request(body):
                msg = {"content": answer}
                finish = "stop"
                if actions:
                    fn = dict(name="terminal", arguments=json.dumps(dict(action=actions.pop(0))))
                    msg = dict(tool_calls=[dict(id="abc", function=fn)])
                    finish = "tool_calls"
                return {"choices":[dict(message=msg, finish_reason=finish)],
                        "usage":dict(completion_tokens=20,completion_tokens_details=dict(reasoning_tokens=2))}
            return request
        for case in fixtures():
            self.assertTrue(task(case, replay(list(case[-2]),case[-1]))["ok"])
            with patch("draft_terminal.apply_action") as action:
                self.assertEqual(task(case, replay(["unknown"],case[-1]))["invalid"], 1)
                action.assert_not_called()

    def test_terminal_gate_checks_each_task(self):
        def run(i):
            role = ("updated", "expo-trained")[i%2]
            return dict(role=role, draft=(DRAFT_DIGEST,"trial")[i%2],
                        identity=dict(target=target_id(role)),
                        rows=[dict(id=k, fixture=k, invalid=0, failed=0, ok=True, seconds=2, first_action_s=1)
                              for k in ("port","rename","sort")])
        runs = [run(i) for i in range(11)]
        self.assertFalse(check_terminal(runs,"trial")[0])
        runs[3]["rows"][1]["ok"] = False
        runs[7]["rows"][0]["seconds"] = 4
        issues, _ = check_terminal(runs,"trial")
        self.assertIn("rename lost a solve", issues)
        self.assertIn("port seconds has a higher median or P90", issues)
        with self.assertRaises(ValueError):
            check_terminal(runs[:-1],"trial")
        with self.assertRaises(ValueError):
            timing([1]*5,[float("nan")]*5)
