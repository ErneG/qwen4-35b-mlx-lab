"""Offline lookahead tests with toy logits and saved terminal state hashes."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from terminal_queue import QueuedStep, audit, nax_tasks, reference_run


def comparison(pairs=1, stock=False):
    ref = reference_run(stock)
    saved = nax_tasks.read("expo-protocol-grammar-stock" if stock else "expo-protocol-grammar")
    count = sum(t["padded_steps"]-1 for t in ref["turns"])
    work = dict(forwards=count, queued=count//2, skipped_heads=3, constrained_rows=140)
    def pair():
        return [dict(mode="control", result=deepcopy(ref), work=None),
                dict(mode="queued", result=deepcopy(ref), work=work.copy())]
    return dict(pairs=pairs, stock=stock, deploy=False, identity=saved["identity"],
                warmup=pair() if pairs == 5 else [],
                runs=[r for i in range(pairs) for r in pair()[::(-1 if i % 2 else 1)]])


class QueueTest(unittest.TestCase):
    def test_queue_matches_greedy_across_windows(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run in the speed environment for array checks")
        mx = SimpleNamespace(array=np.array, argmax=np.argmax, concatenate=np.concatenate,
                             async_eval=Mock())
        def lm(tokens, *, cache, skip_logits=False):
            cache[0].state.append(tokens.tolist())
            if not skip_logits:
                return SimpleNamespace(logits=np.arange(8).reshape(1,1,-1) + tokens[:, :, None])
        cache, ref = [SimpleNamespace(state=[])], [SimpleNamespace(state=[])]
        actual = expected = np.array([[1], [2]])
        step = QueuedStep()
        # A newly opened call invalidates the queued argmax. Both rows then
        # have forced tokens. The last row returns to unconstrained padding.
        for window in [[{}, {0:[1, 3], 1:[2]}, {0:[2], 1:[3]}, {0:[4]}],
                       [{0:[3]}, {}, {}, {}]]:
            for i, choices in enumerate(window):
                expected = nax_tasks.select_tokens(np, lm(expected, cache=ref).logits, choices)
                actual = step(mx, lm, cache, actual, choices, len(window)-i)
                self.assertEqual(expected.tolist(), actual.tolist())
            self.assertIsNone(step.pending)
            self.assertEqual(cache, ref)
        self.assertEqual(step.work, dict(forwards=8, queued=4, skipped_heads=1, constrained_rows=6))

    def test_exactness_and_timing_scope(self):
        single = audit(comparison())
        self.assertEqual(single["control_forwards"], 220)
        self.assertTrue(single["all_passed"])
        self.assertIsNone(single["timing"])
        stock = audit(comparison(stock=True))
        self.assertEqual(stock["solved"], ["port", "rename"])
        self.assertFalse(stock["all_passed"])
        data = comparison(5)
        self.assertEqual(audit(data)["timing"]["verdict"], "overlap")
        for r in data["runs"]:
            if r["mode"] == "control":
                r["result"]["seconds"] += 1
        self.assertEqual(audit(data)["timing"]["verdict"], "faster")

    def test_invalid_or_incomplete_runs_never_pass(self):
        for edit in (lambda d: d.update(invalid="pressure"),
                     lambda d: d["warmup"].pop(),
                     lambda d: d["runs"].pop(),
                     lambda d: d["runs"].reverse(),
                     lambda d: d["runs"][1]["work"].update(forwards=219),
                     lambda d: d["runs"][1]["work"].update(queued=0),
                     lambda d: d["runs"][0]["result"].update(seconds=float("nan")),
                     lambda d: d["warmup"][1]["result"]["rows"][1]["actions"].reverse(),
                     lambda d: d["runs"][-1]["result"]["turns"][2].update(outputs="0"*64),
                     lambda d: d["runs"][2]["result"]["turns"][0]["checkpoints"][0].update(state="0"*64)):
            data = comparison(5)
            edit(data)
            with self.assertRaises(ValueError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
