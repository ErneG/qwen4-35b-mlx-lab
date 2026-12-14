"""Verify final-stop accounting with toy logits and saved terminal results."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from terminal_finish import audit, decode, nax_tasks, schedule, terminal_queue


def comparison(pairs=1, stock=False):
    saved = nax_tasks.read("expo-protocol-grammar-stock" if stock else "expo-protocol-grammar")
    data = dict(pairs=pairs, stock=stock, deploy=False, identity=saved["identity"], warmup=[], runs=[])
    for group, mode in schedule(pairs):
        run = deepcopy(saved["runs"][0])
        trial = dict(mode=mode, result=run, work=None)
        if mode != "control":
            for turn in run["turns"]:
                step = turn["steps"]
                if step != turn["padded_steps"]:
                    turn["checkpoints"][0].update(state="b"*64, step=step,
                                                  offsets=[n+step-1 for n in turn["lengths"]])
                    turn["padded_steps"] = step
            if mode == "finish":
                trial["work"] = dict(forwards=sum(t["steps"]-1 for t in run["turns"]),
                                     queued=40, skipped_heads=3, constrained_rows=140)
        if mode == "greedy":
            data[group] = trial
        else:
            data[group].append(trial)
    return data


class FinishTest(unittest.TestCase):
    def test_only_live_nonterminal_choices_permit_lookahead(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run in the speed environment for array checks")
        mx = SimpleNamespace(array=np.array, argmax=np.argmax, concatenate=np.concatenate,
                             async_eval=Mock())
        eos, delimiter = 7, 6
        def lm(tokens, *, cache, skip_logits=False):
            cache.append(tokens.tolist())
            if not skip_logits:
                return SimpleNamespace(logits=np.arange(8).reshape(1,1,-1) + tokens[:, :, None])
        def choices(rows, stops):
            return {1:[4]} if len(rows[1]) == 1 else {1:[4, delimiter]}
        original = nax_tasks.consume
        def consume(outputs, stops, i, tokens, ends):
            return original(outputs, stops, i, tokens, ends | {delimiter})
        ref = []
        for queue in (None, terminal_queue.QueuedStep()):
            cache = []
            with patch.object(nax_tasks, "consume", consume):
                _, outputs, stops, ends = decode(mx, lm, cache, np.array([[1], [2]]), {eos},
                                                delimiter, choices, Mock(), queue)
            self.assertEqual(stops, [2, 3])
            self.assertEqual(ends, [eos, delimiter])
            self.assertEqual(outputs, [[1], [2, 4]])
            self.assertEqual(len(cache), 2)
            if queue:
                self.assertEqual(cache, ref)
                self.assertEqual(queue.work["queued"], 1)
                self.assertIsNone(queue.pending)
            ref = cache
        lm = Mock()
        decode(mx, lm, [], np.array([[eos], [eos]]), {eos}, delimiter, choices, Mock(),
               terminal_queue.QueuedStep())
        lm.assert_not_called()

    def test_saved_work_and_paired_order(self):
        result = audit(comparison())
        self.assertEqual(result["saved_forwards"], 34)
        self.assertEqual(result["work"]["forwards"], 186)
        self.assertIsNone(result["timing"])
        self.assertEqual(audit(comparison(stock=True))["solved"], ["port", "rename"])
        self.assertEqual(audit(comparison(5))["timing"]["verdict"], "overlap")

    def test_pair_ratios_account_for_reversed_trials(self):
        data = comparison(5)
        for t in data["runs"]:
            t["result"]["seconds"] = 120 if t["mode"] == "control" else 100
        timing = audit(data)["timing"]
        self.assertEqual(timing["median_speedup"], 1.2)
        self.assertEqual(timing["wins"], 5)
        self.assertEqual(timing["verdict"], "faster")

    def test_outcome_diagnostics(self):
        for edit, message in ((dict(actions=[]), "actions for port"),
                              (dict(output=114, thinking=29), "token counts for port"),
                              (dict(thinking=27), "token counts for port"),
                              (dict(id="rename"), "task order at port"),
                              (dict(failed=1), "outcome for port")):
            data = comparison()
            data["runs"][0]["result"]["rows"][1].update(edit)
            with self.assertRaisesRegex(ValueError, message):
                audit(data)

    def test_deny_drift_and_leftover_work(self):
        for edit in (lambda d: d.update(invalid="pressure"),
                     lambda d: d["warmup"].pop(),
                     lambda d: d["runs"].reverse(),
                     lambda d: d["runs"][1]["work"].update(forwards=187),
                     lambda d: d["runs"][1]["work"].update(queued=0),
                     lambda d: d["greedy"]["result"]["turns"][0]["checkpoints"][0].update(state="c"*64),
                     lambda d: d["runs"][1]["result"]["turns"][0].update(padded_steps=48),
                     lambda d: d["runs"][1]["result"]["turns"][0]["checkpoints"][0].update(step=48),
                     lambda d: d["runs"][0]["result"]["turns"][0]["ends"].pop(),
                     lambda d: d["warmup"][1]["result"]["turns"][0].update(outputs="0"*64),
                     lambda d: d["greedy"]["result"]["rows"][1]["actions"].reverse()):
            data = comparison(5)
            edit(data)
            with self.assertRaises(ValueError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
