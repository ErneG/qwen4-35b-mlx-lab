"""Offline checks for full-task NAX comparison. No weights or runtime imports."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from nax_tasks import audit, consume, cool, fingerprint, panel, read


def sample(suite="terminal"):
    """Build matching test records from real tasks with synthetic state digests."""
    source = read("expo-batch-terminal" if suite == "terminal" else "expo-batch-panel-"+suite)
    run = source["runs"][0]
    for turn in run["turns"]:
        size, steps = turn["rows"], turn["steps"]
        end = ((steps+15)//16)*16
        turn.update(lengths=[10]*size, stops=[steps]*size, ends=[7]*size, padded_steps=end, forced=[],
                    checkpoints=[dict(live=list(range(size)), step=end, offsets=[end+9]*size,
                                      state=fingerprint(["state",end]))])
    data = dict(suite=suite, fixture=None, identity=source["identity"], deploy=False,
                correctness_only=True, runs=[run,deepcopy(run)])
    data["runs"][1]["mode"] = "nax"
    if suite != "terminal":
        data["panel_sha256"] = fingerprint(panel(int(suite)))
    return data


class NaxTasks(unittest.TestCase):
    def test_padding_fix_preserves_both_panels_but_does_not_clear_saved_loss(self):
        for suite in ("5","6"):
            record = read(f"expo-padding-panel{suite}")
            earlier = read(f"expo-nax-panel{suite}-paced")
            self.assertTrue(record["invalidate_decode_padding"])
            result = audit(record)
            self.assertTrue(result["exact"] and result["complete"])
            self.assertFalse(result["quality_pass"])
            self.assertEqual(result["lost_vs_control"], [])
            self.assertEqual(result["lost_vs_prior_splash"], ["multi-file"])
            for a,b in zip(record["runs"], earlier["runs"], strict=True):
                self.assertEqual(a["turns"],b["turns"])

    def test_pacing_bounds_and_checks(self):
        events = Mock()
        with patch("nax_tasks.guard", events.guard), patch("nax_tasks.time", events.clock):
            events.clock.monotonic.return_value = 10
            for start, seconds in [(9.5, 0.5), (7.5, 2)]:
                events.reset_mock()
                cool("host", events.memory, start)
                self.assertEqual(events.mock_calls, [call.clock.monotonic(), call.guard("host"),
                    call.memory(), call.clock.sleep(seconds), call.guard("host"), call.memory()])
            events.guard.side_effect = RuntimeError("thermal")
            events.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "thermal"):
                cool("host", events.memory, 9)
            events.clock.sleep.assert_not_called()
            events.guard.side_effect = None
            events.memory.side_effect = [None, MemoryError()]
            with self.assertRaises(MemoryError):
                cool("host", events.memory, 9)

    def test_pacing_does_not_change_scoring(self):
        data = sample("6")
        unpaced = audit(data)
        data["paced"] = True
        self.assertEqual(audit(data), unpaced)
        data["paced"] = "true"
        with self.assertRaisesRegex(ValueError, "Invalid task configuration"):
            audit(data)

    def test_saved_singleton_fallback_fixes_state_only(self):
        with self.assertRaisesRegex(ValueError,"Interrupted"):
            audit(read("expo-nax-panel6"))
        first = audit(read("expo-nax-tasks-terminal"))
        repeat = audit(read("expo-nax-terminal-single"))
        self.assertFalse(first["exact"])
        self.assertTrue(repeat["exact"] and repeat["complete"])
        self.assertEqual(repeat["missed"], ["rename","sort"])
        self.assertEqual(repeat["lost_vs_control"], [])
        self.assertEqual(repeat["lost_vs_prior_splash"], ["sort"])
        self.assertFalse(repeat["quality_pass"])

    def test_padding_and_stop(self):
        rows, stops = [[]], [0]
        consume(rows,stops,0,[4,3],{2,7})
        self.assertEqual(consume(rows,stops,0,[5,7,9],{2,7}), 7)
        consume(rows,stops,0,[1,7],{2,7})
        self.assertEqual((rows,stops), ([[4,3,5]],[4]))

    def test_fresh_parity_separate_from_saved_scores(self):
        for suite, missed in [("terminal", ["port","rename"]), ("5",["held-order2-L2-1"]),
                              ("6",["python-3"])]:
            data = sample(suite)
            result = audit(data)
            self.assertTrue(result["exact"] and result["complete"] and result["saved_mlx_tokens_match"])
            self.assertFalse(result["quality_pass"] or result["deploy"])
            self.assertIsNone(result["timing"])
            self.assertEqual(result["missed"], missed)
            self.assertEqual(result["lost_vs_saved_mlx"], [])
            self.assertEqual(result["lost_vs_prior_splash"], {"terminal":["port"],"5":missed,"6":[]}[suite])
            for run in data["runs"]:
                run["turns"][0]["outputs"] = "a"*64
            result = audit(data)
            self.assertTrue(result["exact"])
            self.assertFalse(result["saved_mlx_tokens_match"])

    def test_lost_solve_despite_unchanged_score(self):
        data = sample("5")
        rows = data["runs"][1]["rows"]
        rows[0]["ok"] = False
        next(r for r in rows if r["id"]=="held-order2-L2-1")["ok"] = True
        result = audit(data)
        self.assertFalse(result["exact"])
        self.assertEqual(result["lost_vs_control"], [rows[0]["id"]])
        self.assertEqual(result["lost_vs_saved_mlx"], [rows[0]["id"]])

    def test_changed_turns(self):
        for change in (lambda r: r["rows"][0]["actions"].__setitem__(0, "rename"),
                       lambda r: r["turns"][0].update(outputs="b"*64),
                       lambda r: r["turns"][0]["ends"].__setitem__(0, 9),
                       lambda r: r["turns"][0]["checkpoints"][0].update(state="b"*64)):
            data = sample()
            change(data["runs"][1])
            self.assertFalse(audit(data)["exact"])

    def test_incomplete_or_wrong_workloads(self):
        for change in (lambda d: d.update(invalid="interrupted"),
                       lambda d: d["identity"].update(sha256="b"*64),
                       lambda d: d["runs"].pop(),
                       lambda d: d["runs"][0]["rows"].pop(),
                       lambda d: d["runs"][0]["rows"][0].update(fixture="b"*64),
                       lambda d: d["runs"][0]["turns"][0].update(inputs="b"*64),
                       lambda d: d["runs"][0]["turns"][0].update(forced=[1]),
                       lambda d: d["runs"][1]["turns"].pop(),
                       lambda d: d["runs"][1]["turns"][0]["checkpoints"].clear(),
                       lambda d: d["runs"][1]["turns"][0]["checkpoints"][0].update(offsets=[])):
            data = sample()
            change(data)
            with self.assertRaises(ValueError):
                audit(data)
        for change in (lambda d: d.update(panel_sha256="b"*64),
                       lambda d: d["runs"][1]["turns"].pop()):
            data = sample("6")
            change(data)
            with self.assertRaises(ValueError):
                audit(data)

    def test_filter_and_final_offsets(self):
        data = sample("5")
        for run in data["runs"]:
            turn = run["turns"][0]
            turn["stops"][0] = 31
            cp = turn["checkpoints"][0]
            cp["live"].pop(0)
            cp["offsets"].pop(0)
            turn["checkpoints"].insert(0, dict(step=32, live=list(range(30)),
                                               offsets=[41]*30, state="a"*64))
        self.assertTrue(audit(data)["exact"])
        data["runs"][0]["turns"][0]["checkpoints"].pop(0)
        with self.assertRaises(ValueError):
            audit(data)

    def test_partial_terminal_does_not_pass_suite(self):
        data = sample()
        data["fixture"] = "sort"
        for run in data["runs"]:
            run["rows"] = [r for r in run["rows"] if r["id"]=="sort"]
            run["turns"] = run["turns"][:3]
            for t in run["turns"]:
                t.update(rows=1, lengths=[10], stops=[t["steps"]], ends=[7], stopped=1)
                t["checkpoints"][0].update(live=[0],offsets=[9+t["padded_steps"]])
        result = audit(data)
        self.assertEqual(result["missed"], [])
        self.assertTrue(result["exact"])
        self.assertFalse(result["quality_pass"])
        self.assertIsNone(result["saved_mlx_tokens_match"])

    def test_quality_requires_complete_generation(self):
        data = sample("6")
        for run in data["runs"]:
            run["passed"] = len(run["rows"])
            for row in run["rows"]:
                row["ok"] = True
        self.assertTrue(audit(data)["quality_pass"])
        for run in data["runs"]:
            t = run["turns"][0]
            t.update(steps=4096, padded_steps=4096, stopped=0,
                     ends=[None]*t["rows"], stops=[0]*t["rows"])
            t["checkpoints"][0].update(step=4096, offsets=[4105]*t["rows"])
        result = audit(data)
        self.assertTrue(result["exact"])
        self.assertFalse(result["complete"] or result["quality_pass"])

    def test_paired_experts_exercise_and_fallback(self):
        for suite, cycles in [("terminal",0),("5",2000)]:
            data = sample(suite)
            data["paired_experts"] = True
            data["runs"][0]["pair_cycles"] = 0
            data["runs"][1].update(pair_cycles=cycles, expert_stats=dict(eligible=40,calls=cycles*40))
            self.assertTrue(audit(data)["exact"])
            data["runs"][1]["expert_stats"]["calls"] += 1
            with self.assertRaises(ValueError):
                audit(data)
            for bad in (1, 5000):
                data["runs"][1].update(pair_cycles=bad, expert_stats=dict(eligible=40,calls=bad*40))
                with self.assertRaisesRegex(ValueError, "Missing paired expert"):
                    audit(data)


if __name__ == "__main__":
    unittest.main()
