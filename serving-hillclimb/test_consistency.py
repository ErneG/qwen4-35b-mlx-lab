"""Run against the saved evidence with the system Python. No MLX import."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from consistency_audit import audit, read
from hidraft import (BLOCK, BUDGET, FAR_PAGES, PAGE, QUERIES, RECENT, accepted,
                     check_prefix, layout, query_positions, replay)


class ArithmeticTests(unittest.TestCase):
    def test_reference_and_failed_kernel(self):
        base = read("batch-05")
        self.assertFalse(audit(read("consistent-01"), base)["exact"])
        result = audit(read("consistent-02"), base)
        self.assertTrue(result["exact"])
        self.assertIsNone(result["timing"])
        self.assertFalse(result["deploy"])
        large = read("consistent-03")
        self.assertTrue(audit(large, large)["exact"])

    def test_reject_control_drift_even_if_both_match(self):
        for field in ("state", "output"):
            data = read("consistent-02")
            for r in data["runs"]:
                r[field] = "changed"
            with self.assertRaisesRegex(ValueError, "Greedy baseline changed"):
                audit(data, read("batch-05"))

    def test_no_credit_for_missing_or_mixed_runs(self):
        base = read("batch-05")
        for record in ("consistent-04","consistent-stock"):
            with self.assertRaisesRegex(ValueError, "Interrupted"):
                audit(read(record), base)
        data = read("consistent-02")
        with self.assertRaisesRegex(ValueError, "Different identity"):
            audit(data, read("batch-stock"))
        data["runs"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete benchmark"):
            audit(data, base)

    def test_all_states_and_continuations_required(self):
        data = read("consistent-02")
        for key in ("state_matches", "continuation_matches", "matched"):
            trial = deepcopy(data)
            trial["runs"][1][key] -= 1
            self.assertFalse(audit(trial,read("batch-05"))["exact"])

    def test_initial_call_changes_prefill(self):
        short, long, normal = [read("recurrent-"+s) for s in ("8","9","natural")]
        for x in (short, long):
            self.assertEqual(x["inputs"], normal["inputs"])
            self.assertEqual(x["identity"], normal["identity"])
        self.assertNotEqual(short["prefill_state"], normal["prefill_state"])
        self.assertEqual(long["prefill_state"], normal["prefill_state"])
        self.assertFalse(any(short["mismatches"].values()))
        self.assertEqual(long["mismatches"], normal["mismatches"])
        self.assertGreater(normal["mismatches"]["state_1"], 0)


class HiDraftTests(unittest.TestCase):
    def test_chronological_budget(self):
        for length in (BUDGET+1, 6339, 32768):
            bound = (length-RECENT)//PAGE
            pages = list(range(bound-1,bound-1-FAR_PAGES,-1))
            rows = layout(length, pages)
            self.assertEqual(len(rows), BUDGET)
            self.assertEqual(rows, sorted(set(rows)))
            self.assertEqual(rows[-RECENT:], list(range(length-RECENT,length)))
            self.assertEqual(rows[0], min(pages)*PAGE)
            self.assertLess(max(rows), length)

    def test_no_duplicate_partial_or_overlapping_pages(self):
        good = list(range(FAR_PAGES))
        for bad in (good[:-1], good+[0], good[:-1]+[0], good[:-1]+[-1],
                    good[:-1]+[(6339-RECENT)//PAGE], good[:-1]+[3.5]):
            with self.assertRaises(ValueError):
                layout(6339,bad)

    def test_short_prefix(self):
        for n in (0, 1, BUDGET):
            self.assertEqual(layout(n, []), list(range(n)))
        with self.assertRaises(ValueError):
            layout(20,[0])

    def test_only_committed_prefix_is_visible(self):
        length = 6339
        check_prefix(length, length, length)
        for bank, keys in [(length+1,length),(length,length+1),(length-1,length)]:
            with self.assertRaises(ValueError):
                check_prefix(length,bank,keys)
        for i, stop in enumerate(query_positions(length)):
            self.assertEqual(stop, length-QUERIES+i)

    def test_stop_at_first_mismatch_or_end(self):
        self.assertEqual(accepted([1, 8, 3], [1, 2, 3]), 1)
        self.assertEqual(accepted([1, 2, 3], [1, 2]), 2)
        self.assertEqual(accepted([1], []), 0)
        emitted = list(range(BLOCK+2))
        proposals = [list(range(i+1, i+BLOCK)) for i in emitted]
        proposals[1][0] = -1
        kept, rounds = replay(emitted, proposals)
        self.assertEqual(kept, [BLOCK-1, 0, BLOCK-1])
        self.assertEqual(rounds, [BLOCK, 2])
        with self.assertRaises(ValueError):
            replay(emitted, proposals[:-1])

    def test_completed_replay_is_not_a_speed_win(self):
        case, = read("hidraft-02")["cases"]
        self.assertTrue(case["correct"] and case["native_window_match"])
        window, selected = [case["stats"][key] for key in ("window","selected")]
        self.assertGreater(selected["rounds"],window["rounds"])
        for stats in case["stats"].values():
            self.assertEqual(len(stats["accepted"]),case["emitted"]-BLOCK+1)
            self.assertAlmostEqual(stats["committed_per_round"]*stats["rounds"],case["emitted"])
