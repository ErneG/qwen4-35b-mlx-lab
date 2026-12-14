"""Exercise expert staging and evidence checks without loading weights."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "speed/c"))
from consistency_audit import audit, read, EXPERT_BYTES
from prefill_grouped import stage_fields


class ExpertCacheTests(unittest.TestCase):
    def test_final_round_preserves_width(self):
        base = read("batch-05")
        for name in ("short-tail","short-tail-position"):
            trial = read(name)
            self.assertEqual(trial["runs"][1]["matched"],8)
            self.assertFalse(audit(trial,base)["exact"])
        trial = read("skip-last")
        report = audit(trial,base)
        self.assertTrue(report["exact"])
        self.assertTrue(report["timing"]["blockers"])
        trial["runs"][1]["skipped_last_draft"] = False
        with self.assertRaisesRegex(ValueError,"Incorrect final round"):
            audit(trial,base)

    def test_paired_resident_runs(self):
        trial = read("paired-eight")
        result = audit(trial,read("batch-05"))
        self.assertTrue(result["exact"])
        self.assertEqual(result["schedules"],[dict(rounds=10,tail_rounds=2,tail_tokens=10,
                                                   committed=128,inactive_slots=8,slots=80)])
        self.assertTrue(result["timing"]["blockers"])
        self.assertFalse(result["deploy"])
        stock = audit(read("paired-stock"),read("batch-stock"))
        self.assertTrue(stock["exact"])
        self.assertIsNone(stock["timing"])
        trial["paced"] = True
        with self.assertRaisesRegex(ValueError,"Correctness run"):
            audit(trial,read("batch-05"))

    def test_saved_32_row_output_and_acceptance(self):
        scratch = read("scratch-32")
        base = read("consistent-03")
        report = audit(scratch, base)
        self.assertTrue(report["exact"])
        self.assertIsNone(report["timing"])
        self.assertEqual(scratch["runs"][1]["retained"],base["runs"][1]["retained"])
        self.assertEqual(scratch["runs"][1]["expert_stats"],dict(eligible=40,calls=440))
        for name in ("file-32-01","file-32-02","file-32-stream","paired-32","paired-128","paired-128-paced"):
            with self.assertRaisesRegex(ValueError,"Interrupted"):
                audit(read(name),base)

    def test_scratch_exclusive_and_released_after_abort(self):
        scratch = SimpleNamespace(busy=False, load=Mock())
        fields = [({}, "weight", object()) for _ in range(9)]
        layer = SimpleNamespace(fields=fields, scratch=scratch)
        other = SimpleNamespace(fields=[({}, "weight", object()) for _ in range(9)],scratch=scratch)
        rows = [0,5,255]
        with self.assertRaises(InterruptedError), stage_fields(layer, Mock(), rows):
            self.assertTrue(scratch.busy)
            self.assertEqual(scratch.load.call_count,9)
            for i,(_,_,raw) in enumerate(fields):
                scratch.load.assert_any_call(i,raw,rows)
            with self.assertRaises(ValueError), stage_fields(other, Mock()):
                self.fail()
            raise InterruptedError()
        self.assertFalse(scratch.busy)
        self.assertTrue(all(not op for op,_,_ in fields))
        scratch.load.side_effect = MemoryError()
        with self.assertRaises(MemoryError), stage_fields(layer, Mock()):
            self.fail()
        self.assertFalse(scratch.busy)

    def test_no_credit_for_partial_projection_or_missing_pair(self):
        base = read("batch-05")
        trial = read("nax-schedule")
        del trial["mapped_experts"]
        trial.update(paired_experts=True, grouped_prefill=True, expert_staging="scratch",
                     file_experts=dict(layers=40,tensors=360,bytes=EXPERT_BYTES))
        candidate = trial["runs"][1]
        candidate["expert_stats"] = dict(eligible=40,calls=40*(candidate["cycles"]+1))
        self.assertIsNone(audit(trial,base)["timing"])
        candidate["expert_stats"]["calls"] -= 1
        with self.assertRaisesRegex(ValueError,"Missed paired"):
            audit(trial,base)
        trial["file_experts"]["bytes"] -= 1
        with self.assertRaisesRegex(ValueError,"Incomplete expert"):
            audit(trial,base)
