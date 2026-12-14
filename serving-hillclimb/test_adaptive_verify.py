"""Offline selector checks. All passing speeds and task reports below are synthetic."""
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from adaptive_verify import qualify
from consistency_audit import read


def synthetic_trial():
    record = read("nax-schedule")
    del record["mapped_experts"], record["correctness_only"]
    record.update(pairs=5, warmup=read("nax-batch-01")["warmup"], invalidate_decode_padding=True)
    original, record["runs"] = record["runs"], []
    for i in range(5):
        for run in deepcopy(original if i % 2 == 0 else original[::-1]):
            seconds = (1 if run["mode"] == "greedy" else 0.8) + i*0.01
            run.update(pair=i, seconds=seconds, tps=128/seconds, prefill_s=1)
            if run["mode"] == "nax":
                run["abort_checked"] = False
            record["runs"].append(run)
    return record


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.base = read("batch-05")
        self.trial = synthetic_trial()
        self.tasks = [dict(identity=self.base["identity"], suite=s, fixture=None, saved_mlx_tokens_match=True,
                           quality_pass=True, exact=True, invalidate_decode_padding=True)
                      for s in ("terminal", "5", "6")]
        # Exercise the selector with simulated task audit reports. No model or task execution.
        task_audit = patch("nax_tasks.audit", side_effect=dict)
        task_audit.start()
        self.addCleanup(task_audit.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MLX_GATED_DELTA_CHUNK", None)

    def select(self, policy, **options):
        inputs = dict(identity=self.base["identity"], lengths=[72]*8, steps=16,
                      cache_limit_mib=128, mapped_experts=0, file_experts=None, paired_experts=False)
        return policy.select(**{**inputs, **options})

    def test_known_evidence_stays_greedy(self):
        for name in ("nax-schedule", "nax-mapped-01", "nax-batch-01", "nax-batch-02",
                     "nax-large", "nax-large-02", "nax-packed", "nax-replay", "consistent-02"):
            with self.subTest(name=name):
                policy = qualify(read(name), self.base, self.tasks)
                self.assertTrue(policy.blockers)
                self.assertEqual(self.select(policy), "greedy")
        self.assertTrue(qualify(read("nax-stock"), read("batch-stock"), self.tasks).blockers)

    def test_use_only_pre_batch_information(self):
        policy = qualify(self.trial, self.base, self.tasks)
        self.assertFalse(policy.blockers)
        self.trial.clear()
        self.assertEqual(self.select(policy), "nax")
        for changed in (dict(steps=15), dict(steps=17), dict(lengths=[72]*9),
                        dict(lengths=[72]*7 + [94]), dict(lengths=[56]*8),
                        dict(mapped_experts=1), dict(cache_limit_mib=64),
                        dict(identity=read("batch-stock")["identity"]),
                        dict(identity={**self.base["identity"], "sha256":"changed"})):
            with self.subTest(changed=changed):
                self.assertEqual(self.select(policy, **changed), "greedy")
        os.environ["MLX_GATED_DELTA_CHUNK"] = "16"
        self.assertEqual(self.select(policy), "greedy")

    def test_invalid_benchmark(self):
        for change in (dict(pairs=1), dict(cache_limit_mib=256), dict(first_prefill_length=8),
                       dict(modes=["greedy","serial"]), dict(correctness_only=True),
                       dict(mapped_experts=16), dict(paced=True), dict(warmup=[]), dict(invalid="pressure")):
            with self.subTest(change=change):
                self.assertTrue(qualify({**self.trial, **change}, self.base, self.tasks).blockers)
        self.assertTrue(qualify(self.trial, deepcopy(self.trial), self.tasks).blockers)
        for key in ("state", "output", "abort_checked"):
            trial = deepcopy(self.trial)
            trial["warmup"][1][key] = False
            self.assertTrue(qualify(trial, self.base, self.tasks).blockers)
        for record in (self.trial, self.base):
            record["identity"]["model"] = "other"
        self.assertTrue(qualify(self.trial, self.base, self.tasks).blockers)

    def test_missing_trace_or_hash_drift(self):
        for key in ("lengths_by_round", "retained", "cycles", "state_matches", "output",
                    "state", "matched", "continuation_matches", "pair"):
            with self.subTest(key=key):
                trial = deepcopy(self.trial)
                del trial["runs"][1][key]
                self.assertTrue(qualify(trial, self.base, self.tasks).blockers)

    def test_timing_uses_all_rows_and_includes_prefill(self):
        for change in (dict(prefill_s=1.1), dict(seconds=1, tps=128),
                       dict(seconds=2, tps=64), dict(tps=999)):
            with self.subTest(change=change):
                trial = deepcopy(self.trial)
                trial["runs"][1].update(saturated_tps=10000, **change)
                self.assertTrue(qualify(trial, self.base, self.tasks).blockers)

    def test_invalid_greedy_reference(self):
        for change in (dict(seconds=0), dict(tps=float("nan")), dict(prefill_s=-1),
                       dict(matched=7), dict(output="changed"), dict(state="changed")):
            with self.subTest(change=change):
                base = deepcopy(self.base)
                last = [r for r in base["runs"] if r["mode"] == "greedy"][-1]
                last.update(change)
                self.assertTrue(qualify(self.trial, base, self.tasks).blockers)

    def test_quality_coverage(self):
        self.assertTrue(qualify(self.trial, self.base).blockers)
        for record in [self.trial, *self.tasks]:
            del record["invalidate_decode_padding"]
            self.assertTrue(qualify(self.trial, self.base, self.tasks).blockers)
            record["invalidate_decode_padding"] = True
        for change in (dict(identity=read("batch-stock")["identity"]), dict(suite="5"),
                       dict(fixture="sort"), dict(quality_pass=False), dict(exact=False),
                       dict(saved_mlx_tokens_match=False), dict(paired_experts=True)):
            with self.subTest(change=change):
                tasks = deepcopy(self.tasks)
                tasks[0].update(change)
                self.assertTrue(qualify(self.trial, self.base, tasks).blockers)

    def test_file_backing_and_pairing_must_match(self):
        mapping = dict(layers=40, tensors=360, bytes=34225520640)
        options = dict(file_experts=mapping, paired_experts=True)
        self.trial.update(options)
        for r in self.trial["warmup"] + self.trial["runs"]:
            if r["mode"] == "nax":
                r["expert_stats"] = dict(eligible=40, calls=40*(r["cycles"] + int(r["abort_checked"])))
        self.assertTrue(qualify(self.trial, self.base, self.tasks).blockers)
        control = deepcopy(self.trial)
        control.update(pairs=1, warmup=[], runs=control["runs"][:2])
        control["runs"][0].update(seconds=2, tps=64)
        self.assertTrue(qualify(self.trial, control, self.tasks).blockers)
        for task in self.tasks:
            task.update(options)
        self.assertTrue(qualify(self.trial, control, self.tasks).blockers)
        for record in [self.trial, control, *self.tasks]:
            del record["file_experts"]
        policy = qualify(self.trial, control, self.tasks)
        self.assertFalse(policy.blockers)
        self.assertEqual(self.select(policy, **options), "greedy")
        self.assertEqual(self.select(policy, file_experts=mapping), "greedy")
        self.assertEqual(self.select(policy, paired_experts=True), "nax")
        mapping["bytes"] += 1
        self.assertEqual(self.select(policy, **options), "greedy")
        mapping["bytes"] -= 1
        copied = deepcopy(control)
        copied["runs"][0] = deepcopy(self.trial["runs"][0])
        self.assertIn("independent", qualify(self.trial, copied, self.tasks).blockers[0])
        self.trial["runs"][1]["expert_stats"]["calls"] -= 1
        self.assertTrue(qualify(self.trial, control, self.tasks).blockers)


if __name__ == "__main__":
    unittest.main()
