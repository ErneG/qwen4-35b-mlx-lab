"""Audit the recorded M5 recurrence without importing MLX."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from consistency_audit import audit, read, verify_lengths


class NaxTests(unittest.TestCase):
    def test_queued_fences_and_live_kernel_count_from_commits(self):
        baseline = read("bounded-128")
        for queued,live in ((True,False),(False,True),(True,True)):
            trial = read("fused-128")
            trial.update(queue_state=queued,live_state=live)
            stats = trial["runs"][1]["bounded_stats"]
            extra = {}
            if queued:
                extra.update(queued_pairs=121,waits=61)
            if live:
                extra.update(live_calls=180,skipped_positions=34020)
            stats.update(extra)
            self.assertTrue(audit(trial,baseline)["exact"])
            for key in extra:
                stats[key] -= 1
                with self.assertRaisesRegex(ValueError,"rollback"):
                    audit(trial,baseline)
                stats[key] += 1
            with self.assertRaisesRegex(ValueError,"State options"):
                audit(dict(trial,fused_bounded=False),baseline)

    def test_fused_groups_and_partial_abort_cannot_be_omitted(self):
        record = read("padding-128-simple")
        baseline = read("bounded-128")
        record["fused_bounded"] = True
        run = record["runs"][1]
        stats = dict(group_size=2, flushes=2, groups=29, output_calls=120,
                     midstream_abort_after=1, fused_calls=362, fused_groups=181)
        run["bounded_stats"] = stats
        with self.assertRaisesRegex(ValueError,"expert calls"):
            audit(record,baseline)
        run["expert_stats"]["calls"] += 1
        report = audit(record,baseline)
        self.assertTrue(report["exact"])
        self.assertIsNone(report["timing"])
        for key in stats:
            run["bounded_stats"] = {**stats,key:stats[key]-1}
            with self.assertRaisesRegex(ValueError,"rollback"):
                audit(record,baseline)
        with self.assertRaisesRegex(ValueError,"Fused bounded"):
            audit({**record,"split_all":False},baseline)

    def test_bounded_live_work_matches_saved_schedule_and_excludes_aborts(self):
        baseline = read("bounded-128")
        for positions,stats in (
            (False, dict(rounds=6,calls=240,skipped=12760,padded=8280)),
            (True, dict(unit="positions",rounds=6,calls=240,skipped=27480,padded=17880)),
        ):
            record = read("padding-128-simple")
            record.update(live_experts=True, live_positions=positions)
            run = record["runs"][1]
            run["live_stats"] = stats
            report = audit(record,baseline)
            self.assertTrue(report["exact"])
            self.assertIsNone(report["timing"])
            self.assertEqual(run["expert_stats"]["calls"], 40*(14+2))
            for key in ("rounds","calls","skipped","padded"):
                run["live_stats"] = {**stats,key:stats[key]+1}
                with self.assertRaisesRegex(ValueError,"live expert count"):
                    audit(record,baseline)
            run["live_stats"] = stats
            with self.assertRaisesRegex(ValueError,"live expert count"):
                audit({**record, "live_positions":not positions},baseline)
            with self.assertRaisesRegex(ValueError,"Live positions"):
                audit({**record,"live_positions":True,"live_experts":False},baseline)

    def test_padding_fix_preserves_prefix_and_repairs_continuation(self):
        baseline = read("bounded-128")
        previous = read("trace-block")
        current = read("padding-128")
        before, after = [audit(data, baseline) for data in (previous, current)]
        self.assertIn("attention", before["changed_block7"])
        self.assertNotIn("input", before["changed_block7"])
        self.assertTrue(current["invalidate_decode_padding"])
        for key in ("inputs","identity","names","steps","bounded_state","align_cache","rebuild_cache"):
            self.assertEqual(previous[key], current[key])
        for k in ("retained","state","bounded_stats","expert_stats"):
            self.assertEqual(previous["runs"][1][k], current["runs"][1][k])
        self.assertTrue(after["exact"])
        self.assertIsNone(after["first_changed_layer"])
        self.assertEqual(after["changed_block7"], [])
        self.assertIsNone(after["timing"])

    def test_exact_prefix_is_insufficient_for_continuation(self):
        baseline = read("bounded-128")
        for name in ("bounded-128-split", "align-128", "rebuild-128", "trace-128"):
            record = read(name)
            trial = record["runs"][1]
            self.assertEqual(trial["state_matches"], 30)
            self.assertGreater(min(trial["first_diff"].values()), record["steps"])
            report = audit(record, baseline)
            self.assertFalse(report["exact"])
            self.assertIsNone(report["timing"])
            if record.get("align_cache"):
                self.assertEqual(report["changed_cache_layers"], {"attention":[], "history":[]})
        self.assertEqual(report["first_changed_layer"], 7)
        self.assertEqual(report["changed_trace_fields"], ["logits"])

    def test_alignment_does_not_hide_changed_attention_or_history(self):
        baseline = read("batch-05")
        record = read("bounded-8")
        record.update(split_all=True, align_cache=True)
        for r in record["runs"]:
            r["layout"] = dict(trimmed=0 if r["mode"] == "greedy" else 3,
                               attention=["a"*64]*10, history=["b"*64]*30)
        self.assertTrue(audit(record, baseline)["exact"])
        layout = record["runs"][1]["layout"]
        layout["attention"][3] = "c"*64
        layout["history"][29] = "d"*64
        result = audit(record, baseline)
        self.assertFalse(result["exact"])
        self.assertEqual(result["changed_cache_layers"], {"attention":[3], "history":[29]})
        layout["trimmed"] += 1
        with self.assertRaisesRegex(ValueError, "alignment"):
            audit(record,baseline)

    def test_bounded_work_is_checked_and_never_timed(self):
        trial = read("paired-stock")
        trial.update(bounded_state=True, correctness_only=True)
        candidate = trial["runs"][1]
        n = candidate["cycles"]
        candidate["expert_stats"]["calls"] += 40
        stats = dict(group_size=2, flushes=n, groups=15*n, output_calls=30*(n+2),
                     midstream_abort_after=1)
        candidate["bounded_stats"] = stats
        baseline = read("batch-stock")
        result = audit(trial, baseline)
        self.assertTrue(result["exact"])
        self.assertIsNone(result["timing"])
        for key in stats:
            candidate["bounded_stats"] = {**stats, key: stats[key]+1}
            with self.assertRaisesRegex(ValueError, "rollback"):
                audit(trial, baseline)
        candidate["bounded_stats"] = stats
        for change in (dict(correctness_only=False), dict(bounded_state=False), dict(live_experts=True)):
            with self.assertRaisesRegex(ValueError, "bounded state"):
                audit({**trial, **change}, baseline)
        candidate["expert_stats"]["calls"] -= 40
        with self.assertRaisesRegex(ValueError, "expert calls"):
            audit(trial, baseline)

    def test_layer_preserves_real_prefill(self):
        data = read("nax-fused-02")
        normal = read("recurrent-natural")
        for field in ("inputs","identity","prefill_state","first_length","mismatches"):
            self.assertEqual(data[field],normal[field])
        self.assertEqual(set(data["fused"]),set(normal["mismatches"]))
        self.assertFalse(any(data["fused"].values()))
        self.assertEqual([r["batch"] for r in data["decode"]],[1,8,32,128])
        for r in data["decode"]:
            self.assertTrue(r["exact"] and r["rejected_isolated"])
            self.assertEqual(r["steps"],16)
            for k in ("native","one","fused"):
                self.assertEqual(len(r["chain_ms"][k]),5)
                self.assertTrue(all(x>0 for x in r["chain_ms"][k]))

    def test_mapped_experts_match_independent_controls(self):
        for result,ref in [("nax-mapped-01","batch-05"), ("nax-stock","batch-stock")]:
            data = read(result)
            report = audit(data,read(ref))
            self.assertTrue(report["exact"])
            self.assertIsNone(report["timing"])
            self.assertFalse(report["deploy"])
            data["correctness_only"] = False
            with self.assertRaisesRegex(ValueError,"Mapped run"):
                audit(data,read(ref))

    def test_abort_and_schedule(self):
        data = read("nax-stock")
        candidate = data["runs"][1]
        candidate["abort_checked"] = False
        with self.assertRaisesRegex(ValueError,"Missing abort"):
            audit(data,read("batch-stock"))
        candidate["abort_checked"] = True
        candidate["retained"] = "changed"
        with self.assertRaisesRegex(ValueError,"Changed acceptance"):
            audit(data,read("batch-stock"))

    def test_no_extra_work_or_short_rows(self):
        verify_lengths([[2,1],[0,1]],2,2)
        for rows in ([[1,2]], [[0,2],[2,0]], [[2,2],[0,0]], [[1,2],[2,0]], [[1,2],[1]],
                     [[1,True],[1,1]], [[3,2]]):
            with self.assertRaises(ValueError):
                verify_lengths(rows,2,2)

    def test_interrupted_runs_fail_closed(self):
        for name in ("nax-batch-01","nax-batch-02","nax-large","nax-large-02"):
            with self.assertRaisesRegex(ValueError,"Interrupted"):
                audit(read(name),read("batch-05"))

    def test_schedule_matches_original_and_layer_replay(self):
        data = read("nax-schedule")
        self.assertTrue(audit(data,read("batch-05"))["exact"])
        replay = read("nax-replay")
        self.assertEqual(replay["schedule"], data["runs"][1]["retained"])
        self.assertEqual(replay["schedule"], read("nax-mapped-01")["runs"][1]["retained"])
        self.assertEqual(replay["schedule"], read("consistent-02")["runs"][1]["retained"])
        self.assertEqual(replay["prefill_state"],read("recurrent-natural")["prefill_state"])
        self.assertEqual([r["batch"] for r in replay["decode"]],[8,128])
        for r in replay["decode"]:
            self.assertTrue(r["exact"] and r["rejected_isolated"])
            for name in ("native","mixed"):
                self.assertEqual(len(r["chain_ms"][name]),5)

    def test_packed_repeat_uses_the_same_trace(self):
        trial, baseline = read("nax-packed"), read("nax-replay")
        for key in ("schedule","identity","inputs","prefill_state"):
            self.assertEqual(trial[key],baseline[key])
        self.assertTrue(trial["packed"])
        for a,b in zip(trial["decode"],baseline["decode"],strict=True):
            self.assertEqual((a["batch"],a["steps"]),(b["batch"],b["steps"]))
            self.assertTrue(a["exact"])
            self.assertEqual(len(a["chain_ms"]["packed"]),5)
