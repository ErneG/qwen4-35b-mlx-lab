"""Verify routed row selection and recorded work without MLX or weights."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

# Import before patching sys.modules. Restoring that patch must not unload NumPy.
try:
    import numpy as np
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    np = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "speed/c"))
import expert_pair
from live_experts import expected_stats, live_experts


class Rows(list):
    @property
    def shape(self):
        return (len(self),)

    def __getitem__(self, key):
        if isinstance(key, list):
            return Rows(self[i] for i in key)
        return super().__getitem__(key)


class LiveExpertTests(unittest.TestCase):
    def setUp(self):
        core = SimpleNamespace(array=lambda values, dtype: values, int32=int,
                               expand_dims=lambda x, axes: x)
        modules = patch.dict(sys.modules, {"mlx": SimpleNamespace(core=core), "mlx.core": core})
        modules.start()
        self.addCleanup(modules.stop)

    @unittest.skipIf(np is None, "Requires numpy")
    def test_select_individual_positions_and_restore_both_axes(self):
        for remaining in ([0, 3, 0, 1, 0, 1, 0, 2], [1]*8, [0]*126+[1,2], [2]*90+[1]*38):
            batch = len(remaining)
            x = np.arange(batch*2*3).reshape(batch, 2, 3)
            indices = np.arange(batch*2*8).reshape(batch, 2, 8)
            selected = [i for i in range(batch*2) if i%2 < remaining[i//2]]
            slots = max(len(selected), 128 if batch >= 128 else 0)
            padded = selected + [selected[0]] * (slots-len(selected))
            stats = {}
            def project(_, values, ids, *, original_batch):
                self.assertEqual(original_batch, batch)
                np.testing.assert_array_equal(values, x.reshape(-1,1,3)[padded])
                np.testing.assert_array_equal(ids, indices.reshape(-1,1,8)[padded])
                return values[:,:,None,:] + ids[:,:,:,None]
            with self.subTest(batch=batch,slots=slots), patch.object(expert_pair, "project_pair", project):
                with live_experts(remaining, stats, positions=True):
                    result = expert_pair.project_pair(None, x, indices)
            self.assertEqual(result.shape, (batch,2,8,3))
            expected = x[:,:,None,:] + indices[:,:,:,None]
            for i, count in enumerate(remaining):
                np.testing.assert_array_equal(result[i,:count],expected[i,:count])
            self.assertEqual(stats,dict(unit="positions",rounds=1,calls=1,
                                        skipped=batch*2-slots,padded=slots-len(selected)))

    def test_no_second_position_trim_until_one_token_remains(self):
        stats = {}
        original = expert_pair.project_pair
        with live_experts([2]*8, stats, positions=True):
            self.assertIs(expert_pair.project_pair,original)
        self.assertEqual(stats,dict(unit="positions",rounds=0,calls=0,skipped=0,padded=0))

    def test_select_live_rows_and_restore_original_order(self):
        remaining = [0, 3, 0, 1, 0, 1, 0, 2]
        stats = {}
        x, routes = Rows(range(8)), Rows(range(10,18))
        with patch.object(expert_pair, "project_pair") as original:
            original.side_effect = lambda _, a, b, **kw: Rows(zip(a,b))
            with live_experts(remaining, stats):
                result = expert_pair.project_pair("switch", x, routes)
            self.assertIs(expert_pair.project_pair, original)
            original.assert_called_once_with("switch", [1,3,5,7], [11,13,15,17], original_batch=8)
        self.assertEqual(len(result), 8)
        self.assertEqual(result[[1,3,5,7]], [(1,11),(3,13),(5,15),(7,17)])
        self.assertEqual(stats, dict(rounds=1,calls=1,skipped=4,padded=0))

    def test_padding_preserves_dispatch_threshold(self):
        for batch, count, width in ((8,1,1),(127,63,63),(128,1,64),(128,64,64),
                                    (128,65,65),(384,120,120),(384,150,150)):
            with self.subTest(batch=batch,count=count), patch.object(expert_pair, "project_pair") as original:
                stats = {}
                rows = Rows(range(batch))
                original.side_effect = lambda _, x, ids, **kw: x
                with live_experts([0]*(batch-count)+[1]*count, stats):
                    result = expert_pair.project_pair(None, rows, rows)
                expected = list(range(batch-count,batch)) + [batch-count]*(width-count)
                original.assert_called_once_with(None,expected,expected,original_batch=batch)
                self.assertEqual(result[-count:],rows[-count:])
                self.assertEqual(stats,dict(rounds=1,calls=1,skipped=batch-width,padded=width-count))
                if batch >= 128:
                    self.assertGreaterEqual(2*width*8,4*256)

    def test_projection_dispatch_uses_full_batch(self):
        switch = Mock()
        layers = SimpleNamespace(_gather_sort=lambda x, ids: (x,ids,None), _scatter_unsort=Mock())
        with patch.dict(sys.modules, {"mlx_vlm.models.switch_layers":layers}):
            for batch, matrix in ((127,False),(128,True)):
                rows = Rows(range(batch))
                layers._scatter_unsort.return_value.squeeze.return_value = Rows(range(64))
                with live_experts([1]*64+[0]*(batch-64),{}):
                    restored = expert_pair.project_pair(switch,rows,rows)
                self.assertEqual(restored[:64],list(range(64)))
                for op in (switch.up_proj,switch.gate_proj,switch.down_proj):
                    self.assertIs(op.call_args.kwargs["sorted_indices"],matrix)

    def test_full_batch_abort_and_disabled_path(self):
        original = expert_pair.project_pair
        stats = {}
        with live_experts([1]*8,stats):
            self.assertIs(expert_pair.project_pair,original)
        self.assertEqual(stats,dict(rounds=0,calls=0,skipped=0,padded=0))
        with live_experts([0,1],None):
            self.assertIs(expert_pair.project_pair,original)
        with self.assertRaisesRegex(ValueError,"batch changed"), live_experts([0]+[1]*7,stats):
            expert_pair.project_pair(None,Rows(range(7)),Rows(range(7)))
        self.assertIs(expert_pair.project_pair,original)
        for invalid in ([0]*8, [1]*7, [1]*8+[-1], [1]*8+[True]):
            with self.assertRaises(ValueError), live_experts(invalid,{}):
                self.fail()

    def test_actual_schedules_and_matrix_padding(self):
        for name, rounds, skipped in (("paired-eight",2,320),("paired-stock",1,120),
                                      ("scratch-32",2,1280)):
            record = json.loads((ROOT / "results" / f"expo-{name}.json").read_text())
            traces = [r["lengths_by_round"] for r in record["runs"] if r["mode"] == "nax"]
            self.assertTrue(traces)
            for trace in traces:
                self.assertEqual(expected_stats(trace,record["batch"],record["steps"]),
                                 dict(rounds=rounds,calls=40*rounds,skipped=skipped,padded=0))
        trace = [[2]*127+[1],[0]*127+[1]]
        self.assertEqual(expected_stats(trace,128,2),
                         dict(rounds=1,calls=40,skipped=64*40,padded=63*40))

    def test_schedule_must_exhaust_each_row_exactly(self):
        for trace in ([],[[2]*7],[[2]*8,[0]*8],[[1]*8],[[1]*8,[2]*8],
                      [[0]+[2]*7,[2]+[0]*7],[[True]*8,[1]*8]):
            with self.assertRaises(ValueError):
                expected_stats(trace,8,2)
