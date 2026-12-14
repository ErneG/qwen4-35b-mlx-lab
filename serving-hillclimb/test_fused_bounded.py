"""Check bounded state ownership, rollback and retirement without loading MLX."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from batch_verify import InjectedAbort, check_abort, state_hashes
from fused_bounded import FusedBounded, expected_fused_stats, pending_hashes
import nax_decode


class Cache(list):
    history_capacity = 0
    left_padding = lengths = None


class State(list):
    @property
    def size(self):
        return len(self)


class FusedBoundedTests(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, {
            "mlx_vlm.models.qwen3_5.gated_delta":
                SimpleNamespace(_compute_g_beta=lambda params, a, b, bias: (a, b)),
            "numpy": SimpleNamespace(asarray=bytes),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.cache = [Cache(["window", State([i]*3)]) for i in range(30)]
        layers = [SimpleNamespace(is_linear=True)]*30
        self.lm = SimpleNamespace(model=SimpleNamespace(layers=layers))
        self.sizes = []
        mx = SimpleNamespace(int32=int, array=lambda x, dtype: State(x),
                             zeros=lambda shape, dtype: State([0]*shape[0]),
                             zeros_like=lambda x: State([0]*len(x)),
                             eval=lambda states: self.sizes.append(len(states)))

        def kernel(current, previous, state, keep, *, flush=False):
            advanced = State([x+previous[0]*n for x, n in zip(state, keep, strict=True)])
            return None if flush else list(advanced), advanced

        self.submitted, self.widths = [], []
        mx.async_eval = lambda states: self.submitted.append(len(states))

        def masked(*args, widths):
            self.widths.append(list(widths))
            return kernel(*args)

        def create(queued=False, live=False):
            with patch.object(nax_decode, "make_delayed", side_effect=lambda mx,live=False: masked if live else kernel), \
                    patch.object(nax_decode, "make_output_only", return_value=lambda *x: list(x[-1])):
                return FusedBounded(mx, 3, queued=queued, live=live)

        self.create = create
        self.d = create()

    @contextmanager
    def transaction(self, remaining=None):
        with self.d.detached(remaining):
            self.d.begin()
            snapshots = [list(c) for c in self.cache]
            for c in self.cache:
                c.history_capacity = 2
            try:
                yield
                self.assertTrue(all(c[1] is s[1] for c,s in zip(self.cache, snapshots)))
            except BaseException:
                for c, old in zip(self.cache, snapshots):
                    c[:] = old
                self.d.staged.clear()
                raise
            finally:
                for c in self.cache:
                    c.history_capacity = 0
            self.d.publish()

    def update(self, c, value):
        return self.d.update(SimpleNamespace(shape=(3,2)), value, None, None, None,
                             None, None, mask=None, use_kernel=True, cache=c)[0]

    def run_round(self, value, lengths, abort=None):
        with self.transaction():
            for i, c in enumerate(self.cache, 1):
                self.update(c, value)
                if abort == i:
                    raise InjectedAbort()
            self.d.prepare(lengths)

    def test_retire_each_pair_without_pinning_old_states(self):
        self.run_round(4, [2,1,0])
        old = [weakref.ref(c[1]) for c in self.cache]
        with self.transaction():
            self.assertTrue(all(c[1] is None for c in self.cache))
            for i, c in enumerate(self.cache):
                self.assertEqual(self.update(c, 9), [i+8,i+4,i])
                self.assertEqual(sum(r() is None for r in old), (i+1)//2*2)
            self.d.prepare([1,0,2])
        self.assertEqual(self.sizes, [2]*15)
        self.d.flush()
        self.assertEqual([c[1] for c in self.cache], [[i+17,i+4,i+18] for i in range(30)])
        self.assertEqual(self.sizes, [2]*30)

    def test_pending_abort_after_even_odd_and_final_layers(self):
        for stop in (1, 2, 15, 30):
            with self.subTest(stop=stop):
                self.run_round(2, [1,2,0])
                expected = pending_hashes(self.lm, self.cache, self.d)
                self.assertEqual(len(self.d.pending), 30)
                with self.assertRaises(InjectedAbort):
                    self.run_round(19, [2,2,2], abort=stop)
                self.assertEqual(state_hashes(self.lm, self.cache), expected)
                self.assertFalse(self.d.pending or self.d.staged)

    def test_submit_pairs_then_retire_six_layers_after_one_wait(self):
        self.d = self.create(queued=True,live=True)
        self.run_round(4, [2,1,0])
        old = [weakref.ref(c[1]) for c in self.cache]
        with self.transaction([0,1,4]):
            for i,c in enumerate(self.cache):
                self.assertEqual(self.update(c,9),[i+8,i+4,i])
                self.assertEqual(sum(r() is None for r in old), (i+1)//6*6)
            self.d.prepare([0,1,2])
        self.assertEqual(self.submitted,[2]*10)
        self.assertEqual(self.sizes,[6]*5)
        self.assertEqual(self.widths,[[0,1,2]]*30)
        self.assertEqual(self.d.stats["skipped_positions"],90)
        self.assertIsNone(self.d.widths)
        self.run_round(2,[1,1,1])
        self.assertEqual(len(self.widths),30)
        self.d.flush()
        self.assertEqual([c[1] for c in self.cache], [[i+10,i+15,i+20] for i in range(30)])

    def test_submission_abort_discards_unpublished_states(self):
        self.d = self.create(queued=True,live=True)
        for stop in (2,4,7,10,30):
            self.run_round(6,[2,1,0])
            expected = pending_hashes(self.lm,self.cache,self.d)
            with self.assertRaises(InjectedAbort):
                with self.transaction([0,1,2]):
                    for c in self.cache[:stop]:
                        self.update(c,4)
                    raise InjectedAbort()
            self.assertEqual(state_hashes(self.lm,self.cache),expected)
            self.assertFalse(self.d.pending or self.d._group)
            self.assertIsNone(self.d.widths)

    @patch("prefill_grouped.digest", side_effect=repr)
    def test_queued_partial_interruption_checks_retired_pair(self,digest):
        self.d = self.create(queued=True)
        self.run_round(10,[2,1,0])
        def verify(proposal, *, abort):
            self.run_round(proposal, [2,2,2])
        check_abort(self.lm,self.cache,self.d,verify,15,partial=True)
        self.assertEqual(self.submitted,[2])
        self.assertEqual(self.sizes,[2]*15)
        self.assertEqual(self.d.stats["waits"],1)
        self.assertEqual(self.d.stats["fused_groups"],1)
        self.assertEqual(self.d.stats["groups"],14)

    def test_bad_widths_leave_pending_state_untouched(self):
        self.d = self.create(live=True)
        self.run_round(1,[2,2,2])
        for remaining in ([0,0,0],[1,1],[True,1,1],[-1,1,2]):
            with self.assertRaisesRegex(ValueError,"remaining positions"):
                with self.transaction(remaining):
                    self.fail()
            self.assertEqual(len(self.d.pending),30)
            self.assertTrue(all(c[1] is not None for c in self.cache))

    def test_mixed_abort_probe_counters_and_final_flush(self):
        with self.assertRaises(InjectedAbort):
            self.run_round(10, [2,1,0], abort=30)
        self.run_round(4, [2,1,0])
        with self.assertRaises(InjectedAbort):
            self.run_round(15, [1,2,1], abort=2)
        with self.assertRaises(InjectedAbort):
            self.run_round(15, [1,2,1], abort=30)
        self.d.stats["midstream_abort_after"] = 1
        for _ in range(13):
            self.run_round(1, [1,1,1])
        self.d.flush()
        self.assertEqual(self.d.stats, expected_fused_stats(14, 1))
        self.assertEqual([c[1] for c in self.cache], [[i+21,i+17,i+13] for i in range(30)])

    @patch("prefill_grouped.digest", side_effect=repr)
    def test_partial_probe_interrupts_before_commit_and_checks_windows(self, digest):
        def verify(proposal, *, abort):
            self.assertTrue(abort)
            self.run_round(proposal, [2,2,2])
        self.run_round(4, [2,1,0])
        check_abort(self.lm,self.cache,self.d,verify,15,partial=True)
        self.assertEqual(self.d.stats["fused_calls"], 2)
        self.assertEqual(self.d.stats["groups"], 14)
        self.assertEqual([c[1] for c in self.cache], [[i+8,i+4,i] for i in range(30)])
        self.run_round(4, [2,1,0])
        digest.side_effect = ["before","changed"]
        with self.assertRaisesRegex(ValueError,"changed recurrent history"):
            check_abort(self.lm,self.cache,self.d,verify,15,partial=True)

    def test_failed_group_recovery_never_reapplies_retired_layers(self):
        self.run_round(6, [1,0,2])
        def interrupted(states):
            if len(self.sizes) == 1:
                raise RuntimeError("interrupted")
            self.sizes.append(len(states))
        self.d.mx.eval = interrupted
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_round(19, [2,2,2])
        self.assertEqual(len(self.d.pending), 28)
        self.assertTrue(all(c[1] is not None for c in self.cache))
        self.d.mx.eval = lambda states: self.sizes.append(len(states))
        self.d.flush()
        self.assertEqual([c[1] for c in self.cache], [[i+6,i,i+12] for i in range(30)])

    def test_missing_scope_or_partial_forward_does_not_drop_the_prefix(self):
        self.run_round(3, [0,2,1])
        with self.assertRaisesRegex(ValueError, "Missing detached"):
            self.d.begin()
        with self.assertRaisesRegex(ValueError, "Incomplete fused"):
            with self.transaction():
                self.update(self.cache[0], 5)
                self.d.prepare([1,1,1])
        self.assertEqual([c[1] for c in self.cache], [[i,i+6,i+3] for i in range(30)])
