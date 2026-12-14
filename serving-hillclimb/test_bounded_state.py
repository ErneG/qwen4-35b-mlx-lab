"""Check the bounded verifier protocol without MLX, a GPU or weights."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
import batch_verify
from batch_verify import Delayed, InjectedAbort, check_abort
import nax_decode


class Cache(list):
    history_capacity = 2


class Lengths(list):
    @property
    def size(self):
        return len(self)


class BoundedStateTests(unittest.TestCase):
    def test_partial_commit_clears_all_cached_padding_without_touching_offsets(self):
        linear = SimpleNamespace()
        layers = [SimpleNamespace(left_padding=[1, 4], offset=[10, 7],
                                  _qwen3_5_decode_left_padding=[0, 4]) for _ in range(10)]
        for _ in range(2):
            batch_verify.invalidate_decode_padding([linear, *layers])
            self.assertEqual(vars(linear), {})
            for entry in layers:
                self.assertEqual(vars(entry), dict(left_padding=[1, 4], offset=[10, 7]))

    def setUp(self):
        self.mx = SimpleNamespace(int32=int, bfloat16="bf16", float32="f32",
                                  zeros=lambda shape, dtype: Lengths([0]*shape[0]),
                                  zeros_like=lambda a: Lengths([0]*len(a)),
                                  array=lambda a, dtype: Lengths(a), eval=Mock())
        delta = SimpleNamespace(_compute_g_beta=lambda params, a, b, bias: (a,b))
        modules = patch.dict(sys.modules, {"mlx_vlm.models.qwen3_5.gated_delta":delta})
        modules.start()
        self.addCleanup(modules.stop)

    def test_kernel_emits_only_two_bfloat_positions(self):
        dispatch = Mock(return_value=["out"])
        self.mx.fast = SimpleNamespace(metal_kernel=Mock(return_value=dispatch))
        output = nax_decode.make_output_only(self.mx)
        build = self.mx.fast.metal_kernel.call_args.kwargs
        self.assertEqual(build["output_names"], ["y"])
        self.assertIn(nax_decode.VERIFY, build["source"])
        self.assertNotIn("advanced[", build["source"])
        self.assertNotIn("prev_k", build["source"])
        def tensor(*shape, dtype="bf16"):
            return SimpleNamespace(shape=(128,*shape), dtype=dtype)
        args = [tensor(2,16,128), tensor(2,16,128), tensor(2,32,128), tensor(2,32,dtype="f32"),
                tensor(2,32), tensor(32,128,128,dtype="f32")]
        self.assertEqual(output(*args), "out")
        dispatch.assert_called_once_with(inputs=args, template=[("Width",2),("Flush",False)],
                                         grid=(32,8,4096), threadgroup=(32,4,1),
                                         output_shapes=[(128,2,32,128)], output_dtypes=["bf16"])
        for i in range(len(args)):
            bad = args.copy()
            bad[i] = tensor(2,16,128,dtype="int")
            with self.assertRaisesRegex(ValueError, "Unsupported verification"):
                output(*bad)
        dispatch.assert_called_once()

    def delayed(self, bounded=True):
        self.flush = Mock()
        self.output = Mock(return_value="y")
        with patch.object(nax_decode, "make_delayed", return_value=self.flush), \
             patch.object(nax_decode, "make_output_only", return_value=self.output):
            return Delayed(self.mx, 3, nax=True, bounded_state=bounded)

    def test_live_kernel_validates_one_width_per_row_and_preserves_state_shape(self):
        dispatch = Mock(return_value=["out","state"])
        self.mx.fast = SimpleNamespace(metal_kernel=Mock(return_value=dispatch))
        verify = nax_decode.make_delayed(self.mx,live=True)
        build = self.mx.fast.metal_kernel.call_args.kwargs
        self.assertEqual(build["input_names"][-1],"widths")
        self.assertIn(nax_decode.COMMIT+nax_decode.STORE+nax_decode.VERIFY_LIVE, build["source"])
        def tensor(*shape, dtype="bf16"):
            return SimpleNamespace(shape=(128,*shape),dtype=dtype)
        block = [tensor(2,16,128),tensor(2,32,128),tensor(2,32,dtype="f32"),tensor(2,32)]
        state = tensor(32,128,128,dtype="f32")
        widths = tensor(dtype=int)
        args = ([block[0],*block],block,state,tensor(dtype=int))
        self.assertEqual(verify(*args,widths=widths),["out","state"])
        self.assertIs(dispatch.call_args.kwargs["inputs"][-1],widths)
        self.assertEqual(dispatch.call_args.kwargs["output_shapes"],[(128,2,32,128),state.shape])
        for kwargs in ({},{"widths":tensor()},{"widths":tensor(2,dtype=int)},{"widths":widths,"flush":True}):
            with self.assertRaises(ValueError):
                verify(*args,**kwargs)
        dispatch.assert_called_once()

    def stage(self, delayed, caches):
        delayed.begin()
        for c in caches:
            y, state = delayed.update(SimpleNamespace(shape=(3,2)), "k", "v", "g", "beta",
                                      None, None, mask=None, use_kernel=True, cache=c)
            self.assertEqual(y, "y")
            self.assertIs(state, c[1])

    def test_accept_only_committed_prefix_in_small_groups(self):
        d = self.delayed()
        caches = [Cache([None, (i,i,i)]) for i in range(30)]
        old = [c[1] for c in caches]
        self.stage(d, caches)
        d.prepare([2,1,0])
        d.publish()
        self.assertTrue(all(c[1] is before for c, before in zip(caches, old)))
        self.flush.assert_not_called()
        def advance(inputs, previous, state, keep, *, flush):
            self.assertTrue(flush)
            self.assertEqual(tuple(inputs[1:]), previous)
            return None, tuple(n+k for n,k in zip(state, keep))
        self.flush.side_effect = advance
        pending = []
        self.mx.eval.side_effect = lambda states: pending.append((len(d.pending), len(states)))
        d.begin()
        self.assertEqual(pending, [(n,2) for n in range(30,0,-2)])
        self.assertEqual([c[1] for c in caches], [(i+2,i+1,i) for i in range(30)])
        self.assertEqual(d.stats, dict(group_size=2, flushes=1, groups=15, output_calls=30,
                                      midstream_abort_after=0))
        self.assertFalse(d.pending)
        self.assertEqual(d.keep, [0,0,0])
        d.flush()
        self.assertEqual(self.flush.call_count, 30)
        self.stage(d, caches)
        d.prepare([1,0,0])
        d.publish()
        d.flush()
        self.assertEqual([c[1] for c in caches], [(i+3,i+1,i) for i in range(30)])

    def test_failed_group_is_not_published_or_advanced_twice(self):
        d = self.delayed()
        caches = [Cache([None,i]) for i in range(30)]
        self.stage(d, caches)
        d.prepare([2,1,1])
        d.publish()
        self.flush.side_effect = lambda x, prev, state, keep, flush: (None, state+1)
        self.mx.eval.side_effect = [None, RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            d.begin()
        self.assertEqual([c[1] for c in caches[:4]], [1,2,2,3])
        self.assertEqual(len(d.pending), 28)
        self.mx.eval.side_effect = None
        d.flush()
        self.assertEqual([c[1] for c in caches], list(range(1,31)))

    def test_original_fused_path_keeps_pending_work(self):
        d = self.delayed(bounded=False)
        caches = [Cache([None,i]) for i in range(30)]
        self.flush.side_effect = lambda x, prev, state, keep: ("y", state)
        self.stage(d, caches)
        d.prepare([1,2,1])
        d.publish()
        self.stage(d, caches)
        self.assertEqual(self.flush.call_count, 60)
        self.assertEqual(self.flush.call_args.args[-1], [1,2,1])
        self.output.assert_not_called()
        self.mx.eval.assert_not_called()

    @patch.object(batch_verify, "state_hashes")
    def test_abort_checks_hashes_pending_work_and_every_attention_offset(self, hashes):
        d = self.delayed()
        d.begin()
        lm = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(is_linear=False)]*2))
        cache = [SimpleNamespace(offset=Mock()) for _ in range(2)]
        for c in cache:
            c.offset.tolist.return_value = [2,1,0]
        abort = Mock(side_effect=InjectedAbort)
        hashes.return_value = ["same"]*30
        check_abort(lm, cache, d, abort, "draft")
        abort.assert_called_once_with("draft", abort=True)
        cache[1].offset.tolist.side_effect = [[2,1,0],[2,2,0]]
        with self.assertRaisesRegex(ValueError, "Abort changed"):
            check_abort(lm, cache, d, abort, "draft")
        cache[1].offset.tolist.side_effect = None
        hashes.side_effect = [["old"],["new"]]
        with self.assertRaisesRegex(ValueError, "Abort changed"):
            check_abort(lm, cache, d, abort, "draft")
        hashes.side_effect = None
        with self.assertRaisesRegex(InterruptedError, "real interrupt"):
            check_abort(lm, cache, d, Mock(side_effect=InterruptedError("real interrupt")), "draft")
        with self.assertRaisesRegex(RuntimeError, "Missed abort"):
            check_abort(lm, cache, d, Mock(), "draft")
        d.pending[1] = None
        with self.assertRaisesRegex(ValueError, "Materialize"):
            check_abort(lm, cache, d, abort, "draft")

    def test_flags_need_one_resident_nax_pair(self):
        base = ["batch_verify", "out", "--bounded-state"]
        pair = ["--nax", "--paired-experts"]
        with patch.object(batch_verify, "guard", side_effect=RuntimeError("guard")):
            for opts in ([], ["--nax"], ["--paired-experts"], pair+["--pairs","2"],
                         pair+["--live-experts"], pair+["--mapped-experts","1"], pair+["--file-experts"]):
                with patch.object(sys, "argv", base+opts), self.assertRaisesRegex(ValueError, "Bounded state"):
                    batch_verify.main()
            with patch.object(sys, "argv", base+pair+["--fused-bounded"]), \
                    self.assertRaisesRegex(ValueError,"Fused bounded"):
                batch_verify.main()
            for flag in ("--queue-state","--live-state"):
                with patch.object(sys, "argv", base+pair+[flag]), self.assertRaisesRegex(ValueError,"State options"):
                    batch_verify.main()
            for opts in ([], ["--live-positions"], ["--live-experts","--live-positions"],
                         ["--fused-bounded"], ["--fused-bounded","--live-experts","--live-positions"],
                         ["--fused-bounded","--queue-state","--live-state"]):
                args = base+pair+["--paced","--split-all"]+opts
                with patch.object(sys, "argv", args):
                    if opts == ["--live-positions"]:
                        with self.assertRaisesRegex(ValueError, "Live positions"):
                            batch_verify.main()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "guard"):
                            batch_verify.main()
