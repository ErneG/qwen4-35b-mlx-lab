"""Offline checks for the fixed 4,295-token indexed attention comparison."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
from prefill_fast import CHUNKS, prefix_dispatch, summarize, tiles


def comparison(pairs=5):
    def pair():
        return [dict(mode=name, prefix_layers=hits, chunks_s=[first, 1, .2, .1],
                     hidden="a"*64, states="b"*64, logits="c"*64)
                for name, hits, first in (("control", 0, 1), ("prefix", 10, .8))]

    return dict(pairs=pairs, chunks=list(CHUNKS), warmup=pair() if pairs == 5 else [],
                runs=[r for i in range(pairs) for r in pair()[::(-1 if i % 2 else 1)]])


class PrefixTest(unittest.TestCase):
    def test_stripes_preserve_every_valid_block_and_lane(self):
        chunks = list(tiles(2048))
        self.assertEqual([i for a, b, _ in chunks for i in range(a, b)], list(range(2048)))
        for start, end, width in chunks:
            self.assertLessEqual(width, 512)
            self.assertEqual((512 - width) * 4 % 32, 0)
            for count in range(start + 1, end + 1):
                # Kernel sorts the invalid (-1) slots to the front of the list.
                complete = count // 4
                self.assertGreaterEqual(width, complete)
                self.assertEqual((width - complete) * 4 % 32, (512 - complete) * 4 % 32)

    def test_other_calls_pass_through(self):
        original = Mock()
        hits = []
        language = SimpleNamespace(dispatch_qsa_attention=original, QSAKVCache=object)
        dispatch = prefix_dispatch(None, language, hits)
        q = SimpleNamespace(shape=(1, 16, 2048, 128))
        blocks = SimpleNamespace(shape=(1, 2048, 512))
        kwargs = dict(cache=object(), mask=None, block_size=4, causal=True)
        for override in (dict(mask=True), dict(block_size=8), dict(causal=False),
                         dict(cache=None)):
            self.assertIs(dispatch(q, q, q, blocks, None, **(kwargs | override)),
                          original.return_value)
        keys = SimpleNamespace(shape=(1, 4, 4096, 128))
        self.assertIs(dispatch(q, keys, keys, blocks, None, **kwargs), original.return_value)
        self.assertEqual(hits, [])

    def test_dense_prefix_block_selection(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run in the speed environment for the array test")
        calls = []

        def original(q, k, v, blocks, ends, **kwargs):
            calls.append(blocks.shape)
            # Sorting the reduced list must yield the entire reference suffix.
            expected = np.arange(512) - (512 - ends[..., None] // 4)
            self.assertTrue(np.all(expected[..., :-blocks.shape[-1]] < 0))
            np.testing.assert_array_equal(np.sort(blocks), np.maximum(
                expected[..., -blocks.shape[-1]:], -1))
            return q

        hits = []
        dispatch = prefix_dispatch(np, SimpleNamespace(
            dispatch_qsa_attention=original, QSAKVCache=object), hits)
        q = np.arange(2048).reshape((1, 1, 2048, 1))
        blocks = SimpleNamespace(shape=(1, 2048, 512))
        result = dispatch(q, q, q, blocks, np.arange(1, 2049)[None, :],
                          cache=object(), mask=None, block_size=4, causal=True)
        np.testing.assert_array_equal(result, q)
        self.assertEqual(hits, [1])
        self.assertEqual(calls, [(1, 512, n) for n in (128, 256, 384, 512)])

    def test_scope_and_order(self):
        self.assertEqual(summarize(comparison(1)), dict(exact=True, correctness_only=True))
        stats = summarize(comparison())
        self.assertAlmostEqual(stats["speedup"], 2.3/2.1)
        self.assertAlmostEqual(stats["prefix"]["tokens_per_second"], 4295/2.1)
        self.assertEqual(stats["prefix"]["median_first_chunk_s"], .8)

    def test_no_incomplete_or_drifting_result(self):
        for mutate in (lambda d: d.update(invalid="thermal"),
                       lambda d: d["warmup"].clear(),
                       lambda d: d["runs"].pop(),
                       lambda d: d["chunks"].pop(),
                       lambda d: d["runs"][2].update(mode="control"),
                       lambda d: d["runs"][1].update(prefix_layers=0),
                       lambda d: d["runs"][1]["chunks_s"].pop(),
                       lambda d: d["runs"][0]["chunks_s"].__setitem__(1, float("nan")),
                       lambda d: d["warmup"][1].update(hidden="0"*64),
                       lambda d: d["runs"][4].update(states="1"*64),
                       lambda d: d["runs"][8].update(logits=None)):
            data = comparison()
            mutate(data)
            with self.assertRaises(ValueError):
                summarize(data)


if __name__ == "__main__":
    unittest.main()
