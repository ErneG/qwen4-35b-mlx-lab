"""Test the disposable attention path without loading a model or MLX."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
import terminal_short as s


class Prompt:
    offset = 0
    index_keys = None


class Batch:
    _idx = 1024
    index_offset = 0
    index_keys = None


def example(pairs=1, stock=False):
    ref = s.terminal_pairs.reference(stock)
    data = dict(pairs=pairs, stock=stock, deploy=False, identity=ref["identity"],
                rest_s=12, warmup=[], runs=[])
    for group, mode in s.terminal_pairs.schedule(s.MODES, pairs):
        trial = deepcopy(ref["runs"][0])
        trial.update(mode=mode, skipped=dict(prefill=0, decode=0), attention=[])
        if mode == "short":
            trial["skipped"] = dict(prefill=100 if stock else 110, decode=2690 if stock else 1860)
        if pairs == 1 or group == "warmup":
            trial["attention"] = ["a"*64]*4
        trial["result"]["seconds"] = 110 if mode == "finish" else 100
        data[group].append(trial)
    return data


class ShortTest(unittest.TestCase):
    def setUp(self):
        self.lang = SimpleNamespace(QSAKVCache=Prompt, BatchQSAKVCache=Batch)
        self.work = dict(prefill=0, decode=0)
        self.index = SimpleNamespace(compress_ratio=4, block_topk=512)

    def test_prefill_lists_every_visible_complete_block(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run in the speed environment for array checks")
        select = s.selector(np, self.lang, self.work)
        for size in (3, 5, 971, 2048):
            out = select(self.index, SimpleNamespace(shape=(1, size, 1)), Prompt(), None)
            self.assertEqual(out.selected_blocks.shape, (1, size, 512))
            self.assertEqual(out.query_ends[0].tolist(), list(range(1, size+1)))
            for end in (1, size-1, size):
                n = end // 4
                self.assertEqual(out.selected_blocks[0, end-1].tolist(), list(range(n))+[-1]*(512-n))
        self.assertEqual(self.work, dict(prefill=4, decode=0))

    def test_bounds_depend_on_physical_length(self):
        select = s.selector(None, self.lang, self.work)
        batch = Batch()
        batch._idx = 2047
        hidden = SimpleNamespace(shape=(3, 1, 1))
        self.assertIsNone(select(self.index, hidden, batch, None))
        batch._idx += 1
        used = Prompt()
        used.offset = 1
        for cache, shape in ((batch, hidden.shape), (Batch(), (3, 2, 1)), (used, (1, 971, 1)),
                             (Prompt(), (1, 2049, 1)), (Prompt(), (2, 80, 1)), (None, hidden.shape)):
            with self.assertRaises(ValueError):
                select(self.index, SimpleNamespace(shape=shape), cache, None)
        self.index.block_topk = 256
        with self.assertRaises(ValueError):
            select(self.index, hidden, Batch(), None)
        self.assertEqual(self.work, dict(prefill=0, decode=1))

    def test_saved_stock_and_custom(self):
        self.assertIsNone(s.audit(example())["timing"])
        self.assertEqual(s.audit(example(stock=True))["solved"], 2)
        report = s.audit(example(5))
        self.assertEqual(report["attention_checked_on"], "warmup")
        self.assertEqual(report["timing"]["median_speedup"], 1.1)
        self.assertFalse(report["reusable_cache"])

    def test_patch_restores_indexer_and_state_reader_on_error(self):
        class Indexer:
            select = object()

        self.lang.Qwen4ExpQSAIndexer = Indexer
        read, select = s.terminal_finish.state_hashes, Indexer.select
        modules = {"mlx": SimpleNamespace(core=None), "mlx.core": SimpleNamespace(),
                   "mlx_vlm.models.qwen4_exp": SimpleNamespace(language=self.lang)}
        def fail(*args):
            self.assertIsNot(select, Indexer.select)
            self.assertIsNot(read, s.terminal_finish.state_hashes)
            raise RuntimeError("interrupted")

        with patch.dict(sys.modules, modules), patch.object(s.terminal_finish, "measure", fail):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                s.measure(None, None, None, "short", dict(pairs=1), "runs")
        self.assertIs(select, Indexer.select)
        self.assertIs(read, s.terminal_finish.state_hashes)

    def test_deny_drift_and_missing_work(self):
        for edit in (lambda d: d.update(invalid="swap"),
                     lambda d: d["warmup"].reverse(),
                     lambda d: d["warmup"][1]["attention"].pop(),
                     lambda d: d["warmup"][1].update(attention=["b"*64]*4),
                     lambda d: d["runs"][1]["attention"].append("c"*64),
                     lambda d: d["runs"][1]["skipped"].update(decode=0),
                     lambda d: d["runs"][0]["skipped"].update(prefill=110),
                     lambda d: d["runs"][1]["result"]["rows"][0]["actions"].reverse(),
                     lambda d: d["runs"][1]["result"]["turns"][0]["checkpoints"][0].update(state="b"*64)):
            data = example(5)
            edit(data)
            with self.assertRaises(ValueError):
                s.audit(data)


if __name__ == "__main__":
    unittest.main()
