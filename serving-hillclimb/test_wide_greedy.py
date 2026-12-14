"""Check short index windows, continuation dispatch and greedy evidence offline."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"speed/c"))
from wide_greedy import KeyWindows, audit, fingerprint, schedule, STEPS


def sample(pairs=1):
    width = 256
    result = dict(batch=width, pairs=pairs, steps=STEPS, window=4, unique=width,
                  names=[f"prompt/{i}" for i in range(width)], lengths=[30]*width,
                  inputs="c"*64, identity=dict(embedding="mapped", model="Qwen4-35B-A3B-MLX-8bit",
                                              adapter=None), correctness_only=pairs!=5,
                  paced=False, deploy=False, warmup=[], runs=[],
                  host=dict(start_free_pct=59,min_free_pct=12,max_swap_growth_mib=512,checks=0))
    for group,mode in schedule(pairs):
        result["host"]["checks"] += 83
        tokens = [list(range(STEPS+4)) for i in range(width)]
        recurrent = ["a"*64]*30
        run = dict(mode=mode, cycles=STEPS, ragged=0, retained=fingerprint([[1]*width]*STEPS),
                   abort_checked=False, tokens=tokens, output=fingerprint(tokens), recurrent=recurrent,
                   state=fingerprint(recurrent), attention=["b"*64]*10, peak_gib=53.0,
                   seconds=4.0, prefill_s=22.0, tps=width*STEPS/4)
        if mode=="keys":
            run["keys"] = dict(projections=160,appends=40)
        result[group].append(run)
    return result


class WideGreedy(unittest.TestCase):
    def test_partial_run_order_and_quality_checks(self):
        self.assertFalse(audit(sample(0))["compared"])
        self.assertIsNone(audit(sample(1))["timing"])
        data = sample(5)
        self.assertEqual(audit(data)["timing"]["keys"]["tps"]["median"],1024)
        for edit in (lambda d:d.update(paced=True), lambda d:d.update(invalid="swap"),
                     lambda d:d["warmup"].pop(),lambda d:d["runs"].reverse(),
                     lambda d:d["runs"][1]["tokens"][0].pop(),
                     lambda d:d["runs"][1]["recurrent"].pop(),
                     lambda d:d["runs"][1]["attention"].__setitem__(0,"e"*64),
                     lambda d:d["runs"][1].update(tps=9999),
                     lambda d:d["runs"][1]["keys"].update(appends=39)):
            changed = deepcopy(data)
            edit(changed)
            with self.assertRaises(ValueError):
                audit(changed)

    def test_host_evidence(self):
        for bad in (dict(checks=165),dict(start_free_pct=44),dict(min_free_pct=11),
                    dict(min_free_pct=60),dict(max_swap_growth_mib=512.01)):
            data = sample()
            data["host"].update(bad)
            with self.assertRaisesRegex(ValueError,"memory pressure"):
                audit(data)
        data = sample()
        data["paced"] = True
        with self.assertRaisesRegex(ValueError,"memory pressure"):
            audit(data)
        data["host"]["checks"] = 302
        self.assertTrue(audit(data)["compared"])

    def test_cache_on_window_and_original_continuation(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("Run with NumPy for the array test")

        class Cache:
            index_offset = _idx = 8
            offset = 8
            def __init__(self):
                self.blocks = []
            def update_indexer(self, keys, positions):
                self.blocks.append((keys,positions))
                self.index_offset += keys.shape[1]

        class Projection(dict):
            def __getattr__(self,key):
                if key not in self:
                    raise AttributeError(key)
                return self[key]

        weights = np.arange(24).reshape(6,4)
        op = Projection(weight=weights,scales=np.ones((6,1)),biases=np.zeros((6,1)),
                        group_size=64,bits=8,mode="affine")
        model = SimpleNamespace(index_qk_proj=op, n_heads=2, kv_heads=1, head_dim=2,
                                compress_ratio=4,block_topk=512,
                                _default_position_ids=lambda batch,off,n:np.full((batch,n),off))
        original = Mock(return_value="rank")
        mx = SimpleNamespace(concatenate=np.concatenate,
                             quantized_matmul=Mock(side_effect=lambda x,w,s,b,**kw:x@w.T))
        runner = KeyWindows(mx,Cache,original,2,4,4)
        cache = Cache()
        inputs = np.arange(32).reshape(2,4,4)
        self.assertEqual(runner.select(model,inputs,None,None),"rank")
        for i in range(4):
            self.assertIsNone(runner.select(model,inputs[:,i:i+1],cache,None))
            self.assertEqual(len(cache.blocks),int(i==3))
            cache._idx += 1
            cache.offset += 1
        self.assertEqual(runner.select(model,inputs[:,:1],cache,None),"rank")
        self.assertEqual(original.call_count,2)
        self.assertEqual(mx.quantized_matmul.call_count,4)
        keys,positions = cache.blocks[0]
        np.testing.assert_array_equal(keys,(inputs@weights.T)[...,-2:])
        np.testing.assert_array_equal(positions,np.tile(np.arange(8,12),(2,1)))
        with patch("wide_greedy.ATTENTION",1):
            self.assertEqual(runner.stats(),dict(projections=4,appends=1))
        model.block_topk = 1
        with self.assertRaisesRegex(ValueError,"Unsupported"):
            KeyWindows(mx,Cache,original,2,4,4).select(model,inputs[:,:1],Cache(),None)
