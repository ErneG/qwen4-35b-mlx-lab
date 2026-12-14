"""Check the wide timing runner without a GPU or a model."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"speed/c"))
import wide_timing as wt
from test_wide_greedy import sample


def record():
    data = sample(5)
    data["identity"].update(adapter=wt.batch.ADAPTER.name, sha256=wt.batch.SHA, modules=170)
    data.update(initial="a"*64, final="a"*64, prefill_s=82, prefills=1,
                paced_prefill=True, cache_mib=2048)
    data["host"]["checks"] = 128 + 12*19
    control = {k: data[k] for k in wt.WORKLOAD}
    control.update(paced=True, deploy=False, pairs=0, correctness_only=True, window=4,
                   warmup=[], runs=[deepcopy(data["warmup"][0])], host=data["host"].copy())
    for run in data["runs"] + data["warmup"]:
        del run["prefill_s"]
        t = 5 if run["mode"] == "greedy" else 4
        run.update(initial=data["initial"], seconds=t, tps=4096/t, restore_s=.1)
    data["warmup"][1].update(seconds=10, tps=409.6)
    return data, control


class Array(list):
    shape = (384, 32, 128, 128)


class Cache:
    _idx = index_offset = 159
    left_padding = lengths = None
    history_capacity = 0

    def __init__(self, _):
        self.state = [Array([1, 2]), Array([3, 4])]

    def __getitem__(self, index):
        return self.state[index]


class TestWideTiming(unittest.TestCase):
    def test_control_and_paired_clock(self):
        data, control = record()
        with tempfile.TemporaryDirectory() as tmp, patch.object(wt.wide, "RESULTS", Path(tmp)):
            path = Path(tmp)/"expo-wide-256.json"
            path.write_text(json.dumps(control))
            report = wt.audit(data)
            self.assertEqual(report["wins"], 5)
            self.assertTrue(report["separated"])
            self.assertEqual(report["tps"]["keys"]["low"], 1024)
            self.assertEqual(report["seconds"]["greedy"]["median"], 5)
            control["invalid"] = "swap"
            path.write_text(json.dumps(control))
            with self.assertRaises(ValueError):
                wt.audit(data)

    def test_allocator_only_does_not_change_decode(self):
        data, control = record()
        data["allocator_only"] = True
        trials = data["warmup"] + data["runs"]
        for run, (_, mode) in zip(trials, wt.schedule(data), strict=True):
            run.update(mode=mode, cache_mib=128 if mode=="greedy" else 2048)
            run.pop("keys", None)
        with patch.object(wt, "baseline", return_value=control):
            self.assertEqual(wt.audit(data)["tps"]["larger_cache"]["median"], 1024)
            trials[1]["keys"] = dict(projections=160, appends=40)
            with self.assertRaises(ValueError):
                wt.audit(data)
            del trials[1]["keys"]
            trials[1]["cache_mib"] = 128
            with self.assertRaises(ValueError):
                wt.audit(data)
            data["cache_mib"] = 128
            with self.assertRaises(ValueError):
                wt.audit(data)

    def test_reject_drift_clock_and_host_failures(self):
        data, control = record()
        with patch.object(wt, "baseline", return_value=control):
            for edit in (lambda d: d.update(invalid="swap"), lambda d: d.update(prefills=2),
                         lambda d: d.update(paced=True), lambda d: d.update(cache_mib=4096),
                         lambda d: d.update(inputs="b"*64), lambda d: d.update(final="c"*64),
                         lambda d: d["runs"].reverse(), lambda d: d["warmup"].pop(),
                         lambda d: d["host"].update(checks=355),
                         lambda d: d["host"].update(max_swap_growth_mib=513),
                         lambda d: d["runs"][0].update(restore_s=0),
                         lambda d: d["runs"][0].update(prefill_s=10),
                         lambda d: d["runs"][1].update(initial="c"*64),
                         lambda d: d["runs"][4].update(tps=42),
                         lambda d: d["runs"][4]["tokens"][0].pop(),
                         lambda d: d["runs"][2]["recurrent"].pop(),
                         lambda d: d["runs"][1]["keys"].update(appends=39)):
                changed = deepcopy(data)
                edit(changed)
                with self.assertRaises(ValueError):
                    wt.audit(changed)
            for run in data["warmup"] + data["runs"]:
                run["attention"][0] = "d"*64
            with self.assertRaisesRegex(ValueError, "independent control"):
                wt.audit(data)

    def test_restoration_once_and_no_mutable_container_reuse(self):
        mx = SimpleNamespace(array=Array)
        lm = SimpleNamespace(model=SimpleNamespace(layers=[
            SimpleNamespace(is_linear=i%4 != 3) for i in range(40)]),
            _position_ids=Array([7]), _rope_deltas=Array([8]))
        snapshot = wt.capture(lm, [Cache(0) for _ in range(40)], Array(range(384)), Array([9]))
        ids, host = [], ("therm", 0)
        data = dict(initial="seed")
        def fake_measure(model, prompts, before, mode, params):
            cache, token, hidden = wt.batch.pipeline(model, prompts, before, overlap=False)
            self.assertEqual(wt.capture(model, cache, token, hidden), snapshot)
            cache[0].state[1][0] = token[0] = hidden[0] = lm._position_ids[0] = 100
            return dict(prefill_s=.01)
        original = wt.batch.pipeline
        with patch.object(wt, "signature", return_value="seed"), patch.object(wt.wide, "measure", fake_measure):
            for mode in wt.MODES:
                run = wt.trial(mx, lm, ids, host, data, mode, snapshot, [Cache]*40, None)
                self.assertEqual(run, dict(initial="seed", restore_s=.01))
                self.assertIs(wt.batch.pipeline, original)
        with patch.object(wt.wide, "measure", return_value={}):
            with self.assertRaisesRegex(ValueError, "Missing snapshot"):
                wt.trial(mx, lm, ids, host, data, "greedy", snapshot, [Cache]*40, None)

    def test_signature_bounded_array_samples(self):
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("Run with NumPy for the array test")
        mx = SimpleNamespace(array=np.ndarray)
        x = np.arange(384*4*128).reshape(384, 4, 128)
        result = wt.signature(mx, [(x, None)], lambda x: x)
        shape, first, last = result[0][0]
        self.assertEqual(shape, x.shape)
        self.assertEqual(first.size, 64)
        self.assertEqual(last.size, 64)
        self.assertEqual(first.flat[0], x.flat[0])
        self.assertEqual(last.flat[-1], x.flat[-1])
