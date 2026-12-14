"""Audit timing runs without models or MLX."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"speed/c"))
import fused_timing as ft


class Array(list):
    pass


class Cache:
    _idx = index_offset = 16
    left_padding = lengths = None
    history_capacity = 0

    def __init__(self, _):
        self.state = [Array([1,2]),(Array([3,4]),None)]


def record():
    saved = ft.read("fused-8")
    initial = "d"*64
    data = dict(deploy=False,stock=False,prefills=1,initial=initial,runs=[])
    for key in ("inputs","identity","names","lengths","batch","steps"):
        data[key] = saved[key]
    tokens = [[i]*20 for i in range(8)]
    hashes = [ft.fingerprint(i) for i in range(30)]
    reference = dict(state=ft.fingerprint(hashes), output=ft.fingerprint(tokens))
    for group, mode in ft.schedule():
        duration = {"greedy":1,"fused":2,"queued":1.5}[mode]
        row = dict(reference,initial=initial,group=group,mode=mode,restore_s=.001,peak_gib=38,
                   tokens=tokens,hashes=hashes,seconds=duration,tps=128/duration,
                   abort_checked=False,cycles=16,ragged=0)
        if mode!="greedy":
            probe = group < 0
            src = saved["runs"][1]
            lengths = src["lengths_by_round"]
            queued = mode=="queued"
            row.update(ragged=src["ragged"],cycles=10,retained=src["retained"],lengths_by_round=lengths,
                       abort_checked=probe,live_stats=ft.expected_stats(lengths,8,16,positions=True),
                       expert_stats=dict(eligible=40,calls=481 if probe else 400),
                       bounded_stats=ft.expected_fused_stats(10,int(probe),timed=not probe,queued=queued,
                                                      live_lengths=lengths if queued else None,steps=16))
        data["runs"].append(row)
    return data,dict(data,runs=[reference])


class TestTiming(unittest.TestCase):
    def test_isolated_handles_for_all_layers_and_model_position_data(self):
        mx = SimpleNamespace(array=Array)
        model = SimpleNamespace(layers=[SimpleNamespace(is_linear=i%4!=3) for i in range(40)])
        lm = SimpleNamespace(model=model,_position_ids=Array([100]),_rope_deltas=Array([12]))
        saved = ft.capture(lm,[Cache(0) for _ in range(40)],Array(range(8)),Array([1000]))
        for _ in range(2):
            cache,token,hidden = ft.restore(mx,lm,[Cache]*40,saved)
            self.assertEqual(ft.capture(lm,cache,token,hidden),saved)
            cache[0].state[0][0] = 2
            cache[3].state[1][0][1] = 6
            token[0] = 10
            hidden[0] = 20
            lm._position_ids[0] = 12
            lm._rope_deltas[0] = 90
        with self.assertRaisesRegex(ValueError,"snapshot size"):
            ft.capture(lm,cache,Array(range(128)),hidden)
        with self.assertRaisesRegex(ValueError,"control"):
            ft.baseline(128,False)

    def test_warmups_and_timed_legs_have_separate_counters(self):
        data,ref = record()
        with patch.object(ft,"baseline",return_value=ref):
            summary = ft.audit(data)
            self.assertEqual(summary["wins"],dict(greedy=0,fused=5))
            self.assertFalse(summary["faster"])
            self.assertEqual(summary["seconds"]["queued"]["median"],1.5)
            self.assertEqual(data["runs"][2]["bounded_stats"]["waits"],41)
            self.assertEqual(data["runs"][5]["bounded_stats"]["waits"],45)

    def test_fail_closed_on_drift_missing_probes_or_wrong_clock(self):
        for edit in (lambda d:d.update(invalid="swap"),lambda d:d.update(prefills=2),
                     lambda d:d["runs"].reverse(),lambda d:d["runs"].pop(),
                     lambda d:d["runs"][2].update(abort_checked=False),
                     lambda d:d["runs"][4].update(abort_checked=True),
                     lambda d:d["runs"][5]["bounded_stats"].update(waits=41),
                     lambda d:d["runs"][5]["expert_stats"].update(calls=481),
                     lambda d:d["runs"][5].update(retained="different"),
                     lambda d:d["runs"][4].update(initial="different"),
                     lambda d:d["runs"][4]["tokens"][0].pop(),
                     lambda d:d["runs"][4]["hashes"].pop(),
                     lambda d:d["runs"][4].update(tps=101)):
            data,ref = record()
            edit(data)
            with patch.object(ft,"baseline",return_value=ref),self.assertRaises(ValueError):
                ft.audit(data)
