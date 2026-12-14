"""Check session isolation, immutable snapshots, cost accounting and saved outcomes."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "speed/c"))
import terminal_prefix as p


def example(pairs=1,stock=False,minimum=512):
    saved = p.reference(stock)
    data = dict(pairs=pairs,stock=stock,minimum=minimum,rest_s=12,identity=saved["identity"],
                deploy=False,warmup=[],runs=[])
    for group,mode in p.schedule(pairs):
        row = deepcopy(saved["runs"][0])
        row["mode"] = mode
        row["result"]["seconds"] = 100 if mode == "prefix" else 110
        if mode == "prefix":
            row["prefixes"] = []
            prior = {}
            for turn in row["result"]["turns"]:
                parts = []
                for i,n in enumerate(turn["lengths"]):
                    hit = prior.get(i,0)
                    created = p.cut(n,minimum) if not hit else 0
                    if created:
                        prior[i] = created
                    parts.append(dict(created=created,reused=hit,key=p.fingerprint([i]) if i in prior else None))
                row["prefixes"].append(parts)
        data[group].append(row)
    return data


class PrefixTest(unittest.TestCase):
    def test_only_exact_salted_prefix_with_enough_suffix_tokens(self):
        cache = p.Prefixes(512)
        mx = SimpleNamespace(array=lambda values:values)
        observed = []
        def lm(ids, *, cache, **kwargs):
            observed.append((cache[0].state[0],len(ids[0])))
            # Mirror ArraysCache replacing elements in the existing slot list.
            cache[0].state[0] += len(ids[0])
            return cache[0].state[0]
        def call(salt,n,first=0):
            cache.work.append([])
            layers = [SimpleNamespace(state=[0],left_padding=None,lengths=None)]
            result = cache.advance(mx,lm,salt,[first]+list(range(1,n)),layers)
            self.assertEqual(result,n)
        call("a",971)
        self.assertEqual(observed,[(0,768),(768,203)])
        call("a",1038)
        call("a",1077)
        self.assertEqual(observed[-2:],[(768,270),(768,309)])
        call("b",1038)
        self.assertEqual(observed[-2:],[(0,896),(896,142)])
        call("a",1038,first=9)
        self.assertEqual(observed[-2:],[(0,896),(896,142)])
        call("a",1000,first=9)
        self.assertEqual(observed[-2:],[(0,768),(768,232)])
        call("b",140)
        self.assertEqual(observed[-1],(0,140))
        self.assertNotIn("b",cache.saved)

    def test_reject_incomplete_attention_and_padded_states(self):
        values = SimpleNamespace(shape=(1,768))
        keys = SimpleNamespace(shape=(1,1,192))
        item = SimpleNamespace(index_keys=values,index_block_keys=keys,offset=768,state=[1,2])
        self.assertEqual(p.snapshot([item],768),[(1,2)])
        item.offset = 640
        with self.assertRaises(ValueError):
            p.snapshot([item],768)
        with self.assertRaises(ValueError):
            p.snapshot([SimpleNamespace(left_padding=1,lengths=None)],768)

    def test_saved_finish_work_counts_and_alternation(self):
        result = p.audit(example())
        self.assertEqual(result["solved"],3)
        self.assertEqual(result["work"],dict(input_tokens=6085,reused=1536,computed=4549,writes=1,hits=2))
        self.assertIsNone(result["timing"])
        self.assertEqual(p.audit(example(stock=True))["work"]["reused"],1792)
        data = example(5,minimum=256)
        self.assertEqual(p.audit(data)["work"]["reused"],2048)
        data["warmup"][0]["result"]["seconds"] = 5000
        data["runs"][2]["result"]["seconds"] = 125
        timing = p.audit(data)["timing"]
        self.assertEqual(timing["median_speedup"],1.1)
        self.assertEqual(timing["wins"],4)
        self.assertEqual(timing["verdict"],"overlap")

    def test_reject_changed_workload_or_state(self):
        for edit in (lambda d:d.update(invalid="swap"),
                     lambda d:d["warmup"].reverse(),lambda d:d["runs"].pop(),
                     lambda d:d["runs"][0]["result"]["rows"][0]["actions"].reverse(),
                     lambda d:d["runs"][1]["result"]["turns"][0]["checkpoints"][0].update(state="b"*64),
                     lambda d:d["runs"][1]["result"]["turns"][2].update(outputs="0"*64),
                     lambda d:d["runs"][1]["work"].update(forwards=187),
                     lambda d:d["runs"][1]["prefixes"][2][0].update(reused=640),
                     lambda d:d["runs"][1]["prefixes"][2][0].update(key="9"*64),
                     lambda d:d["runs"][1]["prefixes"][0][1].update(created=256)):
            data = example(5)
            edit(data)
            with self.assertRaises(ValueError):
                p.audit(data)

    def test_measure_uses_a_new_cache_per_trial(self):
        seen = []
        def run(*args,**kwargs):
            seen.append(p.terminal_finish.pipeline.func.__self__)
        def measure(lm,tok,host,mode):
            p.terminal_finish.generate(lm,tok,[dict(cache_salt="a")])
            return {"mode":mode}
        with patch.object(p.terminal_finish,"generate",run), patch.object(p.terminal_finish,"measure",measure):
            for _ in range(2):
                p.measure(None,None,None,"prefix",512)
        self.assertIsNot(seen[0],seen[1])


if __name__=="__main__":
    unittest.main()
