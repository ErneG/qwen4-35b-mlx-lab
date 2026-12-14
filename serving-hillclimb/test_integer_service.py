"""Check request accounting, trial order and scores on the serving path."""
import unittest
from integer_service import CFG, audit, schedule, fingerprint


def example():
    data = dict(role="updated",identity=dict(target=CFG["target_ids"]["updated"],states="exact"),
                deploy=False, submitted=122, runs=[], memory_start="normal", memory_end="normal")
    for suite, effort, cases in schedule():
        stats = dict(cached=0,input=120,thinking=30,output=35,finish="stop")
        rows = [dict(id=name, ok=True, text=answer, wall_s=2 if effort=="xhigh" else 1,
                     calls=[dict(stats)]) for name,_,answer in cases]
        data["runs"].append(dict(suite=suite,effort=effort,settings=dict(CFG["settings"],reasoning_effort=effort),
                                 workload=fingerprint(cases),rows=rows))
    return data


class Service(unittest.TestCase):
    def test_pair_order_and_losses(self):
        data = example()
        data["runs"][1]["rows"][1].update(text="wrong",ok=False)
        report = audit(data)
        self.assertEqual(report["wins"],5)
        self.assertEqual(report["median_speedup"],2)
        self.assertEqual(report["passed"],dict(xhigh=60,low=59))
        self.assertEqual(report["lost"],["5/python-1"])

    def test_index_rule_only_changes_low_effort_code_prompts(self):
        for fresh in (False,True):
            for a,b in zip(schedule(False,fresh),schedule(True,fresh),strict=True):
                self.assertEqual(a[:2],b[:2])
                self.assertEqual(a[0]>=10,fresh)
                for (name,prompt,key),(new_name,new_prompt,answer) in zip(a[2],b[2],strict=True):
                    self.assertEqual((name,key),(new_name,answer))
                    self.assertEqual(prompt != new_prompt, "print(" in prompt and a[1]=="low")
                    self.assertTrue(new_prompt.endswith(prompt))

    def test_reject_invalid_trials(self):
        for edit in (lambda d: d.update(invalid="swap"),lambda d: d.update(submitted=123),
                     lambda d: d["runs"].reverse(),lambda d: d["runs"][1]["rows"].pop(),
                     lambda d: d["runs"][0]["rows"][0].update(text="wrong"),
                     lambda d: d["runs"][0].update(effort="low")):
            data = example()
            edit(data)
            with self.assertRaises(ValueError):
                audit(data)
