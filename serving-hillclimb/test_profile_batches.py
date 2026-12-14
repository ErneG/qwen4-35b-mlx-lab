"""Offline checks for unchanged panel prompts and per-task comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "speed/c"))
import profile_batches as pb


def example():
    cases = pb.panel(6)
    saved = pb.read("expo-padding-panel6")
    manifest = dict(original=[t["inputs"] for t in saved["runs"][0]["turns"][:2]], groups={})
    turns = []
    for kind, group in pb.group_ids(cases).items():
        n = len(group)
        manifest["groups"][kind] = pb.fingerprint(group)
        for i in range(2 if kind == "lookup" else 1):
            info = dict(inputs=pb.fingerprint(group) if not i else pb.fingerprint(["followup"]),
                        outputs=pb.fingerprint([kind]), rows=n, lengths=[10]*n, steps=4, stops=[4]*n,
                        ends=[9]*n, stopped=n, padded_steps=16, pair_cycles=0, forced=[],
                        checkpoints=[dict(live=list(range(n)), step=16, offsets=[25]*n,
                                          state=pb.fingerprint([kind,i]))])
            turns.append(dict(kind=kind, indices=group, turn=info))
    rows = [dict(id=name, ok=True, text=answer, finish="stop") for name,_,answer in cases]
    greedy = dict(mode="greedy", rows=rows, turns=turns)
    candidate = dict(deepcopy(greedy), mode="nax")
    for item in candidate["turns"]:
        if len(item["indices"]) >= 8:
            item["turn"]["pair_cycles"] = 10
    return dict(suite="6", panel_sha256=pb.fingerprint(cases), deploy=False, correctness_only=True,
                probe=False, trace=False, identity=saved["identity"], workload=manifest, runs=[greedy,candidate])


class Profiles(unittest.TestCase):
    def test_grouping_ignores_scores_and_names_without_tools(self):
        for suite in (5,6):
            cases = pb.panel(suite)
            groups = pb.group_ids(cases)
            self.assertEqual(sorted(i for indices in groups.values() for i in indices), list(range(32)))
            self.assertEqual(len(groups["source"]),5)
            self.assertEqual(len(groups["compact"]),2)
            self.assertEqual(len(groups["lookup"]),3)
            changed = [(name if i in groups["lookup"] else "new",prompt,"") for i,(name,prompt,_) in enumerate(cases)]
            self.assertEqual(pb.group_ids(changed),groups)

    def test_independent_states_and_outcomes(self):
        data = example()
        self.assertTrue(pb.audit(data)["quality_pass"])
        data["runs"][1]["turns"][0]["turn"]["checkpoints"][0]["state"] = "0"*64
        self.assertFalse(pb.audit(data)["exact"])
        data = example()
        for run in data["runs"]:
            run["rows"][22].update(ok=False, text="wrong")
        report = pb.audit(data)
        self.assertTrue(report["exact"])
        self.assertEqual(report["lost"]["saved_mlx"], ["multi-file"])
        self.assertFalse(report["quality_pass"])

    def test_reject_incomplete_or_changed(self):
        for edit in (lambda d: d.update(invalid="interrupted"), lambda d: d.update(trace=True),
                     lambda d: d["workload"]["original"].reverse(),
                     lambda d: d["runs"][1]["turns"].pop(4),
                     lambda d: d["runs"][0]["turns"][0]["indices"].reverse(),
                     lambda d: d["runs"][1]["rows"][0].update(text="wrong")):
            data = example()
            edit(data)
            with self.assertRaises(ValueError):
                pb.audit(data)
