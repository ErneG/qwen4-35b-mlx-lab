"""Offline validation of the C-Eval subject scorer."""
import unittest
from copy import deepcopy
from hashlib import sha256
from ceval_logic import CFG, OPTIONS, REV, audit, prediction


class LogicTest(unittest.TestCase):
    def test_strict_last_marker(self):
        self.assertEqual(prediction("答案：C\n答案：B"), "B")
        for text in (None, "B", "答案:B", "答案： E", "答案：b"):
            self.assertIsNone(prediction(text))

    def test_score_and_invalid_records(self):
        cases = [(i, f"prompt{i}", "A") for i in range(22)]
        rows = [dict(id=i, prompt_hash=sha256(p.encode()).hexdigest(), correct=i!=7,
                     prediction="A" if i!=7 else None, thinking=10, output=15, finish="stop")
                for i,p,_ in cases]
        run = dict(role="updated",seed=0, settings=OPTIONS, dataset=REV, complete=True, rows=rows,
                   identity=dict(target=CFG["target_ids"]["updated"],states="exact"),submitted=22)
        self.assertEqual(audit(run,cases)["correct"],21)
        for edit in (lambda d:d.update(role="stock"),lambda d:d["rows"].pop(),
                     lambda d:d.update(invalid="thermal"),lambda d:d.update(submitted=23),
                     lambda d:d.update(complete=False),lambda d:d.update(seed=5),
                     lambda d:d["rows"][7].update(correct=True),
                     lambda d:d["rows"][0].update(output=17000),
                     lambda d:d["rows"][0].update(prompt_hash="bad")):
            trial=deepcopy(run)
            edit(trial)
            with self.assertRaises(ValueError):
                audit(trial,cases)
