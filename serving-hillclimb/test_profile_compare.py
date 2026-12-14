"""Prove the comparison catches a lost answer across engines and controls."""
import unittest

from profile_compare import compare, SUITES, ROLES
from profile_transfer import audit, CFG
from test_profile_transfer import record


def examples():
    records = {}
    for suite in SUITES:
        for role in ROLES:
            data = record(suite)
            data["role"] = role
            data["identity"].update(target=CFG["target_ids"][role], engine="test", kv="int8", activations="bf16")
            data["summary"] = audit(data)
            records[suite, role] = data
    return records


class Compare(unittest.TestCase):
    def test_overlap(self):
        result = compare(examples())
        self.assertEqual(result["distinct_prompts"], 112)
        self.assertFalse(result["lost_pass"])
        self.assertIsNone(result["timing"])
        self.assertFalse(result["deploy"])

    def test_stock_only_pass(self):
        records = examples()
        data = records["transfer", "updated"]
        for run in data["runs"][:2]:
            row = run["rows"][0]
            row["ok"] = False
            row["replies"][0]["message"]["content"] = "wrong"
        data["summary"] = audit(data)
        result = compare(records)
        changes = result["suites"]["transfer"]["changes"]
        self.assertTrue(result["lost_pass"])
        self.assertEqual(changes["updated_auto"]["lost"], [])
        self.assertEqual(changes["stock_auto"]["lost"], [row["id"]])

    def test_separate_same_input_variation(self):
        records = examples()
        data = records["5", "updated"]
        for index in (0, 12):
            row = data["runs"][0]["rows"][index]
            row["ok"] = False
            row["replies"][0]["message"]["content"] = "wrong"
        data["summary"] = audit(data)
        panel = compare(records)["suites"]["5"]
        self.assertEqual(panel["changed_inputs"], 12)
        self.assertEqual(panel["by_input"]["updated"]["same_input_flips"], [row["id"]])
        self.assertEqual(panel["by_input"]["updated"]["gained"], ["math-0"])

    def test_mismatch(self):
        records = examples()
        data = records["6", "stock"]
        data["identity"]["engine"] = "old"
        with self.assertRaises(ValueError):
            compare(records)
        data["identity"]["engine"] = "test"
        data["summary"]["metrics"]["indexed"]["passed"] = 0
        with self.assertRaises(ValueError):
            compare(records)
        del records["6", "stock"]
        with self.assertRaises(ValueError):
            compare(records)
