import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from exam_run import ROLES, connect
from lcb_batch import groups, prepare


class BatchTest(unittest.TestCase):
    def test_only_complete_ungraded_groups(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            db = connect(root)
            with db:
                for seed, roles, grade in [(0, ROLES, False), (1, ROLES, None), (2, ROLES[:2], None)]:
                    for role in roles:
                        db.execute("INSERT INTO results VALUES ('lcb','id',?,?,?)",
                                   (seed, role, json.dumps({"correct": grade})))
            self.assertEqual(groups(root), [("id", 1)])
            with db:
                db.execute("UPDATE results SET row=? WHERE seed=1 AND role='stock'",
                           (json.dumps({"correct": True}),))
            with self.assertRaises(ValueError):
                groups(root)
            db.close()

    def test_retry_checks_saved_packets(self):
        def fake(root, item, role, seed):
            return {"key": {"role": role, "item": item, "seed": seed}, "code": "data"}

        with TemporaryDirectory() as folder, patch("lcb_batch.packet", side_effect=fake):
            root = Path(folder)
            manifest = prepare(root, "id", 0)
            self.assertEqual(len(set(manifest["packets"])), 3)
            self.assertEqual(prepare(root, "id", 0), manifest)
            path = root / "packets" / (manifest["packets"][0] + ".json")
            path.write_text("{}")
            with self.assertRaises(ValueError):
                prepare(root, "id", 0)
