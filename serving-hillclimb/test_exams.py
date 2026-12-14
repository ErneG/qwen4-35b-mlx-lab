import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from exam_run import (
    CFG,
    ROLES,
    SIZES,
    TOTAL,
    blocks,
    connect,
    identity,
    next_batch,
    progress,
    record,
)
from exams import Case, grade, settings


class ExamTest(unittest.TestCase):
    def test_scoring(self):
        def answer(suite, key, text, finish="stop"):
            return grade(Case(suite, "a", "example", key), text, finish)["correct"]

        self.assertTrue(answer("aime", "21", r"\boxed{0} then \boxed{021}"))
        self.assertFalse(answer("aime", "21", r"\boxed{21}", "length"))
        self.assertFalse(answer("aime", "21", r"\boxed{21"))
        self.assertTrue(answer("mmlu", "C", "The answer is (C). A"))
        self.assertTrue(answer("mmlu", "B", "Answer: B"))
        self.assertTrue(answer("mmlu", "J", "A or J"))
        self.assertTrue(answer("ceval", "A", "答案：B 答案：A"))
        self.assertNotIn("reasoning_effort", settings("ifbench"))
        self.assertEqual(settings("aime")["max_tokens"], 250000)

    def test_code_is_data_only(self):
        fence = chr(96) * 3
        text = f"{fence}python\nfirst\n{fence}\n{fence}python\nlast\n{fence}"
        row = grade(Case("lcb", "id", "example", None), text, "stop")
        self.assertEqual(row, {"correct": None, "code": "last"})
        self.assertEqual(settings("lcb")["max_tokens"], 32768)

    def test_exact_coverage(self):
        data = {
            s: [
                Case(s, ("logic-" if s == "ceval" and 20 <= i < 42 else "") + str(i), "", "")
                for i in range(size)
            ]
            for s, size in SIZES.items()
        }
        keys = [(s, r.suite, r.key) for s, b in blocks(data) for r in b]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys) * len(ROLES), TOTAL)
        self.assertEqual(TOTAL, 215115)

    def test_identity_and_resume(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            db = connect(path)
            ident = {
                "target": CFG["target_ids"]["updated"],
                "states": "exact",
                "kv": "int8",
                "activations": "bf16",
                "engine": "one",
            }
            identity(db, ident, "updated")
            with self.assertRaises(ValueError):
                identity(db, dict(ident, engine="two"), "updated")
            case = Case("ceval", "x", "q", "C")
            row = {
                "correct": False,
                "prompt_hash": case.digest,
                "output": 15,
                "thinking": 4,
                "finish": "length",
            }
            record(db, case, 0, "updated", row)
            with self.assertRaises(sqlite3.IntegrityError):
                record(db, case, 0, "updated", row)
            with self.assertRaises(ValueError):
                record(db, case, 0, "stock", dict(row, prompt_hash=""))
            current = progress(db, path)
            self.assertFalse(current["complete"])
            self.assertEqual(current["parts"][0]["truncated"], 1)
            db.close()
            db = connect(path)
            with patch("exam_run.blocks", return_value=[(0, [case])]):
                self.assertEqual(next_batch(db, {}), ("stock", 0, [case]))
            db.close()

    def test_video_needs_all_four_blind_trials(self):
        import json

        from video_exam import summary

        def trial(i):
            return (
                "updated",
                "item",
                i,
                json.dumps({"correct": i <= 1, "frames": 0 if i else 5, "finish": "stop"}),
            )

        records = [trial(i) for i in range(5)]
        self.assertNotIn("gain_pp", summary(records[:-1], {"item"})["updated"])
        self.assertNotIn("gain_pp", summary(records, {"item", "other"})["updated"])
        result = summary(records, {"item"})["updated"]
        self.assertEqual((result["paired"], result["gain_pp"]), (1, 75))
        with self.assertRaises(ValueError):
            summary(records + [trial(1)], {"item"})
        with self.assertRaises(ValueError):
            summary([trial(5)], {"item"})

    def test_packet_only_exports_the_matching_trial(self):
        import json
        from hashlib import sha256

        from lcb_inputs import prompt
        from lcb_packet import packet

        with TemporaryDirectory() as temp:
            path = Path(temp)
            data = path / "data/lcb"
            data.mkdir(parents=True)
            blob = json.dumps({"question_id": "1", "question_content": "q", "starter_code": ""}).encode()
            (data / "sample").write_bytes(blob)
            db = connect(path)
            case = Case("lcb", "1", prompt("q", ""), None)
            record(
                db,
                case,
                0,
                "updated",
                {
                    "prompt_hash": case.digest,
                    "output": 5,
                    "thinking": 1,
                    "finish": "stop",
                    "correct": None,
                    "code": "plain text",
                },
            )
            db.close()
            index = [("1", "sample", 0, len(blob), "q", "")]
            source = {"files": {"sample": sha256(blob).hexdigest()}, "revision": "rev"}
            with patch("lcb_packet.entries", return_value=index), patch("lcb_packet.SOURCE", source):
                self.assertEqual(packet(path, "1", "updated", 0)["code"], "plain text")
                with self.assertRaises(ValueError):
                    packet(path, "1", "stock", 0)
                (data / "sample").write_bytes(blob + b" ")
                with self.assertRaises(ValueError):
                    packet(path, "1", "updated", 0)
