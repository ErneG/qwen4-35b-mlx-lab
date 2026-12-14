"""Protect the effort comparison from prompt and scoring changes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "speed/c"))
from source_probe import cases, requests, score


class SourceTest(unittest.TestCase):
    def test_only_effort_changes(self):
        rows = cases()
        self.assertEqual(len({name for name,_,_ in rows}), 10)
        before, after = [requests(rows, effort) for effort in ("low","high")]
        self.assertTrue(all(b["reasoning_effort"] == "low" for b in before))
        self.assertEqual(after, [dict(body, reasoning_effort="high") for body in before])
        changed = [(name,query,"different") for name,query,_ in rows]
        self.assertEqual(requests(changed,"low"), before)

    def test_exact_and_complete(self):
        rows = [("a","prompt","code")]
        for text, reason, expected in (("code","stop",True), ("code","length",False),
                                       ("\x60code\x60","stop",False), ("extra code","stop",False)):
            response = dict(choices=[dict(message=dict(content=text), finish_reason=reason)],
                            usage=dict(completion_tokens=6,completion_tokens_details=dict(reasoning_tokens=3)))
            self.assertEqual(score(rows, [response])[0]["ok"], expected)
        with self.assertRaises(ValueError):
            score(rows, [])
