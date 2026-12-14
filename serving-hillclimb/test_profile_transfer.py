"""Check scoring, round trips and role matching offline."""
from copy import deepcopy
import json
import unittest

from profile_transfer import CFG, audit, fingerprint, prepare_case, run_case, schedule
from test_paired import response


def record(suite):
    data = dict(role="updated",identity=dict(target=CFG["target_ids"]["updated"],states="exact"),
                verifier="all",suite=suite,submitted=2,runs=[],deploy=False)
    for i,policy,cases in schedule(suite):
        run = dict(block=i,policy=policy,tasks=fingerprint(cases),rows=[])
        data["runs"].append(run)
        for case in cases:
            name,_,answer = case
            def answer_case(body):
                data["submitted"] += 1
                if "tools" in body and len(body["messages"])==1:
                    args = json.dumps(dict(branch=name.partition("/")[2] or "main"))
                    return response(None,"tool_calls",[dict(id="test",function=dict(name="lookup",arguments=args))])
                return response(answer)
            run["rows"].append(run_case(case,policy,answer_case))
    return data


class ProfileTransfer(unittest.TestCase):
    def test_exact_work_and_level(self):
        for suite in ("5","6","transfer"):
            data = record(suite)
            self.assertEqual(audit(data)["metrics"]["indexed"]["passed"],60 if suite=="transfer" else 32)
            for _,_,cases in schedule(suite):
                for case in cases:
                    kind,_,opts = prepare_case(case,"auto")
                    new = prepare_case(case,"indexed")
                    self.assertEqual(opts["max_tokens"],4096)
                    self.assertEqual(opts.get("thinking_token_budget"),3072 if kind=="reason" else None)
                    self.assertEqual(new!=prepare_case(case,"auto"),kind=="integer")

    def test_reject_tampering(self):
        base = record("5")
        for edit in (lambda d:d.update(invalid="swap"),lambda d:d.update(submitted=2),
                     lambda d:d["runs"].reverse(),lambda d:d["runs"][0]["rows"].pop(),
                     lambda d:d["runs"][1]["rows"][0].update(inputs="changed"),
                     lambda d:d["runs"][0]["rows"][23]["replies"][0]["message"].update(tool_calls=[]),
                     lambda d:d["runs"][0]["rows"][0]["replies"][0]["message"].update(content="wrong")):
            data = deepcopy(base)
            edit(data)
            with self.assertRaises(ValueError):
                audit(data)

    def test_same_score_different_tasks(self):
        data = record("5")
        for i,run in enumerate(data["runs"]):
            row = run["rows"][i]
            row["ok"] = False
            row["replies"][0]["message"]["content"] = "wrong"
        result = audit(data)
        self.assertEqual(result["lost"],["python-1"])
        self.assertEqual(result["gained"],["math-0"])
