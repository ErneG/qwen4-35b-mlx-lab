"""Check serial tool boundaries with a fake tokenizer and saved task hashes."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "speed/c"))
from terminal_protocol import Turn, audit, compare_serial, nax_tasks, shape

EOS = 0
END = 1
CLOSE = 2
OPEN = 3
ARG = 4
BAD = 5
OTHER = 6
CALL = [OPEN, ARG, END]


class Tokenizer:
    pieces = ["", "</tool_call>", "</think>", "<tool_call>",
              "<function=runner><parameter=verb>alpha</parameter></function>",
              "<function=runner><parameter=verb>beta</parameter></function>", "private"]

    def encode(self, text, **kwargs):
        return [self.pieces.index(text)]

    def decode(self, tokens):
        return "".join(self.pieces[i] for i in tokens)


def request():
    params = dict(type="object", required=["verb"], additionalProperties=False,
                  properties=dict(verb=dict(type="string",enum=["alpha"])))
    tool = dict(type="function", function=dict(name="runner",parameters=params))
    return dict(tools=[tool],parallel_tool_calls=False)


class ProtocolTests(unittest.TestCase):
    def test_rejects_missing_grammar_evidence(self):
        trial = nax_tasks.read("expo-protocol-grammar")
        report = audit(trial)["reports"]["grammar"]
        self.assertEqual(report["solved"], ["port", "rename", "sort"])
        self.assertEqual(report["constrained"], 8)
        for edit in (lambda t:t["constrained"].pop(), lambda t:t["ends"].__setitem__(1, 248046)):
            changed = deepcopy(trial)
            edit(changed["runs"][0]["turns"][0])
            with self.assertRaisesRegex(ValueError, "delimiter"):
                audit(changed)

    def test_only_accepted_live_proposals_advance_grammar(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run in the speed environment for array checks")
        outputs = [[CLOSE] for _ in range(5)]
        logits = np.zeros((5, 2, 8))
        logits[:,:,OTHER] = 10
        logits[:,0,OPEN] = 3
        logits[:,1,ARG] = 2
        logits[3,0,END] = 20
        def choices(rows, skip):
            if rows is outputs:
                return {0:[OPEN], 1:[OPEN], 2:[OPEN], 3:[END]}
            self.assertEqual(rows, [[CLOSE, OPEN]] + [[CLOSE]]*4)
            self.assertEqual(skip, [False, True, True, True, True])
            return {0:[BAD,ARG]}
        picked = nax_tasks.constrained_pair(np, logits, np.array([[OPEN],[BAD],[OPEN],[END],[OTHER]]),
                                            [2,2,1,2,2], outputs, [0,0,0,0,1], choices, {EOS,END})
        self.assertEqual(outputs, [[CLOSE]]*5)
        self.assertEqual(picked.tolist(), [[OPEN,ARG],[OPEN,OTHER],[OPEN,OTHER],[END,OTHER],[OTHER,OTHER]])

    def test_grammar_only_controls_visible_serial_calls(self):
        body = request()
        body["tools"][0]["function"]["parameters"]["properties"]["verb"]["enum"].append("beta")
        class Template(Tokenizer):
            def encode(self, text, **kwargs):
                if text.startswith("<tool_call>\n"):
                    return [OPEN, ARG if "alpha" in text else BAD, END]
                return super().encode(text, **kwargs)

            def decode(self, tokens):
                return super().decode(tokens).replace("<function=runner><parameter=verb>",
                      "\n<function=runner>\n<parameter=verb>\n").replace("</parameter></function>",
                      "\n</parameter>\n</function>\n")
        tok = Template()
        turn = Turn(tok, [body, body, body, dict(body, parallel_tool_calls=True)], True)
        rows = [[CLOSE, OPEN], [OTHER, OPEN], [CLOSE, OTHER, OPEN], [CLOSE, OPEN]]
        stops = [0]*4
        self.assertEqual(turn.grammar(rows, stops), {0:[ARG, BAD]})
        rows[0].append(BAD)
        self.assertEqual(turn.grammar(rows, stops), {0:[END]})
        rows[0][-1] = OTHER
        with self.assertRaisesRegex(ValueError, "grammar"):
            turn.grammar(rows, stops)

    def test_constraint_can_only_close_an_allowed_function(self):
        body = request()
        parallel = dict(body, parallel_tool_calls=True)
        rows = [[CLOSE, OPEN, ARG], [CLOSE, OPEN, BAD], [OPEN, ARG],
                [CLOSE, OTHER, OPEN, ARG], [CLOSE, OPEN], [CLOSE, OPEN, ARG],
                [CLOSE, OPEN, ARG], [CLOSE, *CALL, OPEN, ARG]]
        turn = Turn(Tokenizer(), [body]*6 + [parallel, body], True)
        stops = [0]*len(rows)
        stops[5] = 3
        self.assertEqual(turn.close_function(rows, stops), {0:[END]})
        self.assertEqual(turn.append(rows, stops, 0, [END], {EOS}), END)
        self.assertEqual(turn.constrained, turn.boundaries)
        self.assertEqual(turn.close_function(rows, stops), {})

    def test_serial_parity_requires_state_and_all_tasks(self):
        source = nax_tasks.read("expo-nax-terminal-single")
        greedy = dict(mode="serial", stock=False, nax=False, identity=source["identity"],
                      correctness_only=True, deploy=False, runs=source["runs"][:1])
        run = greedy["runs"][0]
        run["mode"] = "serial"
        for turn in run["turns"]:
            turn["formats"] = [dict(kind="text", boundary=False) for _ in range(turn["rows"])]
        run["turns"][0]["formats"][0] = dict(kind="one", boundary=True)
        candidate = deepcopy(greedy)
        candidate["nax"] = True
        candidate["runs"][0]["rows"][0]["seconds"] += 1
        result = compare_serial(greedy, candidate)
        self.assertTrue(result["exact"] and result["complete"])
        self.assertFalse(result["serial_pass"])
        self.assertEqual(result["solved"], ["port"])
        candidate["runs"][0]["turns"][0]["checkpoints"][0]["state"] = "a"*64
        self.assertFalse(compare_serial(greedy, candidate)["exact"])
        with self.assertRaisesRegex(ValueError, "matching greedy"):
            compare_serial(greedy, greedy)

    def test_halt_before_second_call_and_keep_exact_delimiter(self):
        tok = Tokenizer()
        turn = Turn(tok,[request(),request()],True)
        outputs, stops = [[],[]], [0,0]
        for i in (0,1):
            self.assertIsNone(turn.append(outputs,stops,i,[OTHER,CLOSE,OPEN,ARG],{EOS}))
        self.assertEqual(turn.append(outputs,stops,0,[END,OPEN],{EOS}),END)
        self.assertIsNone(turn.append(outputs,stops,0,[ARG,END],{EOS}))
        self.assertEqual(stops,[5,0])
        self.assertEqual(outputs[0],[OTHER,CLOSE,*CALL])
        self.assertEqual(turn.append(outputs,stops,1,[END,EOS],{EOS}),END)
        for row in outputs:
            response = turn.classify(tok,row,True)
            self.assertEqual(response["choices"][0]["finish_reason"],"tool_calls")
        self.assertEqual(turn.records,[dict(kind="one",boundary=True)]*2)
        self.assertNotIn("private",json.dumps(turn.records))

    def test_allow_only_serial_closed_schema(self):
        for edit in ("parallel","unset","unknown","open","missing","ambiguous"):
            body = request()
            spec = body["tools"][0]["function"]["parameters"]
            if edit == "parallel":
                body["parallel_tool_calls"] = True
            elif edit == "unset":
                del body["parallel_tool_calls"]
            elif edit == "unknown":
                spec["properties"]["verb"]["enum"] = ["beta"]
            elif edit == "open":
                spec["additionalProperties"] = True
            elif edit == "missing":
                del body["tools"]
            else:
                body["tools"] *= 2
            turn = Turn(Tokenizer(),[body],True)
            self.assertIsNone(turn.append([[]],[0],0,[CLOSE,*CALL],{EOS}),edit)
            self.assertFalse(turn.boundaries)

    def test_do_not_execute_reasoning_or_mixed_calls(self):
        tok = Tokenizer()
        for row in (CALL,[CLOSE,OTHER,*CALL],[CLOSE,OPEN,BAD,END],
                    [CLOSE,CLOSE,*CALL],[CLOSE,OPEN,END],[CLOSE,OPEN,ARG]):
            turn = Turn(tok,[request()],True)
            outputs,stops = [[]],[0]
            self.assertIsNone(turn.append(outputs,stops,0,row,{EOS}))
            self.assertEqual(stops,[0])
            self.assertFalse(turn.boundaries)
            self.assertEqual(outputs,[row])
        turn = Turn(tok,[request()],True)
        self.assertEqual(turn.append([[]],[0],0,[*CALL,CLOSE,*CALL],{EOS}),END)

    def test_control_classifies_multiple_without_rewriting(self):
        tok = Tokenizer()
        turn = Turn(tok,[request()],False)
        outputs,stops = [[]],[0]
        self.assertEqual(turn.append(outputs,stops,0,[CLOSE,*CALL,*CALL,EOS],{EOS}),EOS)
        reply = turn.classify(tok,outputs[0],True)
        self.assertEqual(reply["choices"][0]["finish_reason"],"stop")
        self.assertEqual(turn.records,[dict(kind="multiple",boundary=False)])
        self.assertEqual(shape(tok.decode([OTHER,*CALL])),"mixed")
        self.assertEqual(shape(tok.decode([OPEN,ARG])),"malformed")

    def test_audit_denies_partial_and_changed_work(self):
        saved = nax_tasks.read("expo-nax-terminal-single")
        control = saved["runs"][0]
        control["mode"] = "control"
        for turn in control["turns"]:
            turn["formats"] = [dict(kind="text",boundary=False) for _ in range(turn["rows"])]
        trial = dict(mode="control",stock=False,identity=saved["identity"],deploy=False,runs=[control])
        report = audit(trial)
        self.assertEqual(report["reports"]["control"]["solved"],["port"])
        self.assertTrue(report["reports"]["control"]["saved_tokens_match"])
        for change in (lambda d:d.update(invalid="pressure"),
                       lambda d:d.update(mode="both"),
                       lambda d:d["runs"][0]["rows"].pop(),
                       lambda d:d["runs"][0]["turns"][0]["formats"].pop(),
                       lambda d:d["runs"][0]["turns"][0]["formats"][0].update(boundary=True),
                       lambda d:d["runs"][0]["turns"][0].update(inputs="e"*64),
                       lambda d:d["runs"][0]["rows"][0].update(fixture="e"*64)):
            data = deepcopy(trial)
            change(data)
            with self.assertRaises(ValueError):
                audit(data)


if __name__ == "__main__":
    unittest.main()
