"""Small supervised examples for Swift. Reserve the last four of each family for validation."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Example:
    prompt: str
    answer: str
    work: str = ""
    tool: str = ""
    argument: str = ""

    def render(self, template):
        args = dict(messages=[dict(role="user", content=self.prompt)],
                    reasoning_effort="xhigh" if self.work else "low")
        assistant = dict(role="assistant", content=self.answer, reasoning_content=self.work)
        if self.tool:
            schema = dict(type="object", properties={"name": {"type": "string"}},
                          required=["name"], additionalProperties=False)
            args["tools"] = [dict(type="function", function=dict(name=self.tool, parameters=schema,
                              description="Look up a named item."))]
            assistant["tool_calls"] = [dict(type="function", function=dict(
                name=self.tool, arguments={"name": self.argument}))]
        prefix = template.render(**args, add_generation_prompt=True)
        args["messages"].append(assistant)
        full = template.render(**args, add_generation_prompt=False).removesuffix("\n")
        if not full.startswith(prefix) or not full.endswith("<|im_end|>"):
            raise ValueError("Unexpected assistant boundary")
        return prefix, full[len(prefix):]


def examples():
    groups = {k: [] for k in ("reason", "code", "format", "tools", "context")}
    for i, noun in enumerate("tile book cup lamp disk pen card bead seed sock coin pear chair badge bag stamp".split()):
        n, m, d = 13 + 3*i, 4+i%5, 5+i
        total = n*m-d
        if i % 2:
            q = f"A box weighs {d} g empty and contains {m} equal items. It weighs {n*m+d} g full. Return only the weight in grams of one item."
            groups["reason"].append(Example(q, str(n), f"({n*m+d}-{d})/{m}={n}"))
        else:
            q = f"From {m} sets of {n} {noun}s, remove {d} {noun}s. Return only the remaining count."
            groups["reason"].append(Example(q, str(total), f"{m}*{n}-{d}={total}"))
        key = noun + "s"
        code = [
            (f"last {m} items of {key}", f"{key}[-{m}:]"),
            (f"length of {key}", f"len({key})"),
            (f"reverse of {key} using slicing", f"{key}[::-1]"),
            (f"sorted copy of {key}", f"sorted({key})"),
        ][i%4]
        groups["code"].append(Example(f"Give only the Python expression for the {code[0]}.", code[1]))
        obj = {"item": noun, "count": n}
        groups["format"].append(Example(
            f"Return only compact JSON with keys item and count in order. Item is {noun}. Count is {n}.",
            json.dumps(obj, separators=(",", ":"))))
        func = ("stock_count", "unit_cost", "next_delivery")[i%3]
        groups["tools"].append(Example(f"Call {func} for the item named {noun}.", "", tool=func, argument=noun))
    idioms = [
        ("break the ice", "start a friendly conversation"),
        ("hit the books", "study hard"), ("cut corners", "skip important steps"),
        ("bite the bullet", "face a difficult task"), ("break a leg", "good luck"),
        ("blow off steam", "release tension"), ("kill time", "pass time"),
        ("hit the road", "leave"), ("take a stab at it", "try it"),
        ("shoot for the moon", "aim high"), ("pull the plug on a project", "cancel the project"),
        ("crash a party", "attend without an invitation"),
        ("hit the sack", "go to bed"), ("beat the clock", "finish before the deadline"),
        ("drop a bombshell", "reveal surprising news"), ("knock it out of the park", "do very well"),
    ]
    groups["context"] = [Example(f"Explain the idiom '{q}' in a few words.", a) for q, a in idioms]
    return groups
