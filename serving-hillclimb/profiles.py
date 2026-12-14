"""Opt-in controls for standalone requests with a machine-readable answer."""
from dataclasses import dataclass, replace
import re


@dataclass(frozen=True)
class Profile:
    effort: str
    contract: str
    budget: int | None = None
    suffix: str = ""

    def apply(self, prompt, settings):
        options = dict(settings, reasoning_effort=self.effort)
        if self.budget is not None:
            options["thinking_token_budget"] = self.budget
        else:
            options.pop("thinking_token_budget", None)
        if self.suffix:
            return prompt + self.suffix, options
        if not self.contract:
            return prompt, options
        return (prompt + "\nThe response goes directly into a program. Return " + self.contract
                + " without explanation, headings, quotes, or Markdown fences."), options


class IndexedInteger(Profile):
    """Keep the original integer contract. Clarify sequence handling in code prompts."""

    def apply(self, prompt, settings):
        if "print(" in prompt:
            prompt = ("For code that processes a sequence, track each item by index. Preserve signs and "
                      "duplicate values. Use the original variables in each expression unless the code changes them.\n"
                      + prompt)
        return super().apply(prompt, settings)


PROFILES = {
    "reason": Profile("xhigh", ""),
    "verify": Profile("xhigh", "", suffix="\nUse compact calculations. Reuse earlier results when "
                      "a state repeats. For ordering constraints, assign numbered positions. "
                      "Check the result against every condition before giving the requested answer."),
    "general": Profile("high", ""),
    "short": Profile("low", ""),
    "direct": Profile("low", "", suffix="\nGive a direct answer in up to three sentences. "
                      "Correct any mistaken premise and say when a fact is unknown."),
    "integer": Profile("xhigh", "only the integer"),
    "integer-indexed": IndexedInteger("low", "only the integer"),
    "edit": Profile("low", "only the requested source fragment"),
    "source": Profile("low", "", suffix="\nReturn only the requested source fragment. "
                      "Keep literal quotes. Omit headings, explanations and Markdown fences."),
    "extract": Profile("low", "only the requested values"),
    "compact": Profile("low", "", suffix="\nPlain text only."),
    "lookup": Profile("low", "only the number after the tool returns"),
}


def select_profile(prompt, tools=None):
    """Choose from the text and declared tools only. Never infer an answer or call a tool."""
    text = prompt.lower().strip()
    if re.search(r"\b(prove|probability|derive|debug|optimize|complexity|trace|step by step)\b", text):
        return "reason"
    if tools:
        if (len(tools) == 1 and tools[0].get("function", {}).get("name") == "lookup"
                and "lookup" in text and "only that number" in text):
            return "lookup"
        return "general"
    if re.search(r"\breturn only (?:the |an )?integer[.!]?$", text):
        return "integer"
    if "print(" in text or re.search(r"\b(what does this python|how many|how much|calculate|exactly \d+ people)\b", text):
        return "reason"
    if any(x in text for x in ("only the replacement", "just the missing text", "only the operator",
                               "only the python expression")):
        return "source"
    if "return only" in text[-320:] and "separated by spaces" in text[-320:]:
        return "compact"
    if len(text) < 500 and re.match(r"(?:return only compact json|extract |translate |define |explain the idiom )", text):
        return "short"
    return "general"


def answer_budget(cap):
    if cap < 4:
        raise ValueError("An answer reserve needs at least four tokens")
    return cap * 3 // 4


def automatic(task, prompt, answer, settings, request, *, verify=False, reserve=False):
    from paired import one
    from panel import LOOKUP
    kind = select_profile(prompt, [LOOKUP] if task == "tool" or task.startswith("tool/") else None)
    if verify and kind == "reason":
        kind = "verify"
    query, options = PROFILES[kind].apply(prompt, settings)
    if reserve and kind == "reason":
        options["thinking_token_budget"] = answer_budget(options["max_tokens"])
    row = dict(one(task, query, answer, options, request), profile=kind, effort=options["reasoning_effort"])
    if "thinking_token_budget" in options:
        row["budget"] = options["thinking_token_budget"]
    return row


def well_formed(kind, text):
    if not text or "\n" in text or "```" in text or "**" in text:
        return False
    if kind in ("integer", "integer-indexed", "lookup"):
        return re.fullmatch(r"-?\d+", text) is not None
    if kind == "extract":
        return re.fullmatch(r"\d+( \d+)*", text) is not None
    return True


def category(task):
    if task.startswith(("math-", "python-")):
        return "integer"
    if task in ("edit", "repair", "multi-file"):
        return "edit"
    if task in ("cold", "warm"):
        return "extract"
    if task == "tool":
        return "lookup"
    return "reason"


def adaptive(task, prompt, answer, settings, request):
    from paired import one
    kind = category(task)
    profile = PROFILES[kind]
    query, options = profile.apply(prompt, settings)
    outputs = []

    def observe(body):
        reply = request(body)
        choice = reply["choices"][0]
        outputs.append((choice["finish_reason"], (choice["message"].get("content") or "").strip()))
        return reply

    first = one(task, query, answer, options, observe)
    first["profile"] = kind
    finish, text = outputs[-1]
    # Do not retry a tool call. Choose retries without consulting the answer key.
    if (kind in ("reason", "lookup") or finish not in ("stop", "length")
            or (finish == "stop" and well_formed(kind, text))):
        return first
    retry = one(task, query + "\nUse exactly one plain line.", answer, settings, request)
    retry.update(profile=kind, retried=True, first_ok=first["ok"],
                 calls=first["calls"] + retry["calls"],
                 wall_s=round(first["wall_s"] + retry["wall_s"], 5))
    return retry


def prepare(body, name, effort=None, budget=None, *, reserve=False):
    """Prepare a fresh chat request. Do not edit thread history or send the request."""
    if budget is None:
        budget = body.get("thinking_token_budget")
    if budget is not None and not 0 < budget < body.get("max_tokens", 4096):
        raise ValueError("Leave room for the visible answer")
    messages = body.get("messages", [])
    if not messages or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), str):
        raise ValueError("Expected a text request ending in a user message")
    if any(m.get("role") not in ("system", "developer") for m in messages[:-1]):
        raise ValueError("Use profiles at the start of a conversation")
    if name == "auto":
        name = select_profile(messages[-1]["content"], body.get("tools"))
    if reserve and name == "reason" and budget is None:
        budget = answer_budget(body.get("max_tokens",4096))
    profile = PROFILES[name]
    if effort == "off" and budget is not None:
        raise ValueError("A thinking budget requires thinking")
    if name == "lookup" and not body.get("tools"):
        raise ValueError("The lookup profile requires tool definitions")
    chosen = replace(profile, effort=effort or profile.effort, budget=budget)
    text, options = chosen.apply(messages[-1]["content"], body)
    options["messages"] = [*messages[:-1], {**messages[-1], "content": text}]
    return options


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("auto", *PROFILES))
    parser.add_argument("--effort", choices=("low", "high", "xhigh", "off"))
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    print(json.dumps(prepare(json.load(sys.stdin), args.profile, args.effort, args.budget)))
