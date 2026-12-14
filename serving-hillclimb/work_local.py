"""Use the custom Qwen model on a local document. Never write files or execute output."""
import argparse
import json
import os
from pathlib import Path
import sys

from paired import MODELS, PORT, api, check, serve
from work_units import LineEdit, document_request, call, preview_request


def process(path, questions, line, request, *, mode="low"):
    source = path.read_bytes().decode("utf-8")
    if not source.strip() or not questions or any(not q.strip() for q in questions):
        raise ValueError("Provide nonempty text and at least one request")
    if line is not None and len(questions) != 1:
        raise ValueError("Use one instruction per source preview")
    edit = LineEdit.select(source, line) if line is not None else None
    if edit:
        text, stats = preview_request(edit, source, questions[0], request, mode=mode)
        return [edit.preview(path.read_bytes().decode("utf-8"), text, stats["finish"], tool=mode=="tool")]
    if mode != "low":
        raise ValueError("Preview modes require a selected line")
    if len(questions) > 1:
        call(request, document_request(source), 1)
    results = []
    for question in questions:
        text, stats = call(request, document_request(source, question), 2048)
        if stats["finish"] != "stop" or not text.strip():
            raise ValueError("No complete reply")
        results.append(text)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--line", type=int, help="Preview one replacement in the full file on stdout")
    parser.add_argument("--mode", choices=("low", "direct", "tool"), default="low",
                        help="For a selected line, direct and tool disable thinking")
    args = parser.parse_args()
    if not (MODELS/"rt/gpu.lock").read_text().startswith(f"pid {os.getppid()} "):
        parser.error("Use ../bin/gpu-lock --try")
    audit = {}
    with serve("updated", audit, exact_cache=True) as problems:
        def request(body):
            if problems:
                raise RuntimeError(problems)
            return api(PORT, body)
        results = process(args.path, args.questions, args.line, request, mode=args.mode)
        status = api(PORT)
        expected = len(results) + int(len(results) > 1)
        if (check(status, "updated") != audit["identity"]
                or status["requests"]["submitted"] != expected):
            raise RuntimeError("Unexpected server identity or traffic")
    if args.line is not None:
        sys.stdout.buffer.write(results[0].encode("utf-8"))
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
