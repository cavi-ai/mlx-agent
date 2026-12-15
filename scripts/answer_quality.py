"""Export short-answer prompts or score a complete JSONL response set offline."""
import argparse
import json
from pathlib import Path
import re
import sys


QUESTIONS = Path(__file__).resolve().parents[1] / "benchmarks" / "answer-quality.jsonl"


def content_value(answer):
    """Accept a standalone value or a labeled final line, never a substring."""
    last = answer.splitlines()[-1].strip() if answer else ""
    match = re.fullmatch(r"(?:final )?answer:\s*(.+)", last, re.IGNORECASE)
    value = match[1] if match else answer
    value = value.removesuffix(".").strip()
    for delimiter in ("**", "`", '"'):
        if len(value) > 2 * len(delimiter) and value.startswith(delimiter) and value.endswith(delimiter):
            value = value[len(delimiter):-len(delimiter)].strip()
            break
    return value.casefold()


def summary(cases, correct):
    categories = {}
    for case in cases:
        group = categories.setdefault(case["category"], {"correct": 0, "total": 0})
        group["total"] += 1
        group["correct"] += case["id"] in correct
    return {"correct": len(correct), "total": len(cases), "categories": categories,
            "missed_ids": sorted(case["id"] for case in cases if case["id"] not in correct)}


def score(cases, lines):
    pending = {case["id"]: case for case in cases}
    exact, content, truncated = set(), set(), set()
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get("answer"), str)):
            raise ValueError(f"Line {number} requires string id and answer fields.")
        case = pending.pop(row["id"], None)
        if case is None:
            raise ValueError(f"Unknown or duplicate question ID on line {number}.")
        if not isinstance(row.get("truncated", False), bool):
            raise ValueError(f"Line {number} requires a boolean truncated flag when supplied.")
        answer = row["answer"].strip()
        if row.get("truncated"):
            truncated.add(case["id"])
            continue
        if answer == case["expected"]:
            exact.add(case["id"])
        if content_value(answer) == case["expected"].casefold():
            content.add(case["id"])
    if pending:
        raise ValueError(f"Missing answers for {len(pending)} questions.")
    return {**summary(cases, exact), "content": summary(cases, content),
            "content_only_ids": sorted(content - exact), "truncated_ids": sorted(truncated)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompts", action="store_true", help="emit one ID and prompt per line")
    mode.add_argument("--score", action="store_true", help="read one ID and answer per line from stdin")
    args = parser.parse_args()
    try:
        cases = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
        if not cases or len({case["id"] for case in cases}) != len(cases):
            raise ValueError("Expected questions with unique IDs.")
        if args.prompts:
            for case in cases:
                print(json.dumps({"id": case["id"], "prompt": case["prompt"]}))
        else:
            print(json.dumps(score(cases, sys.stdin), sort_keys=True))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
