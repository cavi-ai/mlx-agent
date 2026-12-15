"""Export short-answer prompts or score a complete JSONL response set offline."""
import argparse
import json
from pathlib import Path
import sys


QUESTIONS = Path(__file__).resolve().parents[1] / "benchmarks" / "answer-quality.jsonl"


def score(cases, lines):
    pending = {case["id"]: case for case in cases}
    categories = {}
    missed = []
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get("answer"), str)):
            raise ValueError(f"Line {number} requires string id and answer fields.")
        case = pending.pop(row["id"], None)
        if case is None:
            raise ValueError(f"Unknown or duplicate question ID on line {number}.")
        group = categories.setdefault(case["category"], {"correct": 0, "total": 0})
        group["total"] += 1
        if row["answer"].strip() == case["expected"]:
            group["correct"] += 1
        else:
            missed.append(case["id"])
    if pending:
        raise ValueError(f"Missing answers for {len(pending)} questions.")
    return {"correct": len(cases) - len(missed), "total": len(cases),
            "categories": categories, "missed_ids": sorted(missed)}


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
