"""Export short-answer prompts or score a complete JSONL response set offline."""
import argparse
import json
from pathlib import Path
import re
import sys


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
SUITES = {"short": "answer-quality.jsonl", "reasoning": "reasoning-holdout.jsonl",
          "verification": "verification-holdout.jsonl", "selection": "selection-holdout.jsonl",
          "choices": "choice-holdout.jsonl", "semantic": "semantic-holdout.jsonl",
          "constraints": "constraint-holdout.jsonl", "totals": "totals-holdout.jsonl"}
VARIABLE_CHOICE_SUITES = ("constraints", "totals")
CHOICE_SUITES = ("choices", "semantic", *VARIABLE_CHOICE_SUITES)
ANSWER_LINE = re.compile(
    r"(?:(?:so|therefore),\s+)?(?:the )?(?:final )?answer(?::| is\b:?)\s*(.*)",
    re.IGNORECASE,
)


def labeled_value(line):
    line = re.sub(r"^\*\*((?:final )?answer:?)\*\*", r"\1", line, flags=re.IGNORECASE)
    match = ANSWER_LINE.fullmatch(line)
    return match[1] if match else None


def content_value(answer):
    """Accept a standalone value or a labeled final line, never a substring."""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return ""
    value = labeled_value(lines[-1])
    if value is None:
        value = lines[-1] if len(lines) > 1 and labeled_value(lines[-2]) == "" else answer
    outer_period = value.endswith(".")
    value = value.removesuffix(".").strip()
    boxed = re.fullmatch(r"(\$?)\\boxed\{([^{}]+)\}\1", value)
    if boxed:
        value = boxed[2].strip()
    for delimiter in ("**", "`", '"'):
        if len(value) > 2 * len(delimiter) and value.startswith(delimiter) and value.endswith(delimiter):
            value = value[len(delimiter):-len(delimiter)].strip()
            break
    if not outer_period:
        value = value.removesuffix(".").strip()
    return value.casefold()


def summary(cases, correct):
    categories = {}
    for case in cases:
        group = categories.setdefault(case["category"], {"correct": 0, "total": 0})
        group["total"] += 1
        group["correct"] += case["id"] in correct
    return {"correct": len(correct), "total": len(cases), "categories": categories,
            "missed_ids": sorted(case["id"] for case in cases if case["id"] not in correct)}


def score(cases, lines, *, model_only=False):
    pending = {case["id"]: case for case in cases}
    field = "model_answer" if model_only else "answer"
    exact, content, truncated = set(), set(), set()
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get(field), str)):
            raise ValueError(f"Line {number} requires string id and {field} fields.")
        case = pending.pop(row["id"], None)
        if case is None:
            raise ValueError(f"Unknown or duplicate question ID on line {number}.")
        if not isinstance(row.get("truncated", False), bool):
            raise ValueError(f"Line {number} requires a boolean truncated flag when supplied.")
        answer = row[field].strip()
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


def answer_format(category, prompt):
    """Build the answer space from the question alone, without an answer key."""
    if category in ("packing", "elapsed", "transfer", "units", "expression", "story", "updates"):
        return {"max_digits": 6}
    if category == "choice":
        match = re.search(r"Reply with one of (\w+(?:, \w+){3})\.$", prompt)
        options = set(match[1].split(", ")) if match else set()
    elif category == "ordering":
        pairs = re.findall(r"(\w+) finished before (\w+)", prompt)
        options = {name for pair in pairs for name in pair}
    elif category == "lookup":
        options = set(re.findall(r"locker \d+ contains (\w+)", prompt))
    elif category == "filtering":
        options = set(re.findall(r"(\w+) \d+", prompt.split(".")[0]))
    elif category == "routing":
        options = set(re.findall(r"(?:choose |and )(\w+)(?=\.| for a (?:silver|gold) badge)", prompt))
    else:
        raise ValueError("Unknown reasoning category.")
    if len(options) != (3 if category == "routing" else 4):
        raise ValueError("Could not extract all alternatives from the prompt.")
    return {"choices": sorted(options)}


def choice_prompt(prompt, rotate, *, variable=False):
    """Keep IDs and sampling seeds stable when moving every alternative one place."""
    body, marker, tail = prompt.rpartition("? Reply with one of ")
    labels = tail.removesuffix(".").split(", ")
    valid_count = 2 <= len(labels) <= 8 if variable else len(labels) == 4
    if (not body or not tail.endswith(".") or not valid_count or len(set(labels)) != len(labels)
            or not all(s.isalpha() for s in labels)):
        raise ValueError("Expected distinct choices at the end of the question.")
    if rotate:
        labels = labels[1:] + labels[:1]
    return body + marker + ", ".join(labels) + ".", labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="short",
                        help="short (32, default), reasoning (80), verification (96), selection (48), "
                             "choices (64), semantic (64), constraints (80) or totals (80)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompts", action="store_true", help="emit one ID and prompt per line")
    mode.add_argument("--score", action="store_true", help="read one ID and answer per line from stdin")
    parser.add_argument("--model-only", action="store_true",
                        help="score model_answer without credit for solver-only answers")
    parser.add_argument("--rotate-choices", action="store_true",
                        help="move the first option to the end for " + ", ".join(CHOICE_SUITES))
    parser.add_argument("--with-formats", action="store_true",
                        help="include choice sets or integer limits with holdout prompts")
    args = parser.parse_args()
    if args.model_only and not args.score:
        parser.error("--model-only requires --score")
    if args.rotate_choices and (not args.prompts or args.suite not in CHOICE_SUITES):
        parser.error("--rotate-choices requires --prompts with one of " + ", ".join(CHOICE_SUITES))
    if args.with_formats and (not args.prompts or args.suite == "short"):
        parser.error("--with-formats requires --prompts and a holdout suite")
    try:
        questions = BENCHMARKS / SUITES[args.suite]
        cases = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines()]
        if not cases or len({case["id"] for case in cases}) != len(cases):
            raise ValueError("Expected questions with unique IDs.")
        if args.prompts:
            for case in cases:
                item = {"id": case["id"], "prompt": case["prompt"]}
                if args.suite in CHOICE_SUITES:
                    item["prompt"], labels = choice_prompt(
                        item["prompt"], args.rotate_choices, variable=args.suite in VARIABLE_CHOICE_SUITES,
                    )
                    if args.with_formats:
                        item["choices"] = labels
                elif args.with_formats:
                    item.update(answer_format(case["category"], case["prompt"]))
                print(json.dumps(item))
        else:
            print(json.dumps(score(cases, sys.stdin, model_only=args.model_only), sort_keys=True))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
