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
          "constraints": "constraint-holdout.jsonl", "totals": "totals-holdout.jsonl",
          "wording": "wording-holdout.jsonl", "context": "context-holdout.jsonl"}
VARIABLE_CHOICE_SUITES = ("constraints", "totals")
VARIANT_SUITES = ("wording", "context")
CHOICE_SUITES = ("choices", "semantic", *VARIANT_SUITES, *VARIABLE_CHOICE_SUITES)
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


def _coverage(cases, rows):
    attempts, correct, avoided, corrected, regressed, abstained = set(), set(), set(), set(), set(), set()
    calls = 0
    labels = {}
    for case in cases:
        key = case["id"]
        row = rows[key]
        if "requests" not in row:
            continue
        count = row["requests"]
        if type(count) is not int or count < 0:
            raise ValueError("Expected a nonnegative integer request count.")
        calls += count
        if count == 0:
            if row.get("model_answer", "") != "":
                raise ValueError("A zero-request result cannot contain a model prediction.")
            avoided.add(key)
            label = row.get("verification", "unspecified")
            if not isinstance(label, str):
                raise ValueError("Expected a verification label.")
            labels[label] = labels.get(label, 0) + 1
            continue
        attempts.add(key)
        raw = row.get("model_answer", row.get("answer"))
        if not isinstance(raw, str) or ("verification" in row and "model_answer" not in row):
            raise ValueError("Verified attempts require a string model_answer.")
        if row.get("truncated") or not raw.strip():
            abstained.add(key)
            continue
        if raw.strip() == case["expected"]:
            correct.add(key)
        if "answer" in row:
            if not isinstance(row["answer"], str):
                raise ValueError("Expected a string answer.")
            final = row["answer"].strip() == case["expected"]
            if final != (key in correct):
                (corrected if final else regressed).add(key)
    return {"requests": calls, "attempted": len(attempts), "solver_only": len(avoided),
            "unknown": len(cases) - len(attempts) - len(avoided), "solver_labels": labels,
            "model_on_attempts": summary([c for c in cases if c["id"] in attempts], correct),
            "abstained_ids": sorted(abstained), "corrected_ids": sorted(corrected),
            "regressed_ids": sorted(regressed)}


def _score_and_answers(cases, lines, model_only, baseline=None):
    pending = {case["id"]: case for case in cases}
    field = "model_answer" if model_only else "answer"
    exact, content, truncated = set(), set(), set()
    answers = {}
    rows = {}
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not isinstance(row.get(field), str)):
            raise ValueError(f"Line {number} requires string id and {field} fields.")
        case = pending.pop(row["id"], None)
        if case is None:
            raise ValueError(f"Unknown or duplicate question ID on line {number}.")
        rows[case["id"]] = row
        if not isinstance(row.get("truncated", False), bool):
            raise ValueError(f"Line {number} requires a boolean truncated flag when supplied.")
        answer = row[field].strip()
        if row.get("truncated"):
            truncated.add(case["id"])
            continue
        answers[case["id"]] = answer
        if answer == case["expected"]:
            exact.add(case["id"])
        if content_value(answer) == case["expected"].casefold():
            content.add(case["id"])
    if pending:
        raise ValueError(f"Missing answers for {len(pending)} questions.")
    report = {**summary(cases, exact), "content": summary(cases, content),
              "content_only_ids": sorted(content - exact), "truncated_ids": sorted(truncated)}
    if baseline or any("requests" in row for row in rows.values()):
        report["coverage"] = coverage = _coverage(cases, rows)
        if baseline:
            with baseline.open(encoding="utf-8") as source:
                reference, _ = _score_and_answers(cases, source, False)
            control = reference.get("coverage", {})
            if control.get("attempted") != len(cases) or coverage["unknown"]:
                raise ValueError("A paired comparison needs complete request counts and a baseline call for every ID.")
            model = control["model_on_attempts"]
            missed = set(model["missed_ids"])
            report["paired"] = {"baseline_model": model, "requests_saved": control["requests"] - coverage["requests"],
                                "gained_ids": sorted(exact & missed),
                                "lost_ids": sorted(set(rows) - missed - exact)}
    return report, answers


def score(cases, lines, *, model_only=False, baseline=None):
    return _score_and_answers(cases, lines, model_only, baseline)[0]


def compare_variants(cases, first, paths, *, model_only=False, baselines=None):
    """Align by scenario ID. Repeating an empty or invalid prediction is not agreement."""
    baselines = baselines or [None] * (1 + len(paths))
    runs = [_score_and_answers(cases, first, model_only, baselines[0])]
    for path, baseline in zip(paths, baselines[1:], strict=True):
        with path.open(encoding="utf-8") as lines:
            runs.append(_score_and_answers(cases, lines, model_only, baseline))
    groups = {"all_correct": [], "consistent_wrong": [], "changed": [], "incomplete": []}
    for case in cases:
        key = case["id"]
        _, labels = choice_prompt(case["prompt"], False)
        predictions = {answers.get(key) for _, answers in runs}
        if not predictions.issubset(labels):
            outcome = "incomplete"
        elif len(predictions) > 1:
            outcome = "changed"
        elif case["expected"] in predictions:
            outcome = "all_correct"
        else:
            outcome = "consistent_wrong"
        groups[outcome].append(key)
    reports = [report for report, _ in runs]
    return {"total": len(cases) * len(runs), "correct": sum(r["correct"] for r in reports),
            "variants": reports, "scenarios": {"total": len(cases), **{k: len(v) for k, v in groups.items()}},
            "scenario_ids": groups}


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
                             "choices (64), semantic (64), constraints (80), totals (80), "
                             "wording (32 x 3) or context (40 x 3)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompts", action="store_true", help="emit one ID and prompt per line")
    mode.add_argument("--score", action="store_true", help="read one ID and answer per line from stdin")
    parser.add_argument("--variant", type=int, choices=(1, 2, 3),
                        help="export one wording per scenario (default 1), keeping the same IDs")
    parser.add_argument("--compare-variants", type=Path, nargs=2, metavar=("SECOND", "THIRD"),
                        help="compare wording answers from stdin with two more JSONL files")
    parser.add_argument("--model-only", action="store_true",
                        help="score model_answer without credit for solver-only answers")
    parser.add_argument("--baseline", type=Path, nargs="+", metavar="JSONL",
                        help="compare with one complete independent model run per wording")
    parser.add_argument("--rotate-choices", action="store_true",
                        help="move the first option to the end for " + ", ".join(CHOICE_SUITES))
    parser.add_argument("--with-formats", action="store_true",
                        help="include choice sets or integer limits with holdout prompts")
    args = parser.parse_args()
    if args.variant is not None and (not args.prompts or args.suite not in VARIANT_SUITES):
        parser.error("--variant requires --prompts with " + " or ".join(VARIANT_SUITES))
    if args.compare_variants and (not args.score or args.suite not in VARIANT_SUITES):
        parser.error("--compare-variants requires --score with " + " or ".join(VARIANT_SUITES))
    if args.model_only and not args.score:
        parser.error("--model-only requires --score")
    if args.baseline and (not args.score or args.model_only or len(args.baseline) != (3 if args.compare_variants else 1)):
        parser.error("--baseline requires final-answer scoring and one model run per wording")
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
                if args.variant in (2, 3):
                    item["prompt"] = case["alternatives"][args.variant - 2]
                if args.suite in CHOICE_SUITES:
                    item["prompt"], labels = choice_prompt(
                        item["prompt"], args.rotate_choices, variable=args.suite in VARIABLE_CHOICE_SUITES,
                    )
                    if args.with_formats:
                        item["choices"] = labels
                elif args.with_formats:
                    item.update(answer_format(case["category"], case["prompt"]))
                print(json.dumps(item))
        elif args.compare_variants:
            report = compare_variants(cases, sys.stdin, args.compare_variants, model_only=args.model_only,
                                      baselines=args.baseline)
            print(json.dumps(report, sort_keys=True))
        else:
            print(json.dumps(score(cases, sys.stdin, model_only=args.model_only,
                                   baseline=args.baseline[0] if args.baseline else None), sort_keys=True))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
