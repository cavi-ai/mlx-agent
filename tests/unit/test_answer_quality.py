"""Exercise the offline question export and exact answer scorer through their CLI."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
CASES = [json.loads(line) for line in (ROOT / "benchmarks/answer-quality.jsonl").read_text().splitlines()]


def invoke(*options, answers=()):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/answer_quality.py"), *options],
        input="".join(json.dumps(answer) + "\n" for answer in answers),
        text=True, capture_output=True, timeout=10,
    )


class AnswerQualityTests(unittest.TestCase):
    def test_reasoning_formats_cover_every_alternative_without_exporting_keys(self):
        cases = [json.loads(line) for line in (ROOT / "benchmarks/reasoning-holdout.jsonl").read_text().splitlines()]
        export = invoke("--suite", "reasoning", "--prompts", "--with-formats")
        self.assertEqual(export.returncode, 0, export.stderr)
        rows = [json.loads(line) for line in export.stdout.splitlines()]
        for case, row in zip(cases, rows, strict=True):
            self.assertEqual(row.pop("id"), case["id"])
            self.assertEqual(row.pop("prompt"), case["prompt"])
            if case["expected"].isdigit():
                self.assertEqual(row, {"max_digits": 6})
                self.assertLessEqual(len(case["expected"]), row["max_digits"])
            else:
                self.assertEqual(set(row), {"choices"})
                choices = row["choices"]
                self.assertEqual(choices, sorted(set(choices)))
                self.assertEqual(len(choices), 3 if case["category"] == "routing" else 4)
                self.assertTrue(all(item in case["prompt"] for item in choices))
                self.assertIn(case["expected"], choices)
        self.assertEqual(invoke("--prompts", "--with-formats").returncode, 2)
        self.assertEqual(invoke("--suite", "reasoning", "--score", "--with-formats").returncode, 2)

    def test_reasoning_suite_is_distinct_and_graded_by_id(self):
        cases = [json.loads(line) for line in (ROOT / "benchmarks/reasoning-holdout.jsonl").read_text().splitlines()]
        export = invoke("--suite", "reasoning", "--prompts")
        self.assertEqual(export.returncode, 0, export.stderr)
        prompts = [json.loads(line) for line in export.stdout.splitlines()]
        self.assertEqual(prompts, [{"id": row["id"], "prompt": row["prompt"]} for row in cases])
        for key in ("id", "prompt"):
            values = {row[key] for row in prompts}
            self.assertEqual(len(values), 80)
            self.assertTrue(values.isdisjoint(row[key] for row in CASES))
        answers = [{"id": row["id"], "answer": row["expected"]} for row in reversed(cases)]
        answers[0]["truncated"] = True
        scored = invoke("--suite", "reasoning", "--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual((report["correct"], report["content"]["correct"], report["total"]), (79, 79, 80))
        self.assertEqual(report["missed_ids"], [answers[0]["id"]])
        self.assertEqual(invoke("--score", answers=answers).returncode, 2)

    def test_content_accepts_markdown_labels_and_rejects_ambiguous_endings(self):
        variants = {
            "arithmetic-01": "Work shown above.\n**Final answer:** 76",
            "arithmetic-02": "The answer is:\n\n**120.**",
            "arithmetic-03": r"**Answer:** $\boxed{12}$",
            "arithmetic-04": "Therefore, the answer is 48.",
            "arithmetic-05": "One possible answer is 15:30.",
            "logic-01": "Answer: Mei\nCorrection: Lena",
            "logic-02": "**Answer:** NO or YES",
            "logic-03": "I cannot tell.\n**NO**",
        }
        answers = [{"id": r["id"], "answer": variants.get(r["id"], r["expected"])} for r in CASES]
        scored = invoke("--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual(report["correct"], 24)
        self.assertEqual(report["content_only_ids"], sorted(variants)[:4])
        self.assertEqual(report["content"]["missed_ids"], sorted(variants)[4:])

    def test_content_recovers_final_values_without_searching_for_the_key(self):
        replies = {
            "reading-04": "Eli.",
            "reading-06": "I compared both routes.\nFinal answer: **Lake**.",
            "logic-02": "no",
            "logic-03": "NO or YES",
            "arithmetic-01": "I found 76 apples, so the answer is 68.",
            "arithmetic-02": "1200",
            "formatting-02": "2705",
        }
        answers = [{"id": row["id"], "answer": replies.get(row["id"], row["expected"]),
                    "truncated": row["id"] == "formatting-02"} for row in reversed(CASES)]
        scored = invoke("--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual(report["correct"], 25)
        self.assertEqual(report["content"]["correct"], 28)
        self.assertEqual(report["content"]["categories"]["reading"], {"correct": 8, "total": 8})
        self.assertEqual(report["content"]["missed_ids"],
                         ["arithmetic-01", "arithmetic-02", "formatting-02", "logic-03"])
        self.assertEqual(report["content_only_ids"], ["logic-02", "reading-04", "reading-06"])
        self.assertEqual(report["truncated_ids"], ["formatting-02"])
        self.assertNotIn("I compared", scored.stdout)

    def test_prompt_export_and_answer_scoring_are_separate(self):
        export = invoke("--prompts")
        self.assertEqual(export.returncode, 0, export.stderr)
        prompts = [json.loads(line) for line in export.stdout.splitlines()]
        self.assertEqual(prompts, [{"id": case["id"], "prompt": case["prompt"]} for case in CASES])
        self.assertEqual(len({case["id"] for case in prompts}), 32)
        answers = [{"id": row["id"], "answer": " " + row["expected"] + "\n"} for row in reversed(CASES)]
        answers[0]["answer"] = ""
        answers[-1]["answer"] += "extra words"
        scored = invoke("--score", answers=answers)
        self.assertEqual(scored.returncode, 0, scored.stderr)
        report = json.loads(scored.stdout)
        self.assertEqual((report["correct"], report["total"]), (30, 32))
        self.assertEqual(set(report["missed_ids"]), {CASES[0]["id"], CASES[-1]["id"]})
        self.assertEqual(report["categories"][CASES[0]["category"]], {"correct": 7, "total": 8})
        self.assertNotIn("extra words", scored.stdout)

    def test_bad_prediction_sets_do_not_produce_scores(self):
        answers = [{"id": row["id"], "answer": row["expected"]} for row in CASES]
        for invalid in ([], [answers[0]], [{"id": "unseen", "answer": "unknown"}],
                        [{"id": answers[-1]["id"], "answer": 1}], [dict(answers[-1], truncated="no")], [None]):
            with self.subTest(invalid=invalid):
                scored = invoke("--score", answers=answers[:-1] + invalid)
                self.assertEqual(scored.returncode, 2)
                self.assertIn("answer_quality.py: error:", scored.stderr)
                self.assertEqual(scored.stdout, "")
                self.assertNotIn("Traceback", scored.stderr)
