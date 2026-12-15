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
                        [{"id": answers[-1]["id"], "answer": 1}], [None]):
            with self.subTest(invalid=invalid):
                scored = invoke("--score", answers=answers[:-1] + invalid)
                self.assertEqual(scored.returncode, 2)
                self.assertIn("answer_quality.py: error:", scored.stderr)
                self.assertEqual(scored.stdout, "")
                self.assertNotIn("Traceback", scored.stderr)
