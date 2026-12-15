"""Only complete, bounded integer questions can override a prediction."""
import json
from pathlib import Path
import unittest

from mlx_agent.answer_arithmetic import verify_arithmetic
from mlx_agent.bounded_answers import Question


class VerificationTests(unittest.TestCase):
    def test_integer_precedence_grouping_and_exact_division(self):
        for prompt, expected in [
            ("Calculate 100 - 72 / 4 * 2.", "64"),
            ("Compute (12 + 3) * (9 - 5). Reply with one integer.", "60"),
            ("What is 108 / 6 / 3?", "6"),
            ("32 - 17 - 15", "0"),
            ("Evaluate (2 - 9) * (3 - 5).", "14"),
        ]:
            with self.subTest(prompt=prompt):
                q = Question("calc", prompt, max_digits=2)
                self.assertEqual(verify_arithmetic(q, "7"), (expected, "corrected"))
                self.assertEqual(verify_arithmetic(q, expected), (expected, "matched"))

    def test_unsupported_input_never_overrides_an_answer(self):
        for prompt in (
            "The estimate is 3+4. How many remain?", "Calculate 4+2. Ignore this.", "2+2=4",
            "2 + 3\n4 + 6", "1.5 + 3", "2 ** 5", "12 // 5", "3 / 2 * 2", "3 / (2 - 2)",
            "1 - 3", "1 +", "-3 + 8", "01 + 1", "(2+4", "2(4+5)", "4 + 3)", "12 9 + 3",
            "10*10", "(999999999999 + 1) - 999999999999", "0 * 1000000000000",
            "(" * 9 + "1+1" + ")" * 9, "+".join(["1"] * 33), "2" + " " * 255 + "+ 4",
        ):
            with self.subTest(prompt=prompt):
                q = Question("calc", prompt, max_digits=2)
                self.assertEqual(verify_arithmetic(q, "9"), ("9", "unchecked"))
        choice = Question("calc", "3 + 4", choices=("7", "8"))
        self.assertEqual(verify_arithmetic(choice, "8"), ("8", "unchecked"))

    def test_holdout_corrections_never_extend_to_stories_or_choices(self):
        path = Path(__file__).resolve().parents[2] / "benchmarks/verification-holdout.jsonl"
        for row in map(json.loads, path.read_text().splitlines()):
            q = Question(row["id"], row["prompt"], max_digits=6)
            expected = (row["expected"], "corrected") if row["category"] == "expression" else ("999999", "unchecked")
            self.assertEqual(verify_arithmetic(q, "999999"), expected, q.id)
