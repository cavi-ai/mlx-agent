"""Short-answer grammar, budget limits and pre-runtime CLI validation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mlx_agent.bounded_answers import AnswerConstraint, Question, needs_review, prepare, read_questions


class Characters:
    eos_token_id = 0
    eos_token_ids = {0}
    all_special_ids = [0, 1]
    has_thinking = False

    def encode(self, text, *, add_special_tokens):
        return list(map(ord, text))

    def decode(self, tokens):
        return "".join(map(chr, tokens))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if not tokenize or not add_generation_prompt or enable_thinking:
            raise ValueError("Expected a non-thinking generation prompt.")
        return self.encode("\n".join(m["content"] for m in messages), add_special_tokens=False)


class AnswerTests(unittest.TestCase):
    def test_selective_plan_counts_repeated_context_and_reserves_each_verdict(self):
        q = Question("one", "Pick one", choices=("blue", "red"))
        plan = prepare(q, Characters(), "selective", 256)
        self.assertEqual((plan.draft_limit, plan.final_limit, plan.limit), (80, 5, 90))
        self.assertEqual(plan.summary()["requests_max"], 3)
        inputs = 3 * len(plan.prompt) + 160 + len(plan.suffix) + len(plan.review_suffix)
        self.assertEqual(plan.summary()["input_tokens_max"], inputs)
        longest = len(plan.prompt) + 80 + max(len(plan.suffix), len(plan.review_suffix)) + 5
        plan.check_context(longest)
        with self.assertRaisesRegex(ValueError, "context"):
            plan.check_context(longest - 1)
        for ceiling in range(6, 129):
            plan = prepare(q, Characters(), "selective", ceiling)
            calls = plan.summary()["requests_max"]
            self.assertEqual(calls, 2 if ceiling < 26 else 3)
            self.assertEqual(plan.limit, plan.draft_limit + (calls - 1) * plan.final_limit)
            self.assertLessEqual(plan.limit, ceiling)
            self.assertGreater(plan.draft_limit, 0)

    def test_review_checks_both_weak_predictions_and_unfinished_drafts(self):
        self.assertFalse(needs_review(.8, False))
        self.assertTrue(needs_review(.799, False))
        self.assertTrue(needs_review(1.0, True))

    def test_only_selective_verified_arithmetic_can_skip_weights(self):
        script = Path(__file__).resolve().parents[2] / "scripts/generate_answers.py"
        with tempfile.TemporaryDirectory() as empty:
            def run(*options, extra=()):
                rows = [dict(id="zero", prompt="14 - 14", max_digits=1), *extra]
                return subprocess.run(
                    [sys.executable, "-I", str(script), "--model-path", empty, *options],
                    input="".join(json.dumps(row) + "\n" for row in rows),
                    text=True, capture_output=True, timeout=10,
                )
            flags = ("--mode", "selective", "--verify-arithmetic")
            plan = run(*flags, "--plan")
            self.assertEqual(json.loads(plan.stdout),
                             {"id": "zero", "limit": 0, "input_tokens_max": 0, "requests_max": 0})
            result = run(*flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(result.stdout)
            self.assertEqual((row["answer"], row["model_answer"], row["verification"]), ("0", "", "calculated"))
            self.assertEqual((row["input_tokens"], row["output_tokens"], row["requests"]), (0, 0, 0))
            stock = dict(id="count", prompt="A bin holds 12 tokens. Each round 3 tokens are removed "
                         "and 1 is added. How many tokens remain after 2 rounds?", max_digits=2)
            tracked = run(*flags, "--verify-counts", extra=[stock])
            self.assertEqual(tracked.returncode, 0, tracked.stderr)
            zero, count = map(json.loads, tracked.stdout.splitlines())
            self.assertEqual(zero, row)
            self.assertEqual((count["answer"], count["model_answer"], count["verification"],
                              count["state_steps"], count["requests"]), ("8", "", "counted", 2, 0))
            for invalid in (run("--mode", "selective"), run("--mode", "reasoned", "--verify-arithmetic"),
                            run(*flags, extra=[stock]),
                            run(*flags, extra=[dict(id="fraction", prompt="5 / 3", max_digits=1)])):
                self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
                self.assertIn("local MLX snapshot", invalid.stderr)

    def test_reasoned_plan_budgets_both_calls_and_reserves_the_longest_answer(self):
        for q, limit, final in [
            (Question("a", "Pick", choices=("yes", "maybe")), 128, 6),
            (Question("b", "Count", max_digits=3), 256, 4),
        ]:
            with self.assertRaisesRegex(ValueError, "draft"):
                prepare(q, Characters(), "reasoned", final)
            for cap in (final + 1, 64, 512):
                plan = prepare(q, Characters(), "reasoned", cap)
                self.assertEqual(plan.limit, min(limit, cap))
                self.assertEqual(plan.draft_limit, plan.limit - final)
                longest = len(plan.prompt) + plan.draft_limit + len(plan.suffix)
                self.assertEqual(plan.summary()["input_tokens_max"], len(plan.prompt) + longest)
                self.assertEqual(plan.summary()["requests"], 2)
                plan.check_context(longest + final)
                with self.assertRaisesRegex(ValueError, "context"):
                    plan.check_context(longest + final - 1)

    def test_modes_respect_caller_ceiling_and_require_formats(self):
        choice = Question("one", "Pick", choices=("left", "right"))
        numeric = Question("two", "Count", max_digits=3)
        for q, target in [(choice, 128), (numeric, 256)]:
            self.assertEqual(q.budget("fixed", 500), 500)
            self.assertEqual(q.budget("adaptive", 500), target)
            self.assertEqual(q.budget("adaptive", 17), 17)
            with self.assertRaisesRegex(ValueError, "stop token"):
                prepare(q, Characters(), "constrained", 3)
        for mode in ("adaptive", "constrained", "reasoned", "selective"):
            with self.assertRaisesRegex(ValueError, "choices"):
                Question("three", "Explain").budget(mode, 128)

    def test_optional_stop_only_after_complete_choice(self):
        q = Question("one", "Pick", choices=("red", "reddish", "blue"))
        grammar = AnswerConstraint(q, Characters())
        self.assertEqual(grammar.limit, 8)

        def allowed(prefix):
            return set(grammar.allowed(tuple(map(ord, prefix))))

        self.assertEqual(allowed(""), {ord("r"), ord("b")})
        self.assertEqual(allowed("re"), {ord("d")})
        self.assertEqual(allowed("red"), {0, ord("d")})
        self.assertEqual(allowed("reddish"), {0})
        with self.assertRaises(ValueError):
            allowed("redblue")
        with self.assertRaisesRegex(ValueError, "special"):
            AnswerConstraint(Question("one", "Pick", choices=("a", "\x01")), Characters())

    def test_integer_paths_forbid_leading_zero_and_overflow(self):
        q = Question("one", "Count", max_digits=2)
        grammar = AnswerConstraint(q, Characters())
        self.assertEqual(grammar.limit, 3)
        self.assertEqual(set(grammar.allowed(())), set(map(ord, "0123456789")))
        self.assertEqual(grammar.allowed((ord("0"),)), (0,))
        self.assertIn(0, grammar.allowed((ord("3"),)))
        self.assertEqual(grammar.allowed((ord("3"), ord("1"))), (0,))
        for invalid in ("", "00", "-1", "３", " 1", "123"):
            self.assertFalse(q.accepts(invalid))
        for valid in ("0", "3", "99"):
            self.assertTrue(q.accepts(valid))

    def test_invalid_formats_and_duplicate_ids_are_rejected(self):
        row = dict(id="one", prompt="Pick")
        for fields in (dict(choices=["a", "a"]), dict(choices=["a", "b"], max_digits=1),
                       dict(choices=[None, "b"]), dict(choices=[" a", "b"]), dict(max_digits=True),
                       dict(max_digits=0), dict(max_digits=13), dict(answer="a")):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                read_questions([json.dumps({**row, **fields})])
        with self.assertRaisesRegex(ValueError, "unique"):
            read_questions([json.dumps(row)] * 2)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            read_questions(['{"id":"a","prompt":"Pick","max_digits":1,"max_digits":2}'])

    def test_cli_rejects_entire_bad_batch_before_attempting_model_access(self):
        script = Path(__file__).resolve().parents[2] / "scripts/generate_answers.py"
        row = dict(id="one", prompt="Pick", choices=["a", "b"])
        with tempfile.TemporaryDirectory() as empty:
            for extra, options, error in [
                ([dict(row, id="two", expected="a")], [], "Unexpected fields"),
                ([dict(id="two", prompt="Explain")], ["--mode", "adaptive"], "choices"),
                ([], ["--max-tokens", "0"], "ceiling"),
                ([], ["--verify-arithmetic", "--mode", "adaptive"], "requires --mode"),
                ([], ["--plan"], "local MLX snapshot"),
            ]:
                result = subprocess.run(
                    [sys.executable, "-I", str(script), "--model-path", empty, *options],
                    input="".join(json.dumps(item) + "\n" for item in [row, *extra]),
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual((result.returncode, result.stdout), (2, ""))
                self.assertIn(error, result.stderr)
