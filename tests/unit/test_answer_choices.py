"""Exercise the choice verifier's proof boundary and the offline CLI."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mlx_agent.answer_choices import semantic_choice, verified_choice
from mlx_agent.bounded_answers import Question


def solve(text, labels=("red", "white", "blue")):
    prompt = f"{text}? Reply with one of {', '.join(labels)}."
    return verified_choice(Question("q", prompt, choices=tuple(reversed(labels))))


def relation(text, labels=("Mae", "Ben", "Ari")):
    prompt = f"{text}? Reply with one of {', '.join(labels)}."
    return semantic_choice(Question("q", prompt, choices=labels))


class SemanticChoiceTests(unittest.TestCase):
    def test_source_facts_keep_their_order_when_options_and_rank_change(self):
        facts = "Mae earned 10 stars. Ben earned 2 stars. Ari earned 0 stars. "
        for labels in itertools.permutations(("Mae", "Ben", "Ari")):
            item = relation(facts + "Who earned the most stars", labels)
            self.assertEqual(item.prompt, "Stars per person\nMae = 10\nBen = 2\nAri = 0\n"
                             "Sort the people by count from largest to smallest. Who is first in the sorted list?")
            self.assertEqual(item.check("Ben"), ("Mae", "corrected"))
            self.assertEqual(item.check("Mae"), ("Mae", "matched"))
            second = relation(facts + "Who earned the second fewest stars", labels)
            self.assertEqual(second.proof, "Ben")
            self.assertEqual(item.prompt.splitlines()[:-1], second.prompt.splitlines()[:-1])
        for body in (facts.replace("10", "2"), facts.replace("10", "-1"),
                     facts.replace("2 stars", "2 coins"), facts.replace("Ben", "Mae"),
                     facts.replace("Ari earned", "Ari scored"), facts + "Now swap the scores. "):
            self.assertIsNone(relation(body + "Who earned the most stars"), body)

    def test_event_direction_requires_a_forced_rank_and_consistent_verb(self):
        events = "Mae finished later than Ari. Ben finished after Ari. "
        self.assertEqual(relation(events + "Who finished first").proof, "Ari")
        self.assertIsNone(relation(events + "Who finished second"))
        order = events + "Mae finished before Ben. "
        self.assertEqual(relation(order + "Who finished last").proof, "Ben")
        self.assertEqual(relation(order + "Who finished second").proof, "Mae")
        self.assertIsNone(relation(order + "Ben finished before Ari. Who finished last"))
        self.assertIsNone(relation(order + "Who arrived first"))

    def test_transfer_tracks_the_same_object_and_contiguous_senders(self):
        text = "Ari gave a book to Ben. Ben passed it to Mae. "
        self.assertEqual(relation(text + "Who passed the book to Mae").proof, "Ben")
        self.assertEqual(relation(text + "Who received the book from Ari").proof, "Ben")
        for prompt in (text + "Who received the key from Ben", text + "Who received the book from Mae",
                       text + "Who passed the book to Ben", text + "Who gave the book to Ari",
                       text.replace("Ben passed", "Ari passed") + "Who passed the book to Mae",
                       text.replace("to Mae", "to Ari") + "Who received the book from Ben"):
            self.assertIsNone(relation(prompt), prompt)

    def test_exclusions_require_the_entire_domain_and_exactly_one_candidate(self):
        intro = "Exactly one of Mae, Ben, Ari has the badge. "
        query = "Who has the badge"
        self.assertEqual(relation(intro + "Neither Ben nor Ari has it. " + query).proof, "Mae")
        self.assertEqual(relation(intro + "Ari has no badge. Mae does not have it. " + query).proof, "Ben")
        for line in ("Ben has no badge.", "Neither Ari nor Mae has the key.", "Neither Mia nor Mae has it.",
                     "Ari has no badge. Ari has no badge.", "Neither Ben nor Ari has it. Mae has no badge."):
            self.assertIsNone(relation(intro + line + " " + query), line)

    def test_no_rewrite_for_mismatched_labels_or_references_to_option_positions(self):
        body = "Mae arrived before Ari. Ben arrived after Ari. Who arrived first"
        self.assertIsNone(relation(body, ("Mae", "Ben", "Zoe")))
        self.assertIsNone(relation(body + " or is it the last option"))
        self.assertIsNone(semantic_choice(Question("q", body + "? Reply with one of Mae, Ben, Zoe.",
                                                  choices=("Mae", "Ben", "Ari"))))
        self.assertIsNone(semantic_choice(Question("q", body + "?", choices=("Mae", "Ben", "Ari"))))


class ChoiceTests(unittest.TestCase):
    def test_only_the_requested_position_must_be_forced(self):
        facts = "The blue tile is below the red tile. The white tile is under the red tile. "
        for labels in itertools.permutations(("red", "white", "blue")):
            self.assertEqual(solve(facts + "Which tile is third from the bottom", labels), "red")
            self.assertIsNone(solve(facts + "What is the lowest tile", labels))
        exclusion = "The blue tile is not second from the top. "
        self.assertEqual(solve(facts + exclusion + "What is the lowest tile"), "blue")
        conflict = "The white tile is not second from the bottom. "
        self.assertIsNone(solve(facts + exclusion + conflict + "What is the highest tile"))

    def test_reject_inconsistent_domains_and_unparsed_clues(self):
        facts = "The red tag is left of the blue tag. The white tag is right of the blue tag. "
        query = "Which tag is second from the right"
        self.assertEqual(solve(facts + query), "blue")
        for prefix in (facts + "The red tag is right of the white tag. ",
                       facts + "Now reverse them. ", facts.replace("right of", "above"),
                       facts.replace("white tag", "white tile"), facts.replace("blue", "black"),
                       facts.replace("white", "red"), facts.split(". ")[0] + ". "):
            self.assertIsNone(solve(prefix + query), prefix)
        self.assertIsNone(solve(facts + query.replace("second", "fourth")))
        prompt = facts + query + "? Reply with one of red, white, blue."
        for labels in (("red", "white"), ("red", "white", "green"), ("red", "white", "blue", "green")):
            self.assertIsNone(verified_choice(Question("q", prompt, labels)))
        self.assertIsNone(solve("The Red tag is left of the red tag. What is the leftmost tag", ("red", "Red")))

    def test_elimination_needs_a_complete_consistent_assignment(self):
        facts = "The red task is before the white task. The blue task is not first from the start. "
        self.assertEqual(solve(facts + "Which task is first from the start"), "red")
        self.assertIsNone(solve(facts + "Which task is first from the end"))
        # No event can come first, even though a local check could leave white last.
        conflict = "The red task is not first from the start. "
        self.assertIsNone(solve(facts + conflict + "Which task is first from the end"))

    def test_quantity_requires_matching_units_complete_counts_and_no_ties(self):
        query = "Which bag has the second fewest coins"
        facts = "The blue bag has 10 coins, the white bag has 2 and the red bag has 0. "
        self.assertEqual(solve(facts + query), "white")
        shared = "Three bags contain coins. " + facts.replace("10 coins", "10")
        self.assertEqual(solve(shared + "Which bag has the most coins"), "blue")
        for invalid in (facts.replace("2 ", "10 "), facts.replace("10 coins", "10"),
                        facts.replace("10 coins", "10 cards"), facts.replace("2 and", "2 pins and"),
                        facts.replace("0.", "-1."), facts.replace("red", "blue"),
                        facts.replace("2 and", "2. The black bag has 4 and"), shared.replace("Three", "Four")):
            self.assertIsNone(solve(invalid + query), invalid)

    def test_handoffs_never_wrap_or_skip_a_repeated_holder(self):
        route = "A key travels from white to red, then to blue. Who held the key "
        self.assertEqual(solve(route + "two steps before blue"), "white")
        self.assertEqual(solve(route + "immediately after white"), "red")
        self.assertIsNone(solve(route + "immediately before white"))
        self.assertIsNone(solve(route + "two steps after red"))
        self.assertIsNone(solve(route.replace("white to", "white to red, then to") + "immediately before red"))
        self.assertIsNone(solve(route.replace("the key", "the book") + "immediately before blue"))

    def test_cli_only_skips_weights_for_explicit_selective_proofs(self):
        script = Path(__file__).resolve().parents[2] / "scripts/generate_answers.py"
        text = "The red card is above the blue card. What is the highest card? Reply with one of red, blue."
        row = dict(id="order", prompt=text, choices=["blue", "red"])
        with tempfile.TemporaryDirectory() as empty:
            def run(*args, extra=()):
                return subprocess.run(
                    [sys.executable, "-I", str(script), "--model-path", empty, *args],
                    input="".join(json.dumps(q) + "\n" for q in [row, *extra]),
                    capture_output=True, text=True, timeout=10,
                )
            flags = ("--mode", "selective", "--verify-choices")
            result = run(*flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), dict(
                id="order", answer="red", model_answer="", verification="deduced",
                requests=0, input_tokens=0, output_tokens=0, limit=0, truncated=False,
            ))
            self.assertEqual(json.loads(run(*flags, "--plan").stdout),
                             dict(id="order", requests_max=0, input_tokens_max=0, limit=0))
            other = dict(row, id="unknown", prompt="Which color do you like?")
            for rejected in (run("--mode", "selective"), run(*flags, extra=[other])):
                self.assertEqual((rejected.returncode, rejected.stdout), (2, ""))
                self.assertIn("local MLX snapshot", rejected.stderr)
            self.assertIn("--verify-choices requires", run("--mode", "reasoned", "--verify-choices").stderr)
            self.assertIn("--semantic-choices requires", run("--mode", "fixed", "--semantic-choices").stderr)
            # Existing deductions retain their zero-request path with both switches.
            self.assertEqual(json.loads(run(*flags, "--semantic-choices").stdout), json.loads(result.stdout))
            counts = dict(id="scores", choices=["Mae", "Rex"], prompt="Mae scored 8 points. Rex scored 15 points. "
                          "Who scored the most points? Reply with one of Rex, Mae.")
            direct = run(*flags, extra=[counts])
            self.assertEqual(direct.returncode, 0, direct.stderr)
            first, proof = map(json.loads, direct.stdout.splitlines())
            self.assertEqual(first, json.loads(result.stdout))
            self.assertEqual(proof, dict(id="scores", answer="Rex", model_answer="", verification="deduced",
                                         choice_relation="quantity", requests=0, input_tokens=0,
                                         output_tokens=0, limit=0, truncated=False))
            audit = run(*flags, "--semantic-choices", extra=[counts])
            self.assertEqual((audit.returncode, audit.stdout), (2, ""))
            self.assertIn("local MLX snapshot", audit.stderr)
