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
    def test_mixed_facts_are_stable_under_reordering_and_abstain_without_deciding_evidence(self):
        path = Path(__file__).resolve().parents[2] / "benchmarks/facts-holdout.jsonl"
        for case in map(json.loads, path.read_text().splitlines()):
            stem, options = case["prompt"][:-1].split("? Reply with one of ")
            parts = stem.split(". ")
            change = case["replacement"]
            for labels in itertools.permutations(options.split(", ")):
                with self.subTest(case=case["id"], labels=labels):
                    self.assertEqual(relation(stem, labels).proof, case["expected"])
                    modified = parts.copy()
                    modified[change["index"]] = change["fact"]
                    self.assertEqual(relation(". ".join(modified), labels).proof, change["expected"])
                    modified.pop(change["index"])
                    self.assertIsNone(relation(". ".join(modified), labels))
                    self.assertIsNone(relation(change["fact"] + ". " + stem, labels))

    def test_all_context_phrasings_preserve_the_same_ranking(self):
        path = Path(__file__).resolve().parents[2] / "benchmarks/context-holdout.jsonl"
        for case in map(json.loads, path.read_text().splitlines()):
            for prompt in [case["prompt"], *case["alternatives"]]:
                stem, options = prompt[:-1].split("? Reply with one of ")
                labels = tuple(options.split(", "))
                for order in (labels, labels[1:] + labels[:1]):
                    with self.subTest(case=case["id"], order=order):
                        self.assertEqual(relation(stem, order).proof, case["expected"])

    def test_removing_a_deciding_fact_withholds_the_proof_for_both_completions(self):
        path = Path(__file__).resolve().parents[2] / "benchmarks/context-holdout.jsonl"
        for case in map(json.loads, path.read_text().splitlines()):
            with self.subTest(case=case["id"]):
                stem, options = case["prompt"][:-1].split("? Reply with one of ")
                labels = tuple(options.split(", "))
                parts = stem.split(". ")
                change = case["replacement"]
                index = change["index"]
                self.assertIn(index, range(len(parts) - 1))
                self.assertNotEqual(case["expected"], change["expected"])
                self.assertEqual(relation(stem, labels).proof, case["expected"])
                parts[index] = change["fact"]
                self.assertEqual(relation(". ".join(parts), labels).proof, change["expected"])
                parts.pop(index)
                missing = ". ".join(parts)
                self.assertIsNone(solve(missing, labels))
                self.assertIsNone(relation(missing, labels))

    def test_price_for_a_person_agrees_on_both_sides_of_each_comparison(self):
        facts = ("The total on the bill for Mae was $1.15. Ben's bill was 98 cents. "
                 "The bill for Ari was more than the bill for Mae. ")
        query = "Which person had the second highest bill total"
        item = relation(facts + query)
        self.assertEqual(item.proof, "Mae")
        self.assertIn("Mae = 115 cents.", item.prompt)
        for change in ("the fee for Mae", "the bill for Jo", "the bill for Ari", "the bill for Mae yesterday"):
            self.assertIsNone(relation(facts.replace("than the bill for Mae", "than " + change) + query))
        for bad in (facts.replace("more", "not more"), facts.replace("more", "less"),
                    facts.replace("for Mae was", "for Ben was"), facts.replace("on the bill", "on the receipt")):
            self.assertIsNone(relation(bad + query))

    def test_relative_fees_need_enough_evidence_for_the_specific_rank(self):
        facts = "The fee for Ari was less than the fee for Ben. The fee for Ari was less than Mae's. "
        self.assertEqual(relation(facts + "Which person had the lowest fee").proof, "Ari")
        self.assertIsNone(relation(facts + "Which person had the highest fee"))
        self.assertIsNone(relation(facts + "Ben's fee was lower than the fee for Ari. Who had the lowest fee"))

    def test_explicit_totals_preserve_the_time_window_and_action(self):
        facts = ("By noon, Mae solved a total of 3 puzzles. Ben finished 1 puzzle by noon. "
                 "Ari completed a total of 8 puzzles by noon. ")
        query = "Which player solved the second most puzzles by noon"
        self.assertEqual(relation(facts + query).proof, "Mae")
        for value in ("attempted a total of 8 puzzles by noon", "completed a total of 8 riddles by noon",
                      "completed at least 8 puzzles by noon", "completed 8 puzzles before noon",
                      "completed a total of 3 puzzles by noon"):
            self.assertIsNone(relation(facts.replace("completed a total of 8 puzzles by noon", value) + query))

    def test_followed_by_rest_requires_both_intervals_and_the_named_activity(self):
        facts = ("Ben spent 1 minute hiking followed by 15 seconds of rest. Mae hiked for 50 seconds "
                 "then rested for 30 seconds. Ari spent 40 seconds hiking and 10 seconds resting. ")
        query = "Whose combined time for hiking and rest was longest"
        item = relation(facts + query)
        self.assertEqual(item.proof, "Mae")
        self.assertIn("Ben = 60 + 15", item.prompt)
        for bad in ("15 seconds of walking", "15 seconds without rest", "20 seconds of rest", "a short rest"):
            self.assertIsNone(relation(facts.replace("15 seconds of rest", bad) + query))
        self.assertIsNone(relation(facts + query.replace("hiking", "cycling")))
        self.assertIsNone(relation(facts + query.replace(" and rest", "")))

    def test_receipts_and_relative_prices_keep_the_object_and_requested_rank(self):
        facts = "Mae's bill came to 95 cents. Ben’s bill totaled $1.05. Ari's bill was higher than Ben's. "
        for labels in itertools.permutations(("Mae", "Ben", "Ari")):
            self.assertEqual(relation(facts + "Whose bill had the second highest total", labels).proof, "Ben")
            self.assertEqual(relation(facts + "Who had the lowest bill", labels).proof, "Mae")
        query = "Whose bill had the highest total"
        for bad in (facts.replace("Ari's bill", "Ari's fee"), facts.replace("than Ben's", "than Ben's fare"),
                    facts.replace("higher", "not higher"), facts.replace("$1.05", "95 cents"),
                    facts.replace("95 cents", "95 euros"), facts.replace("Ari's", "Jo's")):
            self.assertIsNone(relation(bad + query), bad)
        self.assertIsNone(relation(facts + "Whose receipt had the highest total"))

    def test_fare_direction_agrees_across_equivalent_wordings(self):
        a = "Mae's fare was cheaper than Ben's fare. Ari's fare was more expensive than Ben's. "
        b = "Ben’s fare was higher than Mae’s. Ben's fare was cheaper than Ari's. "
        for body in (a, b):
            self.assertEqual(relation(body + "Who had the highest fare").proof, "Ari")
            self.assertEqual(relation(body + "Whose fare was cheapest").proof, "Mae")
            self.assertIsNone(relation(body + "Ari's fare was cheaper than Mae's. Who had the lowest fare"))
        self.assertIsNone(relation(a.replace("than Ben's. ", "than Mae's. ") + "Who had the highest fare"))

    def test_time_windows_match_all_claims_and_the_question(self):
        facts = "Before noon, Ben solved 2 puzzles. Ari completed 9 puzzles before noon. Mae finished 1 puzzle before noon. "
        query = "Which player solved the most puzzles before noon"
        self.assertEqual(relation(facts + query).proof, "Ari")
        self.assertEqual(relation(facts + "Before noon, who finished the fewest puzzles").proof, "Mae")
        for bad in (facts.replace("before noon", "after noon", 1), facts.replace("Before noon, ", ""),
                    facts.replace("9 puzzles", "9 riddles"), facts.replace("solved", "attempted")):
            self.assertIsNone(relation(bad + query), bad)
        for suffix in ("", " by noon", " before lunch", " before noon except for guesses"):
            self.assertIsNone(relation(facts + "Who completed the most puzzles" + suffix))
        books = "Ben finished 2 books. Mae finished 1 book. Ari finished 4 books. "
        self.assertIsNone(relation(books + "Who solved the most books"))

    def test_elapsed_time_requires_the_same_activity_and_explicit_rest(self):
        facts = ("Mae walked for 40 seconds then rested for 1 minute. Ben walked for 1 minute and rested for "
                 "5 seconds. Ari walked for 45 seconds, then rested for 10 seconds. ")
        query = "Who took the longest time including rest"
        item = relation(facts + query)
        self.assertEqual(item.proof, "Mae")
        self.assertIn("Mae = 40 + 60", item.prompt)
        self.assertEqual(relation(facts + "Who had the second shortest total time, including rest").proof, "Ben")
        for bad in (facts.replace("Ben walked", "Ben swam"), facts.replace("rested", "worked", 1),
                    facts.replace("then rested for 1 minute", "without resting"), facts.replace("45", "55"),
                    facts.replace("1 minute.", "1 minute and ran another lap.")):
            self.assertIsNone(relation(bad + query), bad)
        self.assertIsNone(relation(facts + query.replace("including", "excluding")))

    def test_counts_require_the_same_action_and_unit_across_every_clue(self):
        facts = "Mae ran 1 lap. Ben ran 10 laps. Ari ran more laps than Ben. "
        for labels in itertools.permutations(("Mae", "Ben", "Ari")):
            self.assertEqual(relation(facts + "Who ran the most laps", labels).proof, "Ari")
            self.assertEqual(relation(facts + "Which person ran the second fewest laps", labels).proof, "Ben")
        for invalid in ("Ari walked more laps than Ben", "Ari ran fewer miles than Ben", "Ari ran 10 laps",
                        "Ari ran more laps than Mae", "Ari ran fewer laps than Jo", "Ari ran -2 laps"):
            self.assertIsNone(relation(f"Mae ran 1 lap. Ben ran 10 laps. {invalid}. Who ran the most laps"), invalid)

    def test_whole_unit_constraints_must_be_possible_even_when_the_order_is_unique(self):
        chain = "Ari read fewer pages than Ben. Ben read fewer pages than Mae. "
        query = "Who read the fewest pages"
        self.assertIsNone(relation(chain + "Mae read 1 page. " + query))
        self.assertEqual(relation(chain + "Mae read 2 pages. " + query).proof, "Ari")
        prices = "Mae paid $1.00. Ben paid $1.01. Ari paid more than Mae. Ari paid less than Ben. "
        self.assertIsNone(relation(prices + "Who paid the most"))
        self.assertEqual(relation(prices.replace("$1.01", "$1.02") + "Who paid the second most").proof, "Ari")

    def test_combined_times_preserve_terms_and_align_activities_by_name(self):
        facts = ("Ben spent 1 minute walking and 10 seconds waiting. Mae spent 9 seconds waiting "
                 "and 59 seconds walking. Ari spent 44000 milliseconds walking and 30 seconds waiting. ")
        item = relation(facts + "Who spent the least time walking and waiting combined")
        self.assertEqual(item.prompt.splitlines()[:-1], [
            "Time in seconds for walking + waiting", "Ben = 60 + 10", "Mae = 59 + 9", "Ari = 44 + 30",
        ])
        self.assertEqual(item.check("Ari"), ("Mae", "corrected"))
        second = relation(facts + "Who spent the second most total time waiting and walking")
        self.assertEqual(second.proof, "Ben")
        self.assertEqual(relation(facts + "Who spent the most time walking and waiting in total").proof, "Ari")

    def test_three_activities_keep_subsecond_differences(self):
        facts = ("Mae spent 1 minute reading, 0 seconds eating and 9 milliseconds waiting. "
                 "Ben spent 1 second waiting, 1 minute reading and 0 seconds eating. ")
        item = relation(facts + "Who spent the least total time waiting, eating and reading", ("Ben", "Mae"))
        self.assertEqual(item.proof, "Mae")
        self.assertIn("Mae = 9 + 0 + 60000", item.prompt)

    def test_total_time_does_not_guess_missing_or_unrelated_terms(self):
        facts = ("Mae spent 1 hour reading and 5 minutes drawing. Ben spent 50 minutes reading and "
                 "4 minutes drawing. Ari spent 30 minutes reading and 24 minutes drawing. ")
        query = "Who spent the most total time reading and drawing"
        self.assertIsNone(relation(facts + query))
        for invalid in ("30 minutes reading", "30 minutes reading and 20 minutes reading",
                        "30 minutes reading and 20 minutes painting", "30 minutes reading and 8 years drawing",
                        "30 minutes reading or 20 minutes drawing", "30 minutes reading and 2 minute drawing"):
            self.assertIsNone(relation(facts.replace("30 minutes reading and 24 minutes drawing", invalid) + query))
        valid = facts.replace("24 minutes", "21 minutes")
        self.assertIsNone(relation(valid + "Who spent the most total time reading and reading"))
        self.assertIsNone(relation(valid + "Who spent the least time drawing"))

    def test_exact_prices_and_relative_costs_must_agree(self):
        facts = "Mae paid $1.05. Ari paid 99 cents. Ben paid more than Mae. "
        self.assertEqual(relation(facts + "Who paid the least").proof, "Ari")
        self.assertEqual(relation(facts.replace("paid", "cost") + "Which item cost the most").proof, "Ben")
        self.assertIsNone(relation(facts + "Who spent the least"))
        for price in ("$0.99", "$1.005", "2 euros", "$01.99", "one dollar", "1 cents"):
            self.assertIsNone(relation(facts.replace("$1.05", price) + "Who paid the least"), price)
        partial = "Ari spent more than Ben. Mae spent less than Ari. "
        self.assertEqual(relation(partial + "Who spent the most").proof, "Ari")
        self.assertIsNone(relation(partial + "Who spent the least"))
        self.assertIsNone(relation(partial + "Ari spent less than Mae. Who spent the most"))

    def test_elapsed_time_uses_one_scale_and_keeps_facts_in_source_order(self):
        facts = "Mae took 1 minute. Ben took 55 seconds. Ari took 65000 milliseconds. "
        for labels in itertools.permutations(("Mae", "Ben", "Ari")):
            item = relation(facts + "Who was fastest", labels)
            self.assertEqual(item.check("Mae"), ("Ben", "corrected"))
            self.assertEqual(item.prompt.splitlines()[:-1], [
                "Mae = 60000 milliseconds.", "Ben = 55000 milliseconds.", "Ari = 65000 milliseconds.",
            ])
            self.assertEqual(relation(facts + "Who took the second longest time", labels).proof, "Mae")
        for invalid in ("60 seconds", "1 seconds", "1 hour later", "55 minutes each", "50 yards"):
            self.assertIsNone(relation(facts.replace("55 seconds", invalid) + "Who was fastest"))

    def test_measurements_constrain_only_the_measured_people(self):
        facts = "Ben is 175 centimeters tall. Mae is 2 meters tall. "
        self.assertEqual(relation(facts + "Ari is taller than Mae. Who is second tallest").proof, "Mae")
        self.assertEqual(relation(facts + "Ari is taller than Ben. Who is shortest").proof, "Ben")
        for clue in ("Ari is taller than Ben", "Ben is taller than Ari and Ari is taller than Mae",
                     "Ari is 10 years old", "Leo is taller than Ben", "Ben is 3 meters tall",
                     "Ari is not taller than Mae", "Ari is taller than Ben or Mae"):
            self.assertIsNone(relation(facts + clue + ". Who is tallest"), clue)
        self.assertEqual(relation("Ari weighed 2 kilograms. Mae weighed 950 grams. "
                                  "Ben was heavier than Ari. Who was lightest").proof, "Mae")

    def test_relative_clues_must_force_the_requested_rank(self):
        facts = "Ari is older than Ben and Ben is younger than Mae. "
        self.assertEqual(relation(facts + "Who is youngest").proof, "Ben")
        self.assertIsNone(relation(facts + "Who is the second oldest"))
        self.assertIsNone(relation(facts + "Ben is older than Ari. Who is youngest"))
        self.assertIsNone(relation(facts + "Who was youngest"))
        self.assertIsNone(relation(facts + "Who is fourth youngest"))

    def test_relative_holder_checks_stops_and_chain_boundaries(self):
        facts = "Ari gave a map to Ben. The next stop was Mae, followed by Jo. "
        labels = ("Mae", "Ben", "Ari", "Jo")
        self.assertEqual(relation(facts + "Who had the map just before Mae", labels).proof, "Ben")
        self.assertEqual(relation(facts + "Who held the map two steps after Ben", labels).proof, "Jo")
        for query in ("Who held the map just before Ari", "Who had the map one step after Jo",
                      "Who had the key just before Mae", "Who gave the map to Jo"):
            self.assertIsNone(relation(facts + query, labels))
        for broken in (facts.replace("by Jo", "by Ben"), facts.replace(", followed by Jo", "")):
            self.assertIsNone(relation(broken + "Who had the map just before Mae", labels))

    def test_eligibility_requires_matching_action_and_exclusions(self):
        intro = "The judge must choose one of Mae, Ben, Ari. "
        query = "Who can be chosen"
        for clauses in ("Mae and Ari withdrew.", "Ari is unavailable. Mae cannot be chosen."):
            self.assertEqual(relation(intro + clauses + " " + query).proof, "Ben")
        for bad in ("Mae withdrew.", "Mae and Ari is unavailable.", "Mae and Ari cannot be invited.",
                    "Ari and Leo withdrew.", "Mae and Ari withdrew. Ben is ineligible."):
            self.assertIsNone(relation(intro + bad + " " + query))
        self.assertIsNone(relation(intro + "Mae and Ari withdrew. Who can be nominated"))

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
            elapsed = dict(id="time", choices=["Maya", "Tess"], prompt="Maya took 1 minute. Tess took 55 seconds. "
                           "Who was fastest? Reply with one of Maya, Tess.")
            direct = run(*flags, extra=[counts, elapsed])
            self.assertEqual(direct.returncode, 0, direct.stderr)
            first, proof, time = map(json.loads, direct.stdout.splitlines())
            self.assertEqual(first, json.loads(result.stdout))
            self.assertEqual(proof, dict(id="scores", answer="Rex", model_answer="", verification="deduced",
                                         choice_relation="quantity", requests=0, input_tokens=0,
                                         output_tokens=0, limit=0, truncated=False))
            self.assertEqual(time, dict(proof, id="time", answer="Tess", choice_relation="measurement"))
            tied = dict(elapsed, prompt=elapsed["prompt"].replace("55", "60"))
            self.assertEqual(run(*flags, extra=[tied]).returncode, 2)
            audit = run(*flags, "--semantic-choices", extra=[counts, elapsed])
            self.assertEqual((audit.returncode, audit.stdout), (2, ""))
            self.assertIn("local MLX snapshot", audit.stderr)
