"""Running counts must respect order, units and per-request bounds."""
import unittest

from mlx_agent.answer_state import running_balances
from mlx_agent.bounded_answers import Question


class AnswerStateTests(unittest.TestCase):
    def test_hint_includes_the_initial_count_and_each_completed_cycle(self):
        q = Question("x", "A bin holds 12 tokens. Each round 3 tokens are removed and 1 is added. "
                     "How many tokens remain after 2 rounds?", max_digits=2)
        self.assertEqual(running_balances(q), (12, 10, 8))

    def test_balances_follow_the_given_action_order(self):
        prompt = ("A group has 2 people. Each hour 8 people join and 9 leave. "
                  "How many people remain after 2 hours?")
        self.assertEqual(running_balances(Question("a", prompt, max_digits=2)), (2, 1, 0))
        reversed_order = prompt.replace("8 people join and 9 leave", "9 people leave and 8 join")
        self.assertFalse(running_balances(Question("a", reversed_order, max_digits=2)))
        self.assertFalse(running_balances(Question("a", prompt, choices=("0", "1"))))

    def test_overdraw_midway_through_a_round_is_rejected_even_if_the_total_recovers(self):
        prompt = ("A container holds 80 beads. Every turn 15 beads are withdrawn and 5 are deposited. "
                  "How many beads are left after 8 turns?")
        self.assertFalse(running_balances(Question("x", prompt, max_digits=2)))
        valid = prompt.replace("80 beads", "85 beads")
        self.assertEqual(running_balances(Question("x", valid, max_digits=2)), tuple(range(85, 0, -10)))

    def test_ambiguous_or_out_of_bounds_stories_have_no_hint(self):
        prompt = ("A bus starts with 5 riders. At every stop 2 riders exit and 4 enter. "
                  "How many riders are aboard after 3 stops?")
        self.assertEqual(running_balances(Question("a", prompt, max_digits=2)), (5, 7, 9, 11))
        self.assertFalse(running_balances(Question("a", prompt, max_digits=1)))
        for old, new in [("riders exit", "drivers exit"), ("4 enter", "4 drivers enter"),
                         ("after 3 stops", "after 3 days"), ("every", "the first"), ("3 stops", "33 stops"),
                         ("5 riders", "05 riders"), ("exit", "might exit"), ("?", "? Add another rider.")]:
            with self.subTest(new=new):
                self.assertFalse(running_balances(Question("a", prompt.replace(old, new), max_digits=4)))
