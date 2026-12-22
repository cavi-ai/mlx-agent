import math
import unittest

from mlx_agent import inference_defaults as defaults


class InferenceDefaultsTests(unittest.TestCase):
    def test_plan_and_gateway_share_the_same_allowed_fields(self):
        from argparse import ArgumentParser
        from mlx_agent.cli import _add_serve_launch_arguments
        parser = ArgumentParser()
        _add_serve_launch_arguments(parser, max_tokens_default=128)
        parsed = vars(parser.parse_args(['--runtime', 'mlx_lm', '--default-seed', '0', '--default-top-p', '0.5']))
        self.assertTrue(set(defaults.PLAN_FIELDS) <= parsed.keys())
        selected = defaults.from_plan(defaults.plan_options(parsed))
        self.assertEqual(selected, {'seed': 0, 'top_p': 0.5})
        self.assertEqual(defaults.from_config(selected), selected)
        for invalid in ([], {'unknown': 1}, {'seed': True}, {'temperature': -1}):
            with self.assertRaises(ValueError):
                defaults.from_config(invalid)

    def test_defaults_fill_missing_fields_without_mutating_input(self):
        body = {'messages': [{'role': 'user', 'content': 'Hello'}], 'temperature': 0}
        configured = defaults.validate('Be concise.', 0.7, 0.9)
        result = defaults.apply(body, configured)
        self.assertEqual(result['messages'][0], {'role': 'system', 'content': 'Be concise.'})
        self.assertEqual(result['temperature'], 0)
        self.assertEqual(result['top_p'], 0.9)
        self.assertEqual(body, {'messages': [{'role': 'user', 'content': 'Hello'}], 'temperature': 0})

    def test_explicit_system_or_developer_prompt_has_precedence(self):
        for role in ('system', 'developer'):
            body = {'messages': [{'role': role, 'content': 'Client policy'}]}
            self.assertEqual(defaults.apply(body, defaults.validate('Server policy')), body)
        self.assertEqual(defaults.apply({'prompt': 'Legacy completion'}, defaults.validate('Chat only')), {'prompt': 'Legacy completion'})

    def test_invalid_or_unbounded_settings_are_refused(self):
        for value in ('x' * 8193, 'x\x00', '\ud800', 3):
            with self.assertRaises(ValueError): defaults.validate(system_prompt=value)
        for value in (True, -1, 2.1, math.inf, math.nan, '0.5'):
            with self.assertRaises(ValueError): defaults.validate(temperature=value)
        with self.assertRaises(ValueError): defaults.validate(top_p=1.1)
        self.assertEqual(defaults.validate('', 0, 0), {'temperature': 0.0, 'top_p': 0.0})

    def test_status_summary_contains_no_prompt_content(self):
        result = defaults.summary(defaults.validate('Private instructions', 0.4))
        self.assertNotIn('system_prompt', result)
        self.assertEqual(len(result['system_prompt_sha256']), 64)
        self.assertEqual(result['temperature'], 0.4)

    def test_extended_sampling_defaults_validate_and_apply(self):
        configured = defaults.validate(
            'Be concise.', 0.7, 0.95,
            top_k=40, min_p=0.05, repetition_penalty=1.1,
            presence_penalty=0.2, frequency_penalty=-0.1, seed=42,
        )
        self.assertEqual(configured['top_k'], 40)
        self.assertEqual(configured['min_p'], 0.05)
        self.assertEqual(configured['repetition_penalty'], 1.1)
        self.assertEqual(configured['presence_penalty'], 0.2)
        self.assertEqual(configured['frequency_penalty'], -0.1)
        self.assertEqual(configured['seed'], 42)
        applied = defaults.apply({'messages': [{'role': 'user', 'content': 'Hi'}], 'top_k': 10}, configured)
        self.assertEqual(applied['top_k'], 10)
        self.assertEqual(applied['min_p'], 0.05)
        self.assertEqual(applied['repetition_penalty'], 1.1)
        self.assertEqual(applied['seed'], 42)
        for kwargs in (
            {'top_k': -1}, {'top_k': 201}, {'top_k': True},
            {'min_p': -0.1}, {'min_p': 1.1},
            {'repetition_penalty': 0.9}, {'repetition_penalty': 2.1},
            {'presence_penalty': -2.1}, {'frequency_penalty': 2.1},
            {'seed': -1}, {'seed': True},
        ):
            with self.assertRaises(ValueError):
                defaults.validate(**kwargs)
