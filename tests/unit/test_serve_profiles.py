import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mlx_agent import serve_profiles as profiles


class ServeProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = dict(memory_budget_gb=24, min_headroom_gb=24, strata_context_tokens=16384,
                             strata_decoding="lookup", idle_timeout=300, unload_under_pressure=True,
                             keep_loaded=False)

    def test_common_profile_has_no_strata_requirement(self):
        settings = dict(min_headroom_gb=24, idle_timeout=600, keep_loaded=False,
                        unload_under_pressure=True, execution_wait_seconds=2)
        profiles.save_profile('working', settings, self.root)
        self.assertEqual(profiles.load_profile('working', self.root), settings)

    def test_cli_saves_task_budget_without_adding_strata_settings(self):
        import io
        from contextlib import redirect_stdout
        from mlx_agent.cli import main
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(['serve', 'profile', 'save', 'tasks', '--receipts-dir', str(self.root),
                         '--min-headroom-gb', '2', '--memory-budget-gb', '12', '--json'])
        self.assertEqual(code, 0, output.getvalue())
        settings = profiles.load_profile('tasks', self.root)
        self.assertEqual(settings['memory_budget_gb'], 12)
        self.assertNotIn('strata_context_tokens', settings)
        self.assertNotIn('strata_decoding', settings)

    def test_splash_profile_cli_roundtrip_and_validation(self):
        import io
        from contextlib import redirect_stdout
        from mlx_agent.cli import main
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(['serve', 'profile', 'save', 'splash', '--receipts-dir', str(self.root),
                         '--min-headroom-gb', '8', '--splash-max-memory-gb', '54',
                         '--splash-max-context', '32768', '--json'])
        self.assertEqual(code, 0, output.getvalue())
        settings = profiles.load_profile('splash', self.root)
        self.assertEqual(settings['splash_max_memory_gb'], 54)
        self.assertEqual(settings['splash_max_context_tokens'], 32768)
        for delta in ({'splash_max_memory_gb': 0.5}, {'splash_max_memory_gb': True}, {'splash_max_memory_gb': None},
                      {'splash_max_context_tokens': 511}, {'splash_max_context_tokens': 1_010_001},
                      {'memory_budget_gb': 24}, {'strata_context_tokens': 16384}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                profiles.save_profile('invalid', dict(settings, **delta), self.root)

    def test_splash_tiering_profile_roundtrip_and_validation(self):
        settings = dict(
            min_headroom_gb=8, idle_timeout=300, keep_loaded=False, unload_under_pressure=True,
            splash_expert_memory_gb="off", splash_ple_memory_gb=2.0,
            splash_sparse_kv_memory_gb=1.2, splash_weights="auto",
        )
        profiles.save_profile("splash-tiering", settings, self.root)
        self.assertEqual(profiles.load_profile("splash-tiering", self.root), settings)
        for delta in (
            {"splash_expert_memory_gb": True},
            {"splash_expert_memory_gb": 0},
            {"splash_ple_memory_gb": "auto"},
            {"splash_sparse_kv_memory_gb": "off"},
            {"splash_sparse_kv_memory_gb": float("nan")},
            {"splash_weights": "q8_0"},
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                profiles.save_profile("bad-tiering", dict(settings, **delta), self.root)

    def test_ssd_moe_profile_cli_roundtrip_and_validation(self):
        import io
        from contextlib import redirect_stdout
        from mlx_agent.cli import main
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(['serve', 'profile', 'save', 'moe-tiered', '--receipts-dir', str(self.root),
                         '--min-headroom-gb', '8', '--ssd-moe-expert-memory-gb', '12.5', '--json'])
        self.assertEqual(code, 0, output.getvalue())
        settings = profiles.load_profile('moe-tiered', self.root)
        self.assertEqual(settings['ssd_moe_expert_memory_gb'], 12.5)
        for boundary in ('0.1', '4096'):
            output = io.StringIO()
            with redirect_stdout(output):
                code = main(['serve', 'profile', 'save', 'moe-tiered', '--receipts-dir', str(self.root),
                             '--min-headroom-gb', '8', '--ssd-moe-expert-memory-gb', boundary,
                             '--replace', '--json'])
            self.assertEqual(code, 0, output.getvalue())
            self.assertEqual(profiles.load_profile('moe-tiered', self.root)['ssd_moe_expert_memory_gb'], float(boundary))
        for delta in (
            {'ssd_moe_expert_memory_gb': True},
            {'ssd_moe_expert_memory_gb': False},
            {'ssd_moe_expert_memory_gb': None},
            {'ssd_moe_expert_memory_gb': '12'},
            {'ssd_moe_expert_memory_gb': float('nan')},
            {'ssd_moe_expert_memory_gb': float('inf')},
            {'ssd_moe_expert_memory_gb': float('-inf')},
            {'ssd_moe_expert_memory_gb': 0},
            {'ssd_moe_expert_memory_gb': -1},
            {'ssd_moe_expert_memory_gb': 0.05},
            {'ssd_moe_expert_memory_gb': 4096.1},
            {'splash_max_memory_gb': 54},
            {'splash_weights': 'auto'},
            {'strata_context_tokens': 16384, 'strata_decoding': 'plain', 'memory_budget_gb': 24},
            {'strata_decoding': 'plain'},
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                profiles.save_profile('invalid-moe', dict(settings, **delta), self.root)
        for bad_args in (
            ['--ssd-moe-expert-memory-gb', '0'],
            ['--ssd-moe-expert-memory-gb', '5000'],
            ['--ssd-moe-expert-memory-gb', '12', '--splash-max-memory-gb', '54'],
            ['--ssd-moe-expert-memory-gb', '12', '--strata-decoding', 'plain', '--memory-budget-gb', '24'],
        ):
            output = io.StringIO()
            with self.subTest(bad_args=bad_args), redirect_stdout(output):
                code = main(['serve', 'profile', 'save', 'bad-cli-moe', '--receipts-dir', str(self.root),
                             '--min-headroom-gb', '8', *bad_args, '--json'])
            self.assertNotEqual(code, 0, output.getvalue())
        self.assertNotIn('bad-cli-moe', profiles.list_profiles(self.root))

    def test_oversized_ssd_moe_profile_budget_returns_structured_error(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from mlx_agent.cli import main

        settings = dict(min_headroom_gb=8, idle_timeout=300, keep_loaded=False,
                        unload_under_pressure=True, ssd_moe_expert_memory_gb=12.5)
        profiles.save_profile("moe", settings, self.root)
        profile_path = next(self.root.rglob("moe.json"))
        profile_path.write_text(json.dumps(dict(settings, ssd_moe_expert_memory_gb=10**400)))

        output = StringIO()
        with redirect_stdout(output):
            code = main(["serve", "profile", "show", "moe", "--receipts-dir", str(self.root), "--json"])
        self.assertEqual(code, 2)
        result = json.loads(output.getvalue())
        self.assertEqual(result["error"]["code"], "serve_failed")
        self.assertIn("between 0.1 and 4096 GB", result["error"]["message"])

    def test_ssd_moe_profile_flows_through_serve_start_with_override_and_runtime_gate(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from mlx_agent.cli import main
        profiles.save_profile(
            'moe-start',
            dict(min_headroom_gb=8, idle_timeout=300, keep_loaded=False,
                 unload_under_pressure=True, ssd_moe_expert_memory_gb=12.5),
            self.root,
        )
        model = self.root / 'moe-model'
        model.mkdir()
        captured = []
        def fake_plan_start(*args, **kwargs):
            captured.append(kwargs['policy']['ssd_moe_expert_memory_gb'])
            return {'repo': None, 'path': str(model), 'port': 8080, 'argv': ['mlx_lm.server'],
                    'readiness': 'http://127.0.0.1:8080/v1/models', 'preview_hash': 'd' * 64, 'jit': True}
        with patch('mlx_agent.serve.resolve_serve_runtime', return_value=('mlx_lm', '/usr/bin/mlx_lm')), \
             patch('mlx_agent.serve.plan_start', side_effect=fake_plan_start):
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(['serve', 'start', '--path', str(model), '--runtime', 'mlx_lm', '--jit',
                             '--profile', 'moe-start', '--receipts-dir', str(self.root), '--json'])
            self.assertEqual(code, 2, out.getvalue())
            self.assertEqual(json.loads(out.getvalue())['status'], 'ok')
            out2 = io.StringIO()
            with redirect_stdout(out2):
                code2 = main(['serve', 'start', '--path', str(model), '--runtime', 'mlx_lm', '--jit',
                              '--profile', 'moe-start', '--ssd-moe-expert-memory-gb', '24',
                              '--receipts-dir', str(self.root), '--json'])
            self.assertEqual(code2, 2, out2.getvalue())
            self.assertEqual(json.loads(out2.getvalue())['status'], 'ok')
        self.assertEqual(captured, [12.5, 24.0])
        with patch('mlx_agent.serve.resolve_serve_runtime', return_value=('splash', '/usr/bin/splash')):
            out3 = io.StringIO()
            with redirect_stdout(out3):
                code3 = main(['serve', 'start', '--path', str(model), '--runtime', 'splash', '--jit',
                              '--profile', 'moe-start', '--receipts-dir', str(self.root), '--json'])
        self.assertEqual(code3, 2)
        payload = json.loads(out3.getvalue())
        self.assertEqual(payload['status'], 'error')
        self.assertEqual(payload['error']['code'], 'invalid_arguments')

    def test_task_budget_profile_needs_no_strata_context_or_decoding(self):
        settings = dict(min_headroom_gb=2, idle_timeout=0, keep_loaded=False,
                        unload_under_pressure=False, memory_budget_gb=12)
        profiles.save_profile('tasks', settings, self.root)
        self.assertEqual(profiles.load_profile('tasks', self.root), settings)

    def test_round_trip_replace_delete_and_private_storage(self):
        profiles.save_profile("shared", self.settings, self.root)
        self.assertEqual(profiles.load_profile("shared", self.root), self.settings)
        self.assertEqual(profiles.list_profiles(self.root), {"shared": self.settings})
        with self.assertRaises(ValueError):
            profiles.save_profile("shared", self.settings, self.root)
        changed = dict(self.settings, memory_budget_gb=20)
        profiles.save_profile("shared", changed, self.root, replace=True)
        self.assertEqual(profiles.load_profile("shared", self.root), changed)
        files = list(self.root.rglob("shared.json"))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].stat().st_mode & 0o777, 0o600)
        profiles.delete_profile("shared", self.root)
        self.assertEqual(profiles.list_profiles(self.root), {})
        with self.assertRaises(ValueError):
            profiles.load_profile("shared", self.root)

    def test_rejects_unsafe_names_fields_and_values_without_writing(self):
        for name in ("../escape", "", "UPPER", "/tmp/x", "a" * 65):
            with self.subTest(name=name), self.assertRaises(ValueError):
                profiles.save_profile(name, self.settings, self.root)
        for delta in ({"exe": "evil"}, {"memory_budget_gb": float("nan")},
                      {"min_headroom_gb": True}, {"strata_context_tokens": 12},
                      {"strata_decoding": "auto"}, {"keep_loaded": True}, {"idle_timeout": -1}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                profiles.save_profile("bad", dict(self.settings, **delta), self.root)
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_refuses_symlinked_store_and_modified_profile(self):
        profiles.save_profile("shared", self.settings, self.root)
        file = next(self.root.rglob("shared.json"))
        original = file.read_bytes()
        file.write_text(json.dumps(dict(self.settings, exe="evil")))
        with self.assertRaises(ValueError):
            profiles.load_profile("shared", self.root)
        file.write_bytes(original)
        external = self.root / "outside.json"
        external.write_bytes(original)
        file.unlink()
        file.symlink_to(external)
        for operation in (lambda: profiles.load_profile("shared", self.root),
                          lambda: profiles.save_profile("shared", self.settings, self.root, replace=True),
                          lambda: profiles.delete_profile("shared", self.root)):
            with self.assertRaises(ValueError):
                operation()
        self.assertEqual(external.read_bytes(), original)

    def test_missing_store_listing_has_no_side_effect(self):
        self.assertEqual(profiles.list_profiles(self.root), {})
        self.assertEqual(list(self.root.iterdir()), [])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO required")
    def test_replace_refuses_a_nonregular_target_without_removing_it(self):
        import stat
        profiles.save_profile("shared", self.settings, self.root)
        path = next(self.root.rglob("shared.json"))
        path.unlink()
        os.mkfifo(path, 0o600)
        before = path.lstat().st_ino
        with self.assertRaises(ValueError):
            profiles.save_profile("shared", self.settings, self.root, replace=True)
        self.assertTrue(stat.S_ISFIFO(path.lstat().st_mode))
        self.assertEqual(path.lstat().st_ino, before)
