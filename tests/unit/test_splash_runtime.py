import io
import json
import os
import signal
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator, FormatChecker

from mlx_agent import cli
from mlx_agent.serve import (ServeError, load_recipes, plan_start, resolve_serve_runtime, start_serve,
                             status_serve, stop_serve)
from mlx_agent.splash_runtime import SplashError, read_target
from .test_gguf import write_gguf


class ReportedContextTests(unittest.TestCase):
    def test_context_requires_consistent_bounded_integers(self):
        from mlx_agent.splash_runtime import reported_context_tokens
        self.assertEqual(reported_context_tokens({"data": [{"context_length": 4096}, {"context_length": 4096}]}), 4096)
        for payload in ({}, {"data": []}, {"data": [{}]}, {"data": [{"context_length": True}]},
                        {"data": [{"context_length": 4096}, {"context_length": 8192}]},
                        {"data": [{"context_length": 511}]}, {"data": [None]}):
            with self.subTest(payload=payload):
                self.assertIsNone(reported_context_tokens(payload))

SCHEMA = Path(__file__).resolve().parents[2] / "schemas/serve-receipt.schema.json"
SHARD = "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{0}-of-00002.gguf"
TUNING = {"splash_verify_rows": "all", "splash_cached_states": "exact", "splash_kv_format": "bf16",
          "splash_reasoning_effort": "low", "splash_thinking_token_budget": 4096,
          "splash_persistent_cache": True, "splash_max_cache_disk_gb": 16}
# Splash's serving contract: its key from SPLASH_API_KEY, and only its served name as a request model.
SPLASH_SERVER = '''
import argparse, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
p = argparse.ArgumentParser()
p.add_argument('command'); p.add_argument('--model'); p.add_argument('--model-dir')
p.add_argument('--offline', action='store_true'); p.add_argument('--host'); p.add_argument('--port', type=int)
p.add_argument('--max-memory')
a = p.parse_args()
key = os.environ.get('SPLASH_API_KEY')
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, status, value):
        self.send_response(status); self.send_header('Content-Type', 'application/json'); self.end_headers()
        self.wfile.write(json.dumps(value).encode())
    def authorized(self):
        return key is not None and self.headers.get('Authorization') == 'Bearer ' + key
    def do_GET(self):
        self.reply(200 if self.authorized() else 401, {'object': 'list', 'data': [{'id': a.model}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if not self.authorized():
            return self.reply(401, {'error': 'invalid or missing API key'})
        if body.get('model') not in (None, '', a.model):
            return self.reply(404, {'error': 'model not found'})
        self.reply(200, {'model': body['model'], 'stops_with': os.environ.get('SPLASH_APP_PID'), 'model_dir': a.model_dir,
                         'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'hi'}, 'finish_reason': 'stop'}]})
class Server(ThreadingHTTPServer):
    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
Server((a.host, a.port), Handler).serve_forever()
'''
# Like Splash's launcher, exec the server in place of the launcher process.
SPLASH_LAUNCHER = '''
import os, sys
from pathlib import Path
server = str(Path(__file__).with_name('server.py'))
os.execv(sys.executable, [sys.executable, '-u', server, *sys.argv[1:]])
'''


class SplashServeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.receipts = str(self.root / "receipts")
        self.launcher = self.install("Splash 1.7.0")

    def install(self, version_line):
        launcher = self.root / "bin/splash"
        launcher.parent.mkdir(exist_ok=True)
        launcher.write_text("#!/bin/sh\nprintf '%s\\n' '{0}'\n".format(version_line))
        launcher.chmod(0o755)
        environment = patch.dict(os.environ, {"MLX_AGENT_SPLASH": str(launcher)})
        environment.start()
        self.addCleanup(environment.stop)
        return str(launcher)

    def strata_profile(self):
        profile = self.root / "Qwen3.8-Flash-Next-Q2_0"
        (profile / "Q2_0").mkdir(parents=True)
        (profile / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "serving_runtime": "strata"}))
        (profile / "strata-model.json").write_text(json.dumps(
            {"schema_version": 1, "gguf": "Q2_0/" + SHARD.format(1), "mtp": None}))
        for part in (1, 2):
            write_gguf(profile / "Q2_0" / SHARD.format(part), architecture="qwen4exp")
        (profile / "tokenizer").mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"):
            (profile / "tokenizer" / name).write_text("{}")
        return profile

    def draft(self):
        draft = self.root / "draft"
        draft.mkdir()
        (draft / "config.json").write_text(json.dumps({"dflash_config": {"block_size": 16}}))
        (draft / "model.safetensors").write_bytes(b"draft weights")
        return draft

    def plan(self, path, **options):
        return plan_start(None, "splash", load_recipes(), path=str(path), receipts_dir=self.receipts, **options)

    def start(self, plan, spawn=None):
        return start_serve(plan, receipts_dir=self.receipts, confirm=True, preview_hash=plan["preview_hash"],
                           which=lambda executable: executable, port_free=lambda port: True,
                           spawn=spawn or (lambda argv, log_path: 4242), readiness=lambda url, deadline: True)

    def code(self, call):
        with self.assertRaises(ServeError) as error:
            call()
        return error.exception.code

    def test_strata_profile_serves_its_gguf_through_the_reviewed_launcher(self):
        profile = self.strata_profile()
        self.assertEqual(resolve_serve_runtime(None, str(profile), "splash", load_recipes()), ("splash", self.launcher))
        plan = self.plan(profile, splash_max_memory_gb=64, splash_max_context_tokens=32768, thinking="off")
        self.assertEqual(plan["argv"], [
            self.launcher, "serve", "--model", "local/Qwen3.8-Flash-Next-Q2_0",
            "--model-dir", str(profile / "Q2_0" / SHARD.format(1)), "--offline", "--host", "127.0.0.1",
            "--port", "8086", "--max-memory", "64000000000", "--max-context", "32768",
            "--default-reasoning-effort", "none"])
        self.assertEqual((plan["splash_source"], plan["splash_version"], plan["weight_format"], plan["thinking"]),
                         ("strata_profile", "1.7.0", "gguf", "off"))
        self.assertEqual(plan["readiness"], "http://127.0.0.1:8086/ready")
        other = self.plan(profile, splash_max_memory_gb=48, splash_max_context_tokens=32768, thinking="off")
        self.assertNotEqual(plan["preview_hash"], other["preview_hash"])

    def test_saved_profile_flows_through_direct_and_workflow_plans(self):
        import sys
        from mlx_agent import workflow_sets
        from mlx_agent.serve_profiles import save_profile
        model = self.strata_profile()
        libexec = Path(self.launcher).resolve().parents[1] / 'libexec'
        python, launcher = libexec / 'python/bin/python3', libexec / 'install/launcher.py'
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        launcher.parent.mkdir(parents=True)
        launcher.write_text(SPLASH_LAUNCHER)
        settings = {'min_headroom_gb': 8, 'idle_timeout': 0, 'keep_loaded': False,
                    'unload_under_pressure': False, 'splash_max_memory_gb': 54,
                    'splash_max_context_tokens': 32768}
        save_profile('splash', settings, self.receipts)

        def direct(*extra):
            output = io.StringIO()
            with redirect_stdout(output):
                code = cli.main(['serve', 'start', '--path', str(model), '--runtime', 'splash', '--jit',
                                 '--profile', 'splash', '--receipts-dir', self.receipts, '--json', *extra])
            self.assertEqual(code, 2, output.getvalue())
            return json.loads(output.getvalue())['data']['plan']

        plan = direct()
        self.assertEqual((plan['splash_max_memory_gb'], plan['splash_max_context_tokens']), (54, 32768))
        changed = direct('--splash-max-memory-gb', '48', '--splash-max-context', '16384')
        self.assertEqual((changed['splash_max_memory_gb'], changed['splash_max_context_tokens']), (48, 16384))
        self.assertNotEqual(plan['preview_hash'], changed['preview_hash'])
        self.assertEqual(direct('--splash-max-context', '8192')['splash_max_memory_gb'], 54)
        self.assertEqual(direct('--splash-max-memory-gb', '32')['splash_max_context_tokens'], 32768)
        for extra in (['--memory-budget-gb', '24'], ['--strata-context-tokens', '16384']):
            output = io.StringIO()
            with self.subTest(extra=extra), redirect_stdout(output):
                code = cli.main(['serve', 'start', '--path', str(model), '--runtime', 'splash', '--jit',
                                 '--profile', 'splash', '--receipts-dir', self.receipts, '--json', *extra])
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(output.getvalue())['error']['code'], 'invalid_arguments')
        member = {'path': str(model), 'runtime': 'splash', 'port': 8086, 'profile': 'splash'}
        workflow = workflow_sets._member_plan(member, self.receipts)
        self.assertEqual((workflow['splash_max_memory_gb'], workflow['splash_max_context_tokens']), (54, 32768))
        self.assertIn('--max-memory', workflow['worker_argv'])
        self.assertIn('54000000000', workflow['worker_argv'])
        self.assertIn('32768', workflow['worker_argv'])
        with patch('mlx_agent.workflow_sets.resolve_serve_runtime', return_value=('mlx_lm', sys.executable)):
            with self.assertRaisesRegex(ValueError, 'Splash profile requires'):
                workflow_sets._member_plan(dict(member, runtime='mlx_lm'), self.receipts)
        output = io.StringIO()
        with patch('mlx_agent.serve.resolve_serve_runtime', return_value=('mlx_lm', sys.executable)), redirect_stdout(output):
            code = cli.main(['serve', 'start', '--path', str(model), '--runtime', 'mlx_lm', '--jit',
                             '--profile', 'splash', '--receipts-dir', self.receipts, '--json'])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())['error']['code'], 'invalid_arguments')

        from mlx_agent import workflow_activation
        definition = {'schema': 'serving-workflow/1', 'name': 'studio', 'members': {'coding': member}}
        workflow_sets.save_workflow('studio', definition, self.receipts)
        claim = Mock(key='a' * 64, generation='b' * 64)
        def launch(reviewed, **kwargs):
            self.assertEqual((reviewed['splash_max_memory_gb'], reviewed['splash_max_context_tokens']), (54, 32768))
            return {'receipt': {'runtime': 'splash', 'port': reviewed['port'], 'pid': 123,
                                'process_started_at': 'start', 'task_kinds': []}}
        with patch.dict(os.environ, {'XDG_STATE_HOME': str(self.root / 'state')}), \
             patch('mlx_agent.workflow_sets._existing_claim_candidate', return_value=None), \
             patch('mlx_agent.workflow_sets.MemoryRegistry.inspect', return_value={'state': 'uninitialized', 'entries': {}, 'errors': [], 'agent_budget': None}), \
             patch('mlx_agent.workflow_sets.available_memory_bytes', return_value=100_000_000_000), \
             patch('mlx_agent.workflow_activation._default_port_free', return_value=True), \
             patch('mlx_agent.workflow_activation.start_serve', side_effect=launch) as start, \
             patch('mlx_agent.workflow_activation._member_claim', return_value=claim), \
             patch('mlx_agent.workflow_activation._config_identity', return_value='identity'):
            preview = workflow_sets.preview_workflow(definition, receipts_dir=self.receipts)
            self.assertEqual(preview['members']['coding']['action'], 'start')
            result = workflow_activation.start_workflow('studio', preview['preview_hash'], receipts_dir=self.receipts)
        self.assertEqual(result['state'], 'active', result)
        self.assertEqual(start.call_count, 1)

    def test_split_gguf_requires_every_part_and_names_the_model(self):
        first = write_gguf(self.root / "gguf" / SHARD.format(1), architecture="qwen4exp")
        self.assertEqual(self.code(lambda: self.plan(first)), "model_not_local")
        write_gguf(self.root / "gguf" / SHARD.format(2), architecture="qwen4exp")
        plan = self.plan(first)
        self.assertEqual(plan["splash_target"], str(first))
        self.assertEqual(plan["splash_served_model"], "local/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0")
        self.assertIsNone(plan["splash_source"])

    def test_served_name_follows_the_splash_model_rule(self):
        target = write_gguf(self.root / "my model--v2..final.gguf")
        self.assertEqual(self.plan(target)["splash_served_model"], "local/my-model-v2.final")

    def test_quantized_mlx_directory_is_served_and_unquantized_is_refused(self):
        model = self.root / "mlx"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"weights")
        (model / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        self.assertEqual(self.code(lambda: self.plan(model)), "splash_model_invalid")
        (model / "config.json").write_text(json.dumps({"model_type": "qwen3", "quantization": {"bits": 4}}))
        plan = self.plan(model)
        self.assertEqual((plan["weight_format"], plan["splash_target"]), ("mlx", str(model)))

    def test_scan_reports_the_family_the_splash_engine_finds_for_each_quantized_output(self):
        models = self.root / "models"
        for name, width in (("Qwen3.8-27B-4bit", 5120), ("Other-9B-4bit", 4096)):
            (models / name).mkdir(parents=True)
            (models / name / "model.safetensors").write_bytes(b"weights")
            (models / name / "config.json").write_text(json.dumps(
                {"model_type": "qwen3_5", "text_config": {"hidden_size": width}, "quantization": {"bits": 4}}))

        def scan():
            out = io.StringIO()
            with patch("mlx_agent.gguf.default_gguf_roots", return_value=[]), redirect_stdout(out):
                self.assertEqual(cli.main(["convert", "scan", "--mlx-root", str(models), "--receipts-dir",
                                           self.receipts, "--no-signature", "--json"]), 0)
            return {item["name"]: item.get("splash") for item in json.loads(out.getvalue())["data"]["outputs"]}

        self.assertEqual(scan(), {"Other-9B-4bit": None, "Qwen3.8-27B-4bit": None})
        engine = self.root / "libexec/engine/splash"
        engine.parent.mkdir(parents=True)
        engine.write_text("#!/bin/sh\nif grep -q '\"hidden_size\": 5120' \"$4\"; then echo '{\"family\": \"Qwen3.8-27B\"}'; "
                          "else echo 'error: no supported model has this architecture' >&2; exit 1; fi\n")
        engine.chmod(0o755)
        self.assertEqual(scan(), {
            "Other-9B-4bit": {"family": None, "reason": "no supported model has this architecture"},
            "Qwen3.8-27B-4bit": {"family": "Qwen3.8-27B"},
        })

    def test_cached_splash_start_uses_reviewed_snapshot_identity(self):
        repo = 'mlx-community/Qwen3.8-27B-4bit'
        hf = self.root / 'custom-hf'
        entry = hf / 'models--mlx-community--Qwen3.8-27B-4bit'
        snapshot = entry / 'snapshots/abc123'; snapshot.mkdir(parents=True)
        (entry / 'refs').mkdir(); (entry / 'refs/main').write_text('abc123')
        (snapshot / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5', 'quantization': {'bits': 4, 'group_size': 64}}))
        (snapshot / 'model.safetensors').write_bytes(b'weights')
        plan = plan_start(repo, 'splash', load_recipes(), hf_cache=str(hf), receipts_dir=self.receipts)
        with patch('mlx_agent.model_serving.state_root', return_value=self.root / 'state'), \
             patch('mlx_agent.service_registry.discover_services', return_value={'services': [], 'errors': []}), \
             patch('mlx_agent.compute.process_birth_identity', return_value='fixture-birth'):
            receipt = self.start(plan)['receipt']
        self.assertEqual(receipt['model_artifact'], str(snapshot.resolve()))

    def test_cached_mlx_repository_is_served_under_its_repository_id(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        repo, hf = "mlx-community/Qwen3.8-27B-4bit", str(self.root / "hf")
        self.assertEqual(self.code(lambda: plan_start(repo, "splash", load_recipes(), hf_cache=hf)), "model_not_local")
        entry = self.root / "hf/models--mlx-community--Qwen3.8-27B-4bit"
        snapshot = entry / "snapshots/abc123"
        snapshot.mkdir(parents=True)
        (entry / "refs").mkdir()
        (entry / "refs/main").write_text("abc123")
        (snapshot / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64}}))
        (snapshot / "model.safetensors").write_bytes(b"weights")
        self.assertEqual(resolve_serve_runtime(repo, None, "splash", load_recipes(), hf_cache=hf), ("splash", self.launcher))
        plan = plan_start(repo, "splash", load_recipes(), hf_cache=hf, receipts_dir=self.receipts)
        self.assertEqual(plan["argv"][2:6], ["--model", repo, "--model-dir", str(snapshot)])
        receipt = self.start(plan)["receipt"]
        validator = Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=FormatChecker())
        self.assertEqual(list(validator.iter_errors(receipt)), [])
        self.assertEqual((receipt["repo"], receipt["splash_served_model"]), (repo, repo))
        command = "python -u -P -m server.server prepared --model {0} --port 8086".format(repo)
        self.assertTrue(status_serve(self.receipts, pid_alive=lambda pid: True, pid_command=lambda pid: command)[0]["argv_match"])
        (snapshot / "model.safetensors").write_bytes(b"other weights")
        self.assertEqual(self.code(lambda: self.start(plan)), "preview_stale")
        with self.assertRaises(SplashError) as error:
            read_target(snapshot, served_model="pub/name--copy")
        self.assertEqual(error.exception.code, "invalid_repo")

    def test_launcher_must_report_splash_1_7_or_later(self):
        target = write_gguf(self.root / "model.gguf")
        self.install("Splash 1.6.1")
        with self.assertRaises(ServeError) as error:
            self.plan(target)
        self.assertEqual(error.exception.code, "splash_version_unsupported")
        self.assertIn("1.7.0", str(error.exception))
        self.install("Splash (source checkout)")
        self.assertEqual(self.code(lambda: self.plan(target)), "splash_not_installed")
        with patch.dict(os.environ, {"MLX_AGENT_SPLASH": str(self.root / "missing")}):
            self.assertEqual(self.code(lambda: self.plan(target)), "splash_not_installed")

    def test_unsupported_selections_are_refused(self):
        target = write_gguf(self.root / "model.gguf")
        adapter = self.root / "adapter"
        adapter.mkdir()
        self.assertEqual(self.code(lambda: self.plan(target, jit=True)), "invalid_arguments")
        self.assertEqual(self.code(lambda: self.plan(target, adapter_path=str(adapter))), "unsupported_runtime")
        self.assertEqual(self.code(lambda: plan_start("pub/model", "mlx_lm", load_recipes(),
                                                      splash_max_context_tokens=8192)), "invalid_arguments")
        for options in ({"splash_max_memory_gb": 0.5}, {"splash_max_memory_gb": True},
                        {"splash_max_context_tokens": 1_010_001}, {"splash_max_context_tokens": 511}):
            with self.subTest(options=options):
                self.assertEqual(self.code(lambda: self.plan(target, **options)), "invalid_arguments")

    def test_draft_is_validated_and_bound_to_the_preview(self):
        target = write_gguf(self.root / "model.gguf")
        draft = self.draft()
        plan = self.plan(target, splash_draft_model=str(draft))
        self.assertEqual(plan["argv"][plan["argv"].index("--draft-model") + 1], str(draft))
        (draft / "model.safetensors").write_bytes(b"other draft weights")
        spawn = Mock()
        self.assertEqual(self.code(lambda: self.start(plan, spawn)), "preview_stale")
        spawn.assert_not_called()
        (draft / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        self.assertEqual(self.code(lambda: self.plan(target, splash_draft_model=str(draft))), "splash_draft_invalid")

    def test_splash_1_7_tuning_reaches_the_reviewed_launch(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        target = write_gguf(self.root / "model.gguf")
        base = self.plan(target)
        plan = self.plan(target, splash_tuning=dict(TUNING))
        added = ["--verify-rows", "all", "--cached-states", "exact", "--kv-format", "bf16",
                 "--reasoning-effort", "low", "--thinking-token-budget", "4096",
                 "--persistent-cache", "--max-cache-disk", "16000000000"]
        self.assertEqual(plan["argv"], base["argv"] + added)
        self.assertEqual({key: plan[key] for key in TUNING}, TUNING)
        self.assertEqual({key: base[key] for key in TUNING}, dict.fromkeys(TUNING))
        self.assertNotEqual(plan["preview_hash"], base["preview_hash"])
        self.assertEqual(self.start(plan)["receipt"]["argv"][-len(added):], added)
        off = self.plan(target, splash_tuning={"splash_persistent_cache": False, "splash_max_cache_disk_gb": 0})
        self.assertEqual(off["argv"], base["argv"] + ["--max-cache-disk", "0"])

    def test_splash_1_7_6_ssd_tiering_and_weights_reach_reviewed_launch(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        target = write_gguf(self.root / "model.gguf")
        base = self.plan(target)
        tiering = {
            "splash_expert_memory_gb": 16,
            "splash_ple_memory_gb": 2.5,
            "splash_sparse_kv_memory_gb": 1.2,
            "splash_weights": "auto",
        }
        plan = self.plan(target, splash_tuning=tiering)
        added = [
            "--expert-memory", "16000000000",
            "--ple-memory", "2500000000",
            "--sparse-kv-memory", "1200000000",
            "--weights", "auto",
        ]
        self.assertEqual(plan["argv"], base["argv"] + added)
        self.assertEqual({key: plan[key] for key in tiering}, tiering)
        for key in tiering:
            self.assertNotIn(key, base)
        self.assertNotEqual(plan["preview_hash"], base["preview_hash"])
        receipt = self.start(plan)["receipt"]
        validator = Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=FormatChecker())
        self.assertEqual(list(validator.iter_errors(receipt)), [])
        self.assertEqual(receipt["argv"][-len(added):], added)
        off_plan = self.plan(target, splash_tuning={
            "splash_expert_memory_gb": "off",
            "splash_ple_memory_gb": "off",
            "splash_weights": "original",
        })
        self.assertEqual(
            off_plan["argv"],
            base["argv"] + ["--expert-memory", "off", "--ple-memory", "off", "--weights", "original"],
        )
        edge_plan = self.plan(target, splash_tuning={
            "splash_expert_memory_gb": 4096,
            "splash_ple_memory_gb": 1e-9,
            "splash_sparse_kv_memory_gb": 4096,
        })
        self.assertEqual(
            edge_plan["argv"],
            base["argv"] + ["--expert-memory", "4096000000000", "--ple-memory", "1", "--sparse-kv-memory", "4096000000000"],
        )

    def test_splash_1_7_6_ssd_tiering_and_weights_reject_invalid_values(self):
        target = write_gguf(self.root / "model.gguf")
        bad_mem_or_off = (0, 0.0, -1, -0.5, 1e-10, 4096.1, 4097, float("nan"), float("inf"), float("-inf"),
                          True, False, "auto", "OFF", "16", "16G", "", [])
        def assert_value_rejected(tuning):
            with self.assertRaises(ServeError) as error:
                self.plan(target, splash_tuning=tuning)
            self.assertEqual(error.exception.code, "invalid_arguments")
            self.assertNotIn("Unknown Splash settings", str(error.exception))

        for key in ("splash_expert_memory_gb", "splash_ple_memory_gb"):
            for value in bad_mem_or_off:
                with self.subTest(key=key, value=value):
                    assert_value_rejected({key: value})
        for value in ("off", *bad_mem_or_off):
            with self.subTest(key="splash_sparse_kv_memory_gb", value=value):
                assert_value_rejected({"splash_sparse_kv_memory_gb": value})
        for value in ("q8_0", "AUTO", "off", True, False, 1, "", []):
            with self.subTest(key="splash_weights", value=value):
                assert_value_rejected({"splash_weights": value})
        for tuning in ({"splash_expert_memory_gb": 16}, {"splash_ple_memory_gb": "off"},
                       {"splash_sparse_kv_memory_gb": 1.2}, {"splash_weights": "auto"}):
            with self.subTest(runtime="mlx_lm", tuning=tuning):
                self.assertEqual(
                    self.code(lambda: plan_start("pub/model", "mlx_lm", load_recipes(), splash_tuning=tuning)),
                    "invalid_arguments",
                )

    def test_splash_1_7_6_ssd_tiering_flows_through_cli_profiles_and_workflows(self):
        import sys
        from mlx_agent import workflow_sets
        model = self.strata_profile()
        libexec = Path(self.launcher).resolve().parents[1] / "libexec"
        (libexec / "python/bin").mkdir(parents=True)
        (libexec / "python/bin/python3").symlink_to(sys.executable)
        (libexec / "install").mkdir(parents=True)
        (libexec / "install/launcher.py").write_text(SPLASH_LAUNCHER)

        def run(*argv):
            output = io.StringIO()
            with redirect_stdout(output):
                code = cli.main([*argv, "--receipts-dir", self.receipts, "--json"])
            return code, json.loads(output.getvalue())

        expected = {
            "splash_expert_memory_gb": 16.0,
            "splash_ple_memory_gb": "off",
            "splash_sparse_kv_memory_gb": 1.2,
            "splash_weights": "auto",
        }
        code, saved = run(
            "serve", "profile", "save", "tiering", "--min-headroom-gb", "8",
            "--splash-expert-memory-gb", "16",
            "--splash-ple-memory-gb", "off",
            "--splash-sparse-kv-memory-gb", "1.2",
            "--splash-weights", "auto",
        )
        self.assertEqual(code, 0, saved)
        self.assertEqual({key: saved["data"]["settings"][key] for key in expected}, expected)

        start = ("serve", "start", "--path", str(model), "--runtime", "splash", "--jit", "--profile", "tiering")
        code, preview = run(*start)
        self.assertEqual(code, 2, preview)
        plan = preview["data"]["plan"]
        self.assertEqual({key: plan[key] for key in expected}, expected)
        self.assertEqual(
            plan["worker_argv"][-8:],
            ["--expert-memory", "16000000000", "--ple-memory", "off", "--sparse-kv-memory", "1200000000", "--weights", "auto"],
        )

        code, overridden = run(
            *start,
            "--splash-expert-memory-gb", "off",
            "--splash-ple-memory-gb", "2",
            "--splash-weights", "original",
        )
        self.assertEqual(code, 2, overridden)
        changed = overridden["data"]["plan"]
        self.assertEqual(
            (changed["splash_expert_memory_gb"], changed["splash_ple_memory_gb"],
             changed["splash_sparse_kv_memory_gb"], changed["splash_weights"]),
            ("off", 2.0, 1.2, "original"),
        )
        self.assertEqual(
            changed["worker_argv"][-8:],
            ["--expert-memory", "off", "--ple-memory", "2000000000", "--sparse-kv-memory", "1200000000", "--weights", "original"],
        )

        member = {"path": str(model), "runtime": "splash", "port": 8086, "profile": "tiering"}
        workflow = workflow_sets._member_plan(member, self.receipts)
        self.assertEqual({key: workflow[key] for key in expected}, expected)
        self.assertEqual(
            workflow["worker_argv"][-8:],
            ["--expert-memory", "16000000000", "--ple-memory", "off", "--sparse-kv-memory", "1200000000", "--weights", "auto"],
        )

        code, refused = run("serve", "start", "--path", str(model), "--runtime", "splash", "--jit",
                            "--splash-expert-memory-gb", "0")
        self.assertEqual((code, refused["error"]["code"]), (2, "invalid_arguments"))
        code, refused_sparse = run("serve", "start", "--path", str(model), "--runtime", "splash", "--jit",
                                   "--splash-sparse-kv-memory-gb", "-1")
        self.assertEqual((code, refused_sparse["error"]["code"]), (2, "invalid_arguments"))

    def test_splash_tuning_outside_its_values_is_refused(self):
        target = write_gguf(self.root / "model.gguf")
        for tuning in ({"splash_verify_rows": "some"}, {"splash_cached_states": "fp32"}, {"splash_kv_format": "fp8"},
                       {"splash_reasoning_effort": "extreme"}, {"splash_thinking_token_budget": -1},
                       {"splash_thinking_token_budget": True}, {"splash_persistent_cache": "yes"},
                       {"splash_max_cache_disk_gb": -1}, {"splash_max_cache_disk_gb": float("nan")},
                       {"splash_unknown": 1}):
            with self.subTest(tuning=tuning):
                self.assertEqual(self.code(lambda: self.plan(target, splash_tuning=tuning)), "invalid_arguments")
        self.assertEqual(self.code(lambda: self.plan(target, thinking="off",
                                                     splash_tuning={"splash_reasoning_effort": "high"})),
                         "invalid_arguments")
        self.assertEqual(self.code(lambda: plan_start("pub/model", "mlx_lm", load_recipes(),
                                                      splash_tuning={"splash_verify_rows": "all"})),
                         "invalid_arguments")

    def test_jit_worker_rechecks_reviewed_template_and_refuses_legacy_unbound(self):
        import sys
        from mlx_agent.identity_pass import recheck_bound_identity
        from mlx_agent.serving_plan import worker_config
        model = self.strata_profile()
        libexec = Path(self.launcher).resolve().parents[1] / 'libexec'
        (libexec / 'python/bin').mkdir(parents=True)
        (libexec / 'python/bin/python3').symlink_to(sys.executable)
        (libexec / 'install').mkdir(parents=True)
        (libexec / 'install/launcher.py').write_text(SPLASH_LAUNCHER)
        template = self.root / 'chat.jinja'
        template.write_text('original')
        plan = self.plan(model, jit=True, splash_chat_template=str(template))
        config = worker_config(plan, control_token='token', state_path='state')
        recheck_bound_identity(config)
        recheck_bound_identity(config)
        legacy = dict(config)
        legacy.pop('splash_chat_template', None)
        legacy.pop('splash_chat_template_sha256', None)
        with self.assertRaises(ServeError):
            recheck_bound_identity(legacy)
        template.write_text('changed')
        with self.assertRaises(ServeError):
            recheck_bound_identity(config)

    @patch("mlx_agent.splash_runtime._engine", return_value="engine")
    @patch("mlx_agent.splash_runtime.installed_runtime")
    def test_support_is_shared_by_config_within_one_scan_only(self, runtime, engine):
        from mlx_agent.splash_runtime import annotate_support
        items = []
        for index, kind in enumerate(["one", "one", "two", "two", "three", "three"]):
            folder = self.root / str(index)
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps({"model_type": kind}))
            items.append({"path": str(folder), "quantization": {}})
        ok = Mock(returncode=0, stdout='{"family":"one"}')
        rejected = Mock(returncode=70, stderr="error: no supported model has this architecture")
        unreadable = Mock(returncode=70, stderr="error: cannot read this file")
        run = Mock(side_effect=[ok, rejected, unreadable, ok])
        annotate_support(items, run=run)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(items[0]["splash"], items[1]["splash"])
        self.assertIsNot(items[0]["splash"], items[1]["splash"])
        self.assertEqual(items[2]["splash"], items[3]["splash"])
        self.assertEqual(items[4]["splash"]["reason"], "cannot read this file")
        self.assertEqual(items[5]["splash"]["family"], "one")

        (self.root / "1/config.json").write_text('{"model_type":"new"}')
        run = Mock(side_effect=[rejected, ok])
        annotate_support(items[:2], run=run)
        self.assertEqual(run.call_count, 2)
        self.assertIsNone(items[0]["splash"]["family"])
        self.assertEqual(items[1]["splash"]["family"], "one")

    def test_support_scan_skips_launcher_without_eligible_outputs(self):
        from mlx_agent.splash_runtime import annotate_support
        run = Mock(return_value=Mock(stdout="Splash 1.7.0", returncode=0))
        items = [{'path': '/model', 'runtime': 'strata', 'quantization': {}}, {'path': '/other'}]
        self.assertIs(annotate_support(items, run=run), items)
        self.assertEqual(run.call_count, 0)

    def test_chat_template_file_is_bound_to_the_preview(self):
        target = write_gguf(self.root / "model.gguf")
        template = self.root / "chat.jinja"
        template.write_text("{% for message in messages %}{{ message.content }}{% endfor %}")
        plan = self.plan(target, splash_chat_template=str(template))
        self.assertEqual(plan["argv"][-2:], ["--chat-template-file", str(template)])
        self.assertEqual(plan["splash_chat_template"], str(template))
        template.write_text("changed")
        spawn = Mock()
        self.assertEqual(self.code(lambda: self.start(plan, spawn)), "preview_stale")
        spawn.assert_not_called()
        for missing in (self.root / "missing.jinja", self.root):
            with self.subTest(path=missing):
                self.assertEqual(self.code(lambda: self.plan(target, splash_chat_template=str(missing))),
                                 "splash_chat_template_invalid")

    def test_project_cache_binding_and_validation(self):
        import sys
        model = self.strata_profile()
        libexec = Path(self.launcher).resolve().parents[1] / 'libexec'
        (libexec / 'python/bin').mkdir(parents=True)
        (libexec / 'python/bin/python3').symlink_to(sys.executable)
        (libexec / 'install').mkdir(parents=True)
        (libexec / 'install/launcher.py').write_text(SPLASH_LAUNCHER)
        tuning = {'splash_project_cache': 'agents', 'splash_max_cache_disk_gb': 2,
                  'splash_max_cache_disk_writes_gb': 3}
        def plan(**kw):
            return self.plan(model, jit=True, api_key_sha256=kw.pop('digest', 'a' * 64),
                             splash_tuning=kw.pop('tuning', tuning), **kw)
        first = plan()
        directory = Path(first['splash_project_cache_dir'])
        self.assertFalse(directory.exists())
        self.assertEqual(first['worker_argv'][-2:], ['--cache-dir', str(directory)])
        self.assertIn('--persistent-cache', first['worker_argv'])
        self.assertEqual(first['worker_argv'][first['worker_argv'].index('--max-cache-disk-writes') + 1], '3000000000')
        self.assertEqual(directory, Path(plan()['splash_project_cache_dir']))
        self.assertEqual(directory, Path(plan(tuning={**tuning, 'splash_max_cache_disk_gb': 4, 'splash_max_cache_disk_writes_gb': 5})['splash_project_cache_dir']))
        self.assertNotEqual(directory, Path(plan(port=9876)['splash_project_cache_dir']))
        self.assertNotEqual(directory, Path(plan(digest='b' * 64)['splash_project_cache_dir']))
        self.assertNotEqual(directory, Path(plan(tuning={**tuning, 'splash_kv_format': 'bf16'})['splash_project_cache_dir']))
        template = self.root / 'template.jinja'
        template.write_text('template')
        self.assertNotEqual(directory, Path(plan(splash_chat_template=str(template))['splash_project_cache_dir']))
        from mlx_agent.worker_transport import gateway_config
        templated = plan(splash_chat_template=str(template))
        config = gateway_config(templated, control_token='x', state_path='state')
        self.assertEqual(config['splash_chat_template_sha256'], templated['splash_chat_template_sha256'])
        (model / 'Q2_0' / SHARD.format(1)).write_bytes(b'changed')
        with self.assertRaises(ServeError):
            from mlx_agent.identity_pass import recheck_bound_identity
            recheck_bound_identity(first)
        for bad in ({**tuning, 'splash_project_cache': '../bad'},
                    {**tuning, 'splash_persistent_cache': False},
                    {**tuning, 'splash_max_cache_disk_gb': 0},
                    {**tuning, 'splash_max_cache_disk_writes_gb': 1e-10},
                    {**tuning, 'splash_max_cache_disk_writes_gb': float('nan')},
                    {'splash_max_cache_disk_writes_gb': 1}):
            with self.subTest(bad=bad):
                self.assertEqual(self.code(lambda: plan(tuning=bad)), 'invalid_arguments')
        self.assertEqual(self.code(lambda: self.plan(model, jit=True, splash_tuning=tuning)), 'invalid_arguments')
        from mlx_agent.splash_runtime import prepare_project_cache
        prepare_project_cache(directory)
        self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        directory.chmod(0o755)
        with self.assertRaisesRegex(ValueError, '0700'):
            prepare_project_cache(directory)
        directory.chmod(0o700)
        directory.rmdir()
        directory.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises((ValueError, OSError)):
            prepare_project_cache(directory)

    def test_project_cache_rejects_shared_ancestor_before_creation(self):
        from mlx_agent.splash_runtime import prepare_project_cache

        shared = self.root / "shared"
        receipts = shared / "private-receipts"
        receipts.mkdir(parents=True, mode=0o700)
        cache = receipts / "splash-cache" / "namespace"
        for mode in (0o770, 0o707):
            with self.subTest(mode=oct(mode)):
                shared.chmod(mode)
                with self.assertRaisesRegex(ValueError, "ancestor"):
                    prepare_project_cache(cache)
                self.assertFalse(cache.parent.exists())

    def test_project_cache_allows_sticky_ancestor_with_owned_child(self):
        from mlx_agent.splash_runtime import prepare_project_cache

        shared = self.root / "sticky"
        shared.mkdir()
        shared.chmod(0o1777)
        cache = shared / "private-receipts" / "splash-cache" / "namespace"
        prepare_project_cache(cache)
        self.assertEqual(cache.stat().st_mode & 0o777, 0o700)

    @unittest.skipUnless(os.uname().sysname == "Darwin", "macOS extended ACLs")
    def test_project_cache_rejects_allow_acls_and_accepts_deny_only(self):
        import subprocess
        from mlx_agent.splash_runtime import prepare_project_cache

        receipts = self.root / "private-receipts"
        receipts.mkdir(mode=0o700)
        cache = receipts / "splash-cache" / "namespace"
        subprocess.run(["/bin/chmod", "+a", "everyone allow delete_child", str(receipts)], check=True)
        with self.assertRaisesRegex(ValueError, "ACL"):
            prepare_project_cache(cache)
        self.assertFalse(cache.parent.exists())

        subprocess.run(["/bin/chmod", "-N", str(receipts)], check=True)
        subprocess.run(["/bin/chmod", "+a", "everyone deny add_file", str(receipts)], check=True)
        prepare_project_cache(cache)
        subprocess.run(["/bin/chmod", "+a", "everyone allow list", str(cache)], check=True)
        with self.assertRaisesRegex(ValueError, "ACL"):
            prepare_project_cache(cache)

    def test_profile_tuning_flows_through_cli_and_workflow_plans(self):
        import sys
        from mlx_agent import workflow_sets
        model = self.strata_profile()
        libexec = Path(self.launcher).resolve().parents[1] / 'libexec'
        (libexec / 'python/bin').mkdir(parents=True)
        (libexec / 'python/bin/python3').symlink_to(sys.executable)
        (libexec / 'install').mkdir(parents=True)
        (libexec / 'install/launcher.py').write_text(SPLASH_LAUNCHER)

        def run(*argv):
            output = io.StringIO()
            with redirect_stdout(output):
                code = cli.main([*argv, '--receipts-dir', self.receipts, '--json'])
            return code, json.loads(output.getvalue())

        code, saved = run('serve', 'profile', 'save', 'agents', '--min-headroom-gb', '8',
                          '--splash-verify-rows', 'all', '--splash-cached-states', 'exact', '--splash-kv-format', 'bf16',
                          '--splash-reasoning-effort', 'low', '--splash-thinking-budget', '4096',
                          '--splash-persistent-cache', '--splash-max-cache-disk-gb', '16')
        self.assertEqual(code, 0, saved)
        self.assertEqual({key: saved['data']['settings'][key] for key in TUNING}, TUNING)
        start = ('serve', 'start', '--path', str(model), '--runtime', 'splash', '--jit', '--profile', 'agents')
        code, preview = run(*start)
        self.assertEqual(code, 2, preview)
        plan = preview['data']['plan']
        self.assertEqual({key: plan[key] for key in TUNING}, TUNING)
        self.assertIn('--verify-rows', plan['worker_argv'])
        code, preview = run(*start, '--splash-verify-rows', 'auto', '--no-splash-persistent-cache')
        changed = preview['data']['plan']
        self.assertEqual((changed['splash_verify_rows'], changed['splash_persistent_cache']), ('auto', False))
        self.assertNotIn('--persistent-cache', changed['worker_argv'])
        member = {'path': str(model), 'runtime': 'splash', 'port': 8086, 'profile': 'agents'}
        workflow = workflow_sets._member_plan(member, self.receipts)
        self.assertEqual({key: workflow[key] for key in TUNING}, TUNING)
        self.assertIn('--cached-states', workflow['worker_argv'])
        key = self.root / 'key'
        key.write_text('a' * 40)
        key.chmod(0o600)
        code, saved_cache = run('serve', 'profile', 'save', 'cache', '--min-headroom-gb', '8',
                                '--splash-project-cache', 'agents', '--splash-max-cache-disk-gb', '2',
                                '--splash-max-cache-disk-writes-gb', '3')
        self.assertEqual(code, 0, saved_cache)
        cache_member = dict(member, profile='cache', api_key_file=str(key))
        cache_plan = workflow_sets._member_plan(cache_member, self.receipts)
        self.assertIn('--cache-dir', cache_plan['worker_argv'])
        self.assertEqual(cache_plan['splash_project_cache'], 'agents')
        with patch('mlx_agent.workflow_sets.resolve_serve_runtime', return_value=('mlx_lm', sys.executable)):
            with self.assertRaisesRegex(ValueError, 'Splash profile requires'):
                workflow_sets._member_plan(dict(member, runtime='mlx_lm'), self.receipts)
        with patch('mlx_agent.serve.resolve_serve_runtime', return_value=('mlx_lm', sys.executable)):
            code, refused = run('serve', 'start', '--path', str(model), '--runtime', 'mlx_lm', '--jit', '--profile', 'agents')
        self.assertEqual((code, refused['error']['code']), (2, 'invalid_arguments'))

    def test_confirm_refuses_target_or_launcher_changed_after_preview(self):
        profile = self.strata_profile()
        plan = self.plan(profile)
        (profile / "Q2_0" / SHARD.format(2)).write_bytes(b"changed")
        spawn = Mock()
        self.assertEqual(self.code(lambda: self.start(plan, spawn)), "preview_stale")
        target = write_gguf(self.root / "model.gguf")
        plan = self.plan(target)
        Path(self.launcher).write_text("#!/bin/sh\nprintf '%s\\n' 'Splash 1.7.1'\n")
        self.assertEqual(self.code(lambda: self.start(plan, spawn)), "preview_stale")
        spawn.assert_not_called()

    def test_receipt_owns_the_server_the_launcher_execs(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        profile = self.strata_profile()
        plan = self.plan(profile)
        receipt = self.start(plan)["receipt"]
        validator = Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=FormatChecker())
        self.assertEqual(list(validator.iter_errors(receipt)), [])
        self.assertEqual((receipt["runtime"], receipt["splash_served_model"], receipt["splash_version"]),
                         ("splash", "local/Qwen3.8-Flash-Next-Q2_0", "1.7.0"))
        server = ("/opt/homebrew/Cellar/splash/1.7.0/libexec/runtime/bin/python -u -P -m server.server "
                  "/Users/me/Library/Application Support/Splash/models/prepared --model {0} "
                  "--binary /opt/homebrew/Cellar/splash/1.7.0/libexec/engine/splash --port {1} --host 127.0.0.1")
        own = server.format("local/Qwen3.8-Flash-Next-Q2_0", 8086)
        foreign = server.format("local/other", 8086)
        status = lambda command: status_serve(self.receipts, pid_alive=lambda pid: True,
                                              pid_command=lambda pid: command)[0]["argv_match"]
        self.assertEqual((status(own), status(foreign)), (True, False))
        signals = []
        self.assertEqual(self.code(lambda: stop_serve(8086, self.receipts, pid_alive=lambda pid: True,
                                                      pid_command=lambda pid: foreign,
                                                      terminate=lambda pid, sig: signals.append(sig))),
                         "pid_argv_mismatch")
        self.assertEqual(signals, [])

    def test_load_on_request_serves_splash_behind_the_endpoint_key(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        import hashlib
        import http.client
        import sys
        import threading
        from mlx_agent.jit_serve import make_server
        from mlx_agent.worker_transport import gateway_config
        profile = self.strata_profile()
        libexec = Path(self.launcher).resolve().parents[1] / "libexec"
        python, launcher = libexec / "python/bin/python3", libexec / "install/launcher.py"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        launcher.parent.mkdir(parents=True)
        launcher.write_text(SPLASH_LAUNCHER)
        launcher.with_name("server.py").write_text(SPLASH_SERVER)
        bearer_probe = "client-" + "s" * 40
        plan = self.plan(profile, jit=True, api_key_sha256=hashlib.sha256(bearer_probe.encode()).hexdigest(),
                         splash_max_memory_gb=3)
        served = "local/Qwen3.8-Flash-Next-Q2_0"
        worker = plan["worker_argv"]
        self.assertEqual(worker[:2], [str(python), str(launcher)])
        self.assertEqual(worker[worker.index("--model") + 1], served)
        receipt = self.start(plan)["receipt"]
        validator = Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=FormatChecker())
        self.assertEqual(list(validator.iter_errors(receipt)), [])
        gateway_command = " ".join(plan["argv"])
        self.assertTrue(status_serve(self.receipts, pid_alive=lambda pid: True,
                                     pid_command=lambda pid: gateway_command)[0]["argv_match"])

        state = self.root.resolve()
        config = gateway_config(plan, control_token="control-" + "c" * 32, state_path=str(state / "state.json"))
        self.assertEqual(config['splash_version'], '1.7.0')
        config.update(memory_state_dir=str(state / "memory"), compute_state_dir=str(state / "compute"))
        server = make_server(config, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        for cleanup in (lambda: thread.join(2), server.server_close, server.controller.close, server.shutdown):
            self.addCleanup(cleanup)

        def request(method, path, body=None, key=bearer_probe):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
            try:
                connection.request(method, path, json.dumps(body) if body is not None else None,
                                   {"Authorization": "Bearer " + key} if key else {})
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()

        chat = {"model": profile.name, "messages": [{"role": "user", "content": "Hello"}]}
        self.assertEqual(request("POST", "/_mlx/policy", {"minimum_headroom_gb": 0}, key=config["control_token"])[0], 200)
        server.controller.memory_probe = lambda: 3_000_000_000 - 1
        status, body = request("POST", "/v1/chat/completions", chat)
        self.assertEqual((status, body["error"]["code"]), (503, "insufficient_headroom"))
        self.assertEqual(server.controller.status()["memory_check"]["required_available_bytes"], 3_000_000_000)
        server.controller.memory_probe = lambda: 64_000_000_000
        self.assertEqual(request("POST", "/v1/chat/completions", chat, key=None)[0], 401)
        for _ in range(2):
            status, body = request("POST", "/v1/chat/completions", chat)
            self.assertEqual(status, 200, body)
            self.assertEqual((body["model"], body["stops_with"], body["model_dir"]),
                             (served, str(os.getpid()), str(profile / "Q2_0" / SHARD.format(1))))

    def test_stop_waits_for_the_engine_grace_period_before_killing(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        plan = self.plan(write_gguf(self.root / "model.gguf"))
        self.start(plan)
        now, signals = [0.0], []
        command = "python -u -P -m server.server prepared --model local/model --port 8086"

        def sleep(seconds):
            now[0] += seconds

        result = stop_serve(8086, self.receipts, pid_alive=lambda pid: now[0] < 12, pid_command=lambda pid: command,
                            terminate=lambda pid, sig: signals.append(sig), clock=lambda: now[0], sleep=sleep)
        self.assertEqual((result["status"], result.get("forced"), signals), ("stopped", None, [signal.SIGTERM]))
        self.assertFalse((Path(self.receipts) / "8086.json").exists())


if __name__ == "__main__":
    unittest.main()
