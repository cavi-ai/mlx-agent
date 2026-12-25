import json
import os
import selectors
import signal
import sys
import struct
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent import strata_runtime as strata
from .test_gguf import write_gguf
from mlx_agent.serve import ServeError, load_recipes, plan_start, resolve_serve_runtime
from mlx_agent.gguf import scan_gguf, scan_mlx_outputs
from mlx_agent import serve


class StrataProfileTests(unittest.TestCase):
    def tensor_model(self):
        self.valid_model()
        from .test_gguf import _string
        first = self.root / "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
        write_gguf(first, architecture="qwen4exp", tensor_count=2)
        metadata = first.read_bytes()
        table = (_string("blk.0.ffn_up_exps.weight") + struct.pack("<IQQIQ", 2, 64, 2, 42, 0)
                 + _string("output.weight") + struct.pack("<IQIQ", 1, 32, 1, 64))
        prefix = metadata + table
        first.write_bytes(prefix + b"\0" * ((-len(prefix)) % 32) + b"\0" * 128)

    def test_expert_budget_and_context_reach_engine_and_change_confirmation(self):
        self.tensor_model()
        self.installed()
        plan = plan_start(None, "strata", load_recipes(), path=str(self.root),
                          strata_expert_memory_gb=8, strata_context_tokens=8192)
        self.assertEqual(plan["strata_expert_memory_gb"], 8)
        self.assertEqual(plan["strata_context_tokens"], 8192)
        self.assertIn("--expert-memory-gb", plan["argv"])
        config = strata.frontend_config(strata.read_model(self.root), strata.installed_runtime(),
                                       expert_memory_gb=8, context_tokens=8192)
        self.assertEqual(config["args"][config["args"].index("--expert-memory") + 1], "8")
        self.assertEqual(config["args"][config["args"].index("--max-context") + 1], "8192")
        other = plan_start(None, "strata", load_recipes(), path=str(self.root),
                           strata_expert_memory_gb=9, strata_context_tokens=8192)
        self.assertNotEqual(plan["preview_hash"], other["preview_hash"])
        self.assertGreater(strata.memory_estimate(strata.read_model(self.root), 8, 131072),
                           plan["strata_memory_estimate_bytes"])

    def test_memory_options_refuse_invalid_numbers_and_unknown_tensor_types(self):
        self.tensor_model()
        for budget in (0, -1, float("nan"), float("inf"), True, 65, "8"):
            with self.subTest(budget=budget), self.assertRaises(strata.StrataError):
                strata.memory_estimate(strata.read_model(self.root), budget, 8192)
        for context in (0, 511, 131073, True, 1024.5):
            with self.subTest(context=context), self.assertRaises(strata.StrataError):
                strata.memory_estimate(strata.read_model(self.root), 8, context)

        first = Path(strata.read_model(self.root)["gguf"])
        data = first.read_bytes()
        # The first descriptor's type follows its rank and dimensions.
        from .test_gguf import _string
        start = data.index(_string("blk.0.ffn_up_exps.weight")) + len(_string("blk.0.ffn_up_exps.weight")) + 20
        first.write_bytes(data[:start] + struct.pack("<I", 999) + data[start + 4:])
        with self.assertRaises(strata.StrataError) as error:
            strata.memory_estimate(strata.read_model(self.root), 8, 8192)
        self.assertEqual(error.exception.code, "strata_memory_unknown")

    def test_metal_engine_receives_reviewed_arena_and_local_shard(self):
        self.tensor_model()
        model = strata.read_model(self.root)
        runtime = {"root": str(self.root), "engine": str(self.root / "strata"), "metal": True}
        config = strata.frontend_config(model, runtime, expert_memory_gb=8, decoding="lookup")
        self.assertEqual(config["env"]["STRATA_METAL_STREAM"], "1")
        self.assertEqual(config["env"]["STRATA_METAL_ARENA_GB"], "8")
        self.assertEqual(config["args"][config["args"].index("--ple-gguf") + 1], model["ple_gguf"])
        self.assertEqual(config["args"][config["args"].index("--prefill") + 1], "auto")
        self.assertEqual(config["args"][config["args"].index("--spec") + 1], "2")
        self.assertEqual(config["args"][config["args"].index("--suffix-draft") + 1], "1")
        self.assertNotIn("--expert-memory", config["args"])
        self.assertNotIn("--mtp", config["args"])

        resident = strata.frontend_config(model, runtime)
        self.assertEqual(resident["env"]["STRATA_METAL_STREAM"], "0")
        self.assertNotIn("STRATA_METAL_ARENA_GB", resident["env"])

    def test_eager_admission_refuses_unknown_and_insufficient_memory_before_spawn(self):
        self.tensor_model()
        self.installed()
        plan = plan_start(None, "strata", load_recipes(), path=str(self.root),
                          strata_expert_memory_gb=8, strata_context_tokens=8192)
        for available, code in ((None, "memory_unknown"), (1, "insufficient_headroom")):
            with self.subTest(available=available), patch("mlx_agent.jit_serve.available_memory_bytes", return_value=available):
                spawn = unittest.mock.Mock()
                with self.assertRaises(ServeError) as error:
                    serve.start_serve(plan, preview_hash=plan["preview_hash"], confirm=True, spawn=spawn)
                self.assertEqual(error.exception.code, code)
                spawn.assert_not_called()

    def test_paged_estimate_refuses_truncated_tensor_payload(self):
        self.tensor_model()
        model = strata.read_model(self.root)
        first = Path(model["gguf"])
        first.write_bytes(first.read_bytes()[:-100])
        with self.assertRaises(strata.StrataError) as error:
            strata.memory_estimate(model, 2, 8192)
        self.assertEqual(error.exception.code, "strata_memory_unknown")

    def test_jit_admission_uses_the_reviewed_budget_and_context(self):
        self.tensor_model()
        from mlx_agent import jit_serve
        model = strata.read_model(self.root)
        worker = jit_serve.ModelWorker({"local_path": str(self.root), "runtime": "strata",
            "worker_argv": [sys.executable, "strata_runtime.py", "--port", "{worker_port}"],
            "memory_state_dir": str(self.root / ".memory"),
            "strata_expert_memory_gb": 2, "strata_context_tokens": 8192,
            "strata_memory_estimate_bytes": strata.memory_estimate(model, 2, 8192),
            "strata_memory_growth_bytes": strata.memory_growth_allowance(model, 8192, 2),
            "memory_policy": {"minimum_headroom_gb": 2}})
        self.addCleanup(worker.close)
        required = strata.memory_estimate(strata.read_model(self.root), 2, 8192) + 2_000_000_000
        worker.memory_probe = lambda: required
        worker._check_memory()
        self.assertEqual(worker.memory_check["required_available_bytes"], required)
        worker.memory_probe = lambda: required - 1
        with self.assertRaises(jit_serve.GatewayError) as error:
            worker._check_memory()
        self.assertEqual(error.exception.code, "insufficient_headroom")

    def test_policy_context_is_refused_because_strata_sizes_its_own_context(self):
        self.tensor_model()
        self.installed()
        with self.assertRaises(ServeError) as error:
            plan_start(None, "strata", load_recipes(), path=str(self.root), jit=True,
                       memory_policy={"minimum_headroom_gb": 2, "context_tokens": 8192})
        self.assertIn("--strata-context-tokens", str(error.exception))
        from mlx_agent import jit_serve
        worker = jit_serve.ModelWorker({"local_path": str(self.root), "runtime": "strata", "strata_context_tokens": 8192})
        with self.assertRaises(jit_serve.GatewayError) as error:
            worker.configure({"minimum_headroom_gb": 2, "context_tokens": 8192})
        self.assertIn("--strata-context-tokens", str(error.exception))
        self.assertNotIn("context_tokens", worker.status()["memory_policy"])

    def test_standalone_helper_can_estimate_explicit_expert_budget(self):
        self.tensor_model()
        program = "import runpy,sys; m=runpy.run_path(sys.argv[1]); assert m[\"memory_estimate\"](m[\"read_model\"](sys.argv[2]), 2, 8192) > 0"
        result = subprocess.run([sys.executable, "-c", program, str(Path(strata.__file__).resolve()), str(self.root)],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "serving_runtime": "strata"}))

    def profile(self, **changes):
        value = {"schema_version": 1, "gguf": "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", "mtp": None}
        value.update(changes)
        (self.root / "strata-model.json").write_text(json.dumps(value))

    def test_existing_vq_pack_is_refused_without_changing_it(self):
        config = self.root / "config.json"
        config.write_text(json.dumps({"model_type": "qwen4_exp", "quantization": {"bits": 8}}))
        before = config.read_bytes()
        with self.assertRaises(strata.StrataError) as error:
            strata.read_model(self.root)
        self.assertEqual(error.exception.code, "strata_model_required")
        self.assertEqual(config.read_bytes(), before)

    def test_profile_cannot_supply_executable_or_escape_its_directory(self):
        for changes in ({"exe": "evil"}, {"gguf": "../model.gguf"}, {"gguf": "/model.gguf"}, {"schema_version": True}):
            with self.subTest(changes=changes):
                self.profile(**changes)
                with self.assertRaises(strata.StrataError):
                    strata.read_model(self.root)

    def test_incomplete_pair_is_refused(self):
        self.profile()
        first = self.root / "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
        first.parent.mkdir()
        first.write_bytes(b"GGUF")
        with self.assertRaises(strata.StrataError) as error:
            strata.read_model(self.root)
        self.assertEqual(error.exception.code, "strata_model_incomplete")

    def test_profile_refuses_symbolic_link_to_external_weights(self):
        self.profile()
        first = self.root / "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
        first.parent.mkdir()
        external = self.root / "external.gguf"
        external.write_bytes(b"GGUF")
        first.symlink_to(external)
        with self.assertRaises(strata.StrataError):
            strata.read_model(self.root)

    def test_uninstalled_runtime_has_an_actionable_error(self):
        with self.assertRaises(strata.StrataError) as error:
            strata.installed_runtime(self.root)
        self.assertEqual(error.exception.code, "strata_not_installed")

    def terminal_installation(self):
        runtime = self.root / "terminal"
        engine = self.root / "component/strata"
        for path in (runtime / "bin/strata", runtime / "python/bin/python3", runtime / "serve/server.py", runtime / "strata.py",
                     runtime / "tools/iq_pack.py", runtime / "tools/mtp_pack.py", engine,
                     engine.with_name("engine-component.json")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
            path.chmod(0o700)
        (runtime / "VERSION").write_text("0.1.94\n")
        component = {"ok": True, "usable": True, "engine": {"exe": str(engine), "platform": "macos-arm64",
                                                            "version": "0.1.94", "backend": "metal", "signed": True}}
        return runtime, engine, component

    def test_terminal_runtime_requires_signed_metal_and_binds_control_source(self):
        runtime, engine, component = self.terminal_installation()
        with patch.object(strata.subprocess, "run") as run:
            run.return_value.stdout = json.dumps(component)
            first = strata.installed_runtime(runtime)
            self.assertEqual(first["engine"], str(engine))
            self.assertIn("--full", run.call_args.args[0])
            self.assertEqual(run.call_args.args[0][0], str(runtime / "python/bin/python3"))
            (runtime / "serve/server.py").write_text("changed")
            self.assertNotEqual(first["fingerprint"], strata.installed_runtime(runtime)["fingerprint"])

            component["engine"]["signed"] = False
            run.return_value.stdout = json.dumps(component)
            with self.assertRaises(strata.StrataError) as error:
                strata.installed_runtime(runtime)
            self.assertEqual(error.exception.code, "strata_not_installed")

    def test_changed_terminal_launcher_is_rejected_before_the_component_probe(self):
        self.valid_model()
        runtime, engine, component = self.terminal_installation()
        with patch.dict(os.environ, {"MLX_AGENT_STRATA_ROOT": str(runtime)}), patch.object(strata.subprocess, "run") as run:
            run.return_value.stdout = json.dumps(component)
            plan = plan_start(None, "strata", load_recipes(), path=str(self.root), jit=True)
            argv = plan["worker_argv"]
            self.assertEqual(argv[argv.index("--reviewed-metal-engine") + 1], str(engine))
            argv[argv.index("{worker_port}")] = "0"
            (runtime / "bin/strata").write_text("changed")
            run.reset_mock()
            with patch.object(sys, "argv", argv[1:]), self.assertRaises(strata.StrataError) as error:
                strata.main()
            self.assertEqual(error.exception.code, "preview_stale")
            run.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "Strata worker shutdown uses POSIX signals")
    def test_terminating_metal_worker_reaps_packer_and_removes_partial_pack(self):
        self.valid_model()
        runtime, _, component = self.terminal_installation()
        python = runtime / "python/bin/python3"
        python.unlink()
        python.symlink_to(sys.executable)
        (runtime / "bin/strata").write_text('#!/bin/sh\nexec "$STRATA_PYTHON" "$(dirname "$0")/../strata.py" "$@"\n')
        (runtime / "strata.py").write_text(f"print({json.dumps(component)!r})\n")
        (runtime / "tools/iq_pack.py").write_text(
            "import json, os, sys, time\n"
            "from pathlib import Path\n"
            "pack = Path(sys.argv[sys.argv.index('--out') + 1])\n"
            "pack.mkdir()\n"
            "(pack / 'partial').touch()\n"
            "print(json.dumps([os.getpid(), str(pack)]), flush=True)\n"
            "time.sleep(30)\n"
        )
        temp = self.root / "worker-tmp"
        temp.mkdir()
        with patch.dict(os.environ, {"MLX_AGENT_STRATA_ROOT": str(runtime)}):
            plan = plan_start(None, "strata", load_recipes(), path=str(self.root), jit=True)
        argv = ["0" if value == "{worker_port}" else value for value in plan["worker_argv"]]
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env={**os.environ, "TMPDIR": str(temp)}, start_new_session=True) as worker:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(worker.stdout, selectors.EVENT_READ)
                    self.assertTrue(ready.select(10), "Metal worker never started packing")
                packer_pid, pack = json.loads(worker.stdout.readline())
                self.assertTrue((Path(pack) / "partial").is_file())
                worker.terminate()
                _, error = worker.communicate(timeout=5)
                self.assertEqual(list(temp.iterdir()), [], error)
                self.assertEqual(worker.returncode, 128 + signal.SIGTERM, error)
                with self.assertRaises(ProcessLookupError):
                    os.kill(packer_pid, 0)
            finally:
                if worker.poll() is None or list(temp.iterdir()):
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_source_change_changes_runtime_fingerprint(self):
        for folder in ("engine/strata_mlx", "http/serve", "http/tools"):
            (self.root / folder).mkdir(parents=True)
        source = self.root / "engine/strata_mlx/serve.py"
        source.write_text("original")
        first = strata.source_digest(self.root)
        source.write_text("modified")
        self.assertNotEqual(first, strata.source_digest(self.root))

    def valid_model(self):
        self.profile()
        weights = self.root / "Q2_0"
        weights.mkdir()
        for part in (1, 2):
            write_gguf(weights / f"Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-0000{part}-of-00002.gguf", architecture="qwen4exp")
        tokenizer = self.root / "tokenizer"
        tokenizer.mkdir()
        for name in ("vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"):
            (tokenizer / name).write_text("{}")

    def test_valid_local_pair_has_a_fingerprint_that_changes_with_assets(self):
        self.valid_model()
        model = strata.read_model(self.root)
        self.assertEqual(model["gguf"], str(self.root / "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"))
        (self.root / "tokenizer/vocab.json").write_text('{"a": 0}')
        self.assertNotEqual(model["fingerprint"], strata.read_model(self.root)["fingerprint"])

    def test_ngram_companion_may_omit_architecture_metadata(self):
        self.valid_model()
        companion = self.root / "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"
        companion.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
        self.assertEqual(strata.read_model(self.root)["root"], str(self.root))

    def test_disk_ngram_table_does_not_inflate_resident_memory_admission(self):
        self.valid_model()
        before = strata.read_model(self.root)
        companion = self.root / "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf"
        with companion.open("ab") as handle:
            handle.write(b"x" * 65536)
        after = strata.read_model(self.root)
        self.assertGreater(after["weight_bytes"], before["weight_bytes"])
        self.assertEqual(after["memory_estimate_bytes"], before["memory_estimate_bytes"])
        self.assertNotEqual(after["fingerprint"], before["fingerprint"])

    def test_standalone_jit_memory_admission_retains_headroom_and_unknown_memory_guards(self):
        self.tensor_model()
        from mlx_agent import jit_serve
        program = """
import runpy, sys
from pathlib import Path
module = runpy.run_path(sys.argv[1])
strata = runpy.run_path(sys.argv[3])
model = strata['read_model'](sys.argv[2])
estimate = strata['memory_estimate'](model, None, 131072)
growth = strata['memory_growth_allowance'](model, 131072, None)
worker = module['ModelWorker']({'local_path': sys.argv[2], 'runtime': 'strata',
                              'worker_argv': [sys.executable, 'strata_runtime.py', '--port', '{worker_port}'],
                              'memory_state_dir': str(Path(sys.argv[2]) / '.memory'),
                              'strata_memory_estimate_bytes': estimate, 'strata_memory_growth_bytes': growth,
                              'memory_policy': {'minimum_headroom_gb': 2}})
worker.memory_probe = lambda: 1 << 40
worker._check_memory()
assert worker.memory_check['required_available_bytes'] > 10_000_000_000
for available, code in ((100, 'insufficient_headroom'), (None, 'memory_unknown')):
    worker.memory_probe = lambda: available
    try:
        worker._check_memory()
    except module['GatewayError'] as error:
        assert error.code == code, error.code
    else:
        raise AssertionError('memory admission was bypassed')
worker.close()
"""
        result = subprocess.run([sys.executable, "-c", program, str(Path(jit_serve.__file__).resolve()), str(self.root),
                                str(Path(strata.__file__).resolve())],
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_frontend_receives_only_controlled_offline_engine_arguments(self):
        self.valid_model()
        model = strata.read_model(self.root)
        runtime = {"python": "/installed/python", "engine": "/installed/strata-mlx", "root": "/installed"}
        config = strata.frontend_config(model, runtime, speculation=False)
        self.assertEqual(config["exe"], runtime["engine"])
        self.assertEqual(config["args"][0], "--native")
        self.assertEqual(config["host"], "127.0.0.1")
        self.assertEqual(config["model_name"], model["root"])
        self.assertEqual(config["args"][config["args"].index("--spec") + 1], "1")
        self.assertEqual(config["args"][config["args"].index("--suffix-draft") + 1], "0")

    def test_frontend_never_inherits_unbudgeted_residency_defaults(self):
        self.valid_model()
        config = strata.frontend_config(strata.read_model(self.root),
            {"engine": "/engine", "root": "/runtime"})
        args = config["args"]
        for flag, value in (("--conversation-cache-mib", "0"), ("--keep-awake", "0"), ("--wired", "off")):
            self.assertIn(flag, args)
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_lookup_uses_target_verification_without_loading_draft_weights(self):
        self.tensor_model()
        self.installed()
        model = strata.read_model(self.root)
        model.update(mtp="/draft", mtp_bytes=5_000_000_000)
        config = strata.frontend_config(model, {"engine": "/engine", "root": "/runtime"}, decoding="lookup")
        self.assertNotIn("--mtp", config["args"])
        self.assertEqual(config["args"][config["args"].index("--spec") + 1], "1")
        self.assertEqual(config["args"][config["args"].index("--suffix-draft") + 1], "1")
        plan = plan_start(None, "strata", load_recipes(), path=str(self.root), strata_decoding="lookup", jit=True)
        plain = plan_start(None, "strata", load_recipes(), path=str(self.root), jit=True)
        self.assertEqual(plan["strata_decoding"], "lookup")
        self.assertEqual(plan["strata_memory_estimate_bytes"], plain["strata_memory_estimate_bytes"])
        self.assertNotEqual(plan["preview_hash"], plain["preview_hash"])
        self.assertEqual(plan["worker_argv"][plan["worker_argv"].index("--decoding") + 1], "lookup")
        from mlx_agent.jit_serve import ModelWorker
        worker = ModelWorker(dict(plan, local_path=str(self.root)))
        self.assertEqual(worker.status()["strata_decoding"], "lookup")
        self.assertFalse(worker._strata_speculation())

    def test_explicit_mtp_requires_assets_and_legacy_on_preserves_lookup_fallback(self):
        self.valid_model()
        model = strata.read_model(self.root)
        self.assertEqual(strata.resolve_decoding(model, True), "lookup")
        self.assertEqual(strata.resolve_decoding(model, False), "plain")
        for mode in ("mtp", "unknown", True, 1):
            with self.subTest(mode=mode), self.assertRaises(strata.StrataError):
                strata.resolve_decoding(model, decoding=mode)
        model["mtp"] = "/draft"
        self.assertEqual(strata.resolve_decoding(model, True), "mtp")
        config = strata.frontend_config(model, {"engine": "/engine", "root": "/runtime"}, decoding="mtp")
        self.assertIn("--mtp", config["args"])
        with self.assertRaises(strata.StrataError):
            strata.resolve_decoding(model, True, "lookup")

    def test_saved_profile_launch_binds_settings_and_explicit_overrides(self):
        import io
        from contextlib import redirect_stdout
        from mlx_agent.cli import main
        self.tensor_model()
        self.installed()
        def run(args):
            output = io.StringIO()
            with redirect_stdout(output):
                code = main(["serve", *args, "--json"])
            return code, json.loads(output.getvalue())
        code, result = run(["profile", "save", "unity", "--receipts-dir", str(self.root),
            "--memory-budget-gb", "20", "--min-headroom-gb", "32", "--strata-decoding", "lookup"])
        self.assertEqual(code, 0, result)
        args = ["start", "--runtime", "strata", "--path", str(self.root), "--jit", "--profile", "unity",
                "--receipts-dir", str(self.root)]
        code, result = run(args)
        self.assertEqual(code, 2)
        plan = result["data"]["plan"]
        self.assertEqual(plan["memory_policy"]["model_memory_budget_gb"], 20)
        self.assertEqual(plan["memory_policy"]["minimum_headroom_gb"], 32)
        self.assertEqual(plan["strata_decoding"], "lookup")
        _, other = run(args + ["--memory-budget-gb", "24", "--strata-decoding", "plain", "--idle-timeout", "0"])
        changed = other["data"]["plan"]
        self.assertEqual(changed["memory_policy"]["model_memory_budget_gb"], 24)
        self.assertEqual(changed["memory_policy"]["idle_timeout_seconds"], 0)
        self.assertEqual(changed["strata_decoding"], "plain")
        self.assertNotEqual(plan["preview_hash"], changed["preview_hash"])
        _, legacy = run(args + ["--strata-speculation", "off"])
        self.assertEqual(legacy["data"]["plan"]["strata_decoding"], "plain")
        for command in (["list"], ["show", "unity"], ["delete", "unity"]):
            code, result = run(["profile", *command, "--receipts-dir", str(self.root)])
            self.assertEqual(code, 0, result)
        code, result = run(["profile", "save", "default", "--receipts-dir", str(self.root),
            "--memory-budget-gb", "20", "--min-headroom-gb", "32"])
        self.assertEqual(code, 0, result)
        self.assertNotIn("strata_decoding", result["data"]["settings"])
        _, default = run(["start", "--runtime", "strata", "--path", str(self.root), "--jit",
                          "--profile", "default", "--receipts-dir", str(self.root)])
        self.assertEqual(default["data"]["plan"]["strata_decoding"], "plain")

    def test_previous_pinned_installation_remains_source_verified(self):
        runtime = self.installed()
        marker = json.loads((runtime / strata.INSTALL_MARKER).read_text())
        marker.update(engine_revision="ac0523f51c9935805904de889747d2b4ce011516",
                      http_revision="a0116b2782a5b82622358c04a06496485d12b2d6")
        (runtime / strata.INSTALL_MARKER).write_text(json.dumps(marker))
        self.assertEqual(strata.installed_runtime(runtime)["engine"], str(runtime / "strata-mlx"))
        (runtime / "engine/strata_mlx/serve.py").write_text("changed")
        with self.assertRaises(strata.StrataError):
            strata.installed_runtime(runtime)

    def test_unrelated_strata_on_path_preserves_the_cached_runtime(self):
        runtime = self.installed(self.root / ".cache/mlx-agent/strata")
        executable = self.root / "bin/strata"
        executable.parent.mkdir()
        executable.write_text("#!/bin/sh\nexit 1\n")
        executable.chmod(0o700)
        with patch.dict(os.environ, {"HOME": str(self.root), "PATH": str(executable.parent)}):
            del os.environ["MLX_AGENT_STRATA_ROOT"]
            self.assertEqual(strata.installed_runtime()["root"], str(runtime))

    def installed(self, runtime=None):
        if runtime is None:
            runtime = self.root / "runtime"
        for folder in ("engine/strata_mlx", "engine/.venv/bin", "http/serve", "http/tools"):
            (runtime / folder).mkdir(parents=True, exist_ok=True)
        for source in ("engine/strata_mlx/serve.py", "http/serve/server.py", "http/tools/strata_tokenizer.py"):
            (runtime / source).write_text("# pinned source")
        (runtime / "engine/.venv/bin/python").symlink_to(sys.executable)
        (runtime / "strata-mlx").write_text(strata.engine_launcher(runtime))
        (runtime / "strata-mlx").chmod(0o700)
        marker = {"engine_revision": strata.ENGINE_REVISION, "http_revision": strata.HTTP_REVISION,
                  "source_sha256": strata.source_digest(runtime)}
        (runtime / strata.INSTALL_MARKER).write_text(json.dumps(marker))
        self.environment = patch.dict(os.environ, {"MLX_AGENT_STRATA_ROOT": str(runtime)})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        return runtime

    def test_auto_selects_strata_only_for_an_explicit_valid_local_profile(self):
        self.valid_model()
        runtime = self.installed()
        resolved, executable = resolve_serve_runtime(None, str(self.root), "auto", load_recipes())
        self.assertEqual(resolved, "strata")
        self.assertEqual(executable, str(runtime / "engine/.venv/bin/python"))

    def test_strata_plan_binds_model_runtime_and_speculation_to_preview(self):
        self.valid_model()
        self.installed()
        plan = plan_start(None, "strata", load_recipes(), path=str(self.root), strata_speculation=True)
        off = plan_start(None, "strata", load_recipes(), path=str(self.root), strata_speculation=False)
        default = plan_start(None, "strata", load_recipes(), path=str(self.root))
        self.assertFalse(default["strata_speculation"])
        self.assertEqual(default["preview_hash"], off["preview_hash"])
        self.assertNotEqual(plan["preview_hash"], off["preview_hash"])
        self.assertEqual(plan["runtime"], "strata")
        self.assertEqual(plan["weight_format"], "gguf")
        self.assertEqual(plan["weight_quantization"], "GSQ-RCO Q2_0")
        self.assertTrue(plan["weights_preserved"])
        self.assertIn("--expected-model-fingerprint", plan["argv"])
        self.assertIn("--expected-runtime-fingerprint", plan["argv"])
        self.assertEqual(plan["bind"], "127.0.0.1")
        self.assertEqual(plan["readiness_deadline"], 900)
        (self.root / "tokenizer/vocab.json").write_text('{"b": 1}')
        changed = plan_start(None, "strata", load_recipes(), path=str(self.root))
        self.assertNotEqual(plan["preview_hash"], changed["preview_hash"])

    def test_jit_preserves_strata_adapter_and_reviewed_assets(self):
        self.valid_model()
        self.installed()
        plan = plan_start(None, "strata", load_recipes(), path=str(self.root), jit=True)
        self.assertIn("strata_runtime.py", " ".join(plan["worker_argv"]))
        self.assertIn("--expected-model-fingerprint", plan["worker_argv"])
        self.assertEqual(plan["worker_argv"][plan["worker_argv"].index("--host") + 1], "127.0.0.1")

    def test_strata_refuses_repo_ids_and_lora_without_downloading(self):
        self.valid_model()
        self.installed()
        for arguments in ({"repo": "Qwen/Qwen3.8-Flash-Next"}, {"repo": None, "path": str(self.root), "adapter_path": "/adapter"}):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ServeError):
                    plan_start(runtime="strata", recipes=load_recipes(), **arguments)

    def test_inventory_includes_a_valid_profile_and_excludes_a_changed_one(self):
        self.valid_model()
        self.assertEqual([item["runtime"] for item in scan_mlx_outputs([self.root])], ["strata"])
        (self.root / "tokenizer/vocab.json").unlink()
        self.assertEqual(scan_mlx_outputs([self.root]), [])

    def test_prepared_profile_shards_are_not_separate_conversion_candidates(self):
        self.valid_model()
        self.assertEqual(scan_gguf([self.root]), [])

    def test_exited_child_ends_readiness_wait_without_waiting_for_full_deadline(self):
        with patch.object(serve.os, "waitpid", return_value=(42, 256)), patch.object(serve.urllib.request, "build_opener") as opener:
            self.assertFalse(serve._default_readiness("http://127.0.0.1:8084/v1/models", 900, child_pid=42))
            opener.return_value.open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
