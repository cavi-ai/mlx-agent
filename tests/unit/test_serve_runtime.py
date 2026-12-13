import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent import backends
from mlx_agent.backends import load_manifests
from mlx_agent.serve import ServeError, load_recipes, plan_start, resolve_serve_runtime
from .backend_fixtures import synthetic_manifests, synthetic_registries


class ServeRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.manifests = synthetic_manifests()
        # A specialized loader is declared by its backend, never remote code.
        self.manifests["mlx-vlm"]["registry"]["vision_language"]["model_types"].append("prism_hadamard_qwen35")
        self.registries = synthetic_registries(self.manifests, ("mlx-lm", "mlx-vlm"))

    def resolve(self, runtime="auto"):
        return resolve_serve_runtime(None, str(self.model), runtime, load_recipes(),
                                     manifests=self.manifests, registries=self.registries,
                                     backend_root=self.root / "backends")

    def config(self, value):
        (self.model / "config.json").write_text(json.dumps(value))

    def test_prism_uses_declared_isolated_backend_without_executing_repo_code(self):
        self.config({"model_type": "prism_hadamard_qwen35", "requires_runtime": "runtime/artifact.py"})
        runtime, executable = self.resolve()
        self.assertEqual(runtime, "mlx-vlm")
        self.assertEqual(executable, str(self.root / "backends/mlx-vlm/bin/mlx_vlm.server"))

    def test_text_model_keeps_builtin_and_vision_uses_vlm(self):
        self.config({"model_type": "llama"})
        self.assertEqual(self.resolve()[0], "mlx_lm")
        self.config({"model_type": "llama", "vision_config": {}})
        self.assertEqual(self.resolve()[0], "mlx-vlm")

    def test_auto_refuses_missing_and_unknown_configs(self):
        for value in (None, {"model_type": "unimplemented"}, {"model_type": "whisper"}):
            if value is not None:
                self.config(value)
            with self.assertRaises(ServeError):
                self.resolve()

    def test_explicit_runtime_remains_available_but_rejects_known_mismatch(self):
        self.assertEqual(self.resolve("mlx_lm")[0], "mlx_lm")
        self.config({"model_type": "prism_hadamard_qwen35"})
        with self.assertRaises(ServeError) as caught:
            self.resolve("mlx_lm")
        self.assertEqual(caught.exception.code, "unsupported_runtime")

    def test_explicit_runtime_handles_non_object_config_without_a_traceback(self):
        self.config(["invalid config document"])
        self.assertEqual(self.resolve("mlx_lm")[0], "mlx_lm")
        with self.assertRaises(ServeError) as caught:
            self.resolve()
        self.assertEqual(caught.exception.code, "model_config_unavailable")

    def test_explicit_text_preview_ignores_unreadable_vision_backend(self):
        from mlx_agent.cli import main

        self.config({"model_type": "qwen2"})
        (self.model / "model.safetensors").write_bytes(b"weights")

        def installed(manifest, *args):
            if manifest["id"] == "mlx-vlm":
                raise PermissionError("vision backend is unreadable")
            return False

        with patch.object(backends, "is_installed", side_effect=installed):
            for runtime in ("mlx_lm", "mlx-vlm"):
                output = StringIO()
                with redirect_stdout(output):
                    code = main(["serve", "start", "--runtime", runtime, "--path", str(self.model),
                                 "--receipts-dir", str(self.root), "--json"])
                self.assertEqual(code, 2)
                result = json.loads(output.getvalue())
                if runtime == "mlx_lm":
                    self.assertEqual(result["status"], "ok")
                    self.assertTrue(result["data"]["requires_confirmation"])
                    self.assertEqual(result["data"]["plan"]["runtime"], runtime)
                else:
                    self.assertEqual(result["error"]["code"], "serve_failed")
                    self.assertIn("vision backend is unreadable", result["error"]["message"])

    def test_explicit_vision_probes_only_its_live_registry(self):
        manifest = self.manifests["mlx-vlm"]
        target = backends.backend_target(manifest, self.root)
        (target / "bin").mkdir(parents=True)
        (target / "bin/python").touch()
        (target / backends.INSTALL_MARKER).write_text(json.dumps({"id": "mlx-vlm", "version": manifest["version"]}))
        models = target / "lib/python3.12/site-packages/mlx_vlm/models"
        models.mkdir(parents=True)
        (models / "new_model.py").write_text("class Model: pass")
        self.config({"model_type": "new_model"})
        with patch.object(backends, "is_installed", wraps=backends.is_installed) as probe:
            runtime, executable = resolve_serve_runtime(None, str(self.model), "mlx-vlm", load_recipes(),
                                                       manifests=self.manifests, backend_root=self.root)
        self.assertEqual([call.args[0]["id"] for call in probe.call_args_list], ["mlx-vlm"])
        self.assertEqual((runtime, executable), ("mlx-vlm", str(target / "bin/mlx_vlm.server")))

    def test_explicit_runtime_reports_missing_manifest_without_model_metadata(self):
        from mlx_agent.cli import main

        output = StringIO()
        with patch.object(backends, "load_manifests", return_value={}), redirect_stdout(output):
            code = main(["serve", "start", "--runtime", "mlx_lm", "--path", str(self.model), "--json"])
        self.assertEqual(code, 2)
        error = json.loads(output.getvalue())["error"]
        self.assertEqual(error["code"], "manifest_invalid")
        self.assertIn("mlx-lm", error["message"])

    def test_missing_backend_never_falls_back_to_an_unmanaged_executable(self):
        self.config({"model_type": "prism_hadamard_qwen35"})
        self.registries["mlx-vlm"]["installed"] = False
        with self.assertRaises(ServeError) as caught:
            self.resolve()
        self.assertEqual(caught.exception.code, "runtime_not_installed")

    def test_inkling_uses_the_standard_managed_vision_backend(self):
        self.config({"model_type": "inkling2_loop", "vision_config": {}})
        self.manifests["mlx-vlm"] = load_manifests()["mlx-vlm"]
        self.registries = synthetic_registries(self.manifests, ("mlx-vlm",))
        for requested in ("auto", "mlx-vlm"):
            with self.subTest(requested=requested):
                self.assertEqual(self.resolve(requested), (
                    "mlx-vlm", str(self.root / "backends/mlx-vlm/bin/mlx_vlm.server"),
                ))

    def test_resolved_executable_is_bound_in_eager_and_jit_preview(self):
        self.config({"model_type": "prism_hadamard_qwen35"})
        (self.model / "model.safetensors").write_bytes(b"weights")
        runtime, executable = self.resolve()
        for jit in (False, True):
            plan = plan_start(None, runtime, load_recipes(), path=str(self.model), jit=jit,
                              runtime_executable=executable, receipts_dir=self.root)
            self.assertEqual(plan["worker_argv" if jit else "argv"][0], executable)
            argv = plan["worker_argv" if jit else "argv"]
            self.assertEqual(argv.count("--host"), 1)
            self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
            other = plan_start(None, runtime, load_recipes(), path=str(self.model), jit=jit,
                               runtime_executable=executable + ".changed", receipts_dir=self.root)
            self.assertNotEqual(plan["preview_hash"], other["preview_hash"])
