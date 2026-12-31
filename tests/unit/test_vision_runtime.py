import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator
from mlx_agent import vision_runtime
from mlx_agent.serve import ServeError, load_recipes, plan_start, start_serve, status_serve


class VisionRuntimeTests(unittest.TestCase):
    def environment(self, root):
        prefix = Path(root)/"backend"
        (prefix/"bin").mkdir(parents=True)
        python = prefix/"bin/python"
        python.write_text("")
        python.chmod(0o755)
        (prefix/"pyvenv.cfg").write_text("include-system-site-packages = false\n")
        entry = prefix/"bin/mlx_vlm.server"
        entry.write_text("#!"+str(python)+"\n")
        entry.chmod(0o755)
        site = prefix/"lib/python3.12/site-packages"
        site.mkdir(parents=True)
        for name, version in vision_runtime.VERSIONS.items():
            folder = site/(name.replace("-", "_")+"-"+version+".dist-info")
            folder.mkdir()
            (folder/"METADATA").write_text("Metadata-Version: 2.1\nName: "+name+"\nVersion: "+version+"\n")
        sources = {}
        for name in vision_runtime.UPSTREAM_SOURCES:
            path = site/"mlx_vlm"/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# fixture "+name)
            sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return entry, python, sources

    def test_eligibility_distinguishes_source_and_version_mismatches_without_paths(self):
        from mlx_agent.host import runtime_eligibility
        with TemporaryDirectory() as root:
            entry, _, _ = self.environment(root)
            report = runtime_eligibility(text="missing-runtime", vision=str(entry))
            self.assertEqual(report["shared_prefix_cache"]["reason"], "runtime_unavailable")
            self.assertEqual(report["vision_cache"]["reason"], "source_mismatch")
            self.assertNotIn(root, json.dumps(report))
            site = entry.parent.parent / "lib/python3.12/site-packages"
            next(site.glob("mlx_vlm-*/METADATA")).write_text("Name: mlx-vlm\nVersion: 0.0\n")
            report = runtime_eligibility(text="missing-runtime", vision=str(entry))
            self.assertEqual(report["vision_cache"]["reason"], "version_mismatch")
            self.assertEqual(report["vision_cache"]["version_mismatches"], ["mlx-vlm"])

    def test_preview_reads_isolated_metadata_and_binds_source_without_running_python(self):
        with TemporaryDirectory() as root:
            entry, python, sources = self.environment(root)
            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources):
                profile = vision_runtime.identity(str(entry))
                self.assertEqual(profile["versions"], vision_runtime.VERSIONS)
                self.assertEqual(vision_runtime.interpreter(str(entry)), str(python))
                self.assertTrue(vision_runtime.available(profile))
                plan = plan_start("pub/model", "mlx-vlm", load_recipes(), runtime_executable=str(entry), vision_cache=True)
                self.assertEqual(plan["vision_profile"]["fingerprint"], profile["fingerprint"])
                self.assertEqual(plan["argv"][:3], [str(python), "-I", "-B"])
                self.assertIn("--feature-cache", plan["argv"])
                (entry.parent.parent/"lib/python3.12/site-packages/mlx_vlm/server/generation.py").write_text("# changed")
                with self.assertRaises(ServeError) as caught:
                    start_serve(plan, confirm=True, preview_hash=plan["preview_hash"])
                self.assertEqual(caught.exception.code, "vision_profile_changed")

    def test_foreign_entrypoint_and_unknown_runtime_keep_native_arguments(self):
        with TemporaryDirectory() as root:
            entry, _, sources = self.environment(root)
            entry.write_text("#!/other/python\n")
            self.assertIsNone(vision_runtime.interpreter(str(entry)))
            plan = plan_start("pub/model", "mlx-vlm", load_recipes(), runtime_executable=str(entry), vision_cache=True)
            self.assertFalse(plan["vision_profile"]["adapter_enabled"])
            self.assertEqual(plan["argv"][0], str(entry))
            with self.assertRaises(ServeError):
                plan_start("pub/model", "mlx_lm", load_recipes(), vision_cache=True)

    def test_unreadable_moondream3_processor_keeps_qwen_cache_available(self):
        with TemporaryDirectory() as root:
            entry, _, sources = self.environment(root)
            site = entry.parent.parent / "lib/python3.12/site-packages"
            processor = site / "mlx_vlm" / vision_runtime.MOONDREAM3_PROCESSOR_SOURCE
            processor.parent.mkdir(parents=True)
            processor.write_text("class Moondream3Processor: pass\n")
            read_bytes = Path.read_bytes

            def read_source(path):
                if path == processor:
                    raise PermissionError(path)
                return read_bytes(path)

            with patch.object(Path, "read_bytes", read_source), patch.object(vision_runtime, "UPSTREAM_SOURCES", sources):
                plan = plan_start("pub/model", "mlx-vlm", load_recipes(), runtime_executable=str(entry), vision_cache=True)

            self.assertTrue(plan["vision_profile"]["adapter_enabled"])
            self.assertEqual(plan["vision_profile"]["runtime_sources"], sources)
            self.assertIn("--feature-cache", plan["argv"])

    def test_jit_receipt_and_status_retain_the_reviewed_profile(self):
        from tests.unit.test_serve import _isolate_ownership
        _isolate_ownership(self)
        with TemporaryDirectory() as root:
            entry, python, sources = self.environment(root)
            model = Path(root)/"model"
            model.mkdir()
            (model/"config.json").write_text("{}")
            (model/"model.safetensors").write_bytes(b"fixture")
            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources):
                plan = plan_start(None, "mlx-vlm", load_recipes(), path=str(model), jit=True,
                    receipts_dir=root, runtime_executable=str(entry), vision_cache=True)
                self.assertEqual(plan["worker_argv"][:3], [str(python), "-I", "-B"])
                result = start_serve(plan, receipts_dir=root, confirm=True, preview_hash=plan["preview_hash"],
                    which=lambda _: "/python", port_free=lambda _: True, spawn=lambda *_: 4242, readiness=lambda *_: True)
                receipt = result["receipt"]
                self.assertEqual(receipt["vision_profile"], plan["vision_profile"])
                schema = json.loads((Path(__file__).resolve().parents[2]/"schemas/serve-receipt.schema.json").read_text())
                Draft202012Validator(schema).validate(receipt)
                rows = status_serve(root, pid_alive=lambda _: True)
                self.assertEqual(rows[0]["vision_profile"], plan["vision_profile"])

    def test_worker_rejects_stale_source_before_importing_gpu_dependencies(self):
        with self.assertRaises(SystemExit), patch.dict(sys.modules, {"mlx": None, "mlx_vlm": None}):
            vision_runtime.main(["--runtime-executable", "/missing/mlx_vlm.server", "--expected-vision-fingerprint", "stale"])

    def test_dependency_skew_leaves_the_native_entrypoint_unchanged(self):
        with TemporaryDirectory() as root:
            entry, _, sources = self.environment(root)
            metadata = next(entry.parent.parent.glob("lib/*/site-packages/mlx_vlm-*.dist-info/METADATA"))
            metadata.write_text("Name: mlx-vlm\nVersion: 0.7.5\n")
            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources):
                plan = plan_start("pub/model", "mlx-vlm", load_recipes(), runtime_executable=str(entry), vision_cache=True)
            self.assertFalse(plan["vision_profile"]["adapter_enabled"])
            self.assertEqual(plan["argv"][0], str(entry))

    def test_worker_restores_native_loader_and_preserves_arguments_on_error(self):
        with TemporaryDirectory() as root:
            entry, _, sources = self.environment(root)
            model, processor = object(), object()
            original = lambda *args, **kwargs: (model, processor)
            generation = SimpleNamespace(load=original)
            observed = []
            def run():
                observed.append(sys.argv[1:])
                self.assertEqual(generation.load("local", None), (model, processor))
                raise RuntimeError("server stopped")
            server = SimpleNamespace(main=run)
            modules = {"mlx_vlm": SimpleNamespace(server=server), "mlx_vlm.server": SimpleNamespace(generation=generation)}
            previous = sys.argv
            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources), patch.dict(sys.modules, modules), \
                    patch("mlx_agent._vision_cache.apply", return_value=True) as adapted, patch.object(sys, "platform", "darwin"):
                fingerprint = vision_runtime.identity(str(entry))["fingerprint"]
                with self.assertRaises(RuntimeError):
                    vision_runtime.main(["--runtime-executable", str(entry), "--expected-vision-fingerprint", fingerprint,
                                         "--feature-cache", "--model", "local", "--port", "8083"])
                adapted.assert_called_once_with(model)
            self.assertIs(generation.load, original)
            self.assertIs(sys.argv, previous)
            self.assertEqual(observed, [["--model", "local", "--port", "8083"]])

    def test_moondream3_requests_use_the_query_layout(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=True):
                self.seen = (text, add_special_tokens)
                return [41] * len(text.split())
        tokenizer = Tokenizer()
        ids, mask = vision_runtime.moondream3_rows(tokenizer, "Capital of France?", image=False)
        self.assertEqual(ids, [[0, 1, 15381, 2, 41, 41, 41, 3]])
        self.assertEqual(mask, [[1] * 8])
        self.assertEqual(tokenizer.seen, ("Capital of France?", False))
        ids, mask = vision_runtime.moondream3_rows(tokenizer, ["What is this?", "Color?"], image=True)
        self.assertEqual(ids[0], [0] + [0] * 729 + [1, 15381, 2, 41, 41, 41, 3])
        self.assertEqual(ids[1], [0, 0] + [0] + [0] * 729 + [1, 15381, 2, 41, 3])
        self.assertEqual(mask[1], [0, 0] + [1] * 735)

    def test_moondream3_worker_preserves_other_processors_image_inputs(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return [41]

        class Moondream3Processor:
            tokenizer = Tokenizer()

        image_tokens = [[151652, 151655, 151653]]

        def native(processor, images=None, prompts=None):
            return {"input_ids": image_tokens}

        core = SimpleNamespace(array=lambda rows, dtype: rows, int32="int32")
        modules = {"mlx": SimpleNamespace(core=core), "mlx.core": core,
                   "mlx_vlm.models.moondream3.processing_moondream3":
                       SimpleNamespace(Moondream3Processor=Moondream3Processor)}
        with patch.dict(sys.modules, modules):
            prepare = vision_runtime.moondream3_inputs(native)
            image = [object()]
            other_processor = SimpleNamespace(tokenizer=Tokenizer())
            self.assertEqual(prepare(other_processor, image, prompts="Color?"), {"input_ids": image_tokens})
            result = prepare(Moondream3Processor(), image, prompts="Color?")
            self.assertEqual(result["input_ids"], [[0] * 730 + [1, 15381, 2, 41, 3]])
            self.assertEqual(result["attention_mask"], [[1] * 735])

    def test_moondream3_worker_binds_every_route_and_restores_it(self):
        with TemporaryDirectory() as root:
            entry, _, sources = self.environment(root)
            native = lambda *args, **kwargs: {}
            utils = SimpleNamespace(__name__="mlx_vlm.utils", prepare_inputs=native)
            generation = SimpleNamespace(__name__="mlx_vlm.server.generation", load=None, prepare_inputs=native)
            routes = SimpleNamespace(__name__="mlx_vlm.server.openai", prepare_inputs=native)
            bound = []
            def run():
                bound.extend([generation.prepare_inputs, routes.prepare_inputs, utils.prepare_inputs])
            modules = {"mlx_vlm": SimpleNamespace(server=SimpleNamespace(main=run), utils=utils),
                       "mlx_vlm.utils": utils, "mlx_vlm.server": SimpleNamespace(generation=generation),
                       "mlx_vlm.server.generation": generation, "mlx_vlm.server.openai": routes}
            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources), patch.dict(sys.modules, modules):
                fingerprint = vision_runtime.identity(str(entry))["fingerprint"]
                vision_runtime.main(["--runtime-executable", str(entry), "--expected-vision-fingerprint", fingerprint,
                                     "--prompt-format", "moondream3", "--model", "local"])
            self.assertEqual(len(bound), 3)
            self.assertTrue(all(function is not native and function is bound[0] for function in bound))
            self.assertIs(generation.prepare_inputs, native)
            self.assertIs(routes.prepare_inputs, native)
            self.assertIs(utils.prepare_inputs, native)

    def test_moondream3_serves_through_the_query_layout_without_feature_reuse(self):
        with TemporaryDirectory() as root:
            entry, python, _ = self.environment(root)
            model = Path(root)/"moondream"
            model.mkdir()
            (model/"model.safetensors").write_bytes(b"fixture")
            for model_type in ("moondream3", "Moondream3"):
                with self.subTest(model_type=model_type):
                    (model/"config.json").write_text(json.dumps({"model_type": model_type}))
                    plan = plan_start(None, "mlx-vlm", load_recipes(), path=str(model), runtime_executable=str(entry))
                    self.assertEqual(plan["argv"][:3], [str(python), "-I", "-B"])
                    self.assertEqual(plan["argv"][plan["argv"].index("--prompt-format") + 1], "moondream3")
                    self.assertNotIn("--feature-cache", plan["argv"])
                    self.assertNotIn("vision_profile", plan)
            (model/"config.json").write_text('{"model_type": "qwen3_vl"}')
            plan = plan_start(None, "mlx-vlm", load_recipes(), path=str(model), runtime_executable=str(entry))
            self.assertEqual(plan["argv"][0], str(entry))

    def test_eager_mlx_vlm_prepares_for_moondream3_after_starting_qwen(self):
        from mlx_agent.serve import _argv_matches

        with TemporaryDirectory() as root:
            entry, python, sources = self.environment(root)
            site = entry.parent.parent / "lib/python3.12/site-packages"
            processor = site / "mlx_vlm/models/moondream3/processing_moondream3.py"
            processor.parent.mkdir(parents=True)
            processor.write_text("class Moondream3Processor: pass\n")
            model = Path(root) / "qwen"
            model.mkdir()
            (model / "config.json").write_text('{"model_type": "qwen3_vl"}')
            (model / "model.safetensors").write_bytes(b"fixture")
            recipes = load_recipes()

            eager = plan_start(None, "mlx-vlm", recipes, path=str(model), runtime_executable=str(entry))
            launcher = str(Path(vision_runtime.__file__).resolve())
            self.assertEqual(eager["argv"][:4], [str(python), "-I", "-B", launcher])
            self.assertEqual(eager["argv"][-6:], ["--model", str(model), "--port", "8083", "--host", "127.0.0.1"])
            index = eager["argv"].index("--prompt-format")
            self.assertEqual(eager["argv"][index + 1], "moondream3")
            self.assertNotIn("--feature-cache", eager["argv"])
            command = " ".join(eager["argv"])
            self.assertTrue(_argv_matches(eager, command))
            self.assertFalse(_argv_matches(eager, command.replace(launcher, "/other/server.py")))

            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources):
                cached = plan_start(None, "mlx-vlm", recipes, path=str(model), runtime_executable=str(entry),
                                    vision_cache=True)
            self.assertIn("--feature-cache", cached["argv"])
            self.assertTrue(cached["vision_profile"]["adapter_enabled"])

            jit = plan_start(None, "mlx-vlm", recipes, path=str(model), runtime_executable=str(entry),
                             jit=True, receipts_dir=root)
            self.assertEqual(jit["worker_argv"][0], str(entry))
            self.assertNotIn("--prompt-format", jit["worker_argv"])

    def test_moondream3_preview_accepts_pip_launcher_in_path_with_spaces(self):
        with TemporaryDirectory() as root:
            entry, python, _ = self.environment(Path(root)/"data home")
            launcher = "#!/bin/sh\n'''exec' \"{}\" \"$0\" \"$@\"\n' '''\n"
            entry.write_text(launcher.format(python))
            model = Path(root)/"model"
            model.mkdir()
            (model/"config.json").write_text('{"model_type": "moondream3"}')
            (model/"model.safetensors").write_bytes(b"fixture")
            plan = plan_start(None, "mlx-vlm", load_recipes(), path=str(model), runtime_executable=str(entry))
            self.assertEqual(plan["argv"][:3], [str(python), "-I", "-B"])
            self.assertIn("--prompt-format", plan["argv"])
            entry.write_text(launcher.format(python.with_name("other-python")))
            self.assertIsNone(vision_runtime.interpreter(str(entry)))

    def test_eager_cached_repo_matches_the_reviewed_snapshot_argument(self):
        from mlx_agent.serve import _argv_matches

        with TemporaryDirectory() as root:
            entry, python, sources = self.environment(root)
            snapshot = Path(root) / "models--pub--model" / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text('{"model_type": "qwen3_vl"}')
            with patch.object(vision_runtime, "UPSTREAM_SOURCES", sources):
                plan = plan_start("pub/model", "mlx-vlm", load_recipes(), runtime_executable=str(entry),
                                  hf_cache=root, vision_cache=True)

            argv = plan["argv"]
            self.assertEqual(argv[:4], [str(python), "-I", "-B", str(Path(vision_runtime.__file__).resolve())])
            self.assertEqual(argv[argv.index("--model") + 1], str(snapshot))
            self.assertEqual(plan["repo"], "pub/model")
            command = " ".join(argv)
            self.assertTrue(_argv_matches(plan, command))
            self.assertFalse(_argv_matches(plan, command.replace(str(snapshot), str(snapshot) + "-other")))
            self.assertFalse(_argv_matches(plan, command.replace(str(snapshot), plan["repo"])))
