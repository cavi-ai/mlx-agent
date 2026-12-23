import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent.backends import (
    BackendError,
    INSTALL_MARKER,
    PORT_MARKER,
    PORTS_DIR,
    backend_environment,
    backend_python,
    backend_target,
    backends_root,
    choose_backend,
    component_matches,
    conversion_bits,
    is_installed,
    is_vision_type,
    load_manifests,
    load_registries,
    lookup,
    lookup_squashed,
    probe_sources_from_directory,
    port_bits,
    port_converter,
    port_downloads,
    port_files,
    port_for_files,
    port_is_prompted,
    port_requirements,
    probe_sources_from_wheel,
    quantize_rule,
    registry_from_sources,
    spawn_with_env,
    sync_ports,
    with_ports,
)

from .backend_fixtures import synthetic_manifests, synthetic_registries

AUDIO_SOURCES = {
    "stt/models/whisper/__init__.py": "from .whisper import Model, ModelConfig\n",
    "stt/models/voxtral_realtime/__init__.py": "from .voxtral_realtime import Model\n",
    "stt/models/helpers/__init__.py": "from .x import Helper\n",
    "stt/models/base.py": "class BaseModelArgs:\n    pass\n",
    "stt/models/_private/__init__.py": "from .x import Model\n",
    "stt/utils.py": "MODEL_REMAPPING = {\"parakeet_tdt\": \"parakeet\", \"glm\": \"glmasr\"}\n",
    "tts/models/kokoro/__init__.py": "from .kokoro import Model\n",
    "tts/utils.py": "MODEL_REMAPPING: dict = {}\n",
}


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.manifests = synthetic_manifests()
        self.registries = synthetic_registries(self.manifests)

    def test_registry_from_sources_keeps_model_modules_only(self):
        registry = registry_from_sources(AUDIO_SOURCES, self.manifests["mlx-audio"])
        self.assertEqual(registry["speech_to_text"]["model_types"], ["voxtral_realtime", "whisper"])
        self.assertEqual(registry["speech_to_text"]["remapping"], {"glm": "glmasr", "parakeet_tdt": "parakeet"})
        self.assertEqual(registry["text_to_speech"]["model_types"], ["kokoro"])

    def test_flat_modules_with_model_class_count(self):
        manifest = self.manifests["mlx-lm"]
        sources = {
            "models/llama.py": "class ModelArgs:\n    pass\nclass Model:\n    pass\n",
            "models/cache.py": "class KVCache:\n    pass\n",
            "utils.py": "MODEL_REMAPPING = {\"mistral\": \"llama\"}\n",
        }
        registry = registry_from_sources(sources, manifest)
        self.assertEqual(registry["text_llm"], {"model_types": ["llama"], "remapping": {"mistral": "llama"}})

    def test_wheel_and_directory_probes_read_the_same_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / "mlx_audio-0.0-py3-none-any.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                for relative, text in AUDIO_SOURCES.items():
                    archive.writestr("mlx_audio/" + relative, text)
                archive.writestr("mlx_audio/stt/models/whisper/whisper.py", "class Model:\n    pass\n")
            package = root / "site" / "mlx_audio"
            for relative, text in AUDIO_SOURCES.items():
                location = package / relative
                location.parent.mkdir(parents=True, exist_ok=True)
                location.write_text(text, encoding="utf-8")
            manifest = self.manifests["mlx-audio"]
            from_wheel = probe_sources_from_wheel(str(wheel), manifest)
            from_directory = probe_sources_from_directory(package, manifest)
            self.assertEqual(from_wheel, from_directory)
            self.assertNotIn("stt/models/whisper/whisper.py", from_wheel)

    def test_remapping_files_share_the_source_limit(self):
        manifest = self.manifests["mlx-audio"]
        with TemporaryDirectory() as directory, patch("mlx_agent.backends.MAX_PROBE_FILES", 1):
            for name in ("stt", "tts"):
                folder = Path(directory) / name
                folder.mkdir()
                (folder / "utils.py").write_text("MODEL_REMAPPING = {}")
            self.assertEqual(list(probe_sources_from_directory(directory, manifest)), ["stt/utils.py"])

    def test_private_modules_and_unrelated_helpers_do_not_displace_models(self):
        manifest = self.manifests["mlx-lm"]
        with TemporaryDirectory() as directory, patch("mlx_agent.backends.MAX_PROBE_FILES", 2):
            models = Path(directory) / "models"
            (models / "first").mkdir(parents=True)
            (models / "_helper.py").write_text("class Model: pass")
            (models / "first/__init__.py").write_text("from .layers import Model")
            (models / "first/image.py").write_text("class Image: pass")
            (models / "second.py").write_text("class Model: pass")
            sources = probe_sources_from_directory(directory, manifest)
            self.assertEqual(set(sources), {"models/first/__init__.py", "models/second.py"})

    def test_lookup_exact_remap_and_normalization(self):
        hits = lookup("Qwen2", self.manifests, self.registries)
        self.assertEqual(
            [(h["backend"], h["category"], h["match"], h["module"]) for h in hits],
            [("mlx-lm", "text_llm", "exact", "mlx_lm.models.qwen2"),
             ("mlx-vlm", "vision_language", "exact", "mlx_vlm.models.qwen2")],
        )
        remap = lookup("mistral", self.manifests, self.registries)
        self.assertEqual([(h["backend"], h["match"], h["module"]) for h in remap], [("mlx-lm", "remap", "mlx_lm.models.llama")])
        self.assertEqual(lookup("audio8_asr_infinite", self.manifests, self.registries), [])
        self.assertEqual(lookup(None, self.manifests, self.registries), [])

    def test_component_matches_strips_role_suffixes(self):
        hits = component_matches("voxtral_realtime_encoder", self.manifests, self.registries)
        self.assertEqual(hits, [{
            "backend": "mlx-audio", "category": "speech_to_text", "match": "stripped",
            "module": "mlx_audio.stt.models.voxtral_realtime",
        }])

    def test_lookup_squashed_matches_gguf_architecture_names(self):
        hits = lookup_squashed("qwen3moe", self.manifests, self.registries)
        self.assertEqual([(h["backend"], h["match"]) for h in hits], [("mlx-lm", "squashed")])

    def test_choose_backend_follows_task_preference(self):
        qwen2 = lookup("qwen2", self.manifests, self.registries)
        self.assertEqual(choose_backend(qwen2, "text_llm"), "mlx-lm")
        self.assertEqual(choose_backend(qwen2, "text_llm", has_vision_config=True), "mlx-vlm")
        self.assertEqual(choose_backend(lookup("qwen2_vl", self.manifests, self.registries), "vision_language"), "mlx-vlm")
        self.assertEqual(choose_backend(lookup("whisper", self.manifests, self.registries), "speech_to_text"), "mlx-audio")
        self.assertIsNone(choose_backend(qwen2, "speech_to_text"))
        glm = lookup("glm", self.manifests, self.registries)
        self.assertEqual(choose_backend(glm, "text_llm"), "mlx-lm")


class VisionRegistryTests(unittest.TestCase):
    SOURCES = {
        "models/moondream3/__init__.py": "from .moondream3 import Model\n",
        "models/moondream3/image_crops.py": "def crop():\n    pass\n",
        "models/glm4_moe_lite/__init__.py": "from .glm4_moe_lite import Model\n",
        "models/glm4_moe_lite/language.py": "class LanguageModel:\n    pass\n",
        "utils.py": "MODEL_REMAPPING = {}\n",
    }

    def test_vision_types_come_from_vision_files(self):
        manifest = synthetic_manifests()["mlx-vlm"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / "mlx_vlm-0.0-py3-none-any.whl"
            package = root / "site" / "mlx_vlm"
            with zipfile.ZipFile(wheel, "w") as archive:
                for relative, text in self.SOURCES.items():
                    archive.writestr("mlx_vlm/" + relative, text)
                    location = package / relative
                    location.parent.mkdir(parents=True, exist_ok=True)
                    location.write_text(text, encoding="utf-8")
            from_wheel = registry_from_sources(probe_sources_from_wheel(str(wheel), manifest), manifest)
            from_directory = registry_from_sources(probe_sources_from_directory(package, manifest), manifest)
        self.assertEqual(from_wheel, from_directory)
        entry = from_wheel["vision_language"]
        self.assertEqual(entry["model_types"], ["glm4_moe_lite", "moondream3"])
        self.assertEqual(entry["vision_types"], ["moondream3"])

    def test_private_vision_helpers_do_not_use_wheel_budget(self):
        manifest = synthetic_manifests()["mlx-vlm"]
        with TemporaryDirectory() as directory, patch("mlx_agent.backends.MAX_PROBE_FILES", 1):
            wheel = Path(directory) / "fixture.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("mlx_vlm/models/_utils/vision.py", "")
                archive.writestr("mlx_vlm/models/demo.py", "class Model: pass")
            self.assertEqual(list(probe_sources_from_wheel(wheel, manifest)), ["models/demo.py"])

    def test_vision_markers_respect_remaining_budget_inside_one_directory(self):
        manifest = synthetic_manifests()["mlx-vlm"]
        with TemporaryDirectory() as directory, patch("mlx_agent.backends.MAX_PROBE_FILES", 2):
            model = Path(directory) / "models/demo"
            model.mkdir(parents=True)
            (model / "__init__.py").write_text("class Model: pass")
            for name in ("vision_b.py", "vision_a.py", "vision_c.py"):
                (model / name).touch()
            sources = probe_sources_from_directory(directory, manifest)
            self.assertEqual(list(sources), ["models/demo/__init__.py", "models/demo/vision_a.py"])

    def test_oversized_vision_marker_matches_wheel_and_is_rechecked(self):
        manifest = synthetic_manifests()["mlx-vlm"]
        with TemporaryDirectory() as directory, patch("mlx_agent.backends.MAX_PROBE_FILE_BYTES", 64):
            package = Path(directory) / "mlx_vlm"
            model = package / "models/demo"
            model.mkdir(parents=True)
            # Python normalizes this identifier to Model. Never execute the module.
            (model / "__init__.py").write_text("class \u2133odel: pass\nraise RuntimeError", encoding="utf-8")
            marker = model / "vision.py"
            marker.write_bytes(b"x" * 65)
            wheel = Path(directory) / "fixture.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                for file in model.iterdir():
                    archive.write(file, file.relative_to(directory))
            sources = probe_sources_from_directory(package, manifest)
            self.assertEqual(sources, probe_sources_from_wheel(wheel, manifest))
            entry = registry_from_sources(sources, manifest)["vision_language"]
            self.assertEqual(entry["model_types"], ["demo"])
            self.assertEqual(entry["vision_types"], [])
            marker.write_bytes(b"x" * 64)
            updated = registry_from_sources(probe_sources_from_directory(package, manifest), manifest)
            self.assertEqual(updated["vision_language"]["vision_types"], ["demo"])

    def test_is_vision_type(self):
        manifests = synthetic_manifests()
        registries = synthetic_registries(manifests)
        self.assertTrue(is_vision_type("moondream3", manifests, registries))
        self.assertTrue(is_vision_type("Qwen2-VL", manifests, registries))
        self.assertFalse(is_vision_type("glm4_moe_lite", manifests, registries))
        self.assertFalse(is_vision_type("whisper", manifests, registries))


class InstallStateTests(unittest.TestCase):
    def test_marker_and_python_make_an_optional_backend_installed(self):
        manifest = synthetic_manifests()["mlx-audio"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertFalse(is_installed(manifest, root))
            target = backend_target(manifest, root)
            (target / "bin").mkdir(parents=True)
            (target / "bin" / "python").write_text("", encoding="utf-8")
            (target / INSTALL_MARKER).write_text(json.dumps({"id": "mlx-audio", "version": "0.0-test"}), encoding="utf-8")
            self.assertTrue(is_installed(manifest, root))
            self.assertEqual(backend_python(manifest, root), target / "bin" / "python")
            (target / INSTALL_MARKER).write_text(json.dumps({"id": "mlx-audio", "version": "9.9"}), encoding="utf-8")
            self.assertFalse(is_installed(manifest, root))

    def test_builtin_installed_follows_find_spec(self):
        manifests = synthetic_manifests()
        registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
        self.assertEqual(registries["mlx-lm"], {"registry": manifests["mlx-lm"]["registry"], "source": "snapshot", "installed": False})

    def test_backends_root_honours_xdg(self):
        self.assertEqual(backends_root({"XDG_DATA_HOME": "/x"}), Path("/x/mlx-workbench/backends"))
        self.assertEqual(backends_root({}), Path.home() / ".local/share/mlx-workbench/backends")

    def test_backend_environment_is_an_allowlist(self):
        env = backend_environment({"PATH": "/bin", "HOME": "/h", "HF_HOME": "/hf", "AWS_SECRET_ACCESS_KEY": "x", "OPENAI_API_KEY": "y"})
        self.assertEqual(env, {"PATH": "/bin", "HOME": "/h", "HF_HOME": "/hf"})

    def test_spawn_keeps_the_pid_when_closing_the_parent_log_fails(self):
        with patch("mlx_agent.backends.open", create=True) as open_log, \
                patch("mlx_agent.backends.subprocess.Popen") as launch:
            open_log.return_value.close.side_effect = OSError("log close failed")
            launch.return_value.pid = 123
            self.assertEqual(spawn_with_env(["worker"], "worker.log", {}), 123)


class ManifestTests(unittest.TestCase):
    def test_declared_manifests_load(self):
        manifests = load_manifests()
        self.assertEqual(sorted(manifests), ["ace-step", "ltx-video", "mflux", "mlx-3d", "mlx-audio", "mlx-embeddings", "mlx-lm", "mlx-video", "mlx-vlm", "sam2"])
        self.assertTrue(manifests["mlx-lm"]["builtin"])
        self.assertEqual(manifests["mlx-audio"]["version"], "0.5.7")
        self.assertEqual(manifests["mlx-vlm"]["version"], "0.8.0+111ac66")
        self.assertEqual(manifests["mlx-vlm"]["registry"]["vision_language"]["remapping"]["inkling2_loop"], "inkling2")
        self.assertEqual(manifests["mlx-embeddings"]["version"], "0.1.0")

    def test_invalid_manifest_is_refused(self):
        with TemporaryDirectory() as directory:
            bad = dict(synthetic_manifests()["mlx-audio"], lock=None)
            Path(directory, "mlx-audio.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(BackendError) as caught:
                load_manifests(Path(directory))
            self.assertEqual(caught.exception.code, "manifest_invalid")

class PortTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = load_manifests()["mlx-audio"]
        self.models = self.root / "mlx-audio" / "lib" / "python3.12" / "site-packages" / "mlx_audio" / "stt" / "models"

    def install(self):
        self.models.mkdir(parents=True)

    def write_manifest(self, ports):
        directory = self.root / "manifests"
        directory.mkdir(exist_ok=True)
        manifest = dict(self.manifest, ports=ports)
        (directory / "mlx-audio.json").write_text(json.dumps(manifest), encoding="utf-8")
        return directory

    def test_manifest_ports_must_name_modules_in_declared_categories(self):
        self.assertEqual(self.manifest["ports"], {"source_separation": ["mel_band_roformer", "sam_audio"],
                                                  "speech_to_text": ["audio8_asr_infinite"]})
        for bad in ({"text_llm": ["x"]}, {"speech_to_text": "x"}, {"speech_to_text": ["../x"]}):
            with self.assertRaises(BackendError) as caught:
                load_manifests(self.write_manifest(bad))
            self.assertEqual(caught.exception.code, "manifest_invalid")

    def test_prompted_ports_are_declared_separation_ports(self):
        manifests = load_manifests()
        self.assertTrue(port_is_prompted("sam_audio", "mlx-audio", manifests))
        self.assertFalse(port_is_prompted("mel_band_roformer", "mlx-audio", manifests))
        directory = self.write_manifest(self.manifest["ports"])
        for bad in (["audio8_asr_infinite"], ["missing"], "sam_audio"):
            manifest = dict(self.manifest, port_prompted=bad)
            (directory / "mlx-audio.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.subTest(port_prompted=bad), self.assertRaises(BackendError) as caught:
                load_manifests(directory)
            self.assertEqual(caught.exception.code, "manifest_invalid")

    def test_port_quantize_rules_name_declared_ports(self):
        manifests = load_manifests()
        self.assertEqual(quantize_rule("Audio8_ASR_Infinite", "mlx-audio", manifests),
                         {"include": ["language_model."], "exclude": ["ada_rms_norm"]})
        self.assertIsNone(quantize_rule("whisper", "mlx-audio", manifests))
        self.assertIsNone(quantize_rule("audio8_asr_infinite", None, manifests))
        directory = self.write_manifest(self.manifest["ports"])
        for bad in ({"whisper": {"include": ["x."]}}, {"audio8_asr_infinite": {"only": ["x."]}},
                    {"audio8_asr_infinite": {"include": "x."}}):
            manifest = dict(self.manifest, port_quantize=bad)
            (directory / "mlx-audio.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(BackendError) as caught:
                load_manifests(directory)
            self.assertEqual(caught.exception.code, "manifest_invalid")

    def test_ports_join_the_registry_whether_or_not_the_backend_is_installed(self):
        manifests = load_manifests()
        self.assertNotIn("audio8_asr_infinite", self.manifest["registry"]["speech_to_text"]["model_types"])
        merged = with_ports(self.manifest["registry"], self.manifest)
        self.assertIn("audio8_asr_infinite", merged["speech_to_text"]["model_types"])
        self.assertIn("whisper", merged["speech_to_text"]["model_types"])
        registries = load_registries(manifests, root=self.root, find_spec=lambda name: None)
        hits = lookup("audio8_asr_infinite", manifests, registries)
        self.assertEqual(hits, [{
            "backend": "mlx-audio", "category": "speech_to_text", "match": "exact",
            "module": "mlx_audio.stt.models.audio8_asr_infinite",
        }])
        self.assertEqual(lookup("audio8_asr_infinite", manifests, {}), hits)
        self.assertEqual(lookup("mel_band_roformer", manifests, registries), [{
            "backend": "mlx-audio", "category": "source_separation", "match": "exact",
            "module": "mlx_audio.mlx_agent_ports.mel_band_roformer",
        }])

    def test_sync_copies_once_marks_and_replaces_a_stale_copy(self):
        self.install()
        self.assertEqual(sync_ports(self.manifest, self.root), ["mel_band_roformer", "sam_audio", "audio8_asr_infinite"])
        self.assertTrue((self.models.parents[1] / "mlx_agent_ports" / "mel_band_roformer" / "__init__.py").is_file())
        target = self.models / "audio8_asr_infinite"
        sources = sorted(path.name for path in (PORTS_DIR / "mlx-audio" / "audio8_asr_infinite").glob("*.py"))
        self.assertEqual(sorted(path.name for path in target.glob("*.py")), sources)
        marker = json.loads((target / PORT_MARKER).read_text(encoding="utf-8"))
        self.assertEqual((marker["backend"], marker["port"]), ("mlx-audio", "audio8_asr_infinite"))
        self.assertEqual(sync_ports(self.manifest, self.root), [])
        (target / "config.py").write_text("stale = True\n", encoding="utf-8")
        (target / PORT_MARKER).write_text(json.dumps(dict(marker, sha256="stale")), encoding="utf-8")
        self.assertEqual(sync_ports(self.manifest, self.root), ["audio8_asr_infinite"])
        self.assertNotIn("stale", (target / "config.py").read_text(encoding="utf-8"))
        self.assertEqual(sorted(path.name for path in self.models.iterdir()), ["audio8_asr_infinite"])

    def test_sync_updates_a_port_when_only_its_json_defaults_change(self):
        self.install()
        ports = self.root / "ports"
        manifest = dict(self.manifest, ports={"speech_to_text": ["audio8_asr_infinite"]})
        source = ports / "mlx-audio" / "audio8_asr_infinite"
        source.mkdir(parents=True)
        (source / "__init__.py").touch()
        defaults = source / "defaults.json"
        defaults.write_text('{"limit": 32}', encoding="utf-8")
        sync_ports(manifest, self.root, ports_dir=ports)
        defaults.write_text('{"limit": 64}', encoding="utf-8")
        self.assertEqual(sync_ports(manifest, self.root, ports_dir=ports), ["audio8_asr_infinite"])
        installed = self.models / "audio8_asr_infinite" / "defaults.json"
        self.assertEqual(json.loads(installed.read_text(encoding="utf-8")), {"limit": 64})

    def test_sync_refuses_a_module_the_backend_ships_and_symlinks(self):
        self.install()
        (self.models / "audio8_asr_infinite").mkdir()
        with self.assertRaises(BackendError) as caught:
            sync_ports(self.manifest, self.root)
        self.assertEqual(caught.exception.code, "port_conflict")
        (self.models / "audio8_asr_infinite").rename(self.root / "elsewhere")
        (self.models / "audio8_asr_infinite").symlink_to(self.root / "elsewhere")
        with self.assertRaises(BackendError) as caught:
            sync_ports(self.manifest, self.root)
        self.assertEqual(caught.exception.code, "port_target_symlink")

    def test_sync_needs_an_installed_backend_and_a_shipped_port(self):
        with self.assertRaises(BackendError) as caught:
            sync_ports(self.manifest, self.root)
        self.assertEqual(caught.exception.code, "backend_not_installed")
        self.install()
        with self.assertRaises(BackendError) as caught:
            sync_ports(self.manifest, self.root, ports_dir=self.root / "no-ports")
        self.assertEqual(caught.exception.code, "port_missing")
        self.assertEqual(sync_ports(load_manifests()["mlx-vlm"], self.root), [])


class ClassificationPortTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.manifests = load_manifests()
        self.manifest = self.manifests["mlx-embeddings"]

    def load_with(self, **fields):
        directory = Path(self.directory.name) / "manifests"
        directory.mkdir(exist_ok=True)
        (directory / "mlx-embeddings.json").write_text(json.dumps(dict(self.manifest, **fields)), encoding="utf-8")
        return load_manifests(directory)

    def test_laya_is_a_classification_port_with_its_own_converter_and_signature(self):
        self.assertEqual(self.manifest["ports"], {"classification": ["kev", "laya"]})
        self.assertEqual(port_converter("Laya", "mlx-embeddings", self.manifests), "mlx_embeddings.classifiers.laya.convert")
        self.assertIsNone(port_converter("bert", "mlx-embeddings", self.manifests))
        self.assertIsNone(port_converter("audio8_asr_infinite", "mlx-audio", self.manifests))
        self.assertEqual(quantize_rule("laya", "mlx-embeddings", self.manifests)["group_size"], 32)
        self.assertEqual(port_bits("laya", "mlx-embeddings", self.manifests), [6, 8])
        self.assertEqual(port_bits("audio8_asr_infinite", "mlx-audio", self.manifests), [4, 8])
        signature = port_files("laya", "mlx-embeddings", self.manifests)
        self.assertEqual(port_for_files(signature + ["README.md", "multilingual/model.safetensors"], self.manifests), "laya")
        self.assertIsNone(port_for_files(signature[1:], self.manifests))
        self.assertIsNone(port_for_files(["config.json", "model.safetensors"], self.manifests))
        registries = load_registries(self.manifests, root=Path(self.directory.name), find_spec=lambda name: None)
        hits = lookup("laya", self.manifests, registries)
        self.assertIn(("mlx-embeddings", "classification"), [(hit["backend"], hit["category"]) for hit in hits])
        self.assertEqual(choose_backend(hits, "classification"), "mlx-embeddings")

    def test_the_estimate_rule_matches_what_the_laya_converter_quantizes(self):
        import ast

        source = (PORTS_DIR / "mlx-embeddings" / "laya" / "convert.py").read_text(encoding="utf-8")
        constants = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("QUANTIZE_INCLUDE", "GROUP_SIZE")
        }
        rule = quantize_rule("laya", "mlx-embeddings", self.manifests)
        self.assertEqual((tuple(rule["include"]), rule.get("exclude", [])), (constants["QUANTIZE_INCLUDE"], []))
        self.assertEqual(rule["group_size"], constants["GROUP_SIZE"])
        sources = next(
            ast.literal_eval(node.value) for node in ast.parse(source).body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SOURCE_FILES"
        )
        self.assertEqual(sorted(port_files("laya", "mlx-embeddings", self.manifests)), sorted(sources))

    def test_kev_converts_its_adapter_over_the_pinned_qwen3_base(self):
        import ast
        from mlx_agent.backends import recipe_for

        self.assertEqual(port_converter("kev", "mlx-embeddings", self.manifests), "mlx_embeddings.classifiers.kev.convert")
        self.assertEqual(port_bits("kev", "mlx-embeddings", self.manifests), [8, 32])
        signature = port_files("kev", "mlx-embeddings", self.manifests)
        self.assertEqual(port_for_files(signature + ["README.md", "tokenizer.json", "train.log"], self.manifests), "kev")
        self.assertIsNone(port_for_files([name for name in signature if name != "head.pt"], self.manifests))
        recipe = recipe_for("jaredpalmer/kev-4b", self.manifests)
        self.assertEqual({key: recipe[key] for key in ("port", "base", "base_revision", "lora", "lora_scale")},
                         {"port": "kev", "base": "Qwen/Qwen3-4B-Base", "base_revision": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
                          "lora": "adapter_model.safetensors", "lora_scale": 1.0})
        source = (PORTS_DIR / "mlx-embeddings" / "kev" / "convert.py").read_text(encoding="utf-8")
        constants = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("QUANTIZE_INCLUDE", "GROUP_SIZE", "CHECKPOINT_FILES")
        }
        rule = quantize_rule("kev", "mlx-embeddings", self.manifests)
        self.assertEqual((tuple(rule["include"]), rule["group_size"]), (constants["QUANTIZE_INCLUDE"], constants["GROUP_SIZE"]))
        self.assertEqual(sorted(signature), sorted(constants["CHECKPOINT_FILES"]))
        registries = load_registries(self.manifests, root=Path(self.directory.name), find_spec=lambda name: None)
        hits = lookup("kev", self.manifests, registries)
        self.assertEqual([(hit["backend"], hit["category"], hit["module"]) for hit in hits],
                         [("mlx-embeddings", "classification", "mlx_embeddings.classifiers.kev")])

    def test_image_ports_resolve_by_pipeline_class_and_curated_recipe(self):
        from mlx_agent.backends import port_for_pipeline, recipe_for

        self.assertEqual(port_for_pipeline("QwenImage21Pipeline", self.manifests), "qwen_image_21")
        self.assertIsNone(port_for_pipeline("FluxPipeline", self.manifests))
        recipe = recipe_for("ABENZERPS/qwen-image-2.1-uncensored-gguf", self.manifests)
        self.assertEqual((recipe["backend"], recipe["port"], recipe["lora_scale"]), ("mflux", "qwen_image_21", 1.0))
        self.assertIsNone(recipe_for("Qwen/Qwen-Image-2.1", self.manifests))
        registries = load_registries(self.manifests, root=Path(self.directory.name), find_spec=lambda name: None)
        hits = lookup("qwen_image_21", self.manifests, registries)
        self.assertEqual([(hit["backend"], hit["category"], hit["module"]) for hit in hits],
                         [("mflux", "image_generation", "mflux.mlx_agent_ports.qwen_image_21")])
        self.assertEqual(choose_backend(hits, "image_generation"), "mflux")
        video = lookup("t2v", self.manifests, registries)
        self.assertEqual([(hit["backend"], hit["category"], hit["module"]) for hit in video],
                         [("mlx-video", "video_generation", "mlx_video.mlx_agent_ports.t2v")])
        self.assertEqual(choose_backend(video, "video_generation"), "mlx-video")
        self.assertEqual(port_converter("t2v", "mlx-video", self.manifests), "mlx_video.mlx_agent_ports.t2v.convert")
        self.assertIsNone(choose_backend(video, "text_llm"))
        manifest = self.manifests["mflux"]
        recipe = manifest["port_recipes"]["abenzerps/Qwen-Image-2.1-Uncensored-GGUF"]
        directory = Path(self.directory.name) / "mflux"
        directory.mkdir()
        bad = [
            {"port_pipelines": {"QwenImage21Pipeline": "other"}}, {"port_pipelines": {"lowercase": "qwen_image_21"}},
            {"port_recipes": {"x/y": dict(recipe, base_revision="main")}}, {"port_recipes": {"x/y": dict(recipe, lora="../l.safetensors")}},
            {"port_recipes": {"x/y": dict(recipe, lora_scale=0)}}, {"port_recipes": {"x/y": dict(recipe, port="other")}},
            {"port_recipes": {"x/y": dict(recipe, extra=1)}}, {"port_recipes": {"bad id": recipe}},
        ]
        for fields in bad:
            with self.subTest(fields=fields):
                (directory / "mflux.json").write_text(json.dumps(dict(manifest, **fields)), encoding="utf-8")
                with self.assertRaises(BackendError) as caught:
                    load_manifests(directory)
                self.assertEqual(caught.exception.code, "manifest_invalid")

    def test_port_converter_signature_and_group_size_are_validated(self):
        bad = [
            {"port_convert": {"other": "convert"}}, {"port_convert": {"laya": "../convert"}},
            {"port_signatures": {"laya": []}}, {"port_signatures": {"laya": ["../config.json"]}},
            {"port_signatures": {"other": ["config.json"]}}, {"port_signatures": {"laya": ["/abs.json"]}},
            {"port_quantize": {"laya": {"include": ["encoder."], "group_size": 48}}},
            {"port_quantize": {"laya": {"include": ["encoder."], "group_size": True}}},
            {"port_bits": {"laya": []}}, {"port_bits": {"laya": [7]}}, {"port_bits": {"other": [8]}},
            {"port_bits": {"laya": [True]}}, {"port_bits": {"laya": [6, 6]}},
            {"q_bits": []}, {"q_bits": [7]}, {"q_bits": [32]}, {"q_bits": [4, True]}, {"q_bits": "4"},
        ]
        for fields in bad:
            with self.subTest(fields=fields):
                with self.assertRaises(BackendError) as caught:
                    self.load_with(**fields)
                self.assertEqual(caught.exception.code, "manifest_invalid")

    def test_conversion_widths_come_from_the_port_then_the_converter_then_every_width(self):
        self.assertEqual(conversion_bits("laya", "mlx-embeddings", self.manifests), [6, 8])
        self.assertEqual(conversion_bits("wan", "mlx-video", self.manifests), [4, 8])
        self.assertEqual(conversion_bits("qwen2", "mlx-lm", self.manifests), [2, 3, 4, 5, 6, 8, 16, 32])
        self.assertEqual(conversion_bits("qwen2_vl", "mlx-vlm", self.manifests), [4, 5, 6, 8])
        self.assertEqual(conversion_bits("triposg", "mlx-3d", self.manifests), [4, 8, 16, 32])


TRELLIS2_FILES = [
    ".gitattributes", "README.md", "pipeline.json", "texturing_pipeline.json",
    "ckpts/shape_dec_next_dc_f16c32_fp16.json", "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
    "ckpts/shape_enc_next_dc_f16c32_fp16.json", "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json", "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json", "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16.json", "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "ckpts/tex_dec_next_dc_f16c32_fp16.json", "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
    "ckpts/tex_enc_next_dc_f16c32_fp16.json", "ckpts/tex_enc_next_dc_f16c32_fp16.safetensors",
]
PIXAL3D_FILES = [
    ".gitattributes", "LICENSE", "NOTICE", "README.md", "pipeline.json", "pipeline_mv.json",
    "ckpts/shape_dec_next_dc_f16c32_fp16.json", "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.json", "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.json", "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16_mv.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.json", "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.json", "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16_mv.safetensors",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json", "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.json",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.safetensors",
    "ckpts/ss_dec_conv3d_16l8_fp16.json", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16.json", "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.json", "ckpts/ss_flow_img_dit_1_3B_64_bf16_mv.safetensors",
    "ckpts/tex_dec_next_dc_f16c32_fp16.json", "ckpts/tex_dec_next_dc_f16c32_fp16.safetensors",
]


class MeshPortTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.manifests = load_manifests()

    def load_with(self, **fields):
        directory = Path(self.directory.name) / "manifests"
        directory.mkdir(exist_ok=True)
        (directory / "mlx-3d.json").write_text(json.dumps(dict(self.manifests["mlx-3d"], **fields)), encoding="utf-8")
        return load_manifests(directory)

    def test_trellis2_and_pixal3d_snapshots_are_told_apart_by_their_files(self):
        self.assertEqual(port_for_files(TRELLIS2_FILES, self.manifests), "trellis2")
        self.assertEqual(port_for_files(PIXAL3D_FILES, self.manifests), "pixal3d")
        self.assertIsNone(port_for_files([name for name in TRELLIS2_FILES if name != "texturing_pipeline.json"], self.manifests))
        self.assertIsNone(port_for_files([name for name in PIXAL3D_FILES if "ss_dec" not in name], self.manifests))
        registries = load_registries(self.manifests, root=Path(self.directory.name), find_spec=lambda name: None)
        for port, bits in (("trellis2", [4, 8, 16, 32]), ("pixal3d", [8, 32])):
            with self.subTest(port=port):
                self.assertEqual(port_converter(port, "mlx-3d", self.manifests), "mlx.mlx_agent_ports.{0}.convert".format(port))
                self.assertEqual(conversion_bits(port, "mlx-3d", self.manifests), bits)
                self.assertEqual([(hit["backend"], hit["category"]) for hit in lookup(port, self.manifests, registries)],
                                 [("mlx-3d", "mesh_generation")])

    def test_pixal3d_names_its_camera_and_encoder_repositories_and_the_upsampler_it_downloads(self):
        self.assertEqual(port_requirements("pixal3d", self.manifests), {
            "facebook/dinov3-vitl16-pretrain-lvd1689m": ["config.json", "model.safetensors"],
            "Ruicheng/moge-2-vitl": ["model.pt"],
        })
        self.assertEqual(port_downloads("Pixal3D", self.manifests), [{
            "url": "https://github.com/valeoai/NAF/releases/download/model/naf_release.pth",
            "sha256": "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f", "size": 2664431}])
        self.assertEqual(port_downloads("trellis2", self.manifests), [])
        self.assertEqual(port_downloads(None, self.manifests), [])

    def test_port_downloads_are_validated(self):
        good = {"url": "https://example.org/files/w.pth", "sha256": "a" * 64, "size": 10}
        bad = [
            [], {"other": [good]}, {"pixal3d": []}, {"pixal3d": good}, {"pixal3d": [dict(good, url="http://example.org/w.pth")]},
            {"pixal3d": [dict(good, url="https://example.org/files/")]}, {"pixal3d": [dict(good, url="https://example.org/w.pth?x=1")]},
            {"pixal3d": [dict(good, url="https://example.org/.w.pth")]}, {"pixal3d": [dict(good, sha256="A" * 64)]},
            {"pixal3d": [dict(good, size=0)]}, {"pixal3d": [dict(good, size=True)]}, {"pixal3d": [dict(good, extra=1)]},
            {"pixal3d": [good, dict(good, sha256="b" * 64)]},
        ]
        for downloads in bad:
            with self.subTest(downloads=downloads):
                with self.assertRaises(BackendError) as caught:
                    self.load_with(port_downloads=downloads)
                self.assertEqual(caught.exception.code, "manifest_invalid")
        self.assertEqual(port_downloads("pixal3d", self.load_with(port_downloads={"pixal3d": [good]})), [good])

    def test_trellis2_names_the_files_its_converter_reads_from_other_repositories(self):
        self.assertEqual(port_requirements("TRELLIS2", self.manifests), {
            "microsoft/TRELLIS-image-large": ["ckpts/ss_dec_conv3d_16l8_fp16.json", "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"],
            "facebook/dinov3-vitl16-pretrain-lvd1689m": ["config.json", "model.safetensors"],
        })
        self.assertEqual(port_requirements("triposg", self.manifests), {})
        self.assertEqual(port_requirements(None, self.manifests), {})

    def test_port_requirements_are_validated(self):
        files = ["config.json"]
        bad = [
            [], {"other": {"org/repo": files}}, {"trellis2": {}}, {"trellis2": []},
            {"trellis2": {"not-a-repo": files}}, {"trellis2": {"org/repo/extra": files}}, {"trellis2": {"org/repo": []}},
            {"trellis2": {"org/repo": ["../config.json"]}}, {"trellis2": {"org/repo": ["/config.json"]}},
            {"trellis2": {"org/repo": [3]}}, {"trellis2": {"org/repo": "config.json"}},
        ]
        for requires in bad:
            with self.subTest(requires=requires):
                with self.assertRaises(BackendError) as caught:
                    self.load_with(port_requires=requires)
                self.assertEqual(caught.exception.code, "manifest_invalid")
        self.assertEqual(port_requirements("trellis2", self.load_with(port_requires={"trellis2": {"org/repo": files}})),
                         {"org/repo": files})


if __name__ == "__main__":
    unittest.main()
