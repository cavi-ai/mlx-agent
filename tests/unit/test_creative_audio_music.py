"""Regression tests for Track 3 Lane A1+A2: resident audio/music workers and full nuance/conditioning."""

import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from mlx_agent import (
    acestep_compose_runner,
    acestep_runner,
    kokoro_runtime,
    music_requantize_runner,
    resident_worker,
    runner_model_cache,
    separate_runner,
    served,
    speak_runner,
    task_kinds,
    task_serving,
    transcribe_runner,
)
from mlx_agent.backends import INSTALL_MARKER, PORTS_DIR, load_manifests, load_registries
from mlx_agent.music import MusicError, plan_music, run_music
from mlx_agent.speak import SpeakError, plan_speak, run_speak
from mlx_agent.task_contracts import MEDIA_REQUEST_SCHEMA, REQUEST_SCHEMA, TaskError, validate_request
from mlx_agent.transcribe import TranscribeError, plan_transcribe

from .backend_fixtures import synthetic_manifests, synthetic_registries

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _reset_runner_cache(test):
    previous = (
        runner_model_cache._enabled,
        runner_model_cache._entry,
        runner_model_cache._loads,
        runner_model_cache._cache_hits,
        runner_model_cache._load_seconds,
    )

    def restore():
        (
            runner_model_cache._enabled,
            runner_model_cache._entry,
            runner_model_cache._loads,
            runner_model_cache._cache_hits,
            runner_model_cache._load_seconds,
        ) = previous

    test.addCleanup(restore)
    runner_model_cache._entry = None
    runner_model_cache._loads = 0
    runner_model_cache._cache_hits = 0
    runner_model_cache._load_seconds = 0.0


class ResidentUnificationTests(unittest.TestCase):
    def setUp(self):
        from tests.unit.ownership_fixtures import isolate
        isolate(self)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_resident_worker_allows_acestep_and_separate_runners(self):
        self.assertTrue(
            {"acestep_runner", "acestep_compose_runner", "separate_runner"} <= resident_worker.RUNNERS
        )

    def test_task_serving_exposes_source_separation_and_resolves_local_model(self):
        self.assertEqual(task_serving.TASKS.get("source_separation"), ["source_separation"])
        manifests = load_manifests()
        registries = load_registries(manifests, root=self.root / "unused", find_spec=lambda name: None)
        venv = self.root / "backends" / "mlx-audio"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("", encoding="utf-8")
        (venv / INSTALL_MARKER).write_text(
            json.dumps({"id": "mlx-audio", "version": manifests["mlx-audio"]["version"]}),
            encoding="utf-8",
        )
        registries = load_registries(manifests, root=self.root / "backends", find_spec=lambda name: None)
        model = self.root / "mel-roformer"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "mel_band_roformer"}), encoding="utf-8")
        (model / "model.safetensors").write_bytes(b"weights")
        kinds, executable, evidence = task_serving.resolve_model(
            model, manifests=manifests, registries=registries, root=self.root / "backends", capture=False
        )
        self.assertEqual(kinds, ["source_separation"])
        self.assertTrue(executable.endswith("/mlx-audio/bin/python"))
        self.assertIsNone(evidence)

    def test_acestep_runner_caches_handler_and_planner_and_switches_modes_and_lora(self):
        _reset_runner_cache(self)
        runner_model_cache._enabled = True

        checkpoints = self.root / "ACE-Step-1.5" / "checkpoints"
        model = checkpoints / "acestep-v15-turbo"
        model.mkdir(parents=True)
        (model / "config.json").write_text(json.dumps({"model_type": "acestep", "is_turbo": True}))
        (model / "model.safetensors").write_bytes(b"weights")
        (model / "silence_latent.pt").write_bytes(b"silence")
        for name in ("vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"):
            (checkpoints / name).mkdir()
            (checkpoints / name / "config.json").write_text("{}")

        lora_a = self.root / "lora_a"
        lora_a.mkdir()
        (lora_a / "adapter_model.safetensors").write_bytes(b"lora-a")
        lora_b = self.root / "lora_b.safetensors"
        lora_b.write_bytes(b"lora-b")

        counts = {"init": 0, "planner_init": 0, "sync": 0, "stage": 0, "lora_loads": [], "lora_unloads": 0}
        seen_params = []

        class FakeHandler:
            sample_rate = 48000

            def initialize_service(self, **kwargs):
                counts["init"] += 1
                self._sync_model_code_if_needed(kwargs["config_path"], str(Path(kwargs["project_root"]) / "checkpoints"))
                return "ready", True

            def _sync_model_code_if_needed(self, config_path, checkpoint_path):
                counts["sync"] += 1
                target = Path(checkpoint_path) / config_path / "modeling_acestep_v15_turbo.py"
                target.write_text("from vector_quantize_pytorch import ResidualFSQ\n", encoding="utf-8")

            def generate_instruction(self, task_type, complete_track_classes=None):
                return f"inst:{task_type}"

            def load_lora(self, path):
                counts["lora_loads"].append(path)
                return "ok"

            def unload_lora(self):
                counts["lora_unloads"] += 1
                return "ok"

        class FakePlanner:
            def initialize(self, **kwargs):
                counts["planner_init"] += 1
                return "ready", True

        def fake_generate(*, dit_handler, llm_handler, params, save_dir, **kwargs):
            seen_params.append((params, llm_handler))
            wav_path = Path(save_dir) / "music.wav"
            wav_path.write_bytes(b"RIFF")
            return SimpleNamespace(success=True, audios=[{"path": str(wav_path)}], extra_outputs={"lm_metadata": {}})

        mx = SimpleNamespace(reset_peak_memory=lambda: None, get_peak_memory=lambda: 0)
        modules = {
            "mlx": SimpleNamespace(core=mx),
            "mlx.core": mx,
            "soundfile": SimpleNamespace(info=lambda path: SimpleNamespace(frames=48000, samplerate=48000)),
            "acestep.model_downloader": SimpleNamespace(_CHECKPOINT_TO_VARIANT={model.name: "turbo"}),
            "acestep.handler": SimpleNamespace(AceStepHandler=FakeHandler),
            "acestep.inference": SimpleNamespace(
                GenerationParams=SimpleNamespace,
                GenerationConfig=SimpleNamespace,
                generate_music=fake_generate,
            ),
            "acestep.llm_inference": SimpleNamespace(LLMHandler=FakePlanner),
        }

        real_stage = acestep_runner.stage

        def counting_stage(*args, **kwargs):
            counts["stage"] += 1
            return real_stage(*args, **kwargs)

        def run_once(out_name, extra):
            out = self.root / out_name
            buf = io.StringIO()
            argv = [
                "--model", str(model), "--caption", "warm synth", "--lyrics", "[instrumental]",
                "--out", str(out), "--duration", "15", "--steps", "8", "--seed", "7",
                "--shift", "2.5", "--guidance", "5.5", *extra,
            ]
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(acestep_runner.os.environ),                     mock.patch.object(acestep_runner, "stage", counting_stage),                     mock.patch.object(acestep_runner, "socket", SimpleNamespace(socket=SimpleNamespace())),                     redirect_stdout(buf):
                rc = acestep_runner.main(argv)
            self.assertEqual(rc, 0)
            return json.loads(buf.getvalue())

        # Call 1: with planner + lora_a + planner_temp + language
        run_once("take1.wav", ["--planner", "acestep-5Hz-lm-1.7B", "--planner-temp", "0.6",
                               "--language", "ja", "--lora", str(lora_a)])
        # Call 2: resident cache hit, same planner + same lora_a
        run_once("take2.wav", ["--planner", "acestep-5Hz-lm-1.7B", "--lora", str(lora_a)])
        # Call 3: resident cache hit, planner disabled + switch to lora_b
        run_once("take3.wav", ["--planner-mode", "off", "--lora", str(lora_b)])
        # Call 4: resident cache hit, unload lora
        run_once("take4.wav", ["--planner-mode", "off"])

        self.assertEqual(counts["stage"], 1)
        self.assertEqual(counts["init"], 1)
        self.assertEqual(counts["sync"], 1)
        self.assertEqual(counts["planner_init"], 1)
        self.assertEqual(runner_model_cache.statistics()["loads"], 1)
        self.assertEqual(runner_model_cache.statistics()["cache_hits"], 3)
        self.assertEqual(counts["lora_loads"], [str(lora_a), str(lora_b)])
        self.assertEqual(counts["lora_unloads"], 2)

        p1, pl1 = seen_params[0]
        self.assertIsNotNone(pl1)
        self.assertEqual(p1.guidance_scale, 5.5)
        self.assertEqual(p1.shift, 2.5)
        self.assertEqual(p1.lm_temperature, 0.6)
        self.assertEqual(p1.vocal_language, "ja")
        self.assertFalse(p1.use_cot_language)

        p3, pl3 = seen_params[2]
        self.assertIsNone(pl3)
        self.assertFalse(p3.thinking)

    def test_acestep_compose_runner_caches_planner_in_resident_mode(self):
        _reset_runner_cache(self)
        runner_model_cache._enabled = True

        planner_dir = self.root / "acestep-5Hz-lm-1.7B"
        planner_dir.mkdir()
        (planner_dir / "config.json").write_text("{}")

        counts = {"init": 0, "link": 0}

        class FakePlanner:
            def initialize(self, **kwargs):
                counts["init"] += 1
                return "ready", True

        def fake_format(planner, caption, lyrics, user_metadata=None, temperature=0.85):
            return SimpleNamespace(
                success=True, caption="refined " + caption, lyrics=lyrics,
                bpm=120, keyscale="C major", duration=30, timesignature="4", language="en",
            )

        modules = {
            "acestep.inference": SimpleNamespace(format_sample=fake_format),
            "acestep.llm_inference": SimpleNamespace(LLMHandler=FakePlanner),
        }
        real_link = acestep_compose_runner.link_folder

        def counting_link(*args, **kwargs):
            counts["link"] += 1
            return real_link(*args, **kwargs)

        for _ in range(2):
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(acestep_compose_runner.os.environ),                     mock.patch.object(acestep_compose_runner, "link_folder", counting_link),                     mock.patch.object(acestep_compose_runner, "socket", SimpleNamespace(socket=SimpleNamespace())),                     redirect_stdout(buf):
                rc = acestep_compose_runner.main([
                    "--planner", str(planner_dir), "--caption", "lofi", "--lyrics", "[instrumental]",
                    "--temperature", "0.7",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["caption"], "refined lofi")

        self.assertEqual(counts["init"], 1)
        self.assertEqual(counts["link"], 1)
        self.assertEqual(runner_model_cache.statistics()["cache_hits"], 1)

    def test_kokoro_data_directory_persists_inside_resident_worker(self):
        _reset_runner_cache(self)
        data = self.root / "espeak-ng-data"
        data.mkdir()
        loader = SimpleNamespace(get_data_path=lambda: str(data))
        runner_model_cache._enabled = True
        self.addCleanup(kokoro_runtime._cleanup_resident_directory)
        with mock.patch.dict(sys.modules, {"espeakng_loader": loader}), mock.patch.dict(os.environ):
            with kokoro_runtime.kokoro_data_directory():
                first = Path(os.environ["ESPEAK_DATA_PATH"])
                self.assertTrue((first / "espeak-ng-data").is_symlink())
            # Must persist after context exit in resident mode
            self.assertTrue(first.is_dir())
            self.assertEqual(Path(os.environ["ESPEAK_DATA_PATH"]), first)
            with kokoro_runtime.kokoro_data_directory():
                second = Path(os.environ["ESPEAK_DATA_PATH"])
            self.assertEqual(first, second)

    def test_music_requantize_runner_accepts_unquantized_fp16_checkpoint(self):
        source = self.root / "minimax-fp16"
        source.mkdir()
        (source / "config.json").write_text(json.dumps({"model_type": "minimax_music3", "dtype": "float16"}))
        (source / "tokenizer.json").write_text("{}")
        dest = self.root / "minimax-q4"

        calls = {"dequant": 0, "quant": 0, "saved": False}

        class FakeModel:
            def parameters(self):
                return {}

        def fake_dequant(m):
            calls["dequant"] += 1
            return m

        def fake_quant(m, cfg, group_size, bits, quant_predicate=None):
            calls["quant"] += 1
            return m, dict(cfg, quantization={"group_size": group_size, "bits": bits})

        def fake_save_model(d, m, donate_model=True):
            calls["saved"] = True
            (Path(d) / "model.safetensors").write_bytes(b"q4")

        def fake_save_config(cfg, path):
            Path(path).write_text(json.dumps(cfg))

        mx = SimpleNamespace(eval=lambda *a: None, clear_cache=lambda: None)
        modules = {
            "mlx": SimpleNamespace(core=mx),
            "mlx.core": mx,
            "mlx_audio": types.ModuleType("mlx_audio"),
            "mlx_audio.music": SimpleNamespace(load=lambda p: FakeModel()),
            "mlx_audio.convert": SimpleNamespace(build_quant_predicate=lambda m: None),
            "mlx_audio.lm": types.ModuleType("mlx_audio.lm"),
            "mlx_audio.lm.convert": SimpleNamespace(
                dequantize_model=fake_dequant,
                quantize_model=fake_quant,
                save_config=fake_save_config,
                save_model=fake_save_model,
            ),
        }
        with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ):
            music_requantize_runner.main(["--hf-path", str(source), "--mlx-path", str(dest), "--quantize", "--q-bits", "4"])

        self.assertEqual(calls["dequant"], 0)
        self.assertEqual(calls["quant"], 1)
        self.assertTrue(calls["saved"])
        saved_cfg = json.loads((dest / "config.json").read_text())
        self.assertEqual(saved_cfg["quantization"], {"group_size": 64, "bits": 4})

    @unittest.skipUnless(HAS_NUMPY, "requires NumPy")
    def test_depth_cache_preallocates_without_concatenate(self):
        import numpy as np

        concat_calls = []

        def forbid_concatenate(*args, **kwargs):
            concat_calls.append((args, kwargs))
            return np.concatenate(*args, **kwargs)

        def attention(q, k, v, scale, mask=None):
            scores = (q @ k.transpose(0, 1, 3, 2)) * scale
            if mask == "causal":
                scores = np.where(np.triu(np.ones(scores.shape[-2:], dtype=bool), 1), -np.inf, scores)
            weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
            weights /= weights.sum(axis=-1, keepdims=True)
            return weights @ v

        class Embedding:
            def __init__(self, count, width):
                self.weight = np.broadcast_to(np.arange(count)[:, None], (count, width)).astype(np.float32) / 8

            def __call__(self, indices):
                return self.weight[indices]

        core = types.ModuleType("mlx.core")
        for name in ("arange", "array", "broadcast_to", "cumsum", "float32", "zeros_like", "ones_like", "zeros"):
            setattr(core, name, getattr(np, name))
        core.concatenate = forbid_concatenate
        core.fast = SimpleNamespace(scaled_dot_product_attention=attention)
        nn = types.ModuleType("mlx.nn")
        nn.Module = object
        nn.Identity = lambda: lambda x: x
        nn.silu = lambda x: x / (1 + np.exp(-x))
        pkg = types.ModuleType("mlx")
        pkg.__path__ = []
        pkg.core, pkg.nn = core, nn

        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": core, "mlx.nn": nn}):
            spec = importlib.util.spec_from_file_location(
                "mlx_agent._test_prealloc_music_speed",
                Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "music_speed.py",
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            attn = SimpleNamespace(
                heads=1, head_dim=4, to_q=np.zeros_like, to_k=np.zeros_like,
                to_v=lambda x: x, to_out=lambda x: x,
            )
            decoder = SimpleNamespace(
                pos_embedding=Embedding(16, 4),
                projection=lambda x: x,
                audio_embeddings=None,
                audio_heads=[],
                norm=lambda x: x,
                layers=[SimpleNamespace(
                    input_layernorm=lambda x: x, attn=attn,
                    post_attention_layernorm=lambda x: x,
                    gate_proj=np.zeros_like, up_proj=np.ones_like, down_proj=lambda x: x,
                )],
            )
            cached = mod._DepthCache(decoder)
            values = np.arange(64).reshape(2, 8, 4).astype(np.float32) / 32
            positioned = values + decoder.pos_embedding(np.arange(8))
            expected = positioned + np.cumsum(positioned, axis=1) / np.arange(1, 9)[None, :, None]
            for length in range(2, 9):
                actual = cached(values[:, :length])
                np.testing.assert_allclose(actual, expected[:, :length], atol=2e-5, rtol=2e-5)
            self.assertEqual(concat_calls, [])


class NuanceAndConditioningTests(unittest.TestCase):
    def setUp(self):
        from tests.unit.ownership_fixtures import isolate
        isolate(self)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.manifests = load_manifests()
        for bid in ("mlx-audio", "ace-step"):
            venv = self.root / "backends" / bid
            (venv / "bin").mkdir(parents=True)
            (venv / "bin" / "python").touch()
            (venv / INSTALL_MARKER).write_text(
                json.dumps({"id": bid, "version": self.manifests[bid]["version"]})
            )
        self.registries = load_registries(self.manifests, root=self.root / "backends", find_spec=lambda name: None)

    def _acestep_model(self, name="acestep-v15-base", is_turbo=False):
        checkpoints = self.root / "ACE-Step-1.5" / "checkpoints"
        model = checkpoints / name
        model.mkdir(parents=True, exist_ok=True)
        (model / "config.json").write_text(json.dumps({"model_type": "acestep", "is_turbo": is_turbo}))
        (model / "model.safetensors").write_bytes(b"weights")
        (model / "silence_latent.pt").write_bytes(b"silence")
        for sibling in ("vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-1.7B"):
            (checkpoints / sibling).mkdir(exist_ok=True)
            (checkpoints / sibling / "config.json").write_text("{}")
        (checkpoints / "acestep-5Hz-lm-1.7B" / "model.safetensors").write_bytes(b"weights")
        return model

    def test_music_nuance_controls_validate_propagate_and_block_escapes(self):
        model = self._acestep_model()
        out = self.root / "song.wav"
        lora_dir = self.root / "my_lora"
        lora_dir.mkdir()
        (lora_dir / "adapter_model.safetensors").write_bytes(b"weights")

        plan = plan_music(
            str(model), "ambient synth", "[verse]\nHello", str(out),
            steps=20, guidance=4.5, shift=2.0, planner_mode="auto", planner_temp=0.75,
            language="en", lora=str(lora_dir),
            manifests=self.manifests, registries=self.registries, root=self.root / "backends",
        )
        argv = plan["argv"]
        self.assertEqual(argv[argv.index("--guidance") + 1], "4.5")
        self.assertEqual(argv[argv.index("--shift") + 1], "2.0")
        self.assertEqual(argv[argv.index("--planner-temp") + 1], "0.75")
        self.assertEqual(argv[argv.index("--language") + 1], "en")
        self.assertEqual(argv[argv.index("--lora") + 1], str(lora_dir))

        plan_off = plan_music(
            str(model), "ambient synth", "[instrumental]", str(self.root / "off.wav"),
            steps=20, planner_mode="off",
            manifests=self.manifests, registries=self.registries, root=self.root / "backends",
        )
        self.assertNotIn("--planner", plan_off["argv"])
        self.assertIsNone(plan_off["planner"])
        self.assertEqual(plan_off["planner_mode"], "off")

        # Symlink escape and path traversal refusals on lora & source
        outside = self.root / "outside.safetensors"
        outside.write_bytes(b"secret")
        symlink_lora = self.root / "escape.safetensors"
        symlink_lora.symlink_to(outside)
        evil_dir = self.root / "evil_lora"
        evil_dir.mkdir()
        (evil_dir / "adapter_model.safetensors").symlink_to(outside)
        symlink_source = self.root / "escape.wav"
        symlink_source.symlink_to(outside)

        for kwargs in (
            {"guidance": -1.0},
            {"guidance": 25.0},
            {"shift": 0.0},
            {"shift": 11.0},
            {"planner_mode": "always"},
            {"planner_mode": "off", "planner_temp": 0.5},
            {"planner_temp": 2.5},
            {"language": "e n"},
            {"lora": str(symlink_lora)},
            {"lora": str(evil_dir)},
            {"lora": str(self.root / "my_lora" / ".." / "my_lora")},
            {"task": "cover", "source": str(symlink_source)},
            {"task": "cover", "source": str(self.root / "a" / ".." / "outside.wav")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(MusicError) as caught:
                plan_music(
                    str(model), "ambient", "[instrumental]", str(self.root / "bad.wav"),
                    steps=8, manifests=self.manifests, registries=self.registries,
                    root=self.root / "backends", **kwargs,
                )
            self.assertEqual(caught.exception.code, "invalid_arguments")

        # task_kinds and served propagate all ACE-Step controls including cover/repaint/complete
        source = self.root / "mix.wav"
        source.write_bytes(b"RIFF")
        req = {
            "schema": REQUEST_SCHEMA,
            "kind": "music_generation",
            "model_path": str(model),
            "parameters": {
                "caption": "soul groove", "steps": 20, "guidance": 5.0, "shift": 2.0,
                "planner_mode": "off", "language": "en", "lora": str(lora_dir),
                "task": "complete", "source": str(source), "tracks": ["drums", "bass"],
            },
        }
        validated = validate_request(req)
        self.assertEqual(validated["parameters"]["tracks"], ["drums", "bass"])
        self.assertEqual(validated["parameters"]["guidance"], 5.0)
        self.assertEqual(validated["parameters"]["lora"], str(lora_dir))

        ns = SimpleNamespace(
            caption="trap", lyrics="[instrumental]", duration=15.0, steps=8, seed=42,
            bpm=None, time_signature=None, reference=None, key=None, keep_caption=False,
            guidance=6.0, shift=2.5, planner_mode="off", planner_temp=None, language="en",
            lora=str(lora_dir), task="cover", source=str(source), cover_strength=0.4,
            repaint_start=None, repaint_end=None, track=["drums"],
        )
        kind, params = served.request("music", ns)
        self.assertEqual(kind, "music_generation")
        self.assertEqual(params["guidance"], 6.0)
        self.assertEqual(params["shift"], 2.5)
        self.assertEqual(params["planner_mode"], "off")
        self.assertEqual(params["lora"], str(lora_dir))
        self.assertEqual(params["task"], "cover")
        self.assertEqual(params["cover_strength"], 0.4)
        self.assertEqual(params["tracks"], ["drums"])

    @unittest.skipUnless(HAS_NUMPY, "requires NumPy")
    def test_speak_nuance_cloning_and_16k_sentence_chunking(self):
        import numpy as np

        model = self.root / "qwen3-tts"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "qwen3_tts"}))
        ref_audio = self.root / "voice_ref.wav"
        ref_audio.write_bytes(b"RIFF")
        out = self.root / "spoken.wav"

        # 5,000+ chars across sentences (up to 16,000 allowed)
        long_text = " ".join(f"Sentence number {i} speaks clearly." for i in range(180))
        self.assertGreater(len(long_text), 5000)
        self.assertLessEqual(len(long_text), 16000)

        plan = plan_speak(
            model, long_text, out,
            ref_audio=str(ref_audio), ref_text="Reference transcript.",
            instruct="Speak warmly and calmly.", temperature=0.7, top_p=0.9, seed=123,
            manifests=self.manifests, registries=self.registries, root=self.root / "backends",
        )
        argv = plan["argv"]
        self.assertEqual(argv[argv.index("--ref-audio") + 1], str(ref_audio))
        self.assertIn("--ref-text=Reference transcript.", argv)
        self.assertIn("--instruct=Speak warmly and calmly.", argv)
        self.assertEqual(argv[argv.index("--temperature") + 1], "0.7")
        self.assertEqual(argv[argv.index("--top-p") + 1], "0.9")
        self.assertEqual(argv[argv.index("--seed") + 1], "123")

        # Symlink escape, traversal, >16000 chars, ref_text without ref_audio, bad bounds
        symlink_ref = self.root / "escape_ref.wav"
        symlink_ref.symlink_to(ref_audio)
        for kwargs in (
            {"text": "A. " * 6000},
            {"ref_audio": str(symlink_ref)},
            {"ref_audio": str(self.root / "sub" / ".." / "voice_ref.wav")},
            {"ref_text": "orphan"},
            {"temperature": 2.5},
            {"top_p": 0.0},
            {"seed": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(SpeakError) as caught:
                plan_speak(
                    model, kwargs.pop("text", "Hello."), self.root / "bad_speak.wav",
                    manifests=self.manifests, registries=self.registries, root=self.root / "backends",
                    **kwargs,
                )
            self.assertEqual(caught.exception.code, "invalid_arguments")

        # speak_runner executes sentence-chunked synthesis and propagates cloning/prosody kwargs
        seen_calls = []
        seeds_set = []

        class FakeTTS:
            sample_rate = 24000

            def generate(self, text, speed=1.0, verbose=False, ref_audio=None, ref_text=None,
                         instruct=None, temperature=None, top_p=None, seed=None):
                seen_calls.append({
                    "text": text, "ref_audio": ref_audio, "ref_text": ref_text,
                    "instruct": instruct, "temperature": temperature, "top_p": top_p, "seed": seed,
                })
                yield SimpleNamespace(audio=np.full(240, 0.25, dtype=np.float32), sample_rate=24000)

        mx = SimpleNamespace(
            reset_peak_memory=lambda: None,
            get_peak_memory=lambda: 0,
            random=SimpleNamespace(seed=lambda s: seeds_set.append(s)),
        )
        tts_utils = SimpleNamespace(load=lambda path, model_type=None: FakeTTS())
        modules = {
            "mlx": SimpleNamespace(core=mx),
            "mlx.core": mx,
            "mlx_audio": types.ModuleType("mlx_audio"),
            "mlx_audio.tts": types.ModuleType("mlx_audio.tts"),
            "mlx_audio.tts.utils": tts_utils,
        }
        buf = io.StringIO()
        with mock.patch.dict(sys.modules, modules), redirect_stdout(buf):
            rc = speak_runner.main(argv[2:])
        self.assertEqual(rc, 0)
        self.assertGreater(len(seen_calls), 2)
        self.assertTrue(all(len(c["text"]) <= 2000 for c in seen_calls))
        self.assertEqual(seen_calls[0]["ref_audio"], str(ref_audio))
        self.assertEqual(seen_calls[0]["instruct"], "Speak warmly and calmly.")
        self.assertEqual(seen_calls[0]["temperature"], 0.7)
        self.assertEqual(seen_calls[0]["top_p"], 0.9)
        self.assertEqual(seeds_set, [123])
        with wave.open(str(out), "rb") as wav:
            self.assertEqual(wav.getnframes(), 240 * len(seen_calls))

        # task_kinds and served propagate new speak parameters
        req = {
            "schema": MEDIA_REQUEST_SCHEMA,
            "kind": "speak",
            "model_path": str(model),
            "parameters": {
                "text": "Hello world.", "ref_audio": str(ref_audio), "ref_text": "Ref.",
                "instruct": "Excited", "temperature": 0.6, "top_p": 0.85, "seed": 99,
            },
        }
        self.assertEqual(validate_request(req)["parameters"]["instruct"], "Excited")
        ns = SimpleNamespace(
            text="Hi", voice=None, speed=1.0, lang_code=None,
            ref_audio=str(ref_audio), ref_text="Ref.", instruct="Calm",
            temperature=0.5, top_p=0.9, seed=7,
        )
        kind, params = served.request("speak", ns)
        self.assertEqual(kind, "speak")
        self.assertEqual((params["ref_audio"], params["instruct"], params["seed"]), (str(ref_audio), "Calm", 7))

    def test_transcribe_preloaded_samples_sample_rate_and_nuance_controls(self):
        model_dir = self.root / "whisper"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "whisper"}))
        audio = self.root / "clip.wav"
        audio.write_bytes(b"RIFF")

        plan = plan_transcribe(
            model_dir, audio, language="en", prompt="domain terms", temperature=0.2,
            delay_ms=480, frame_len=0.5,
            manifests=self.manifests, registries=self.registries, root=self.root / "backends",
        )
        self.assertIn("--prompt=domain terms", plan["argv"])
        self.assertEqual(plan["argv"][plan["argv"].index("--temperature") + 1], "0.2")
        self.assertEqual(plan["argv"][plan["argv"].index("--delay-ms") + 1], "480")
        self.assertEqual(plan["argv"][plan["argv"].index("--frame-len") + 1], "0.5")

        # Validation refusals
        for kwargs in ({"temperature": 2.5}, {"delay_ms": -1}, {"frame_len": 0.0}, {"prompt": "   "}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TranscribeError) as caught:
                plan_transcribe(
                    model_dir, audio, manifests=self.manifests, registries=self.registries,
                    root=self.root / "backends", **kwargs,
                )
            self.assertEqual(caught.exception.code, "invalid_arguments")

        # Runner loads audio once at model.sample_rate and passes preloaded samples + nuance kwargs
        load_calls = []
        gen_calls = []
        sentinel_samples = SimpleNamespace(shape=(48000,))

        class FakeASR:
            sample_rate = 24000

            def generate(self, audio, language=None, initial_prompt=None, temperature=None,
                         transcription_delay_ms=None, frame_len=None):
                gen_calls.append({
                    "audio": audio, "language": language, "initial_prompt": initial_prompt,
                    "temperature": temperature, "transcription_delay_ms": transcription_delay_ms,
                    "frame_len": frame_len,
                })
                return SimpleNamespace(text="hello world", segments=[])

        def fake_load_audio(path, sr=16000):
            load_calls.append((path, sr))
            return sentinel_samples

        utils = types.ModuleType("mlx_audio.stt.utils")
        utils.load_model = lambda path: FakeASR()
        utils.load_audio = fake_load_audio
        modules = {
            "mlx_audio": types.ModuleType("mlx_audio"),
            "mlx_audio.stt": types.ModuleType("mlx_audio.stt"),
            "mlx_audio.stt.utils": utils,
        }
        buf = io.StringIO()
        with mock.patch.dict(sys.modules, modules), redirect_stdout(buf):
            rc = transcribe_runner.main(plan["argv"][2:])
        self.assertEqual(rc, 0)
        result = json.loads(buf.getvalue())
        self.assertEqual(load_calls, [(str(audio), 24000)])
        self.assertIs(gen_calls[0]["audio"], sentinel_samples)
        self.assertEqual(gen_calls[0]["initial_prompt"], "domain terms")
        self.assertEqual(gen_calls[0]["temperature"], 0.2)
        self.assertEqual(gen_calls[0]["transcription_delay_ms"], 480)
        self.assertEqual(gen_calls[0]["frame_len"], 0.5)
        self.assertEqual(result["audio_seconds"], 2.0)

        # task_kinds accepts new transcribe parameters
        req = {
            "schema": MEDIA_REQUEST_SCHEMA,
            "kind": "transcribe",
            "model_path": str(model_dir),
            "parameters": {
                "audio_path": str(audio), "prompt": "hint", "temperature": 0.0,
                "delay_ms": 240, "frame_len": 1.0,
            },
        }
        self.assertEqual(validate_request(req)["parameters"]["delay_ms"], 240)

    @unittest.skipUnless(HAS_NUMPY, "requires NumPy")
    def test_sam_audio_preserves_stereo_and_skips_stem_when_requested(self):
        import numpy as np

        sys.path.insert(0, str(PORTS_DIR / "mlx-audio"))
        self.addCleanup(sys.path.remove, str(PORTS_DIR / "mlx-audio"))
        port = importlib.import_module("sam_audio")

        length = 12
        # Distinct L (+0.5) and R (-0.25) stereo channels
        stereo = np.stack([
            np.full(length, 0.5, dtype=np.float32),
            np.full(length, -0.25, dtype=np.float32),
        ], axis=1)
        read_kwargs = []

        def fake_read(path, **kwargs):
            read_kwargs.append(kwargs)
            return stereo, 48000

        seen = []

        def separate_long(audios, descriptions):
            seen.append(audios.shape)
            ch_val = float(audios[0, 0, 0])
            return SimpleNamespace(
                target=[np.full(length, ch_val, dtype=np.float32)],
                residual=[np.full(length, -ch_val, dtype=np.float32)],
            )

        model = SimpleNamespace(sample_rate=48000, separate_long=separate_long)
        core = types.ModuleType("mlx.core")
        core.array, core.float32 = np.asarray, np.float32
        pkg = types.ModuleType("mlx")
        pkg.core = core
        audio_io = types.ModuleType("mlx_audio.audio_io")
        audio_io.read = fake_read

        out, rest = self.root / "stereo_drums.wav", self.root / "stereo_rest.wav"
        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": core, "mlx_audio.audio_io": audio_io}):
            res = port.generate(model, "mix.wav", str(out), str(rest), prompt="drums")
        self.assertNotIn("nchannels", read_kwargs[0])
        self.assertEqual(seen, [(1, 1, length), (1, 1, length)])
        self.assertEqual(res["sample_rate"], 48000)
        with wave.open(str(out), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getnframes()), (2, length))
            pcm = np.frombuffer(wav.readframes(length), dtype="<i2").reshape(-1, 2)
            self.assertTrue(np.all(pcm[:, 0] == 16383))
            self.assertTrue(np.all(pcm[:, 1] == -8191))

        # skip_stem=True writes ONLY rest, never creates stem.wav
        skip_out, skip_rest = self.root / "never_created.wav", self.root / "only_rest.wav"
        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": core, "mlx_audio.audio_io": audio_io}):
            res2 = port.generate(model, "mix.wav", str(skip_out), str(skip_rest), prompt="drums", skip_stem=True)
        self.assertFalse(skip_out.exists())
        self.assertTrue(skip_rest.is_file())
        self.assertEqual(res2["rest"], str(skip_rest))

    @unittest.skipUnless(HAS_NUMPY, "requires NumPy")
    def test_mel_band_roformer_batches_windows_b4_and_task_part_rest_skips_stem(self):
        import numpy as np

        sys.path.insert(0, str(PORTS_DIR / "mlx-audio"))
        self.addCleanup(sys.path.remove, str(PORTS_DIR / "mlx-audio"))
        port = importlib.import_module("mel_band_roformer")

        class BatchRecordingEcho:
            def __init__(self):
                self.config = SimpleNamespace(chunk_size=8, num_overlap=2, sample_rate=44100)
                self.shapes = []

            def __call__(self, batch):
                self.shapes.append(batch.shape)
                return batch

        mixture = np.random.default_rng(11).uniform(-0.8, 0.8, size=(2, 60)).astype(np.float32)
        core = types.ModuleType("mlx.core")
        core.array, core.float32 = np.asarray, np.float32
        pkg = types.ModuleType("mlx")
        pkg.core = core
        audio_io = types.ModuleType("mlx_audio.audio_io")
        audio_io.read = lambda *a, **k: (mixture.T, 44100)

        model = BatchRecordingEcho()
        out, rest = self.root / "v.wav", self.root / "r.wav"
        with mock.patch.dict(sys.modules, {"mlx": pkg, "mlx.core": core, "mlx_audio.audio_io": audio_io}):
            port.generate(model, "mix.wav", str(out), str(rest))
        # Must batch windows at B=4
        self.assertIn((4, 2, 8), model.shapes)
        with wave.open(str(out), "rb") as wav:
            self.assertEqual((wav.getnchannels(), wav.getnframes()), (2, 60))

        # task_kinds source_separation part="rest" passes --skip-stem and never writes stem.wav
        sep_model = self.root / "mbr"
        sep_model.mkdir()
        (sep_model / "config.json").write_text(json.dumps({"model_type": "mel_band_roformer"}))
        mix_file = self.root / "mix.wav"
        mix_file.write_bytes(b"RIFF")
        out_dir = self.root / "task_out"
        out_dir.mkdir()
        kind = task_kinds.get("source_separation")
        with mock.patch("mlx_agent.separate.load_manifests", return_value=self.manifests),                 mock.patch("mlx_agent.separate.load_registries", return_value=self.registries),                 mock.patch("mlx_agent.separate.is_installed", return_value=True),                 mock.patch("mlx_agent.separate.backend_python", return_value=self.root / "backends/mlx-audio/bin/python"):
            plan = kind.plan(
                {
                    "schema": MEDIA_REQUEST_SCHEMA,
                    "kind": "source_separation",
                    "model_path": str(sep_model),
                    "parameters": {"audio_path": str(mix_file), "part": "rest"},
                },
                out_dir,
                str(mix_file),
            )
        self.assertIn("--skip-stem", plan["argv"])
        # Execute separate_runner directly with our port and verify stem.wav is never written!
        buf = io.StringIO()
        port_mod = types.ModuleType("mlx_audio.mlx_agent_ports.mel_band_roformer")
        port_mod.load = lambda path: BatchRecordingEcho()
        port_mod.generate = port.generate
        with mock.patch.dict(sys.modules, {
            "mlx": pkg, "mlx.core": core, "mlx_audio.audio_io": audio_io,
            "mlx_audio.mlx_agent_ports.mel_band_roformer": port_mod,
        }), redirect_stdout(buf):
            rc = separate_runner.main(plan["argv"][2:])
        self.assertEqual(rc, 0)
        self.assertFalse((out_dir / "stem.wav").exists())
        self.assertTrue((out_dir / "output.wav").is_file())

    @unittest.skipUnless(importlib.util.find_spec("jsonschema") is not None, "requires jsonschema")
    def test_task_request_schema_matches_runtime_for_music_speak_and_transcribe_controls(self):
        from jsonschema import Draft202012Validator, FormatChecker

        schema_path = Path(__file__).resolve().parents[2] / "schemas" / "task-request.schema.json"
        schema_validator = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")),
                                                format_checker=FormatChecker())

        real_dir = self.root / "real_media"
        real_dir.mkdir()
        source = real_dir / "source.wav"
        source.write_bytes(b"RIFF")
        ref = real_dir / "ref.flac"
        ref.write_bytes(b"fLaC")
        lora_dir = real_dir / "lora_adapter"
        lora_dir.mkdir()
        (lora_dir / "adapter_model.safetensors").write_bytes(b"weights")
        lora_file = real_dir / "adapter.safetensors"
        lora_file.write_bytes(b"weights")

        valid_requests = [
            {
                "schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": str(self.root / "acestep"),
                "parameters": {
                    "caption": "warm synth", "lyrics": "[instrumental]", "duration": 30, "steps": 20, "seed": 7,
                    "bpm": 120, "time_signature": 4, "reference": str(ref), "key": "F# minor", "keep_caption": True,
                    "guidance": 6.5, "shift": 2.5, "planner_mode": "auto", "planner_temp": 0.85,
                    "language": "en", "lora": str(lora_dir),
                },
            },
            {
                "schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": str(self.root / "acestep"),
                "parameters": {
                    "caption": "cover take", "task": "cover", "source": str(source), "cover_strength": 0.4,
                    "planner_mode": "off", "lora": str(lora_file),
                },
            },
            {
                "schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": str(self.root / "acestep"),
                "parameters": {
                    "caption": "repaint take", "task": "repaint", "source": str(source),
                    "repaint_start": 4.5, "repaint_end": 12.0,
                },
            },
            {
                "schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": str(self.root / "acestep"),
                "parameters": {
                    "caption": "complete take", "task": "complete", "source": str(source),
                    "tracks": ["drums", "bass"],
                },
            },
            {
                "schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": str(self.root / "tts"),
                "parameters": {
                    "text": "Hello world.", "voice": "af_heart", "speed": 1.0, "lang_code": "en",
                    "ref_audio": str(ref), "ref_text": "Reference line.", "instruct": "Speak softly.",
                    "temperature": 0.7, "top_p": 0.9, "seed": 42,
                },
            },
            {
                "schema": MEDIA_REQUEST_SCHEMA, "kind": "transcribe", "model_path": str(self.root / "asr"),
                "parameters": {
                    "audio_path": str(source), "language": "en", "words": True,
                    "prompt": "Kubernetes, MLX", "temperature": 0.2, "delay_ms": 480, "frame_len": 0.5,
                },
            },
        ]
        for req in valid_requests:
            with self.subTest(valid=req["kind"], keys=sorted(req["parameters"])):
                self.assertTrue(schema_validator.is_valid(req), list(schema_validator.iter_errors(req)))
                validate_request(req)

        invalid_requests = [
            # additionalProperties: false still enforced
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "unknown_opt": 1}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": "/m",
             "parameters": {"text": "hi", "unknown_opt": 1}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "transcribe", "model_path": "/m",
             "parameters": {"audio_path": str(source), "unknown_opt": 1}},
            # music bounds, enums & cross-field rules
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "guidance": 21.0}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "shift": 0.05}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "planner_mode": "always"}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "planner_mode": "off", "planner_temp": 0.5}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "language": "e1"}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "source": str(source)}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "task": "cover"}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "task": "cover", "source": str(source), "cover_strength": 1.5}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "task": "repaint", "source": str(source)}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "task": "complete", "source": str(source), "tracks": ["drums", "drums"]}},
            {"schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": "/m",
             "parameters": {"caption": "x", "task": "complete", "source": str(source), "tracks": ["kazoo"]}},
            # speak bounds & dependency
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": "/m",
             "parameters": {"text": "hi", "ref_text": "orphan"}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": "/m",
             "parameters": {"text": "hi", "instruct": "   "}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": "/m",
             "parameters": {"text": "hi", "temperature": 2.5}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": "/m",
             "parameters": {"text": "hi", "top_p": 0.0}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": "/m",
             "parameters": {"text": "hi", "seed": -1}},
            # transcribe bounds
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "transcribe", "model_path": "/m",
             "parameters": {"audio_path": str(source), "prompt": "   "}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "transcribe", "model_path": "/m",
             "parameters": {"audio_path": str(source), "temperature": 2.1}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "transcribe", "model_path": "/m",
             "parameters": {"audio_path": str(source), "delay_ms": 10001}},
            {"schema": MEDIA_REQUEST_SCHEMA, "kind": "transcribe", "model_path": "/m",
             "parameters": {"audio_path": str(source), "frame_len": 0.0}},
        ]
        for req in invalid_requests:
            with self.subTest(invalid=req["kind"], params=req["parameters"]):
                self.assertFalse(schema_validator.is_valid(req))
                with self.assertRaises(TaskError):
                    validate_request(req)

    def test_ancestor_symlinks_unnormalized_paths_fifos_and_request_time_validation_are_rejected(self):
        real_dir = self.root / "real_dir"
        real_dir.mkdir()
        audio = real_dir / "clip.wav"
        audio.write_bytes(b"RIFF")
        bad_ext = real_dir / "notes.txt"
        bad_ext.write_text("not audio", encoding="utf-8")
        lora_file = real_dir / "adapter.safetensors"
        lora_file.write_bytes(b"weights")
        lora_dir = real_dir / "adapter_dir"
        lora_dir.mkdir()
        (lora_dir / "adapter_model.safetensors").write_bytes(b"weights")

        # Ancestor symlink pointing to real_dir
        link_dir = self.root / "link_dir"
        link_dir.symlink_to(real_dir)

        # Leaf symlinks
        leaf_wav_link = real_dir / "leaf_link.wav"
        leaf_wav_link.symlink_to(audio)
        leaf_lora_link = real_dir / "leaf_link.safetensors"
        leaf_lora_link.symlink_to(lora_file)

        # Directory disguised as .wav, FIFO disguised as .wav and .safetensors, and LoRA dir with subdir symlink / FIFO
        dir_as_wav = real_dir / "dir_as.wav"
        dir_as_wav.mkdir()
        fifo_wav = real_dir / "fifo.wav"
        os.mkfifo(fifo_wav)
        fifo_lora = real_dir / "fifo.safetensors"
        os.mkfifo(fifo_lora)
        lora_with_sublink = real_dir / "lora_sublink"
        lora_with_sublink.mkdir()
        (lora_with_sublink / "sub").symlink_to(lora_dir)
        lora_with_fifo = real_dir / "lora_fifo"
        lora_with_fifo.mkdir()
        os.mkfifo(lora_with_fifo / "pipe.safetensors")

        unnormalized_dot = f"{real_dir}/./clip.wav"
        unnormalized_slash = f"{real_dir}//clip.wav"
        unnormalized_lora_dot = f"{real_dir}/./adapter.safetensors"
        unnormalized_lora_slash = f"{real_dir}//adapter_dir"
        unnormalized_lora_trailing = f"{lora_dir}/"

        # 1. validate_request() for speak rejects ancestor symlinks, leaf symlinks, bad extensions, FIFOs, and unnormalized paths
        bad_ref_audios = [
            str(link_dir / "clip.wav"),
            str(leaf_wav_link),
            str(bad_ext),
            str(dir_as_wav),
            str(fifo_wav),
            unnormalized_dot,
            unnormalized_slash,
            str(real_dir / "missing.wav"),
        ]
        for ref_path in bad_ref_audios:
            with self.subTest(speak_ref_audio=ref_path):
                req = {
                    "schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": str(self.root / "tts"),
                    "parameters": {"text": "Hello.", "ref_audio": ref_path},
                }
                with self.assertRaises(TaskError) as caught:
                    validate_request(req)
                self.assertEqual(caught.exception.code, "invalid_arguments")

        # 2. validate_request() for music_generation rejects ancestor symlinks, leaf symlinks, bad extensions, FIFOs, and unnormalized paths
        bad_music_params = [
            {"caption": "x", "reference": str(link_dir / "clip.wav")},
            {"caption": "x", "reference": str(leaf_wav_link)},
            {"caption": "x", "reference": str(bad_ext)},
            {"caption": "x", "reference": str(fifo_wav)},
            {"caption": "x", "reference": str(dir_as_wav)},
            {"caption": "x", "reference": unnormalized_dot},
            {"caption": "x", "reference": unnormalized_slash},
            {"caption": "x", "task": "cover", "source": str(link_dir / "clip.wav")},
            {"caption": "x", "task": "cover", "source": str(fifo_wav)},
            {"caption": "x", "task": "cover", "source": str(bad_ext)},
            {"caption": "x", "task": "cover", "source": unnormalized_dot},
            {"caption": "x", "task": "cover", "source": unnormalized_slash},
            {"caption": "x", "lora": str(link_dir / "adapter.safetensors")},
            {"caption": "x", "lora": str(link_dir / "adapter_dir")},
            {"caption": "x", "lora": str(leaf_lora_link)},
            {"caption": "x", "lora": str(bad_ext)},
            {"caption": "x", "lora": str(fifo_lora)},
            {"caption": "x", "lora": str(lora_with_sublink)},
            {"caption": "x", "lora": str(lora_with_fifo)},
            {"caption": "x", "lora": unnormalized_lora_dot},
            {"caption": "x", "lora": unnormalized_lora_slash},
            {"caption": "x", "lora": unnormalized_lora_trailing},
            {"caption": "x", "lora": "/"},
        ]
        for params in bad_music_params:
            with self.subTest(music_params=params):
                req = {
                    "schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": str(self.root / "acestep"),
                    "parameters": params,
                }
                with self.assertRaises(TaskError) as caught:
                    validate_request(req)
                self.assertEqual(caught.exception.code, "invalid_arguments")

        # 3. Direct valid paths still succeed on both speak and music_generation
        self.assertEqual(
            validate_request({
                "schema": MEDIA_REQUEST_SCHEMA, "kind": "speak", "model_path": str(self.root / "tts"),
                "parameters": {"text": "Hello.", "ref_audio": str(audio)},
            })["parameters"]["ref_audio"],
            str(audio),
        )
        self.assertEqual(
            validate_request({
                "schema": REQUEST_SCHEMA, "kind": "music_generation", "model_path": str(self.root / "acestep"),
                "parameters": {"caption": "ambient", "reference": str(audio), "lora": str(lora_dir)},
            })["parameters"]["lora"],
            str(lora_dir),
        )


if __name__ == "__main__":
    unittest.main()
