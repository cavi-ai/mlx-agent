import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.convert import (
    ConvertError,
    load_receipts,
    plan_convert,
    plan_gguf_convert,
    start_convert,
    status_convert,
)

from jsonschema import Draft202012Validator

from .test_gguf import _STRING, _UINT32, _kv, write_gguf

RECEIPT_SCHEMA = Draft202012Validator(json.loads(
    (Path(__file__).resolve().parents[2] / "schemas" / "convert-receipt.schema.json").read_text(encoding="utf-8")
))


class PlanConvertTests(unittest.TestCase):
    def test_cached_source_is_passed_as_local_path(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            entry = cache / "models--pub--model"
            snapshot = entry / "snapshots" / "abc"
            snapshot.mkdir(parents=True)
            (entry / "refs").mkdir()
            (entry / "refs" / "main").write_text("abc")
            (snapshot / "config.json").write_text('{"model_type":"qwen2"}')
            plan = plan_convert("pub/model", hf_cache=cache)
            self.assertEqual(plan["argv"][2], str(snapshot))
            self.assertEqual(plan["source"]["path"], str(snapshot))

    def test_a_revision_pinned_download_without_refs_main_is_passed_as_local_path(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            snapshot = cache / "models--pub--model" / "snapshots" / "abc"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text('{"model_type":"qwen2"}')
            plan = plan_convert("pub/model", hf_cache=cache)
            self.assertEqual(plan["argv"][2], str(snapshot))
            # Two pinned snapshots leave no single answer: convert from the hub id.
            (cache / "models--pub--model" / "snapshots" / "def").mkdir()
            self.assertEqual(plan_convert("pub/model", hf_cache=cache)["argv"][2], "pub/model")

    def test_explicit_download_directory_is_reused_and_changes_invalidate_preview(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "download"
            source.mkdir()
            (source / "config.json").write_text('{"model_type":"qwen2"}')
            first = plan_convert("pub/model", source_path=str(source))
            self.assertEqual(first["argv"][2], str(source))
            (source / "config.json").write_text('{"model_type":"qwen3"}')
            second = plan_convert("pub/model", source_path=str(source))
            self.assertNotEqual(first["preview_hash"], second["preview_hash"])

    def test_default_plan(self):
        plan = plan_convert("pub/model")
        self.assertEqual(plan["q_bits"], 4)
        self.assertEqual(plan["out"], "model-MLX-4bit")
        self.assertEqual(
            plan["argv"],
            ["mlx_lm.convert", "--hf-path", "pub/model", "--mlx-path", "model-MLX-4bit",
             "--quantize", "--q-bits", "4"],
        )
        self.assertNotIn("backend", plan)
        self.assertEqual(len(plan["preview_hash"]), 64)

    def test_explicit_out_and_bits(self):
        plan = plan_convert("pub/model", q_bits=8, out="/tmp/out-8")
        self.assertEqual(plan["out"], "/tmp/out-8")
        self.assertIn("--q-bits", plan["argv"])
        self.assertEqual(plan["argv"][-1], "8")

    def test_builtin_float_recipes_are_explicit_and_require_completed_marker(self):
        for bits in (16, 32):
            with self.subTest(bits=bits):
                plan = plan_convert("pub/model", q_bits=bits)
                self.assertIn("--dequantize", plan["argv"])
                self.assertEqual(plan["argv"][plan["argv"].index("--dtype") + 1], "float%d" % bits)
                self.assertNotIn("--quantize", plan["argv"])
                self.assertTrue(plan["require_completion"])

    def test_builtin_low_bit_recipes_keep_requested_width(self):
        for bits in (2, 3, 4, 5, 6, 8):
            plan = plan_convert("pub/model", q_bits=bits)
            self.assertEqual(plan["argv"][-1], str(bits))
            if bits in (2, 3): self.assertTrue(plan["require_completion"])

    def test_invalid_repo(self):
        with self.assertRaises(ConvertError) as caught:
            plan_convert("../evil")
        self.assertEqual(caught.exception.code, "invalid_repo")

    def test_invalid_q_bits(self):
        for bits in (7, True):
            with self.assertRaises(ConvertError) as caught:
                plan_convert("pub/model", q_bits=bits)
            self.assertEqual(caught.exception.code, "invalid_arguments")
            self.assertEqual(caught.exception.remediation, "Pass --q-bits 2, 3, 4, 5, 6 or 8.")

    def test_five_and_six_bit_plans_quantize_at_that_width(self):
        for bits in (5, 6):
            plan = plan_convert("pub/model", q_bits=bits)
            self.assertEqual(plan["argv"][-3:], ["--quantize", "--q-bits", str(bits)])
            self.assertEqual((plan["out"], plan["slug"], plan["q_bits"]), ("model-MLX-{0}bit".format(bits), "model-{0}bit".format(bits), bits))


class BackendConvertTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_exported_music_uses_local_requantization_but_raw_and_speech_keep_backend_converter(self):
        source = self.root / "source"
        source.mkdir()
        for model_type, quantization, dedicated in (
                ("minimax_music3", {"bits": 8, "group_size": 64}, True),
                ("minimax_music3", None, False), ("kokoro", {"bits": 8}, False)):
            with self.subTest(model_type=model_type, quantization=quantization):
                config = {"model_type": model_type}
                if quantization:
                    config["quantization"] = quantization
                (source / "config.json").write_text(json.dumps(config))
                plan = plan_convert("pub/model", backend="mlx-audio", source_path=str(source),
                                    backends_root_dir=self.root)
                if dedicated:
                    self.assertTrue(plan["argv"][1].endswith("music_requantize_runner.py"))
                else:
                    self.assertEqual(plan["argv"][1:3], ["-m", "mlx_audio.convert"])
                self.assertEqual(plan["argv"][plan["argv"].index("--hf-path") + 1], str(source))

    def test_backend_plan_uses_the_backend_venv(self):
        plan = plan_convert("openai/whisper-tiny", backend="mlx-audio", backends_root_dir=self.root)
        self.assertEqual(plan["backend"], "mlx-audio")
        self.assertEqual(plan["argv"], [
            str(self.root / "mlx-audio" / "bin" / "python"), "-m", "mlx_audio.convert",
            "--hf-path", "openai/whisper-tiny", "--mlx-path", "whisper-tiny-MLX-4bit",
            "--quantize", "--q-bits", "4",
        ])
        self.assertNotIn("--trust-remote-code", plan["argv"])

    def test_backend_plan_rejects_inference_only_separation(self):
        source = self.root / "source"
        source.mkdir()
        (source / "config.json").write_text('{"model_type": "mel_band_roformer"}', encoding="utf-8")
        for options in ({"model_type": "mel-band-roformer"}, {"source_path": source}):
            with self.subTest(options=options), self.assertRaises(ConvertError) as caught:
                plan_convert("pub/model", backend="mlx-audio", backends_root_dir=self.root, **options)
            self.assertEqual(caught.exception.code, "conversion_unavailable")
            self.assertIn("convert separate", caught.exception.remediation)

    def test_unknown_backend_is_refused(self):
        with self.assertRaises(ConvertError) as caught:
            plan_convert("pub/model", backend="nope")
        self.assertEqual(caught.exception.code, "unknown_backend")

    def test_five_and_six_bits_reach_converters_that_accept_them_and_only_those(self):
        for backend in ("mlx-vlm", "mlx-audio"):
            plan = plan_convert("pub/model", q_bits=6, backend=backend, backends_root_dir=self.root)
            self.assertEqual(plan["argv"][-2:], ["--q-bits", "6"])
        laya = plan_convert("convaiinnovations/laya", q_bits=6, backend="mlx-embeddings", model_type="laya", backends_root_dir=self.root)
        self.assertEqual(laya["argv"][-2:], ["--q-bits", "6"])
        refused = (
            ("mlx-video", None, 5, "The mlx-video converter converts at 4 or 8 bits only.", "Pass --q-bits 4 or 8."),
            ("mlx-embeddings", "laya", 5, "The laya port converts at 6 or 8 bits only.", "Pass --q-bits 6 or 8."),
            ("mlx-audio", "audio8_asr_infinite", 6, "The audio8_asr_infinite port converts at 4 or 8 bits only.", "Pass --q-bits 4 or 8."),
        )
        for backend, model_type, bits, message, remediation in refused:
            with self.subTest(backend=backend, model_type=model_type, bits=bits):
                with self.assertRaises(ConvertError) as caught:
                    plan_convert("pub/model", q_bits=bits, backend=backend, model_type=model_type, backends_root_dir=self.root)
                self.assertEqual((caught.exception.code, str(caught.exception), caught.exception.remediation),
                                 ("invalid_arguments", message, remediation))

    def test_exported_music_requantizes_at_four_or_eight_bits_only(self):
        source = self.root / "music"
        source.mkdir()
        (source / "config.json").write_text(json.dumps({"model_type": "minimax_music3", "quantization": {"bits": 8, "group_size": 64}}))
        with self.assertRaises(ConvertError) as caught:
            plan_convert("pub/model", q_bits=6, backend="mlx-audio", source_path=str(source), backends_root_dir=self.root)
        self.assertEqual(caught.exception.remediation, "Pass --q-bits 4 or 8.")
        raw = self.root / "raw"
        raw.mkdir()
        (raw / "config.json").write_text(json.dumps({"model_type": "minimax_music3"}))
        plan = plan_convert("pub/model", q_bits=6, backend="mlx-audio", source_path=str(raw), backends_root_dir=self.root)
        self.assertEqual(plan["argv"][1:3], ["-m", "mlx_audio.convert"])

    def test_start_refuses_uninstalled_backend(self):
        plan = plan_convert("openai/whisper-tiny", backend="mlx-audio", backends_root_dir=self.root)
        with self.assertRaises(ConvertError) as caught:
            start_convert(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                          spawn=lambda argv, log: 1, model_present=lambda repo: True)
        self.assertEqual(caught.exception.code, "backend_not_installed")
        self.assertIn("backend install mlx-audio", caught.exception.remediation)

    def test_backend_plan_names_the_ports_it_installs(self):
        plan = plan_convert("Edge0/Audio8-ASR-Infinite", backend="mlx-audio", backends_root_dir=self.root)
        self.assertEqual(plan["ports"], ["audio8_asr_infinite", "mel_band_roformer", "sam_audio"])
        self.assertNotIn("ports", plan_convert("pub/model", backend="mlx-vlm", backends_root_dir=self.root))

    def test_model_type_selects_a_port_converter_only_where_the_port_ships_one(self):
        plan = plan_convert("convaiinnovations/laya", q_bits=8, backend="mlx-embeddings", model_type="laya", backends_root_dir=self.root)
        self.assertEqual(plan["argv"][1:3], ["-m", "mlx_embeddings.classifiers.laya.convert"])
        self.assertEqual(plan["port_converter"], "mlx_embeddings.classifiers.laya.convert")
        self.assertEqual(plan["ports"], ["kev", "laya"])
        default = plan_convert("convaiinnovations/laya", q_bits=8, backend="mlx-embeddings", backends_root_dir=self.root)
        self.assertEqual(default["argv"][1:3], ["-m", "mlx_embeddings.convert"])
        self.assertNotIn("port_converter", default)
        self.assertNotEqual(plan["preview_hash"], default["preview_hash"])
        whisper = plan_convert("openai/whisper-tiny", backend="mlx-audio", model_type="whisper", backends_root_dir=self.root)
        self.assertEqual(whisper["argv"][1:3], ["-m", "mlx_audio.convert"])
        for bad in ("../x", "laya; rm", "", 3):
            with self.subTest(model_type=bad):
                with self.assertRaises(ConvertError) as caught:
                    plan_convert("pub/model", backend="mlx-embeddings", model_type=bad, backends_root_dir=self.root)
                self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_a_port_converts_only_at_its_declared_bit_widths(self):
        with self.assertRaises(ConvertError) as caught:
            plan_convert("convaiinnovations/laya", q_bits=4, backend="mlx-embeddings", model_type="laya", backends_root_dir=self.root)
        self.assertEqual(caught.exception.code, "invalid_arguments")
        self.assertEqual(caught.exception.remediation, "Pass --q-bits 6 or 8.")
        self.assertEqual(plan_convert("pub/model", q_bits=4, backend="mlx-embeddings", backends_root_dir=self.root)["q_bits"], 4)

    def test_triposg_converts_unquantized_at_32_bits_and_no_other_conversion_does(self):
        full = plan_convert("VAST-AI/TripoSG", q_bits=32, backend="mlx-3d", model_type="triposg", backends_root_dir=self.root)
        self.assertEqual(full["q_bits"], 32)
        self.assertEqual(full["argv"][1:3], ["-m", "mlx.mlx_agent_ports.triposg.convert"])
        self.assertNotIn("--quantize", full["argv"])
        self.assertNotIn("--q-bits", full["argv"])
        eight = plan_convert("VAST-AI/TripoSG", q_bits=8, backend="mlx-3d", model_type="triposg", backends_root_dir=self.root)
        self.assertEqual(eight["argv"][-3:], ["--quantize", "--q-bits", "8"])
        self.assertNotEqual(full["preview_hash"], eight["preview_hash"])
        for settings in ({"q_bits": 16, "backend": "mlx-embeddings"},
                         {"q_bits": 32, "backend": "mlx-embeddings", "model_type": "laya"},
                         {"q_bits": 32, "backend": "mlx-embeddings"}):
            with self.subTest(settings=settings), self.assertRaises(ConvertError) as caught:
                plan_convert("pub/model", backends_root_dir=self.root, **settings)
            self.assertEqual(caught.exception.code, "invalid_arguments")

    def cache(self, repo, subfolder):
        entry = self.root / "hub" / "models--{0}".format(repo.replace("/", "--"))
        (entry / "refs").mkdir(parents=True)
        (entry / "refs" / "main").write_text("abc123\n", encoding="utf-8")
        folder = entry / "snapshots" / "abc123" / subfolder
        folder.mkdir(parents=True)
        return folder

    def test_a_recipe_converts_from_the_cached_base_and_lora(self):
        base = self.root / "hub" / "models--Qwen--Qwen-Image-2.1" / "snapshots" / "d26bb61231c349cf6b7896fa83353113880e1ba3"
        base.mkdir(parents=True)
        with self.assertRaises(ConvertError) as caught:
            plan_convert("abenzerps/Qwen-Image-2.1-Uncensored-GGUF", q_bits=8, backend="mflux", model_type="qwen_image_21",
                         hf_cache=str(self.root / "hub"), backends_root_dir=self.root)
        self.assertEqual(caught.exception.code, "recipe_not_cached")
        lora = self.cache("abenzerps/Qwen-Image-2.1-Uncensored-GGUF", ".")
        (lora / "qwen-image-2.1-uncensored-lora.safetensors").write_bytes(b"x")
        plan = plan_convert("abenzerps/Qwen-Image-2.1-Uncensored-GGUF", q_bits=8, backend="mflux", model_type="qwen_image_21",
                            out=str(self.root / "out"), hf_cache=str(self.root / "hub"), backends_root_dir=self.root)
        argv = plan["argv"]
        self.assertEqual(argv[1:3], ["-m", "mflux.mlx_agent_ports.qwen_image_21.convert"])
        self.assertEqual(argv[argv.index("--hf-path") + 1], str(base))
        self.assertEqual(Path(argv[argv.index("--lora") + 1]).resolve(), (lora / "qwen-image-2.1-uncensored-lora.safetensors").resolve())
        self.assertEqual((argv[-2], argv[-1]), ("--lora-scale", "1.0"))
        self.assertEqual(plan["recipe"]["base"], "Qwen/Qwen-Image-2.1")
        venv = self.root / "mflux"
        (venv / "lib" / "python3.12" / "site-packages" / "mflux").mkdir(parents=True)
        (venv / "bin").mkdir()
        (venv / "bin" / "python").write_text("", encoding="utf-8")
        (venv / ".mlx-agent-backend.json").write_text(json.dumps({"id": "mflux", "version": "0.24.0"}), encoding="utf-8")
        outcome = start_convert(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                                spawn=lambda argv, log: 99, model_present=lambda repo: True)
        RECEIPT_SCHEMA.validate(outcome["receipt"])
        self.assertTrue((venv / "lib" / "python3.12" / "site-packages" / "mflux" / "mlx_agent_ports" / "qwen_image_21" / "convert.py").is_file())
        pipeline = plan_convert("Qwen/Qwen-Image-2.1", q_bits=4, backend="mflux", model_type="qwen_image_21", backends_root_dir=self.root)
        self.assertEqual(pipeline["argv"][pipeline["argv"].index("--hf-path") + 1], "Qwen/Qwen-Image-2.1")
        self.assertNotIn("recipe", pipeline)

    def test_trellis2_converts_with_the_cached_files_it_reads_from_other_repositories(self):
        hub = str(self.root / "hub")
        source = self.cache("microsoft/TRELLIS.2-4B", ".")
        options = dict(q_bits=32, backend="mlx-3d", model_type="trellis2", hf_cache=hub, backends_root_dir=self.root)
        with self.assertRaises(ConvertError) as caught:
            plan_convert("microsoft/TRELLIS.2-4B", **options)
        self.assertEqual(caught.exception.code, "requirement_not_cached")
        self.assertEqual(caught.exception.remediation,
                         "Download it first: mlx-agent intake fetch microsoft/TRELLIS.2-4B --model-type trellis2.")
        encoder = self.cache("facebook/dinov3-vitl16-pretrain-lvd1689m", ".")
        decoder = self.cache("microsoft/TRELLIS-image-large", ".")
        (decoder / "ckpts").mkdir()
        for folder, names in ((encoder, ("config.json", "model.safetensors")),
                              (decoder, ("ckpts/ss_dec_conv3d_16l8_fp16.json",))):
            for name in names:
                (folder / name).write_text("{}", encoding="utf-8")
        with self.assertRaises(ConvertError) as caught:
            plan_convert("microsoft/TRELLIS.2-4B", **options)
        self.assertIn("ckpts/ss_dec_conv3d_16l8_fp16.safetensors", str(caught.exception))
        (decoder / "ckpts/ss_dec_conv3d_16l8_fp16.safetensors").write_bytes(b"x")
        plan = plan_convert("microsoft/TRELLIS.2-4B", **options)
        argv = plan["argv"]
        self.assertEqual(argv[1:3], ["-m", "mlx.mlx_agent_ports.trellis2.convert"])
        self.assertEqual(argv[argv.index("--hf-path") + 1], str(source))
        self.assertEqual([argv[index + 1] for index, value in enumerate(argv) if value == "--requires"],
                         ["facebook/dinov3-vitl16-pretrain-lvd1689m={0}".format(encoder),
                          "microsoft/TRELLIS-image-large={0}".format(decoder)])
        self.assertEqual(plan["requires"], {"facebook/dinov3-vitl16-pretrain-lvd1689m": str(encoder),
                                            "microsoft/TRELLIS-image-large": str(decoder)})
        venv = self.root / "mlx-3d"
        (venv / "lib" / "python3.12" / "site-packages" / "mlx").mkdir(parents=True)
        (venv / "bin").mkdir()
        (venv / "bin" / "python").write_text("", encoding="utf-8")
        (venv / ".mlx-agent-backend.json").write_text(json.dumps({"id": "mlx-3d", "version": "0.32.5"}), encoding="utf-8")
        plan = plan_convert("microsoft/TRELLIS.2-4B", out=str(self.root / "trellis2-out"), **options)
        outcome = start_convert(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                                spawn=lambda argv, log: 99, model_present=lambda repo: True)
        RECEIPT_SCHEMA.validate(outcome["receipt"])
        self.assertEqual(outcome["receipt"]["q_bits"], 32)
        self.assertTrue((venv / "lib" / "python3.12" / "site-packages" / "mlx" / "mlx_agent_ports" / "trellis2" / "convert.py").is_file())
        self.assertNotIn("requires", plan_convert("VAST-AI/TripoSG", q_bits=32, backend="mlx-3d", model_type="triposg",
                                                  hf_cache=hub, backends_root_dir=self.root))

    def test_pixal3d_converts_with_the_upsampler_intake_fetch_stored_by_its_digest(self):
        hub = str(self.root / "hub")
        downloads = self.root / "downloads"
        source = self.cache("TencentARC/Pixal3D", ".")
        for repo, names in (("facebook/dinov3-vitl16-pretrain-lvd1689m", ("config.json", "model.safetensors")),
                            ("Ruicheng/moge-2-vitl", ("model.pt",))):
            folder = self.cache(repo, ".")
            for name in names:
                (folder / name).write_text("{}", encoding="utf-8")
        options = dict(q_bits=32, backend="mlx-3d", model_type="pixal3d", hf_cache=hub, backends_root_dir=self.root,
                       downloads_dir=downloads)
        with self.assertRaises(ConvertError) as caught:
            plan_convert("TencentARC/Pixal3D", **options)
        self.assertEqual(caught.exception.code, "requirement_not_cached")
        self.assertEqual(str(caught.exception), "pixal3d also needs naf_release.pth from github.com.")
        self.assertEqual(caught.exception.remediation,
                         "Download it first: mlx-agent intake fetch TencentARC/Pixal3D --model-type pixal3d.")
        stored = downloads / "c096c1ab2217a5c3ac136365f721685e2201379cb69d509cfb0261183847c98f" / "naf_release.pth"
        stored.parent.mkdir(parents=True)
        stored.write_bytes(b"x" * 10)
        with self.assertRaises(ConvertError):
            plan_convert("TencentARC/Pixal3D", **options)
        stored.write_bytes(b"x" * 2664431)
        plan = plan_convert("TencentARC/Pixal3D", **options)
        argv = plan["argv"]
        self.assertEqual(argv[1:3], ["-m", "mlx.mlx_agent_ports.pixal3d.convert"])
        self.assertEqual(argv[argv.index("--hf-path") + 1], str(source))
        self.assertEqual([argv[index + 1] for index, value in enumerate(argv) if value == "--download"],
                         ["naf_release.pth={0}".format(stored)])
        self.assertEqual(plan["downloads"], {"naf_release.pth": str(stored)})
        self.assertEqual(len([value for value in argv if value == "--requires"]), 2)
        self.assertNotIn("downloads", plan_convert("VAST-AI/TripoSG", q_bits=32, backend="mlx-3d", model_type="triposg",
                                                   hf_cache=hub, backends_root_dir=self.root, downloads_dir=downloads))

    def test_a_wan_checkpoint_converts_with_the_mlx_video_port_converter(self):
        plan = plan_convert("Wan-AI/Wan2.1-T2V-1.3B", hf_cache=self.root / "empty-cache", q_bits=4, backend="mlx-video", model_type="t2v",
                            out=str(self.root / "wan"), backends_root_dir=self.root)
        argv = plan["argv"]
        self.assertEqual(argv[1:3], ["-m", "mlx_video.mlx_agent_ports.t2v.convert"])
        self.assertEqual(argv[argv.index("--hf-path") + 1], "Wan-AI/Wan2.1-T2V-1.3B")
        self.assertEqual((argv[argv.index("--q-bits") + 1], "--quantize" in argv), ("4", True))
        self.assertEqual((plan["backend"], plan["ports"], plan["port_converter"]), ("mlx-video", ["t2v"], "mlx_video.mlx_agent_ports.t2v.convert"))
        self.assertNotIn("recipe", plan)

    def test_a_subfolder_receipt_matches_the_receipt_schema(self):
        self.cache("org/name", "chat")
        plan = plan_convert("org/name", subfolder="chat", out=str(self.root / "out"), hf_cache=str(self.root / "hub"))
        outcome = start_convert(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                                spawn=lambda argv, log: 99, model_present=lambda repo: True, which=lambda name: "/bin/x")
        RECEIPT_SCHEMA.validate(outcome["receipt"])
        self.assertEqual(outcome["receipt"]["source"]["subfolder"], "chat")

    def test_a_subfolder_converts_from_its_cached_folder_with_any_converter(self):
        folder = self.cache("convaiinnovations/laya", "multilingual")
        plan = plan_convert("convaiinnovations/laya", q_bits=8, backend="mlx-embeddings", model_type="laya",
                            subfolder="multilingual", hf_cache=str(self.root / "hub"), backends_root_dir=self.root)
        self.assertEqual(plan["argv"][plan["argv"].index("--hf-path") + 1], str(folder))
        self.assertEqual((plan["out"], plan["slug"]), ("laya-multilingual-MLX-8bit", "laya-multilingual-8bit"))
        self.assertEqual({key: plan["source"][key] for key in ("kind", "repo", "subfolder")}, {"kind": "hf-cache", "repo": "convaiinnovations/laya", "subfolder": "multilingual"})
        self.assertEqual(plan["source"]["path"], str(folder))
        chat = self.cache("org/name", "a/chat")
        builtin = plan_convert("org/name", subfolder="a/chat", hf_cache=str(self.root / "hub"))
        self.assertEqual(builtin["argv"][builtin["argv"].index("--hf-path") + 1], str(chat))
        self.assertEqual(builtin["out"], "name-a-chat-MLX-4bit")
        self.assertEqual(plan_convert("org/name")["source"], {"kind": "hf-cache", "repo": "org/name"})
        for subfolder, code in (("missing", "subfolder_not_cached"), ("../x", "invalid_arguments")):
            with self.subTest(subfolder=subfolder):
                with self.assertRaises(ConvertError) as caught:
                    plan_convert("org/name", subfolder=subfolder, hf_cache=str(self.root / "hub"))
                self.assertEqual(caught.exception.code, code)

    def test_start_with_installed_backend_records_it_and_syncs_ports(self):
        plan = plan_convert("openai/whisper-tiny", backend="mlx-audio", out=str(self.root / "out"), backends_root_dir=self.root)
        venv = self.root / "mlx-audio"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("", encoding="utf-8")
        (venv / ".mlx-agent-backend.json").write_text(json.dumps({"id": "mlx-audio", "version": "0.5.7"}), encoding="utf-8")
        models = venv / "lib" / "python3.12" / "site-packages" / "mlx_audio" / "stt" / "models"
        models.mkdir(parents=True)
        spawned = []
        outcome = start_convert(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                                spawn=lambda argv, log: spawned.append(argv) or 99, model_present=lambda repo: True)
        self.assertEqual(outcome["receipt"]["backend"], "mlx-audio")
        RECEIPT_SCHEMA.validate(outcome["receipt"])
        self.assertEqual(spawned[0], outcome["receipt"]["monitor_argv"])
        self.assertEqual(json.loads(Path(spawned[0][-1]).read_text())["plan"]["argv"], plan["argv"])
        self.assertTrue((models / "audio8_asr_infinite" / "__init__.py").is_file())
        self.assertTrue((models / "audio8_asr_infinite" / ".mlx-agent-port.json").is_file())

    def test_refused_start_leaves_the_backend_untouched(self):
        plan = plan_convert("openai/whisper-tiny", backend="mlx-audio", out=str(self.root / "out"), backends_root_dir=self.root)
        venv = self.root / "mlx-audio"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("", encoding="utf-8")
        (venv / ".mlx-agent-backend.json").write_text(json.dumps({"id": "mlx-audio", "version": "0.5.7"}), encoding="utf-8")
        models = venv / "lib" / "python3.12" / "site-packages" / "mlx_audio" / "stt" / "models"
        models.mkdir(parents=True)
        (self.root / "out").mkdir()
        with self.assertRaises(ConvertError) as caught:
            start_convert(plan, receipts_dir=str(self.root), confirm=True, preview_hash=plan["preview_hash"],
                          spawn=lambda argv, log: 99, model_present=lambda repo: True)
        self.assertEqual(caught.exception.code, "output_exists")
        self.assertEqual(list(models.iterdir()), [])


class StartConvertTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.spawned = []

    def _spawn(self, argv, log_path):
        self.spawned.append((argv, log_path))
        return 7777

    def _start(self, plan, **overrides):
        kwargs = {
            "receipts_dir": str(self.root),
            "confirm": True,
            "preview_hash": plan["preview_hash"],
            "which": lambda executable: "/usr/local/bin/" + executable,
            "model_present": lambda repo: True,
            "spawn": self._spawn,
            "now": lambda: "2026-07-26T00:00:00+00:00",
        }
        kwargs.update(overrides)
        return start_convert(plan, **kwargs)

    def test_preview_without_confirm(self):
        outcome = start_convert(plan_convert("pub/model"), receipts_dir=str(self.root))
        self.assertEqual(outcome["status"], "preview")
        self.assertEqual(self.spawned, [])

    def test_confirm_requires_preview_hash(self):
        with self.assertRaises(ConvertError) as caught:
            self._start(plan_convert("pub/model"), preview_hash=None)
        self.assertEqual(caught.exception.code, "preview_hash_required")

    def test_stale_preview_hash(self):
        with self.assertRaises(ConvertError) as caught:
            self._start(plan_convert("pub/model"), preview_hash="0" * 64)
        self.assertEqual(caught.exception.code, "preview_stale")

    def test_legacy_approval_still_requires_the_same_plan(self):
        plan = plan_convert("pub/model", out=str(self.root / "out-new"))
        previous = {key: value for key, value in plan.items() if key not in ("require_completion", "preview_hash")}
        legacy_hash = hashlib.sha256(json.dumps(previous, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        changed = plan_convert("pub/model", out=str(self.root / "other"))
        with self.assertRaises(ConvertError) as caught:
            self._start(changed, preview_hash=legacy_hash)
        self.assertEqual(caught.exception.code, "preview_stale")

        result = self._start(plan, preview_hash=legacy_hash, attempt_id="a" * 32)
        receipt = result["receipt"]
        self.assertTrue(receipt["require_completion"])
        self.assertEqual(receipt["preview_hash"], legacy_hash)
        self.assertEqual(receipt["attempt_id"], "a" * 32)
        request = json.loads(Path(receipt["monitor_argv"][-1]).read_text())
        self.assertEqual(request["plan"]["preview_hash"], legacy_hash)

    def test_missing_executable(self):
        with self.assertRaises(ConvertError) as caught:
            self._start(plan_convert("pub/model"), which=lambda executable: None)
        self.assertEqual(caught.exception.code, "runtime_not_installed")

    def test_model_gate(self):
        with self.assertRaises(ConvertError) as caught:
            self._start(plan_convert("pub/model"), model_present=lambda repo: False)
        self.assertEqual(caught.exception.code, "model_not_local")

    def test_output_exists_gate(self):
        with TemporaryDirectory() as other:
            plan = plan_convert("pub/model", out=other)
            with self.assertRaises(ConvertError) as caught:
                self._start(plan)
            self.assertEqual(caught.exception.code, "output_exists")

    def test_success_writes_receipt(self):
        outcome = self._start(plan_convert("pub/model", out=str(self.root / "out-new")))
        self.assertEqual(outcome["status"], "started")
        receipt = outcome["receipt"]
        self.assertEqual(receipt["pid"], 7777)
        self.assertEqual(receipt["kind"], "convert")
        self.assertEqual(json.loads(Path(outcome["receipt_path"]).read_text()), receipt)
        self.assertEqual(len(load_receipts(self.root)), 1)

    def test_running_job_blocks_second_start(self):
        plan = plan_convert("pub/model", out=str(self.root / "out-new"))
        receipt = self._start(plan)["receipt"]
        second = plan_convert("pub/other", out=str(self.root / "out-2"))
        with self.assertRaises(ConvertError) as caught:
            start_convert(
                second,
                receipts_dir=str(self.root),
                confirm=True,
                preview_hash=second["preview_hash"],
                which=lambda executable: "/bin/x",
                spawn=self._spawn,
                pid_alive=lambda pid: True,
                pid_command=lambda pid: " ".join(receipt["monitor_argv"]),
            )
        self.assertEqual(caught.exception.code, "job_in_progress")

    def test_receipt_with_reused_pid_does_not_block_start(self):
        plan = plan_convert("pub/model", out=str(self.root / "out-new"))
        first = self._start(plan)
        path = Path(first["receipt_path"])
        # The test runner is live, but it does not own the receipt's conversion request.
        path.write_text(json.dumps(dict(first["receipt"], pid=os.getpid())))
        second = plan_convert("pub/other", out=str(self.root / "out-2"))
        self.assertEqual(self._start(second)["status"], "started")


class StatusConvertTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def _start_one(self, out):
        plan = plan_convert("pub/model", out=str(out))
        return start_convert(
            plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=plan["preview_hash"],
            which=lambda executable: "/bin/x",
            spawn=lambda argv, log_path: 7777,
            now=lambda: "2026-07-26T00:00:00+00:00",
        )

    def test_running_job(self):
        out = self.root / "out-new"
        launch = self._start_one(out)
        entries = status_convert(
            str(self.root),
            pid_alive=lambda pid: True,
            pid_command=lambda pid: " ".join(launch["receipt"]["monitor_argv"]),
        )
        self.assertEqual(entries[0]["state"], "running")

    def test_argv_mismatch_is_unknown(self):
        out = self.root / "out-new"
        self._start_one(out)
        entries = status_convert(
            str(self.root),
            pid_alive=lambda pid: True,
            pid_command=lambda pid: "python something-else",
        )
        self.assertEqual(entries[0]["state"], "unknown")

    def test_empty_directory_never_proves_success(self):
        out = self.root / "out-new"
        launch = self._start_one(out)
        out.mkdir()
        self.assertTrue(launch["receipt"]["require_completion"])
        for monitored in (True, False):
            path = Path(launch["receipt_path"])
            path.write_text(json.dumps(dict(launch["receipt"], require_completion=monitored)))
            for _ in range(2):
                entry, = status_convert(str(self.root), pid_alive=lambda pid: False)
                self.assertEqual(entry["state"], "failed")
                self.assertFalse(entry["completion_observed"])

    def test_missing_output_marks_failed(self):
        out = self.root / "out-new"
        self._start_one(out)
        entries = status_convert(str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(entries[0]["state"], "failed")


class PlanGGUFConvertTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.runner = self.root / "runner.py"
        self.runner.write_text("", encoding="utf-8")

    def _plan(self, filename="alpha-model-Q4_K_M.gguf", **kwargs):
        source = write_gguf(self.root / filename, name="Alpha Model")
        return plan_gguf_convert(source, runner=self.runner, **kwargs)

    def test_plan_argv_targets_the_runner(self):
        plan = self._plan()
        self.assertEqual(plan["source"]["kind"], "gguf")
        self.assertEqual(plan["q_bits"], 4)
        self.assertEqual(plan["out"], "alpha-model-Q4_K_M-MLX-4bit")
        self.assertEqual(plan["argv"][1], str(self.runner))
        self.assertIn("--gguf", plan["argv"])
        self.assertEqual(len(plan["preview_hash"]), 64)
        self.assertEqual(plan["slug"], "alpha-model-Q4_K_M-4bit")

    def test_plan_is_deterministic(self):
        self.assertEqual(self._plan()["preview_hash"], self._plan()["preview_hash"])

    def test_slug_is_filename_safe(self):
        plan = self._plan(filename="weird name (1)-Q4_K_M.gguf")
        self.assertNotIn(" ", plan["slug"])
        self.assertNotIn("/", plan["slug"])

    def test_rejects_non_gguf_suffix(self):
        other = self.root / "model.bin"
        other.write_bytes(b"x")
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(other, runner=self.runner)
        self.assertEqual(caught.exception.code, "invalid_source")

    def test_rejects_missing_file(self):
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(self.root / "absent.gguf", runner=self.runner)
        self.assertEqual(caught.exception.code, "source_not_found")

    def test_rejects_unreadable_header(self):
        broken = self.root / "broken.gguf"
        broken.write_bytes(b"NOPE" + b"\x00" * 16)
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(broken, runner=self.runner)
        self.assertEqual(caught.exception.code, "not_gguf")

    def test_rejects_non_first_shard(self):
        source = write_gguf(self.root / "beta-Q4_K_M-00002-of-00003.gguf", name="Beta")
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(source, runner=self.runner)
        self.assertEqual(caught.exception.code, "shard_not_first")

    def test_dspark_drafter_runs_the_port(self):
        source = write_gguf(self.root / "dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf", architecture="dflash",
                            name="DeepSeek-V4-Flash-0731", extra=(_kv("dflash.hyper_connection.count", _UINT32, 4),))
        plan = plan_gguf_convert(source, runner=self.runner)
        self.assertEqual(plan["argv"][-2:], ["--port", "deepseek_v4_dspark"])
        self.assertEqual(plan["port_converter"], "deepseek_v4_dspark")
        self.assertEqual(plan["draft"]["target"], "DeepSeek-V4-Flash-0731")
        self.assertEqual(plan["out"], "dspark-DeepSeek-V4-Flash-0731-Q8_0-MLX-4bit")

    def test_rejects_drafters_no_port_converts(self):
        source = write_gguf(self.root / "eagle3-Llama.gguf", architecture="eagle3", name="Llama 3.1 8B")
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(source, runner=self.runner)
        self.assertEqual(caught.exception.code, "unsupported_draft")
        self.assertIn("Llama 3.1 8B", str(caught.exception))

    def write_qwen35(self, folder="qwen"):
        return write_gguf(self.root / folder / "Qwen3.8-27B-Q6_K.gguf", architecture="qwen35", name="Qwen3.8 27B",
                          block_count=65, tensor_count=866, extra=(_kv("qwen35.nextn_predict_layers", _UINT32, 1),
                                                                   _kv("qwen35.embedding_length", _UINT32, 5120)))

    def write_projector(self, name, width=5120, projector_type="qwen3vl_merger", folder="qwen"):
        return write_gguf(self.root / folder / name, architecture="clip", name="Qwen3.8 27B", block_count=None,
                          tensor_count=334, extra=(_kv("clip.projector_type", _STRING, projector_type),
                                                   _kv("clip.vision.projection_dim", _UINT32, width)))

    def test_qwen35_model_runs_its_port(self):
        source = self.write_qwen35()
        plan = plan_gguf_convert(source, runner=self.runner)
        self.assertEqual(plan["argv"][-2:], ["--port", "qwen35"])
        self.assertEqual(plan["port_converter"], "qwen35")
        self.assertNotIn("draft", plan)
        self.assertNotIn("projector", plan)

    def test_qwen35_model_attaches_its_vision_projector(self):
        source = self.write_qwen35()
        projector = self.write_projector("mmproj-F32.gguf")
        self.write_projector("mmproj-narrow.gguf", width=4096)
        self.write_projector("mmproj-other.gguf", projector_type="gemma3")
        plan = plan_gguf_convert(source, runner=self.runner)
        self.assertEqual(plan["projector"]["path"], str(projector))
        self.assertEqual(plan["argv"][-4:], ["--port", "qwen35", "--projector", str(projector)])

    def test_two_matching_projectors_leave_the_model_text_only(self):
        source = self.write_qwen35()
        self.write_projector("mmproj-F32.gguf")
        self.write_projector("mmproj-BF16.gguf")
        self.assertNotIn("projector", plan_gguf_convert(source, runner=self.runner))

    def test_rejects_a_multi_token_prediction_export(self):
        source = write_gguf(self.root / "Qwen3.8-27B-FastMTP-32K.gguf", architecture="qwen35", name="Qwen3.8 27B FastMTP",
                            block_count=65, tensor_count=19, extra=(_kv("qwen35.nextn_predict_layers", _UINT32, 1),))
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(source, runner=self.runner)
        self.assertEqual(caught.exception.code, "unsupported_draft")

    def test_new_gguf_widths_require_observed_completion(self):
        source = write_gguf(self.root / "small-F32.gguf", name="Small", file_type=0)
        for bits in (2, 3, 16, 32):
            self.assertTrue(plan_gguf_convert(source, q_bits=bits, runner=self.runner)["require_completion"])

    def test_rejects_bad_q_bits(self):
        source = write_gguf(self.root / "gamma-Q4_K_M.gguf", name="Gamma")
        with self.assertRaises(ConvertError) as caught:
            plan_gguf_convert(source, q_bits=7, runner=self.runner)
        self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_gguf_requantizes_at_five_and_six_bits_but_its_ports_keep_four_and_eight(self):
        source = write_gguf(self.root / "gamma-F16.gguf", name="Gamma", file_type=1)
        plan = plan_gguf_convert(source, q_bits=6, runner=self.runner)
        self.assertEqual(plan["argv"][plan["argv"].index("--q-bits") + 1], "6")
        self.assertEqual(plan["out"], "gamma-F16-MLX-6bit")
        qwen_f16 = write_gguf(
            self.root / "qwen-f16" / "Qwen3.8-27B-F16.gguf",
            architecture="qwen35",
            name="Qwen3.8 27B",
            file_type=1,
            block_count=65,
            tensor_count=866,
            extra=(_kv("qwen35.nextn_predict_layers", _UINT32, 1), _kv("qwen35.embedding_length", _UINT32, 5120)),
        )
        self.assertEqual(plan_gguf_convert(qwen_f16, q_bits=6, runner=self.runner)["q_bits"], 6)

    def test_quantized_gguf_blocks_upscaling_and_warns_on_double_quantization(self):
        q4_path = write_gguf(
            self.root / "qwen3-8b-Q4_K_M.gguf",
            name="Qwen3 8B",
            file_type=15,
            extra=(_kv("general.base_model.0.repo_url", _STRING, "https://huggingface.co/Qwen/Qwen3-8B"),),
        )
        for blocked_bits in (5, 6, 8, 16, 32):
            with self.subTest(bits=blocked_bits):
                with self.assertRaises(ConvertError) as caught:
                    plan_gguf_convert(q4_path, q_bits=blocked_bits, runner=self.runner)
                self.assertEqual(caught.exception.code, "precision_exceeds_source")
                self.assertIn("Qwen/Qwen3-8B", caught.exception.remediation)
        for allowed_bits in (3, 4):
            with self.subTest(allowed_bits=allowed_bits):
                plan = plan_gguf_convert(q4_path, q_bits=allowed_bits, runner=self.runner)
                advisory = plan["quantization_advisory"]
                self.assertEqual(advisory["code"], "double_quantization")
                self.assertEqual(advisory["source_quantization"], "Q4_K_M")
                self.assertEqual(advisory["source_bits"], 4)
                self.assertEqual(advisory["target_bits"], allowed_bits)
                self.assertFalse(advisory["already_mlx"])
                self.assertEqual(advisory["base_model_repo"], "https://huggingface.co/Qwen/Qwen3-8B")
                self.assertEqual(plan["source"]["base_model_repo"], "https://huggingface.co/Qwen/Qwen3-8B")
                self.assertEqual(len(plan["warnings"]), 2)

    def test_full_precision_gguf_emits_no_double_quantization_advisory(self):
        for filename, file_type in (("model-F16.gguf", 1), ("model-BF16.gguf", 32)):
            source = write_gguf(self.root / filename, name="Model", file_type=file_type)
            for bits in (4, 8):
                plan = plan_gguf_convert(source, q_bits=bits, runner=self.runner)
                self.assertNotIn("quantization_advisory", plan)
                self.assertNotIn("warnings", plan)

    def test_local_hf_quantized_checkpoint_blocks_upscaling_and_warns(self):
        mlx_dir = self.root / "mlx-4bit"
        mlx_dir.mkdir()
        (mlx_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "quantization": {"bits": 4, "group_size": 64}}))
        with self.assertRaises(ConvertError) as caught:
            plan_convert("pub/mlx-4bit", q_bits=8, source_path=str(mlx_dir))
        self.assertEqual(caught.exception.code, "precision_exceeds_source")
        plan_same = plan_convert("pub/mlx-4bit", q_bits=4, source_path=str(mlx_dir))
        self.assertEqual(plan_same["quantization_advisory"]["code"], "already_mlx_quantized")
        self.assertTrue(plan_same["quantization_advisory"]["already_mlx"])

        fp8_dir = self.root / "fp8-model"
        fp8_dir.mkdir()
        (fp8_dir / "config.json").write_text(json.dumps({"model_type": "qwen2", "quantization_config": {"quant_method": "fp8"}}))
        with self.assertRaises(ConvertError) as caught:
            plan_convert("pub/fp8-model", q_bits=16, source_path=str(fp8_dir))
        self.assertEqual(caught.exception.code, "precision_exceeds_source")
        for bits in (4, 8):
            plan = plan_convert("pub/fp8-model", q_bits=bits, source_path=str(fp8_dir))
            self.assertEqual(plan["quantization_advisory"]["code"], "double_quantization")
            self.assertEqual(plan["quantization_advisory"]["source_bits"], 8)
            self.assertFalse(plan["quantization_advisory"]["already_mlx"])


class StartGGUFConvertTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.runner = self.root / "runner.py"
        self.runner.write_text("", encoding="utf-8")
        self.source = write_gguf(self.root / "delta-model-Q4_K_M.gguf", name="Delta Model")
        self.spawned = []

    def _plan(self):
        return plan_gguf_convert(
            self.source, out=str(self.root / "out-new"), runner=self.runner
        )

    def _start(self, plan, **overrides):
        kwargs = {
            "receipts_dir": str(self.root),
            "confirm": True,
            "preview_hash": plan["preview_hash"],
            "which": lambda executable: "/usr/local/bin/" + executable,
            "spawn": lambda argv, log_path: self.spawned.append(argv) or 4242,
            "now": lambda: "2026-07-28T00:00:00+00:00",
            "module_present": lambda names: [],
        }
        kwargs.update(overrides)
        return start_convert(plan, **kwargs)

    def test_missing_modules_are_gated(self):
        with self.assertRaises(ConvertError) as caught:
            self._start(self._plan(), module_present=lambda names: [name for name in names if name == "accelerate"])
        self.assertEqual(caught.exception.code, "runtime_not_installed")
        self.assertIn("accelerate", str(caught.exception))
        self.assertIn("accelerate", caught.exception.remediation)
        self.assertEqual(self.spawned, [])

    def test_port_conversions_need_gguf_and_mlx_only(self):
        source = write_gguf(self.root / "dspark.gguf", architecture="dflash", name="DeepSeek-V4-Flash-0731",
                            extra=(_kv("dflash.hyper_connection.count", _UINT32, 4),))
        plan = plan_gguf_convert(source, out=str(self.root / "drafter-out"), runner=self.runner)
        asked = []
        self._start(plan, module_present=lambda names: asked.append(names) or [])
        self.assertEqual(asked, [("gguf", "mlx")])
        request = json.loads(Path(self.spawned[0][-1]).read_text())
        self.assertEqual(request["plan"]["argv"][-2:], ["--port", "deepseek_v4_dspark"])
        with self.assertRaises(ConvertError) as caught:
            self._start(plan_gguf_convert(source, out=str(self.root / "drafter-two"), runner=self.runner),
                        module_present=lambda names: ["mlx"], pid_alive=lambda pid: False)
        self.assertIn("uv pip install gguf mlx", caught.exception.remediation)

    def test_deleted_source_is_gated(self):
        plan = self._plan()
        self.source.unlink()
        with self.assertRaises(ConvertError) as caught:
            self._start(plan)
        self.assertEqual(caught.exception.code, "source_not_found")

    def test_receipt_records_the_gguf_source(self):
        outcome = self._start(self._plan())
        receipt = outcome["receipt"]
        self.assertEqual(receipt["source"]["kind"], "gguf")
        self.assertEqual(receipt["source"]["path"], str(self.source))
        self.assertEqual(receipt["slug"], "delta-model-Q4_K_M-4bit-" + receipt["launch_id"])
        self.assertEqual(Path(outcome["receipt_path"]).name, receipt["slug"] + ".json")
        self.assertEqual(json.loads(Path(outcome["receipt_path"]).read_text()), receipt)
        self.assertEqual(len(self.spawned), 1)

    def test_load_receipts_round_trip(self):
        self._start(self._plan())
        receipts = load_receipts(str(self.root))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["source"]["kind"], "gguf")

    def test_status_reports_the_source_kind(self):
        self._start(self._plan())
        entries = status_convert(str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(entries[0]["source"], "gguf")
        self.assertEqual(entries[0]["state"], "failed")


if __name__ == "__main__":
    unittest.main()
