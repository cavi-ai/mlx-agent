import http.client
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from jsonschema import Draft202012Validator

from mlx_agent import cli, intake_cli
from mlx_agent.backends import load_manifests, load_registries
from mlx_agent.huggingface import HuggingFaceHTTPError
from mlx_agent.intake import _empty_payload, resolve

from .backend_fixtures import synthetic_manifests, synthetic_registries

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures"
SCHEMA = json.loads((ROOT / "schemas" / "intake.schema.json").read_text(encoding="utf-8"))


class FakeClient:
    def __init__(self, info=None, files=None, info_error=None, headers=None, conversions=None, conversions_error=None):
        self.info = info
        self.conversions = conversions or []
        self.conversions_error = conversions_error
        self.conversion_requests = []
        self.files = files or {}
        self.info_error = info_error
        self.headers = headers or {}
        self.raw_requests = []
        self.header_requests = []

    def fetch_model_info(self, repo, revision="main", timeout=8):
        if self.info_error is not None:
            raise self.info_error
        return self.info

    def list_mlx_conversions(self, repo, limit_fetch=8, timeout=8):
        self.conversion_requests.append((repo, limit_fetch))
        if self.conversions_error is not None:
            raise self.conversions_error
        return self.conversions

    def fetch_raw_text(self, repo, revision, filename, timeout=8):
        self.raw_requests.append(filename)
        if filename not in self.files:
            raise HuggingFaceHTTPError(404, "missing")
        return self.files[filename]

    def fetch_safetensors_header(self, repo, revision, filename, timeout=8):
        self.header_requests.append(filename)
        if filename not in self.headers:
            raise HuggingFaceHTTPError(404, "missing")
        return self.headers[filename]


def audio8_client():
    info = json.loads((FIXTURES / "hf" / "audio8-api.json").read_text(encoding="utf-8"))
    config = (FIXTURES / "hf" / "audio8-config.json").read_text(encoding="utf-8")
    headers = json.loads((FIXTURES / "hf" / "audio8-safetensors-headers.json").read_text(encoding="utf-8"))
    return FakeClient(info=info, files={"config.json": config}, headers=headers)


def golden_audio8():
    manifests = load_manifests()
    registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
    return resolve(
        "https://huggingface.co/Edge0/Audio8-ASR-Infinite",
        client=audio8_client(), manifests=manifests, registries=registries,
    )


def golden_laya(text="convaiinnovations/laya", config=None):
    info = json.loads((FIXTURES / "hf" / "laya-api.json").read_text(encoding="utf-8"))
    if config is not None:
        info = dict(info, config=config)
    headers = json.loads((FIXTURES / "hf" / "laya-safetensors-headers.json").read_text(encoding="utf-8"))
    client = FakeClient(info=info, headers=headers)
    manifests = load_manifests()
    registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
    return client, resolve(text, client=client, manifests=manifests, registries=registries)


class ReposClient(FakeClient):
    """Model info per repository (a recipe reads its base repository's listing too)."""

    def __init__(self, infos, **kwargs):
        super().__init__(**kwargs)
        self.infos = infos
        self.info_requests = []

    def fetch_model_info(self, repo, revision="main", timeout=8):
        self.info_requests.append((repo, revision))
        if repo not in self.infos:
            raise HuggingFaceHTTPError(404, "missing")
        return self.infos[repo]


def qwen_image(repo):
    uc = json.loads((FIXTURES / "hf" / "qwen-image-uc-api.json").read_text(encoding="utf-8"))
    base = json.loads((FIXTURES / "hf" / "qwen-image-base-api.json").read_text(encoding="utf-8"))
    index = (FIXTURES / "hf" / "qwen-image-model-index.json").read_text(encoding="utf-8")
    client = ReposClient({"abenzerps/Qwen-Image-2.1-Uncensored-GGUF": uc, "Qwen/Qwen-Image-2.1": base},
                         files={"model_index.json": index})
    manifests = load_manifests()
    registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
    return client, resolve(repo, client=client, manifests=manifests, registries=registries)


def wan_t2v(repo="Wan-AI/Wan2.1-T2V-1.3B"):
    info = json.loads((FIXTURES / "hf" / "wan21-t2v-api.json").read_text(encoding="utf-8"))
    config = (FIXTURES / "hf" / "wan21-t2v-config.json").read_text(encoding="utf-8")
    headers = json.loads((FIXTURES / "hf" / "wan21-t2v-safetensors-headers.json").read_text(encoding="utf-8"))
    client = FakeClient(info=info, files={"config.json": config}, headers=headers)
    manifests = load_manifests()
    registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
    return client, resolve(repo, client=client, manifests=manifests, registries=registries)


def repo_info(model_type=None, tags=(), pipeline_tag=None, library_name="transformers", files=("config.json", "model.safetensors"), gated=False, sizes=True):
    siblings = []
    for name in files:
        sibling = {"rfilename": name}
        if sizes:
            sibling["size"] = 1000
        siblings.append(sibling)
    return {
        "id": "org/name", "pipeline_tag": pipeline_tag, "library_name": library_name,
        "tags": list(tags), "gated": gated, "config": {"model_type": model_type} if model_type else {},
        "siblings": siblings,
    }


class ResolveTests(unittest.TestCase):
    def test_resolution_keeps_requested_revision_and_reports_immutable_target(self):
        client = FakeClient(info={'sha': 'a' * 40, 'siblings': []})
        result = resolve('org/model', client=client)
        self.assertEqual(result['source']['revision'], 'main')
        self.assertEqual(result['source']['resolved_revision'], 'a' * 40)


    def setUp(self):
        self.manifests = synthetic_manifests()
        self.validator = Draft202012Validator(SCHEMA)

    def run_resolve(self, client, installed=(), text="org/name"):
        payload = resolve(text, client=client, manifests=self.manifests,
                          registries=synthetic_registries(self.manifests, installed))
        self.validator.validate(payload)
        return payload

    def test_resolve_checks_a_serving_runtime_outside_the_cli_environment(self):
        from mlx_agent.shared_prefix_cache import UPSTREAM, VERSIONS

        client = FakeClient(info=repo_info("qwen2"), files={"config.json": '{"model_type": "qwen2"}'})
        python = "/serving-venv/bin/python"
        facts = {"versions": VERSIONS, "sources": UPSTREAM}
        with mock.patch("mlx_agent.private_serve.runtime_python", return_value=python) as locate, \
                mock.patch("mlx_agent.shared_prefix_cache.identity", return_value=facts) as probe:
            result = self.run_resolve(client)

        locate.assert_called_once_with("mlx_lm.server")
        probe.assert_called_once_with(python, require_supported=False)
        features = result["mlx_lm_features"]
        self.assertEqual(features["versions"], VERSIONS)
        self.assertEqual(features["private_transport"], "runtime_match")
        self.assertEqual(features["shared_prefix"], "runtime_match")

    def test_cached_reports_a_complete_snapshot_of_the_resolved_revision(self):
        from tempfile import TemporaryDirectory

        info = dict(repo_info("qwen2", files=("config.json", "model.safetensors", "model.onnx")), sha="a" * 40)
        with TemporaryDirectory() as cache, mock.patch.dict("os.environ", {"HF_HUB_CACHE": cache}):
            snapshot = Path(cache, "models--org--name", "snapshots", "a" * 40)
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            self.assertFalse(self.run_resolve(FakeClient(info=info, files={"config.json": "{}"}))["cached"])
            (snapshot / "model.safetensors").write_bytes(b"weights")
            self.assertTrue(self.run_resolve(FakeClient(info=info, files={"config.json": "{}"}))["cached"])
            other = dict(info, sha="b" * 40)
            self.assertFalse(self.run_resolve(FakeClient(info=other, files={"config.json": "{}"}))["cached"])

    def test_audio8_converts_through_the_mlx_audio_port_with_no_download(self):
        payload = golden_audio8()
        self.validator.validate(payload)
        self.assertEqual(payload["verdict"], "convertible_after_install")
        self.assertEqual((payload["backend"], payload["reasons"]), ("mlx-audio", []))
        self.assertTrue(payload["custom_code"])
        self.assertEqual(payload["task"]["type"], "speech_to_text")
        self.assertEqual(payload["task"]["use_cases"], ["realtime_transcription", "transcription"])
        roles = {c["role"]: c for c in payload["components"]}
        self.assertEqual(sorted(roles), ["audio", "model", "text"])
        self.assertEqual([m["module"] for m in roles["model"]["matches"]], ["mlx_audio.stt.models.audio8_asr_infinite"])
        self.assertIn("mlx_audio.stt.models.voxtral_realtime", [m["module"] for m in roles["audio"]["matches"]])
        self.assertIn("mlx_lm.models.qwen2", [m["module"] for m in roles["text"]["matches"]])
        self.assertGreater(payload["bytes"], 8_000_000_000)

    def test_audio8_estimate_counts_only_the_ported_decoder_as_quantized(self):
        payload = golden_audio8()
        self.assertEqual(payload["estimated_output_bytes"], {"4": 3748321085, "8": 5291169597})
        self.assertEqual(payload["q_bits"], [4, 8])

    def test_a_configless_repo_matching_a_port_signature_converts_through_that_port(self):
        client, payload = golden_laya()
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["backend"], payload["model_type"]),
                         ("convertible_after_install", "mlx-embeddings", "laya"))
        self.assertEqual(payload["task"]["type"], "classification")
        self.assertEqual(client.raw_requests, [])
        self.assertEqual(client.header_requests, ["model.safetensors"])
        self.assertEqual([m["module"] for m in payload["components"][0]["matches"]], [
            "mlx_embeddings.classifiers.laya", "mlx_vlm.models.laya",
        ])

    def test_trellis2_download_counts_its_port_files_and_the_files_it_reads_elsewhere(self):
        from .test_backends import TRELLIS2_FILES

        def listing(repo, sizes):
            return {"id": repo, "sha": "a" * 40, "pipeline_tag": "image-to-3d", "tags": [], "gated": False, "config": {},
                    "siblings": [{"rfilename": name, "size": size} for name, size in sizes.items()]}

        infos = {
            "microsoft/TRELLIS.2-4B": listing("microsoft/TRELLIS.2-4B", {name: 1000 for name in TRELLIS2_FILES}),
            "microsoft/TRELLIS-image-large": listing("microsoft/TRELLIS-image-large", {
                "ckpts/ss_dec_conv3d_16l8_fp16.json": 300, "ckpts/ss_dec_conv3d_16l8_fp16.safetensors": 147_000_000,
                "ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.safetensors": 9_000_000_000}),
            "facebook/dinov3-vitl16-pretrain-lvd1689m": listing("facebook/dinov3-vitl16-pretrain-lvd1689m", {
                "config.json": 700, "model.safetensors": 1_212_559_808, "README.md": 50}),
        }
        manifests = load_manifests()
        registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
        payload = resolve("microsoft/TRELLIS.2-4B", client=ReposClient(infos), manifests=manifests, registries=registries)
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["backend"], payload["model_type"]),
                         ("convertible_after_install", "mlx-3d", "trellis2"))
        self.assertEqual(payload["download_bytes"], 16 * 1000 + 300 + 147_000_000 + 700 + 1_212_559_808)
        self.assertEqual(payload["warnings"], [])
        del infos["facebook/dinov3-vitl16-pretrain-lvd1689m"]
        payload = resolve("microsoft/TRELLIS.2-4B", client=ReposClient(infos), manifests=manifests, registries=registries)
        self.assertEqual(payload["download_bytes"], 16 * 1000 + 300 + 147_000_000)
        self.assertEqual(len(payload["warnings"]), 1)
        self.assertTrue(payload["warnings"][0].startswith("facebook/dinov3-vitl16-pretrain-lvd1689m size unavailable"))

    def test_pixal3d_download_counts_the_upsampler_it_fetches_from_outside_hugging_face(self):
        from .test_backends import PIXAL3D_FILES

        def listing(repo, sizes):
            return {"id": repo, "sha": "a" * 40, "pipeline_tag": "image-to-3d", "tags": [], "gated": False, "config": {},
                    "siblings": [{"rfilename": name, "size": size} for name, size in sizes.items()]}

        infos = {
            "TencentARC/Pixal3D": listing("TencentARC/Pixal3D", {name: 1000 for name in PIXAL3D_FILES}),
            "facebook/dinov3-vitl16-pretrain-lvd1689m": listing("facebook/dinov3-vitl16-pretrain-lvd1689m", {
                "config.json": 700, "model.safetensors": 1_212_559_808}),
            "Ruicheng/moge-2-vitl": listing("Ruicheng/moge-2-vitl", {"model.pt": 1_300_000_000, "README.md": 40}),
        }
        manifests = load_manifests()
        registries = load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)
        payload = resolve("TencentARC/Pixal3D", client=ReposClient(infos), manifests=manifests, registries=registries)
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["backend"], payload["model_type"]),
                         ("convertible_after_install", "mlx-3d", "pixal3d"))
        self.assertEqual(payload["download_bytes"], 11 * 1000 + 700 + 1_212_559_808 + 1_300_000_000 + 2_664_431)
        self.assertEqual(payload["warnings"], [])

    def test_laya_estimate_uses_the_port_group_size_and_its_signature_files(self):
        _, payload = golden_laya()
        self.assertEqual(payload["estimated_output_bytes"], {"6": 431822670, "8": 523900750})

    def test_download_bytes_count_what_a_snapshot_fetch_takes(self):
        _, laya = golden_laya()
        self.assertEqual(laya["download_bytes"], 846195574)
        self.assertGreater(laya["bytes"], 2_000_000_000)
        info = repo_info(pipeline_tag="text-generation",
                         files=("config.json", "model.safetensors", "model.onnx", "onnx/decoder.onnx", "flax_model.msgpack"))
        client = FakeClient(info=info, files={"config.json": json.dumps({"model_type": "qwen2"})})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertEqual((payload["bytes"], payload["download_bytes"]), (5000, 2000))

    def test_a_subfolder_checkpoint_resolves_against_its_own_files(self):
        client, payload = golden_laya("https://huggingface.co/convaiinnovations/laya/tree/main/multilingual",
                                      config={"model_type": "bert"})
        self.validator.validate(payload)
        self.assertEqual(payload["source"]["subfolder"], "multilingual")
        self.assertEqual(payload["source"]["url"], "https://huggingface.co/convaiinnovations/laya/tree/main/multilingual")
        self.assertEqual((payload["verdict"], payload["backend"], payload["model_type"]),
                         ("convertible_after_install", "mlx-embeddings", "laya"))
        self.assertEqual(client.header_requests, ["multilingual/model.safetensors"])
        self.assertEqual(payload["bytes"], payload["download_bytes"])
        self.assertEqual(payload["download_bytes"], 678201636)
        self.assertEqual(payload["estimated_output_bytes"], {"6": 538174652, "8": 569287868})
        self.assertEqual(payload["q_bits"], [6, 8])
        self.assertEqual(payload["files"]["python"], [])

    def test_a_missing_subfolder_is_unsupported_and_a_subfolder_config_is_read_there(self):
        _, payload = golden_laya("convaiinnovations/laya/nope")
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["reasons"], payload["bytes"]), ("unsupported", ["subfolder_not_found"], 0))
        info = repo_info(pipeline_tag="text-generation", model_type="llama",
                         files=("README.md", "chat/config.json", "chat/model.safetensors", "chat/model.onnx"))
        client = FakeClient(info=info, files={"chat/config.json": json.dumps({"model_type": "qwen2"})},
                            headers={"chat/model.safetensors": {}})
        payload = self.run_resolve(client, installed=("mlx-lm",), text="org/name/chat")
        self.assertEqual((payload["model_type"], payload["verdict"], payload["q_bits"]), ("qwen2", "convertible", [2, 3, 4, 5, 6, 8, 16, 32]))
        self.assertEqual(client.raw_requests, ["chat/config.json"])
        self.assertEqual((payload["bytes"], payload["download_bytes"]), (3000, 2000))

    def test_a_recipe_repo_converts_from_its_pinned_base_and_lora(self):
        client, payload = qwen_image("abenzerps/Qwen-Image-2.1-Uncensored-GGUF")
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["backend"], payload["model_type"]),
                         ("convertible_after_install", "mflux", "qwen_image_21"))
        self.assertEqual(payload["task"]["type"], "image_generation")
        self.assertEqual(payload["recipe"], {"base": "Qwen/Qwen-Image-2.1", "base_revision": "d26bb61231c349cf6b7896fa83353113880e1ba3",
                                             "lora": "qwen-image-2.1-uncensored-lora.safetensors", "lora_scale": 1.0})
        self.assertEqual(client.info_requests[-1], ("Qwen/Qwen-Image-2.1", "d26bb61231c349cf6b7896fa83353113880e1ba3"))
        self.assertEqual(payload["download_bytes"], 33134949561 + 33586704)
        self.assertIsNone(payload["estimated_output_bytes"])
        self.assertEqual(client.header_requests, [])

    def test_a_wan_text_to_video_repo_converts_through_the_mlx_video_port(self):
        client, payload = wan_t2v()
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["backend"], payload["model_type"], payload["reasons"]),
                         ("convertible_after_install", "mlx-video", "t2v", []))
        self.assertEqual((payload["task"]["type"], payload["task"]["use_cases"], payload["task"]["source"]),
                         ("video_generation", ["video_generation"], "pipeline_tag"))
        self.assertEqual((payload["q_bits"], payload["download_bytes"], payload["recipe"]), ([4, 8], 17573837064, None))
        self.assertEqual(client.raw_requests, ["config.json"])
        self.assertIsNone(payload["estimated_output_bytes"])
        self.assertEqual(client.header_requests, [])

    def test_a_diffusers_pipeline_repo_converts_through_its_port(self):
        client, payload = qwen_image("Qwen/Qwen-Image-2.1")
        self.validator.validate(payload)
        self.assertEqual((payload["verdict"], payload["model_type"], payload["recipe"]), ("convertible_after_install", "qwen_image_21", None))
        self.assertEqual(client.raw_requests, ["model_index.json"])
        self.assertIsNone(payload["estimated_output_bytes"])

    def test_laya_golden_fixture_matches(self):
        expected = json.loads((FIXTURES / "intake-resolve-laya.json").read_text(encoding="utf-8"))
        self.assertEqual(golden_laya()[1], expected)

    def test_packed_quantization_config_does_not_estimate_logical_float_or_quantized_size(self):
        info = repo_info(pipeline_tag="text-generation", files=("config.json", "model.safetensors"))
        config = {"model_type": "qwen2", "quantization_config": {"bits": 4, "group_size": 64}}
        header = {"layer.weight": {"dtype": "I32", "shape": [32, 16], "data_offsets": [0, 0]}}
        client = FakeClient(info=info, files={"config.json": json.dumps(config)}, headers={"model.safetensors": header})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertIsNone(payload["estimated_output_bytes"])
        self.assertEqual(client.header_requests, [])

    def test_estimate_quantizes_matrix_weights_and_keeps_the_rest(self):
        header = {
            "__metadata__": {"format": "pt"},
            "layer.weight": {"dtype": "BF16", "shape": [128, 64], "data_offsets": [0, 0]},
            "layer.bias": {"dtype": "BF16", "shape": [128], "data_offsets": [0, 0]},
            "norm.weight": {"dtype": "BF16", "shape": [64], "data_offsets": [0, 0]},
            "odd.weight": {"dtype": "F32", "shape": [10, 30], "data_offsets": [0, 0]},
        }
        info = repo_info(pipeline_tag="text-generation", files=("config.json", "model.safetensors", "tokenizer.json"))
        client = FakeClient(info=info, files={"config.json": json.dumps({"model_type": "qwen2"})}, headers={"model.safetensors": header})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        kept = 128 * 2 + 64 * 2 + 300 * 4
        quantized = {bits: 8192 * bits // 8 + 128 * 2 * 2 for bits in (2, 3, 4, 5, 6, 8)}
        expected = {str(bits): quantized[bits] + kept + 2000 for bits in quantized}
        expected.update({"16": (8192 + 128 + 64 + 300) * 2 + 2000, "32": (8192 + 128 + 64 + 300) * 4 + 2000})
        self.assertEqual(payload["estimated_output_bytes"], expected)
        self.assertEqual(client.header_requests, ["model.safetensors"])

    def test_estimate_survives_a_nested_pth_checkpoint_beside_root_safetensors_shards(self):
        header = {
            "__metadata__": {"format": "pt"},
            "layer.weight": {"dtype": "BF16", "shape": [128, 64], "data_offsets": [0, 0]},
        }
        shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
        info = repo_info(
            pipeline_tag="text-generation", model_type="llama",
            files=("config.json", "tokenizer.json", "model.safetensors.index.json", *shards, "original/consolidated.00.pth"),
        )
        client = FakeClient(info=info, files={"config.json": json.dumps({"model_type": "llama"})},
                            headers={shard: header for shard in shards})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        quantized = {bits: 8192 * bits // 8 + 128 * 2 * 2 for bits in (2, 3, 4, 5, 6, 8)}
        expected = {str(bits): quantized[bits] * 2 + 2000 for bits in quantized}
        expected.update({"16": 8192 * 2 * 2 + 2000, "32": 8192 * 4 * 2 + 2000})
        self.assertEqual(payload["estimated_output_bytes"], expected)
        self.assertEqual(client.header_requests, list(shards))

    def test_estimate_is_null_when_a_header_is_unreadable_or_the_verdict_is_not_a_conversion(self):
        client = FakeClient(info=repo_info(pipeline_tag="text-generation"), files={"config.json": json.dumps({"model_type": "qwen2"})})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertIsNone(payload["estimated_output_bytes"])
        self.assertTrue(any("output size estimate unavailable" in warning for warning in payload["warnings"]))
        gguf_client = FakeClient(info=repo_info(files=("a-Q4_K_M.gguf",)))
        self.assertIsNone(self.run_resolve(gguf_client)["estimated_output_bytes"])
        self.assertEqual(gguf_client.header_requests, [])

    def test_golden_fixture_matches(self):
        expected = json.loads((FIXTURES / "intake-resolve-audio8.json").read_text(encoding="utf-8"))
        self.assertEqual(golden_audio8(), expected)

    def test_text_model_is_convertible_with_installed_builtin(self):
        client = FakeClient(info=repo_info(pipeline_tag="text-generation"), files={"config.json": json.dumps({"model_type": "qwen2"})})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertEqual((payload["verdict"], payload["backend"], payload["backend_installed"]), ("convertible", "mlx-lm", True))

    def test_speech_model_needs_audio_backend_install(self):
        client = FakeClient(info=repo_info(pipeline_tag="automatic-speech-recognition"), files={"config.json": json.dumps({"model_type": "whisper"})})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertEqual((payload["verdict"], payload["backend"], payload["backend_installed"]), ("convertible_after_install", "mlx-audio", False))

    def test_inference_only_separation_resolves_published_mlx_but_offers_no_conversion(self):
        manifests = load_manifests()
        registries = {backend: {"installed": backend == "mlx-audio"} for backend in manifests}
        config = {"config.json": json.dumps({"model_type": "mel_band_roformer"})}
        for tags, verdict, backend, reasons in (
            ([], "unsupported", None, ["conversion_unavailable"]),
            (["mlx"], "already_mlx", "mlx-audio", []),
        ):
            with self.subTest(tags=tags):
                client = FakeClient(info=repo_info(tags=tags), files=config)
                payload = resolve("org/name", client=client, manifests=manifests, registries=registries)
                self.assertEqual((payload["verdict"], payload["backend"], payload["reasons"]), (verdict, backend, reasons))
                self.assertEqual(payload["backend_installed"], bool(backend))
                self.assertEqual(payload["task"]["type"], "source_separation")
                self.validator.validate(payload)

    def test_vision_config_routes_to_vlm(self):
        client = FakeClient(info=repo_info(pipeline_tag="image-text-to-text"), files={"config.json": json.dumps({"model_type": "qwen2_vl", "vision_config": {"model_type": "qwen2_vl"}})})
        payload = self.run_resolve(client)
        self.assertEqual((payload["verdict"], payload["backend"]), ("convertible_after_install", "mlx-vlm"))

    def test_already_mlx_and_gguf_and_gated(self):
        mlx = self.run_resolve(FakeClient(info=repo_info(library_name="mlx", tags=["mlx"]), files={"config.json": "{}"}))
        self.assertEqual(mlx["verdict"], "already_mlx")
        gguf = self.run_resolve(FakeClient(info=repo_info(files=("a-Q4_K_M.gguf", "a-Q8_0.gguf"))))
        self.assertEqual(gguf["verdict"], "gguf")
        self.assertEqual([f["name"] for f in gguf["files"]["gguf"]], ["a-Q4_K_M.gguf", "a-Q8_0.gguf"])
        gated_client = FakeClient(info=repo_info(gated="manual"))
        gated = self.run_resolve(gated_client)
        self.assertEqual((gated["verdict"], gated["reasons"]), ("blocked", ["gated"]))
        self.assertEqual(gated_client.raw_requests, [])

    def test_already_mlx_keeps_its_required_backend_and_install_state(self):
        client = FakeClient(info=repo_info(library_name="mlx", tags=["mlx"]),
                            files={"config.json": json.dumps({"model_type": "glm4_moe_lite"})})
        for installed in ((), ("mlx-vlm",)):
            payload = self.run_resolve(client, installed=installed)
            self.assertEqual(payload["verdict"], "already_mlx")
            self.assertEqual(payload["backend"], "mlx-vlm")
            self.assertEqual(payload["backend_installed"], bool(installed))
            self.assertIsNone(payload["estimated_output_bytes"])

    def test_existing_mlx_conversions_are_listed_without_the_repo_itself(self):
        rows = [
            {"id": "a/one-mlx-8bit", "downloads": 9, "library_name": "mlx"},
            {"id": "org/name", "downloads": 5},
            {"id": 7, "downloads": 5},
            {"id": "", "downloads": 5},
            {"id": "b/two", "downloads": None, "library_name": None},
        ] + [{"id": "c/extra{0}".format(n), "downloads": n} for n in range(10)]
        client = FakeClient(info=repo_info(pipeline_tag="text-generation"), files={"config.json": json.dumps({"model_type": "qwen2"})},
                            conversions=rows)
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertEqual(client.conversion_requests, [("org/name", 8)])
        self.assertEqual(payload["verdict"], "convertible")
        self.assertEqual(len(payload["mlx_conversions"]), 8)
        self.assertEqual(payload["mlx_conversions"][:3], [
            {"repo": "a/one-mlx-8bit", "downloads": 9, "library_name": "mlx"},
            {"repo": "b/two", "downloads": 0, "library_name": None},
            {"repo": "c/extra0", "downloads": 0, "library_name": None},
        ])

    def test_already_mlx_and_subfolder_repos_skip_the_conversion_lookup(self):
        mlx = FakeClient(info=repo_info(library_name="mlx", tags=["mlx"]), files={"config.json": "{}"},
                         conversions=[{"id": "a/b", "downloads": 1}])
        self.assertEqual(self.run_resolve(mlx)["mlx_conversions"], [])
        self.assertEqual(mlx.conversion_requests, [])
        info = repo_info(files=("config.json", "multilingual/config.json", "multilingual/model.safetensors"))
        sub = FakeClient(info=info, files={"multilingual/config.json": "{}"}, conversions=[{"id": "a/b", "downloads": 1}])
        self.assertEqual(self.run_resolve(sub, text="org/name/multilingual")["mlx_conversions"], [])
        self.assertEqual(sub.conversion_requests, [])

    def test_a_failed_conversion_lookup_warns_and_keeps_the_verdict(self):
        files = {"config.json": json.dumps({"model_type": "qwen2"})}
        info = repo_info(pipeline_tag="text-generation")
        ok = self.run_resolve(FakeClient(info=info, files=files), installed=("mlx-lm",))
        failed = self.run_resolve(FakeClient(info=info, files=files, conversions_error=OSError("offline")), installed=("mlx-lm",))
        self.assertEqual(failed["mlx_conversions"], [])
        self.assertEqual(failed["warnings"], ["mlx conversions lookup failed: offline"] + ok["warnings"])
        self.assertEqual(dict(failed, warnings=[]), dict(ok, warnings=[]))

    def test_malformed_download_counts_become_zero(self):
        files = {"config.json": json.dumps({"model_type": "qwen2"})}
        info = repo_info(pipeline_tag="text-generation")
        ok = self.run_resolve(FakeClient(info=info, files=files), installed=("mlx-lm",))
        bad = ["1.2k", -5, [1], float("inf"), True, float("nan"), {"a": 1}]
        rows = [{"id": "a/m{0}".format(n), "downloads": value} for n, value in enumerate(bad)]
        payload = self.run_resolve(FakeClient(info=info, files=files, conversions=rows), installed=("mlx-lm",))
        self.assertEqual([entry["downloads"] for entry in payload["mlx_conversions"]], [0] * len(bad))
        self.assertEqual(dict(payload, mlx_conversions=[]), ok)

    def test_a_non_list_conversion_document_warns_once(self):
        files = {"config.json": json.dumps({"model_type": "qwen2"})}
        info = repo_info(pipeline_tag="text-generation")
        ok = self.run_resolve(FakeClient(info=info, files=files), installed=("mlx-lm",))
        payload = self.run_resolve(FakeClient(info=info, files=files, conversions={"error": "x"}), installed=("mlx-lm",))
        self.assertEqual(payload["mlx_conversions"], [])
        self.assertEqual(payload["warnings"], ["mlx conversions lookup returned a non-list document"] + ok["warnings"])
        self.assertEqual(dict(payload, warnings=[]), dict(ok, warnings=[]))

    def test_human_output_lists_conversions_before_warnings(self):
        payload = _empty_payload("org/name", {"repo": "org/name", "revision": "main", "file": None})
        payload["warnings"] = ["w"]
        self.assertNotIn("MLX conversions", intake_cli._intake_resolve_human(payload))
        payload["mlx_conversions"] = [
            {"repo": "a/b", "downloads": 9, "library_name": "mlx"},
            {"repo": "c/d", "downloads": 0, "library_name": None},
        ]
        lines = intake_cli._intake_resolve_human(payload).split("\n")
        header = lines.index("  MLX conversions on the Hub:")
        self.assertEqual(lines[header + 1:header + 3], ["    a/b (9 downloads)", "    c/d (0 downloads)"])
        self.assertLess(header, lines.index("  warning: w"))

    def test_early_returns_carry_an_empty_conversion_list(self):
        for client in (FakeClient(info_error=HuggingFaceHTTPError(404, "gone")), FakeClient(info_error=TimeoutError("deadline"))):
            self.assertEqual(self.run_resolve(client)["mlx_conversions"], [])

    def test_hub_failures(self):
        missing = self.run_resolve(FakeClient(info_error=HuggingFaceHTTPError(401, "HTTP 401")))
        self.assertEqual((missing["verdict"], missing["reasons"]), ("blocked", ["not_found_or_private"]))
        offline = self.run_resolve(FakeClient(info_error=TimeoutError("deadline")))
        self.assertEqual((offline["verdict"], offline["reasons"]), ("unknown", ["hub_unreachable"]))
        broken = self.run_resolve(FakeClient(info_error=http.client.HTTPException("boom")))
        self.assertEqual(broken["verdict"], "unknown")

    def test_unknown_architecture_with_custom_code_is_unsupported(self):
        config = {"model_type": "made_up_asr", "auto_map": {"AutoConfig": "configuration_made_up.Config"}}
        client = FakeClient(info=repo_info(pipeline_tag="automatic-speech-recognition"), files={"config.json": json.dumps(config)})
        payload = self.run_resolve(client, installed=("mlx-audio",))
        self.assertEqual((payload["verdict"], payload["reasons"], payload["backend"]),
                         ("unsupported", ["arch_not_in_registry", "custom_code"], None))

    def test_missing_config_is_unsupported_no_config(self):
        payload = self.run_resolve(FakeClient(info=repo_info(files=("model.safetensors",))))
        self.assertEqual((payload["verdict"], payload["reasons"]), ("unsupported", ["no_config"]))

    def test_missing_sizes_count_as_zero(self):
        client = FakeClient(info=repo_info(sizes=False), files={"config.json": json.dumps({"model_type": "qwen2"})})
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertEqual(payload["bytes"], 0)
        self.assertEqual(payload["verdict"], "convertible")

    def test_unreadable_config_warns(self):
        client = FakeClient(info=repo_info(), files={"config.json": "{oops"})
        payload = self.run_resolve(client)
        self.assertEqual(payload["verdict"], "unsupported")
        self.assertTrue(any("config.json" in warning for warning in payload["warnings"]))

    def test_already_quantized_convertible_repo_emits_double_quantization_warning(self):
        config = {"model_type": "qwen2", "quantization_config": {"quant_method": "awq", "bits": 4}}
        client = FakeClient(
            info=repo_info(pipeline_tag="text-generation"),
            files={"config.json": json.dumps(config)},
        )
        payload = self.run_resolve(client, installed=("mlx-lm",))
        self.assertEqual(payload["verdict"], "convertible")
        self.assertTrue(any("already quantized in config.json" in w for w in payload["warnings"]))


class IntakeCliTests(unittest.TestCase):
    def test_resolve_cli_emits_envelope(self):
        with mock.patch("mlx_agent.intake.HuggingFaceClient", return_value=audio8_client()), \
             mock.patch("mlx_agent.intake.load_registries", side_effect=lambda manifests: load_registries(manifests, root=Path("/nonexistent"), find_spec=lambda name: None)):
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli.main(["intake", "resolve", "Edge0/Audio8-ASR-Infinite", "--json"])
        envelope = json.loads(out.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(envelope["operation"], "intake-resolve")
        self.assertEqual(envelope["data"]["verdict"], "convertible_after_install")

    def test_invalid_source_fails_cleanly(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(["intake", "resolve", "https://github.com/x/y", "--json"])
        envelope = json.loads(out.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(envelope["error"]["code"], "invalid_source")


if __name__ == "__main__":
    unittest.main()
