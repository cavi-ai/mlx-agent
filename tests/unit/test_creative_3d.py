"""Regression tests for Track 3 Lane A3: 3D precision, TRELLIS.2 KV cache, dynamic field cache, and per-stage controls."""

import contextlib
import importlib
import importlib.util
import io
import json
import struct
import sys
import types
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from mlx_agent import media_settings, mesh_runner, served, task_kinds
from mlx_agent.backends import INSTALL_MARKER, PORTS_DIR, conversion_bits, load_manifests, port_bits
from mlx_agent.convert import plan_convert
from mlx_agent.mesh import MeshError, plan_mesh
from mlx_agent.task_contracts import MEDIA_REQUEST_SCHEMA, TaskError, capabilities, validate_request
from mlx_agent.worker_telemetry import validate as validate_telemetry

HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
SHELL = "mlx3d_creative_under_test"
DINOV3 = "facebook/dinov3-vitl16-pretrain-lvd1689m"
STRUCTURE = "microsoft/TRELLIS-image-large"
FLOW_ARGS = {"pe_mode": "rope", "share_mod": True, "qk_rms_norm": True, "qk_rms_norm_cross": True}
TRELLIS2_CHECKPOINTS = {
    "sparse_structure_flow_model": ("ckpts/ss_flow", "SparseStructureFlowModel"),
    "sparse_structure_decoder": (STRUCTURE + "/ckpts/ss_dec", "SparseStructureDecoder"),
    "shape_slat_flow_model_512": ("ckpts/slat_512", "SLatFlowModel"),
    "shape_slat_flow_model_1024": ("ckpts/slat_1024", "SLatFlowModel"),
    "shape_slat_decoder": ("ckpts/shape_dec", "FlexiDualGridVaeDecoder"),
    "tex_slat_flow_model_512": ("ckpts/tex_512", "SLatFlowModel"),
    "tex_slat_flow_model_1024": ("ckpts/tex_1024", "SLatFlowModel"),
    "tex_slat_decoder": ("ckpts/tex_dec", "SparseUnetVaeDecoder"),
}


def port(name):
    if SHELL not in sys.modules:
        shell = types.ModuleType(SHELL)
        shell.__path__ = [str(PORTS_DIR / "mlx-3d")]
        sys.modules[SHELL] = shell
    return importlib.import_module(SHELL + "." + name)


def _write_trellis2_source(root, tensors):
    repos = {"": root / "trellis2", STRUCTURE: root / "structure", DINOV3: root / "dinov3"}
    for path in repos.values():
        (path / "ckpts").mkdir(parents=True)
    sampler = {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5,
               "guidance_interval": [0.6, 1.0], "rescale_t": 3.0}
    pipeline = {"name": "Trellis2ImageTo3DPipeline", "args": {
        "models": {key: ref for key, (ref, _) in TRELLIS2_CHECKPOINTS.items()},
        "image_cond_model": {"name": "DinoV3FeatureExtractor", "args": {"model_name": DINOV3}},
        "sparse_structure_sampler": {"params": dict(sampler, guidance_rescale=0.7, rescale_t=5.0)},
        "shape_slat_sampler": {"params": dict(sampler, steps=10, guidance_strength=6.0)},
        "shape_slat_normalization": {"mean": [0.0] * 4, "std": [1.0] * 4},
        "tex_slat_sampler": {"params": dict(sampler, guidance_strength=1.0, guidance_rescale=0.0)},
        "tex_slat_normalization": {"mean": [0.5] * 4, "std": [2.0] * 4},
    }}
    (repos[""] / "pipeline.json").write_text(json.dumps(pipeline))
    for ref, kind in TRELLIS2_CHECKPOINTS.values():
        repo = STRUCTURE if ref.startswith(STRUCTURE) else ""
        stem = repos[repo] / ref[len(repo):].lstrip("/")
        args = dict(FLOW_ARGS) if kind.endswith("FlowModel") else ({"pred_subdiv": False} if kind == "SparseUnetVaeDecoder" else {})
        Path(str(stem) + ".json").write_text(json.dumps({"name": kind, "args": args}))
        tensors(Path(str(stem) + ".safetensors"), kind)
    (repos[DINOV3] / "config.json").write_text(json.dumps({"model_type": "dinov3_vit"}))
    tensors(repos[DINOV3] / "model.safetensors", "DinoV3")
    return repos[""], {STRUCTURE: repos[STRUCTURE], DINOV3: repos[DINOV3]}


class ManifestAndPerStageControlTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifests = load_manifests()
        backend = self.root / "backends" / "mlx-3d"
        (backend / "bin").mkdir(parents=True)
        (backend / "bin" / "python").touch()
        (backend / INSTALL_MARKER).write_text(json.dumps({"id": "mlx-3d", "version": self.manifests["mlx-3d"]["version"]}))
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "config.json").write_text(json.dumps({
            "model_type": "trellis2",
            "mesh": {"resolutions": [512, 1024, 1536], "resolution": 1024, "steps": 12, "guidance": 7.5},
        }))
        self.image = self.root / "input.png"
        self.image.touch()
        self.out = self.root / "output.glb"

    def plan(self, **kwargs):
        return plan_mesh(str(self.model), str(self.image), str(self.out), root=self.root / "backends", **kwargs)

    def test_mlx3d_manifest_declares_4bit_8bit_and_16bit_for_trellis2_and_triposg(self):
        for model_type in ("trellis2", "triposg"):
            with self.subTest(model_type=model_type):
                bits = port_bits(model_type, "mlx-3d", self.manifests)
                for width in (4, 8, 16):
                    self.assertIn(width, bits)
                self.assertEqual(conversion_bits(model_type, "mlx-3d", self.manifests), bits)
        plan4 = plan_convert("VAST-AI/TripoSG", q_bits=4, backend="mlx-3d", model_type="triposg",
                             backends_root_dir=self.root / "backends")
        self.assertEqual(plan4["argv"][-3:], ["--quantize", "--q-bits", "4"])
        plan16 = plan_convert("VAST-AI/TripoSG", q_bits=16, backend="mlx-3d", model_type="triposg",
                              backends_root_dir=self.root / "backends")
        self.assertEqual(plan16["q_bits"], 16)

    def test_reconstruction_json_defines_1gib_dynamic_ceiling(self):
        data = json.loads((PORTS_DIR / "mlx-3d" / "trellis2" / "reconstruction.json").read_text(encoding="utf-8"))
        self.assertEqual(data["field_cache_bytes"], 64 << 20)
        self.assertEqual(data["field_cache_max_bytes"], 1 << 30)
        self.assertEqual(data["projection_budget_bytes"], 64 << 20)

    def test_media_settings_describes_per_stage_controls_for_trellis2_only(self):
        self.assertTrue(media_settings.supports_per_stage_controls({"model_type": "trellis2"}))
        self.assertFalse(media_settings.supports_per_stage_controls({"model_type": "triposg"}))
        binding, controls = media_settings.model_mesh_controls(str(self.model))
        self.assertEqual(binding["path"], str(self.model.resolve()))
        self.assertTrue(controls["supported"])
        self.assertEqual(controls["steps"]["fields"], ["ss_steps", "slat_steps", "tex_steps"])
        self.assertEqual(controls["guidance"]["fields"], ["ss_guidance", "slat_guidance", "tex_guidance"])
        self.assertTrue(controls["no_texture"]["supported"])
        self.assertEqual(controls["decimate_aggression"]["default"], 3)
        self.assertEqual((controls["decimate_aggression"]["minimum"], controls["decimate_aggression"]["maximum"]), (1, 10))
        (self.model / "config.json").write_text(json.dumps({"model_type": "triposg"}))
        _, unsupported = media_settings.model_mesh_controls(str(self.model))
        self.assertFalse(unsupported["supported"])
        self.assertIn("TRELLIS.2", unsupported["unavailable_reason"])

    def test_plan_mesh_emits_and_validates_per_stage_controls_no_texture_and_aggression(self):
        args = self.plan(
            ss_steps=8, slat_steps=10, tex_steps=6,
            ss_guidance=7.0, slat_guidance=5.5, tex_guidance=1.5,
            no_texture=True, decimate_aggression=5,
        )["argv"]
        for flag, expected in (
            ("--ss-steps", "8"), ("--slat-steps", "10"), ("--tex-steps", "6"),
            ("--ss-guidance", "7.0"), ("--slat-guidance", "5.5"), ("--tex-guidance", "1.5"),
            ("--decimate-aggression", "5"),
        ):
            self.assertEqual(args[args.index(flag) + 1], expected)
        self.assertIn("--no-texture", args)
        plain = self.plan()["argv"]
        for flag in ("--ss-steps", "--slat-steps", "--tex-steps", "--ss-guidance", "--slat-guidance",
                     "--tex-guidance", "--no-texture", "--decimate-aggression"):
            self.assertNotIn(flag, plain)

        for bad in (
            {"ss_steps": 0}, {"ss_steps": 101}, {"slat_steps": True}, {"tex_steps": 4.5},
            {"ss_guidance": 0.5}, {"slat_guidance": 21.0}, {"tex_guidance": float("nan")}, {"ss_guidance": True},
            {"no_texture": "yes"}, {"decimate_aggression": 0}, {"decimate_aggression": 11},
            {"decimate_aggression": True}, {"decimate_aggression": 3.5},
        ):
            with self.subTest(bad=bad), self.assertRaises(MeshError) as caught:
                self.plan(**bad)
            self.assertEqual(caught.exception.code, "invalid_arguments")

        view = self.root / "side.png"
        view.touch()
        with self.assertRaises(MeshError):
            self.plan(views=[str(view), str(view)], steps=12, slat_steps=2)

        (self.model / "config.json").write_text(json.dumps({"model_type": "triposg"}))
        for option in (
            {"ss_steps": 8}, {"slat_steps": 8}, {"tex_steps": 8},
            {"ss_guidance": 5.0}, {"slat_guidance": 5.0}, {"tex_guidance": 1.0},
            {"no_texture": True}, {"decimate_aggression": 5},
        ):
            with self.subTest(triposg_option=option), self.assertRaisesRegex(MeshError, "TRELLIS.2"):
                self.plan(**option)

    def test_mesh_runner_forwards_per_stage_controls_no_texture_and_aggression(self):
        port_mock = mock.Mock()
        port_mock.generate.return_value = {"path": str(self.out), "stage_seconds": {"sampling": 1.0}}
        model = object()
        argv = [
            "--module", "fixture", "--model", str(self.model), "--image", str(self.image), "--out", str(self.out),
            "--steps", "12", "--seed", "42", "--resolution", "1024", "--guidance", "7.5", "--max-faces", "500000",
            "--ss-steps", "8", "--slat-steps", "10", "--tex-steps", "6",
            "--ss-guidance", "7.0", "--slat-guidance", "5.5", "--tex-guidance", "1.5",
            "--no-texture", "--decimate-aggression", "6",
        ]
        with (
            mock.patch.object(mesh_runner.importlib, "import_module", return_value=port_mock),
            mock.patch.object(mesh_runner, "load_model", return_value=model),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(mesh_runner.main(argv), 0)
        port_mock.prepare.assert_called_once_with(model, 1024, textured=False, evict_unused=True)
        kwargs = port_mock.generate.call_args.kwargs
        self.assertEqual(kwargs["ss_steps"], 8)
        self.assertEqual(kwargs["slat_steps"], 10)
        self.assertEqual(kwargs["tex_steps"], 6)
        self.assertEqual(kwargs["ss_guidance"], 7.0)
        self.assertEqual(kwargs["slat_guidance"], 5.5)
        self.assertEqual(kwargs["tex_guidance"], 1.5)
        self.assertIs(kwargs["textured"], False)
        self.assertEqual(kwargs["decimate_aggression"], 6)

    @unittest.skipUnless(importlib.util.find_spec("jsonschema") is not None, "requires jsonschema")
    def test_capabilities_schema_task_kinds_and_served_wire_trellis2_stage_controls(self):
        from jsonschema import Draft202012Validator, FormatChecker

        # 1. task_contracts.capabilities(model_path=...) calls media_settings.model_mesh_controls
        unscoped = {item["kind"]: item for item in capabilities()["tasks"]}
        self.assertNotIn("stage_controls", unscoped["mesh_generation"])

        trellis_caps = capabilities(model_path=str(self.model))
        trellis_mesh = next(item for item in trellis_caps["tasks"] if item["kind"] == "mesh_generation")
        self.assertTrue(trellis_mesh["stage_controls"]["supported"])
        self.assertEqual(trellis_mesh["stage_controls"]["steps"]["fields"], ["ss_steps", "slat_steps", "tex_steps"])
        self.assertEqual(trellis_mesh["stage_controls"]["guidance"]["fields"], ["ss_guidance", "slat_guidance", "tex_guidance"])
        self.assertTrue(trellis_mesh["stage_controls"]["no_texture"]["supported"])
        self.assertEqual(trellis_mesh["stage_controls"]["decimate_aggression"], {"minimum": 1, "maximum": 10, "default": 3, "supported": True})

        triposg_model = self.root / "triposg_model"
        triposg_model.mkdir()
        (triposg_model / "config.json").write_text(json.dumps({"model_type": "triposg"}))
        triposg_mesh = next(item for item in capabilities(model_path=str(triposg_model))["tasks"]
                            if item["kind"] == "mesh_generation")
        self.assertFalse(triposg_mesh["stage_controls"]["supported"])
        self.assertIn("TRELLIS.2", triposg_mesh["stage_controls"]["unavailable_reason"])

        # 2. task-request.schema.json + validate_request + task_kinds._plan_mesh accept and propagate all 8 controls
        schema_path = Path(__file__).resolve().parents[2] / "schemas" / "task-request.schema.json"
        schema_validator = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")),
                                                format_checker=FormatChecker())
        params = {
            "image_path": str(self.image),
            "steps": 12, "seed": 42, "resolution": 1024, "guidance": 7.5,
            "ss_steps": 8, "slat_steps": 10, "tex_steps": 6,
            "ss_guidance": 7.0, "slat_guidance": 5.5, "tex_guidance": 1.5,
            "no_texture": True, "decimate_aggression": 5,
        }
        request = {
            "schema": MEDIA_REQUEST_SCHEMA,
            "kind": "mesh_generation",
            "model_path": str(self.model),
            "parameters": params,
        }
        self.assertTrue(schema_validator.is_valid(request), list(schema_validator.iter_errors(request)))
        validated = validate_request(request)
        self.assertEqual(validated, request)

        out_dir = self.root / "planned"
        out_dir.mkdir()
        with mock.patch("mlx_agent.mesh.load_manifests", return_value=self.manifests),              mock.patch("mlx_agent.mesh.is_installed", return_value=True),              mock.patch("mlx_agent.mesh.backend_python", return_value=self.root / "backends/mlx-3d/bin/python"):
            plan = task_kinds.get("mesh_generation").plan(validated, out_dir, str(self.image))
        argv = plan["argv"]
        for flag, expected in (
            ("--ss-steps", "8"), ("--slat-steps", "10"), ("--tex-steps", "6"),
            ("--ss-guidance", "7.0"), ("--slat-guidance", "5.5"), ("--tex-guidance", "1.5"),
            ("--decimate-aggression", "5"),
        ):
            self.assertEqual(argv[argv.index(flag) + 1], expected)
        self.assertIn("--no-texture", argv)

        # Invalid per-stage controls rejected by BOTH schema and validate_request
        for bad in (
            {"ss_steps": 0}, {"slat_steps": 101}, {"tex_steps": True},
            {"ss_guidance": 0.5}, {"slat_guidance": 20.5}, {"tex_guidance": True},
            {"no_texture": "yes"}, {"decimate_aggression": 0}, {"decimate_aggression": 11},
            {"decimate_aggression": True}, {"unknown_mesh_opt": 1},
        ):
            bad_req = dict(request, parameters={**params, **bad})
            with self.subTest(bad=bad):
                self.assertFalse(schema_validator.is_valid(bad_req))
                with self.assertRaises(TaskError):
                    validate_request(bad_req)

        # 3. served.VERBS["mesh"] and served.request("mesh", ...) forward all 8 controls
        for field in ("ss_steps", "slat_steps", "tex_steps", "ss_guidance", "slat_guidance",
                      "tex_guidance", "no_texture", "decimate_aggression"):
            self.assertIn(field, served.VERBS["mesh"][1])

        ns = types.SimpleNamespace(
            image=str(self.image), view=[], guide=None, bbox=None,
            steps=12, seed=42, resolution=1024, guidance=7.5, max_faces=500000,
            denoiser_cache="off", cache_memory_mib=256,
            ss_steps=8, slat_steps=10, tex_steps=6,
            ss_guidance=7.0, slat_guidance=5.5, tex_guidance=1.5,
            no_texture=True, decimate_aggression=5,
        )
        kind, served_params = served.request("mesh", ns)
        self.assertEqual(kind, "mesh_generation")
        self.assertEqual(served_params["ss_steps"], 8)
        self.assertEqual(served_params["slat_steps"], 10)
        self.assertEqual(served_params["tex_steps"], 6)
        self.assertEqual(served_params["ss_guidance"], 7.0)
        self.assertEqual(served_params["slat_guidance"], 5.5)
        self.assertEqual(served_params["tex_guidance"], 1.5)
        self.assertIs(served_params["no_texture"], True)
        self.assertEqual(served_params["decimate_aggression"], 5)

        # Minimal namespace without TRELLIS.2 attrs (and no_texture=False) stays clean
        minimal_ns = types.SimpleNamespace(
            image=str(self.image), view=[], guide=None, bbox=None,
            steps=50, seed=42, resolution=512, guidance=7.0, max_faces=500000,
            denoiser_cache="off", cache_memory_mib=256, no_texture=False,
        )
        _, minimal_params = served.request("mesh", minimal_ns)
        self.assertNotIn("no_texture", minimal_params)
        self.assertNotIn("ss_steps", minimal_params)


@unittest.skipUnless(HAS_NUMPY, "requires numpy")
class DynamicFieldCacheAndGeometryTests(unittest.TestCase):
    def test_dynamic_field_cache_scales_to_1gib_on_64gb_plus_and_respects_overrides(self):
        closed = port("trellis2.closed")
        static = closed.reconstruction_settings()
        self.assertEqual(static, {"field_cache_bytes": 64 << 20, "projection_budget_bytes": 64 << 20})
        self.assertEqual(closed.reconstruction_settings(dynamic=True, host_ram_bytes=16 << 30)["field_cache_bytes"], 64 << 20)
        self.assertEqual(closed.reconstruction_settings(dynamic=True, host_ram_bytes=64 << 30)["field_cache_bytes"], 1 << 30)
        self.assertEqual(closed.reconstruction_settings(dynamic=True, host_ram_bytes=128 << 30)["field_cache_bytes"], 1 << 30)
        # Portable default embedded in converted config.json also scales up on >=64 GB hosts.
        self.assertEqual(
            closed.reconstruction_settings({"field_cache_bytes": 64 << 20}, dynamic=True, host_ram_bytes=64 << 30)["field_cache_bytes"],
            1 << 30,
        )
        # Explicit non-default overrides are always honored verbatim.
        self.assertEqual(
            closed.reconstruction_settings({"field_cache_bytes": 110_000}, dynamic=True, host_ram_bytes=128 << 30)["field_cache_bytes"],
            110_000,
        )
        self.assertEqual(
            closed.reconstruction_settings({"field_cache_bytes": 0}, dynamic=True, host_ram_bytes=128 << 30)["field_cache_bytes"],
            0,
        )

    def test_write_glb_preserves_indexed_vertices_without_uv_seam_splits(self):
        import numpy as np
        geometry = port("triposg.geometry")
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
        colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.float32)
        shared_corner_uv = np.array([
            [0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
            [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        ], dtype=np.float32)
        partial_seam_uv = np.array([
            [0.0, 0.0], [0.25, 0.0], [0.0, 1.0],
            [0.75, 0.0], [1.0, 1.0], [0.0, 1.0],
        ], dtype=np.float32)

        def read_glb(path):
            data = path.read_bytes()
            size = struct.unpack("<I", data[12:16])[0]
            return json.loads(data[20:20 + size]), data[28 + size:]

        def read_attr(doc, binary, name, width, dtype="<f4"):
            accessor = doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"][name]]
            view = doc["bufferViews"][accessor["bufferView"]]
            return np.frombuffer(binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]], dtype=dtype).reshape(-1, width)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            # Case 1: per-corner UVs with identical UV on shared vertices -> 4 indexed vertices (no 3x bloat).
            no_seam = root / "no_seam.glb"
            geometry.write_glb(no_seam, vertices, faces, colors=colors, uv=shared_corner_uv)
            doc, binary = read_glb(no_seam)
            self.assertEqual(doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"], 4)
            np.testing.assert_array_equal(read_attr(doc, binary, "POSITION", 3), vertices)
            np.testing.assert_array_equal(read_attr(doc, binary, "COLOR_0", 3), colors)
            # Case 2: per-vertex UVs -> 4 indexed vertices.
            per_vert = root / "per_vert.glb"
            geometry.write_glb(per_vert, vertices, faces, colors=colors, uv=np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32))
            doc2, _ = read_glb(per_vert)
            self.assertEqual(doc2["accessors"][doc2["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"], 4)
            # Case 3: partial UV seam on vertex 1 only -> 5 vertices instead of 6!
            partial = root / "partial.glb"
            geometry.write_glb(partial, vertices, faces, colors=colors, uv=partial_seam_uv)
            doc3, binary3 = read_glb(partial)
            self.assertEqual(doc3["accessors"][doc3["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]["count"], 5)
            idx_acc = doc3["accessors"][doc3["meshes"][0]["primitives"][0]["indices"]]
            idx_view = doc3["bufferViews"][idx_acc["bufferView"]]
            out_faces = np.frombuffer(binary3[idx_view["byteOffset"]:idx_view["byteOffset"] + idx_view["byteLength"]], dtype="<u4").reshape(-1, 3)
            out_pos = read_attr(doc3, binary3, "POSITION", 3)
            out_uv = read_attr(doc3, binary3, "TEXCOORD_0", 2)
            np.testing.assert_array_equal(out_pos[out_faces.ravel()], vertices[faces.ravel()])
            np.testing.assert_array_equal(out_uv[out_faces.ravel()], partial_seam_uv)


@unittest.skipUnless(HAS_MLX, "requires MLX on Apple Silicon")
class Creative3DMLXTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        self._prev_device = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, self._prev_device)

    def _make_flow_weights(self, dtype_name="float32", proj=False):
        import mlx.core as mx
        import numpy as np
        flow = port("trellis2.flow")
        rng = np.random.default_rng(17)
        channels, context_channels, hidden, heads = 32, 24, 64, 4
        linear = {
            "input_layer": (channels, 8),
            "t_embedder.mlp.0": (channels, flow.FREQUENCY_SIZE),
            "t_embedder.mlp.2": (channels, channels),
            "adaLN_modulation.1": (6 * channels, channels),
            "out_layer": (8, channels),
        }
        cross_prefix = ".cross_attn.cross_attn_block" if proj else ".cross_attn"
        for idx in range(2):
            p = f"blocks.{idx}"
            linear.update({
                f"{p}.self_attn.to_qkv": (3 * channels, channels),
                f"{p}.self_attn.to_out": (channels, channels),
                f"{p}{cross_prefix}.to_q": (channels, channels),
                f"{p}{cross_prefix}.to_kv": (2 * channels, context_channels),
                f"{p}{cross_prefix}.to_out": (channels, channels),
                f"{p}.mlp.mlp.0": (hidden, channels),
                f"{p}.mlp.mlp.2": (channels, hidden),
            })
            if proj:
                linear[f"{p}.cross_attn.proj_linear"] = (channels, 16)
        values = {}
        for name, shape in linear.items():
            values[name + ".weight"] = mx.array(rng.standard_normal(shape).astype(np.float32) * 0.2)
            values[name + ".bias"] = mx.array(rng.standard_normal(shape[0]).astype(np.float32) * 0.05)
        for idx in range(2):
            p = f"blocks.{idx}"
            values[f"{p}.modulation"] = mx.array(rng.standard_normal(6 * channels).astype(np.float32) * 0.1)
            values[f"{p}.norm2.weight"] = mx.ones((channels,), dtype=mx.float32)
            values[f"{p}.norm2.bias"] = mx.zeros((channels,), dtype=mx.float32)
            for attn in ("self_attn", cross_prefix.lstrip(".")):
                for norm in ("q_rms_norm", "k_rms_norm"):
                    values[f"{p}.{attn}.{norm}.gamma"] = mx.array(rng.uniform(0.5, 1.5, (heads, channels // heads)).astype(np.float32))
        config = {"num_blocks": 2, "num_heads": heads, "dtype": dtype_name}
        if not proj and dtype_name != "float32":
            values = flow.block_values(values, flow.compute_dtype(config))
        return values, config, channels, context_channels, heads

    def test_trellis2_cross_attention_cache_is_bit_exact_with_uncached_on_cpu_and_gpu(self):
        import mlx.core as mx
        import numpy as np
        flow = port("trellis2.flow")
        Weights = port("triposg.weights").Weights

        class RecordingWeights(Weights):
            def __init__(self, values, calls):
                super().__init__(values)
                self.calls = calls

            def linear(self, name, x):
                self.calls[name] += 1
                return super().linear(name, x)

        rng = np.random.default_rng(23)
        for device in (mx.cpu, mx.gpu):
            mx.set_default_device(device)
            for dtype_name, use_proj in (("float32", False), ("bfloat16", False), ("float32", True)):
                with self.subTest(device=str(device), dtype=dtype_name, proj=use_proj):
                    values, config, channels, ctx_ch, heads = self._make_flow_weights(dtype_name, proj=use_proj)
                    calls = Counter()
                    w = RecordingWeights(values, calls)
                    x = mx.array(rng.standard_normal((1, 10, 8)).astype(np.float32))
                    c1 = mx.array(rng.standard_normal((1, 6, ctx_ch)).astype(np.float32))
                    c2 = mx.array(rng.standard_normal((1, 6, ctx_ch)).astype(np.float32))
                    neg = mx.zeros_like(c1)
                    rope = flow.rope_tables([[i, i % 3, i // 3] for i in range(10)], channels // heads)
                    proj = mx.array(rng.standard_normal((1, 10, 16)).astype(np.float32)) if use_proj else None

                    # 1. Direct velocity parity across multiple timesteps.
                    cache = flow._CrossAttentionCache(w, c1)
                    for step_t in (900.0, 500.0, 100.0):
                        t = mx.array([step_t], dtype=mx.float32)
                        cached = flow.velocity(w, config, x, t, c1, rope, proj=proj, context_cache=cache)
                        uncached = flow.velocity(Weights(values), config, x, t, c1, rope, proj=proj)
                        mx.eval(cached, uncached)
                        max_diff = float(mx.max(mx.abs(cached - uncached)).item())
                        self.assertEqual(max_diff, 0.0)
                    cross_suffix = ".cross_attn.cross_attn_block.to_kv" if use_proj else ".cross_attn.to_kv"
                    for b in range(config["num_blocks"]):
                        self.assertEqual(calls[f"blocks.{b}{cross_suffix}"], 1)

                    # 2. Cache refuses mismatched weights or context.
                    with self.assertRaisesRegex(ValueError, "conditioning"):
                        cache.get(Weights(values), "blocks.0.cross_attn", c1, mx.float32, heads, channels // heads)
                    with self.assertRaisesRegex(ValueError, "conditioning"):
                        cache.get(w, "blocks.0.cross_attn", c2, mx.float32, heads, channels // heads)

                    # 3. Full Euler sample() parity (guided -> unguided transition + multi-view).
                    calls.clear()
                    sampled = flow.sample(
                        w, config, x, [c1, c2], neg, rope,
                        steps=4, guidance_strength=3.0, guidance_rescale=0.5,
                        guidance_interval=[0.5, 1.0], rescale_t=1.0, proj=proj,
                    )
                    # Uncached reference loop using exact same schedule & math.
                    ref_w = Weights(values)
                    ref_x = x
                    views = [c1, c2]
                    both_proj = None if proj is None else mx.concatenate([proj, mx.zeros_like(proj)], axis=0)
                    for idx, (t_val, t_prev) in enumerate(flow.schedule(4, 1.0)):
                        view = views[idx % len(views)]
                        if 0.5 <= t_val <= 1.0:
                            both = flow.velocity(ref_w, config, mx.concatenate([ref_x, ref_x], axis=0),
                                                 mx.array([1000 * t_val, 1000 * t_val], dtype=mx.float32),
                                                 mx.concatenate([view, neg], axis=0), rope, both_proj)
                            v = flow._guided(ref_x, t_val, both[:1], both[1:], 3.0, 0.5)
                        else:
                            v = flow.velocity(ref_w, config, ref_x, mx.array([1000 * t_val], dtype=mx.float32),
                                              view, rope, proj)
                        ref_x = ref_x - (t_val - t_prev) * v
                        mx.eval(ref_x)
                    mx.eval(sampled, ref_x)
                    self.assertEqual(float(mx.max(mx.abs(sampled - ref_x)).item()), 0.0)

    def test_trellis2_convert_preserves_bf16_fp16_and_supports_4bit_g64(self):
        import mlx.core as mx
        convert = port("trellis2.convert").convert

        def tensors(path, kind):
            dtype = mx.bfloat16 if kind.endswith("FlowModel") else mx.float16
            mx.save_safetensors(str(path), {
                "proj.weight": mx.ones((4, 64), dtype=dtype),
                "bias": mx.zeros((4,), dtype=dtype),
            })

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, sources = _write_trellis2_source(root, tensors)
            out_unq = convert(source, root / "trellis2-unq", sources)
            out_16 = convert(source, root / "trellis2-16bit", sources, quantize=True, q_bits=16)
            out_4 = convert(source, root / "trellis2-4bit", sources, quantize=True, q_bits=4)

            flow_unq = mx.load(str(out_unq / "ss_flow.safetensors"))
            dec_unq = mx.load(str(out_unq / "shape_decoder.safetensors"))
            self.assertEqual(flow_unq["proj.weight"].dtype, mx.bfloat16)
            self.assertEqual(dec_unq["proj.weight"].dtype, mx.float16)

            cfg_16 = json.loads((out_16 / "config.json").read_text())
            prov_16 = json.loads((out_16 / "mlx-converter.json").read_text())
            self.assertNotIn("quantization", cfg_16)
            self.assertEqual(prov_16["q_bits"], 16)
            self.assertEqual(mx.load(str(out_16 / "ss_flow.safetensors"))["proj.weight"].dtype, mx.bfloat16)

            cfg_4 = json.loads((out_4 / "config.json").read_text())
            prov_4 = json.loads((out_4 / "mlx-converter.json").read_text())
            self.assertEqual(cfg_4["quantization"], {"bits": 4, "group_size": 64})
            self.assertEqual(prov_4["q_bits"], 4)
            flow_4 = mx.load(str(out_4 / "ss_flow.safetensors"))
            self.assertIn("proj.scales", flow_4)
            self.assertIn("proj.biases", flow_4)
            self.assertEqual(flow_4["proj.weight"].shape, (4, 8))  # 64 * 4 bits / 32 bits = 8 uint32 words
            # Decoder is not quantized and retains native fp16.
            self.assertEqual(mx.load(str(out_4 / "shape_decoder.safetensors"))["proj.weight"].dtype, mx.float16)

    def test_triposg_convert_preserves_bf16_fp16_strips_vae_encoder_and_supports_4bit_g64(self):
        import mlx.core as mx
        convert = port("triposg.convert").convert
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            for comp, filename, tensors in (
                ("transformer", "diffusion_pytorch_model.safetensors", {
                    "proj.weight": mx.ones((4, 64), dtype=mx.bfloat16),
                }),
                ("vae", "diffusion_pytorch_model.safetensors", {
                    "encoder.proj_in.weight": mx.ones((4, 64), dtype=mx.float16),
                    "encoder.blocks.0.attn1.to_q.weight": mx.ones((4, 64), dtype=mx.float16),
                    "quant.weight": mx.ones((4, 64), dtype=mx.float16),
                    "post_quant.weight": mx.ones((4, 64), dtype=mx.float16),
                    "decoder.proj_out.weight": mx.ones((4, 64), dtype=mx.float16),
                }),
                ("image_encoder_dinov2", "model.safetensors", {
                    "encoder.layer.0.mlp.fc1.weight": mx.ones((4, 64), dtype=mx.float16),
                }),
            ):
                (source / comp).mkdir(parents=True)
                mx.save_safetensors(str(source / comp / filename), tensors)
                (source / comp / "config.json").write_text("{}")
            for name, cfg in (
                ("model_index.json", {"_class_name": "TripoSGPipeline"}),
                ("feature_extractor_dinov2/preprocessor_config.json", {}),
                ("scheduler/scheduler_config.json", {"_class_name": "RectifiedFlowScheduler"}),
            ):
                (source / name).parent.mkdir(exist_ok=True)
                (source / name).write_text(json.dumps(cfg))

            out_unq = convert(source, root / "triposg-unq")
            out_4 = convert(source, root / "triposg-4bit", quantize=True, q_bits=4)

            tx = mx.load(str(out_unq / "transformer.safetensors"))
            vae = mx.load(str(out_unq / "vae.safetensors"))
            dino = mx.load(str(out_unq / "image_encoder_dinov2.safetensors"))
            self.assertEqual(tx["proj.weight"].dtype, mx.bfloat16)
            self.assertEqual(sorted(vae), ["decoder.proj_out.weight", "post_quant.weight"])
            self.assertEqual(vae["decoder.proj_out.weight"].dtype, mx.float16)
            # DINOv2 encoder.layer.* must NOT be stripped!
            self.assertIn("encoder.layer.0.mlp.fc1.weight", dino)
            self.assertEqual(dino["encoder.layer.0.mlp.fc1.weight"].dtype, mx.float16)

            cfg_4 = json.loads((out_4 / "config.json").read_text())
            self.assertEqual(cfg_4["quantization"], {"bits": 4, "group_size": 64})
            tx_4 = mx.load(str(out_4 / "transformer.safetensors"))
            self.assertIn("proj.scales", tx_4)
            self.assertEqual(tx_4["proj.weight"].shape, (4, 8))
            vae_4 = mx.load(str(out_4 / "vae.safetensors"))
            self.assertFalse(any(k.startswith(("encoder.", "quant.")) for k in vae_4))

    def test_trellis2_prepare_evicts_unused_tiers_and_keeps_telemetry_valid(self):
        import mlx.core as mx
        pipeline = port("trellis2.pipeline")
        names = pipeline.COMPONENTS + pipeline.TEXTURE_COMPONENTS
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps({
                "model_type": "trellis2",
                "components": {name: {} for name in names},
            }))
            for name in names:
                mx.save_safetensors(str(root / (name + ".safetensors")), {"value": mx.array([1.0])})
            model = pipeline.load(root)
            pipeline.prepare(model, 1024, evict_unused=True)
            self.assertIn("shape_flow_1024", model.weights)
            self.assertIn("tex_flow_1024", model.weights)
            self.assertNotIn("tex_flow_512", model.weights)

            pipeline.prepare(model, 512, evict_unused=True)
            self.assertNotIn("shape_flow_1024", model.weights)
            self.assertNotIn("tex_flow_1024", model.weights)
            self.assertIn("tex_flow_512", model.weights)
            telemetry = {
                "schema": "worker-memory/1", "active_bytes": 1, "cache_bytes": 0, "peak_bytes": 1,
                "loads": 1, "cache_hits": 0, "load_seconds": 0.1, "captured_at": 1.0,
                "components": model.component_statistics(),
            }
            self.assertEqual(validate_telemetry(telemetry), telemetry)

            pipeline.prepare(model, 1024, textured=False, evict_unused=True)
            for tex_comp in pipeline.TEXTURE_COMPONENTS:
                self.assertNotIn(tex_comp, model.weights)
            self.assertIn("shape_flow_1024", model.weights)
            telemetry["components"] = model.component_statistics()
            self.assertEqual(validate_telemetry(telemetry), telemetry)

    def test_trellis2_generate_applies_per_stage_steps_guidance_no_texture_and_aggression(self):
        import mlx.core as mx
        import numpy as np
        from PIL import Image
        pipeline = port("trellis2.pipeline")
        sampler = {"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5,
                   "guidance_interval": [0.6, 1.0], "rescale_t": 3.0}
        names = pipeline.COMPONENTS + pipeline.TEXTURE_COMPONENTS
        config = {
            "model_type": "trellis2",
            "components": {
                "image_encoder": {},
                "ss_flow": {"resolution": 2, "in_channels": 2, "model_channels": 8, "num_heads": 2},
                "ss_decoder": {},
                "shape_flow_512": {"in_channels": 2, "model_channels": 8, "num_heads": 2},
                "shape_flow_1024": {"in_channels": 2, "model_channels": 8, "num_heads": 2},
                "shape_decoder": {},
                "tex_flow_512": {"in_channels": 4, "model_channels": 8, "num_heads": 2},
                "tex_flow_1024": {"in_channels": 4, "model_channels": 8, "num_heads": 2},
                "tex_decoder": {},
            },
            "pipeline": {
                "sparse_structure_sampler": dict(sampler),
                "shape_slat_sampler": dict(sampler),
                "shape_slat_normalization": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
                "tex_slat_sampler": dict(sampler, guidance_strength=1.0),
                "tex_slat_normalization": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
            },
        }
        weights = pipeline.ComponentWeights(Path("/tmp"), config)
        for name in names:
            weights[name] = name
        model = pipeline.Model(config, weights)

        recorded_samples = []
        recorded_decimate = []

        def fake_sample(w, cfg, noise, *args, **kwargs):
            recorded_samples.append((w, kwargs["steps"], kwargs["guidance_strength"]))
            return mx.zeros_like(noise)

        def fake_decimate(verts, faces, max_faces, aggression=7):
            recorded_decimate.append(aggression)
            return verts, faces

        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        coords = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            img = root / "in.png"
            Image.new("RGB", (16, 16), (128, 128, 128)).save(img)

            with (
                mock.patch.object(pipeline, "prepare") as mock_prepare,
                mock.patch.object(pipeline.dinov3, "crop_object", side_effect=lambda x: x),
                mock.patch.object(pipeline.dinov3, "pixels", return_value=mx.zeros((1, 8, 8, 3))),
                mock.patch.object(pipeline.dinov3, "encode", return_value=mx.zeros((1, 4, 8))),
                mock.patch.object(pipeline.flow, "sample", side_effect=fake_sample),
                mock.patch.object(pipeline.structure, "decode", return_value=mx.ones((1, 2, 2, 2))),
                mock.patch.object(pipeline.structure, "occupied", return_value=coords),
                mock.patch.object(pipeline.sparse, "decode", return_value=(coords, verts, None, None)),
                mock.patch.object(pipeline.sparse, "decode_attributes", return_value=(coords, np.zeros((2, 6), dtype=np.float32))),
                mock.patch.object(pipeline, "surface", return_value=(verts, faces, {"mesh": 0.0, "closed_surface": 0.0})),
                mock.patch.object(pipeline, "decimate", side_effect=fake_decimate),
                mock.patch.object(pipeline.closed, "without_fins", side_effect=lambda v, f: (v, f)),
                mock.patch.object(pipeline, "_write_mesh"),
            ):
                res_tex = pipeline.generate(
                    model, str(img), str(root / "tex.glb"),
                    steps=12, resolution=512, guidance=7.5,
                    ss_steps=7, slat_steps=9, tex_steps=5,
                    ss_guidance=6.0, slat_guidance=4.5, tex_guidance=2.5,
                    textured=True, decimate_aggression=6,
                )
                self.assertEqual(recorded_samples, [
                    ("ss_flow", 7, 6.0),
                    ("shape_flow_512", 9, 4.5),
                    ("tex_flow_512", 5, 2.5),
                ])
                self.assertEqual(recorded_decimate, [6])
                self.assertTrue(res_tex["vertex_colors"])
                self.assertTrue(res_tex["pbr"])
                mock_prepare.assert_called_with(model, 512, textured=True, evict_unused=True)

                recorded_samples.clear()
                recorded_decimate.clear()
                res_notex = pipeline.generate(
                    model, str(img), str(root / "notex.glb"),
                    steps=12, resolution=512, guidance=7.5,
                    ss_steps=4, slat_steps=6, tex_steps=5,
                    textured=False, decimate_aggression=8,
                )
                self.assertEqual(recorded_samples, [
                    ("ss_flow", 4, 7.5),
                    ("shape_flow_512", 6, 7.5),
                ])
                self.assertEqual(recorded_decimate, [8])
                self.assertFalse(res_notex["vertex_colors"])
                self.assertFalse(res_notex["pbr"])
                mock_prepare.assert_called_with(model, 512, textured=False, evict_unused=True)


if __name__ == "__main__":
    unittest.main()
