"""Unit and live Apple Silicon MLX tests for ACE-Step 1.5 & Wan 2.1 DiT LoRA training.

Runs cleanly on all 3 interpreters:
  1. Stdlib-only .venv (no MLX): validates strictly lazy imports, F_NOCACHE pread_exact
     shard streaming, symlink/FIFO rejection, offline latent compilation, PEFT metadata,
     and cached Wan T5/VAE dataset encoding.
  2. mlx-workbench/.venv (MLX 0.31.1 Metal GPU): runs all stdlib tests + live compiled
     Apple Silicon GPU flow-matching DiT LoRA training, convergence, frozen-weight
     invariance, checkpoint/resume, PEFT .safetensors round-trip, Wan multi-batch
     compiled training, and live MlxDitTrainerBackend validate_training_result checks.
  3. /opt/homebrew/bin/python3.14 (MLX 0.32.0 Metal GPU): full suite on MLX 0.32.0.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import stat
import struct
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from tempfile import TemporaryDirectory
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PORT_AUDIO = SRC_ROOT / "mlx_agent" / "resources" / "ports" / "mlx-audio"
PORT_VIDEO = SRC_ROOT / "mlx_agent" / "resources" / "ports" / "mlx-video"
LAB_ROOT = SRC_ROOT / "mlx_agent" / "_lab"

for _p in (str(SRC_ROOT), str(PORT_AUDIO), str(PORT_VIDEO), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _has_mlx_metal() -> bool:
    if importlib.util.find_spec("mlx") is None:
        return False
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except Exception:
        return False


HAS_MLX_METAL = _has_mlx_metal()
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None
HAS_VIDEO_LAB = sys.version_info >= (3, 12) and importlib.util.find_spec("pydantic") is not None


def _sha256_str(tag: str) -> str:
    return "sha256:" + hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_materials(backend_digest: str):
    from video_lab.trainer_protocol import TrainingMaterialHandles

    return TrainingMaterialHandles(
        recipe_digest=_sha256_str("recipe-1"),
        dataset_digest=_sha256_str("dataset-1"),
        base_model_digest=_sha256_str("base-model-1"),
        backend_digest=backend_digest,
        source_digest=_sha256_str("source-1"),
        runtime_digest=_sha256_str("runtime-1"),
        material_digest=_sha256_str("material-1"),
    )


def _pack_f32_2d(rows: int, cols: int, base: float) -> bytes:
    vals = [base + 0.01 * (r * cols + c) for r in range(rows) for c in range(cols)]
    return struct.pack(f"<{len(vals)}f", *vals)


class LazyImportTests(unittest.TestCase):
    def test_standalone_training_modules_import_without_mlx(self) -> None:
        script = (
            "import sys; "
            f"sys.path[:0] = [{str(SRC_ROOT)!r}, {str(PORT_AUDIO)!r}, {str(PORT_VIDEO)!r}]; "
            "import acestep_lora, acestep_lora.encode_latents, acestep_lora.shard_loader, acestep_lora.trainer; "
            "import t2v.training, t2v.training_inputs; "
            "loaded = [m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')]; "
            "assert not loaded, f'Unexpected top-level mlx imports: {loaded}'"
        )
        proc = subprocess.run(
            [sys.executable, "-S", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


class EncodeLatentsAndShardLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _compile_sample_dataset(self, count: int = 5, shard_size: int = 2):
        from acestep_lora.encode_latents import (
            EncodedTrack,
            TrackMetadata,
            compile_latent_shards,
        )

        evicted = {"count": 0}
        closed_refs = {"closed": False}

        class _FakeEncoder:
            def close(self) -> None:
                closed_refs["closed"] = True

        def _encode(meta: TrackMetadata) -> EncodedTrack:
            idx = int(meta.track_id.split("-")[-1])
            return EncodedTrack(
                track_id=meta.track_id,
                latent=_pack_f32_2d(6, 8, float(idx)),
                context=_pack_f32_2d(4, 12, float(idx) + 0.5),
                metadata=meta,
                latent_dtype="F32",
                latent_shape=(6, 8),
                context_dtype="F32",
                context_shape=(4, 12),
            )

        tracks = [
            TrackMetadata(
                track_id=f"track-{i:03d}",
                caption=f"synthwave groove #{i}",
                lyrics=f"[verse] neon lights {i}" if i % 2 else "[Instrumental]",
                bpm=110 + i * 4,
                key="C minor" if i % 2 else "A minor",
                time_signature=4,
                duration_seconds=12.5 + i,
            )
            for i in range(count)
        ]
        out_dir = self.root / "shards"
        manifest = compile_latent_shards(
            tracks,
            out_dir,
            encoder_fn=_encode,
            shard_size=shard_size,
            dtype="F32",
            evict_encoder=True,
            encoder_refs=[_FakeEncoder()],
            on_evict=lambda: evicted.__setitem__("count", evicted["count"] + 1),
        )
        return out_dir, manifest, evicted["count"], closed_refs["closed"]

    def test_offline_compile_atomic_manifest_and_eviction(self) -> None:
        from acestep_lora.encode_latents import MANIFEST_SCHEMA, load_manifest

        out_dir, manifest, evict_calls, closed = self._compile_sample_dataset(count=5, shard_size=2)
        self.assertEqual(manifest["schema"], MANIFEST_SCHEMA)
        self.assertEqual(manifest["sample_count"], 5)
        self.assertEqual(manifest["shard_count"], 3)
        self.assertEqual(evict_calls, 1)
        self.assertTrue(closed)

        # No stray temp files remain after atomic writes.
        leftover_tmp = list(out_dir.glob("*.tmp"))
        self.assertEqual(leftover_tmp, [])

        reloaded = load_manifest(out_dir)
        self.assertEqual(reloaded["sample_count"], 5)
        first = reloaded["samples"][0]
        self.assertEqual(first["bpm"], 110)
        self.assertEqual(first["key"], "A minor")
        self.assertEqual(first["time_signature"], 4)
        self.assertEqual(first["caption"], "synthwave groove #0")
        self.assertEqual(first["lyrics"], "[Instrumental]")

    def test_shard_loader_fnocache_deterministic_multi_epoch_and_clean_close(self) -> None:
        from acestep_lora.shard_loader import F_NOCACHE, LatentShardLoader, ShardLoaderError

        out_dir, _, _, _ = self._compile_sample_dataset(count=5, shard_size=2)
        with LatentShardLoader(out_dir, seed=123, direct_io=True) as loader:
            self.assertEqual(len(loader), 5)
            self.assertEqual(loader.open_fd_count, 3)
            if sys.platform == "darwin":
                self.assertEqual(F_NOCACHE, 48)
                self.assertEqual(loader.nocache_applied_count, 3)

            order_e0_a = loader.epoch_order(0)
            order_e0_b = loader.epoch_order(0)
            order_e1 = loader.epoch_order(1)
            self.assertEqual(order_e0_a, order_e0_b)
            self.assertEqual(sorted(order_e0_a), [0, 1, 2, 3, 4])
            self.assertNotEqual(order_e0_a, order_e1)

            seen_per_epoch: dict[int, list[str]] = {0: [], 1: []}
            for ep, batch in loader.iter_epochs_raw(epochs=2, batch_size=2, shuffle=True):
                self.assertGreaterEqual(len(batch), 1)
                self.assertLessEqual(len(batch), 2)
                for sample in batch:
                    seen_per_epoch[ep].append(sample.sample_id)
                    idx = int(sample.sample_id.split("-")[-1])
                    self.assertEqual(sample.latent_shape, (6, 8))
                    self.assertEqual(sample.context_shape, (4, 12))
                    self.assertEqual(sample.latent_bytes, _pack_f32_2d(6, 8, float(idx)))
                    self.assertEqual(sample.metadata["bpm"], 110 + idx * 4)

            self.assertEqual(sorted(seen_per_epoch[0]), [f"track-{i:03d}" for i in range(5)])
            self.assertEqual(sorted(seen_per_epoch[1]), [f"track-{i:03d}" for i in range(5)])

        self.assertTrue(loader.is_closed)
        self.assertEqual(loader.open_fd_count, 0)
        # Double-close is idempotent; reads after close raise ShardLoaderError.
        loader.close()
        with self.assertRaises(ShardLoaderError):
            loader.read_sample_raw(0)

    def test_pread_exact_partial_reads_and_eof_rejection(self) -> None:
        from acestep_lora.shard_loader import pread_exact

        blob = b"0123456789abcdef" * 4
        target = self.root / "blob.bin"
        target.write_bytes(blob)
        fd = os.open(str(target), os.O_RDONLY)
        try:
            real_pread = os.pread

            def _chunked_pread(file_fd: int, size: int, offset: int) -> bytes:
                return real_pread(file_fd, min(size, 5), offset)

            with mock.patch("os.pread", side_effect=_chunked_pread):
                self.assertEqual(pread_exact(fd, len(blob), 0), blob)

            with self.assertRaises(EOFError):
                pread_exact(fd, len(blob) + 8, 0)
        finally:
            os.close(fd)

    def test_shard_loader_rejects_symlinks_fifos_and_path_traversal(self) -> None:
        from acestep_lora.shard_loader import LatentShardLoader, ShardLoaderError

        out_dir, _, _, _ = self._compile_sample_dataset(count=2, shard_size=2)
        shard_path = out_dir / "shard-00000.safetensors"

        # 1. Symlink shard rejection (O_NOFOLLOW)
        real_copy = self.root / "real_shard.safetensors"
        real_copy.write_bytes(shard_path.read_bytes())
        shard_path.unlink()
        shard_path.symlink_to(real_copy)
        with self.assertRaises(ShardLoaderError):
            LatentShardLoader(out_dir)

        # 2. FIFO rejection (O_NONBLOCK + S_ISREG, must NOT hang!)
        shard_path.unlink()
        os.mkfifo(str(shard_path))
        with self.assertRaises(ShardLoaderError):
            LatentShardLoader(out_dir)

        # 3. Path traversal rejection in manifest
        shard_path.unlink()
        shard_path.write_bytes(real_copy.read_bytes())
        manifest_path = out_dir / "manifest.json"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        m["shards"][0]["filename"] = "../real_shard.safetensors"
        manifest_path.write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(ShardLoaderError):
            LatentShardLoader(out_dir)

    def test_peft_safetensors_stdlib_metadata_and_inspector(self) -> None:
        from acestep_lora.encode_latents import atomic_write_bytes, serialize_safetensors
        from acestep_lora.trainer import PEFT_KEY_PREFIX, inspect_peft_safetensors

        a_bytes = _pack_f32_2d(4, 8, 0.1)
        b_bytes = _pack_f32_2d(8, 4, 0.0)
        payload = serialize_safetensors(
            {
                f"{PEFT_KEY_PREFIX}blocks.0.self_attn.to_q.lora_A.weight": ("F32", (4, 8), a_bytes),
                f"{PEFT_KEY_PREFIX}blocks.0.self_attn.to_q.lora_B.weight": ("F32", (8, 4), b_bytes),
            },
            metadata={"format": "pt", "peft_type": "LORA", "r": "4", "lora_alpha": "8"},
        )
        peft_path = self.root / "adapter_model.safetensors"
        atomic_write_bytes(peft_path, payload)
        info = inspect_peft_safetensors(peft_path)
        self.assertEqual(info["tensor_count"], 2)
        self.assertEqual(info["metadata"]["peft_type"], "LORA")
        self.assertEqual(info["metadata"]["r"], "4")
        self.assertEqual(info["tensors"][f"{PEFT_KEY_PREFIX}blocks.0.self_attn.to_q.lora_A.weight"]["shape"], [4, 8])


class WanCachedDatasetInputsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model_dir = self.root / "wan_converted"
        (self.model_dir / "tokenizer").mkdir(parents=True)
        (self.model_dir / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (self.model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "t2v",
                    "model_version": "2.1",
                    "dual_model": False,
                    "in_dim": 16,
                    "out_dim": 16,
                    "vae_z_dim": 16,
                }
            ),
            encoding="utf-8",
        )
        for name in ("model.safetensors", "t5_encoder.safetensors", "vae.safetensors"):
            (self.model_dir / name).write_bytes(b"placeholder")

    @unittest.skipUnless(HAS_NUMPY, "Requires numpy for stacked batch verification")
    def test_wan_encoder_cache_loads_t5_and_vae_once_across_dataset_with_stage_eviction(self) -> None:
        import numpy as np
        from t2v.training_inputs import WanEncoderCache, prepare_training_dataset

        events: list[str] = []

        def _load_t5(root, raw_cfg):
            events.append("load_t5")
            return object(), object(), 8

        def _load_vae(root, raw_cfg):
            # T5 must already be evicted before VAE is loaded!
            self.assertFalse(cache.has_t5)
            events.append("load_vae")
            return object()

        def _encode_text(enc, tok, caption, text_len):
            events.append(f"encode_text:{caption}")
            return np.ones((1, text_len, 32), dtype=np.float32)

        def _decode_video(clip_path, raw_cfg):
            return np.zeros((5, 16, 16, 3), dtype=np.uint8)

        def _encode_video(vae, pixels):
            events.append("encode_video")
            return np.ones((1, 16, 1, 2, 2), dtype=np.float32)

        clips = []
        for idx in range(4):
            clip_path = self.root / f"clip_{idx}.mp4"
            clip_path.write_bytes(f"video-{idx}".encode("utf-8"))
            clips.append((clip_path, f"caption {idx}"))

        cache = WanEncoderCache(
            self.model_dir,
            load_t5_fn=_load_t5,
            load_vae_fn=_load_vae,
            encode_text_fn=_encode_text,
            encode_video_fn=_encode_video,
            decode_video_fn=_decode_video,
            require_metal=False,
        )
        batches = prepare_training_dataset(
            self.model_dir,
            clips,
            seed=7,
            sigma=0.5,
            batch_size=2,
            evict_after_encode=True,
            encoder_cache=cache,
        )
        self.assertEqual(cache.t5_load_count, 1)
        self.assertEqual(cache.vae_load_count, 1)
        self.assertFalse(cache.has_t5)
        self.assertFalse(cache.has_vae)
        self.assertEqual(events.count("load_t5"), 1)
        self.assertEqual(events.count("load_vae"), 1)
        self.assertLess(events.index("load_t5"), events.index("load_vae"))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual(batch.clean.shape, (2, 16, 1, 2, 2))
            self.assertEqual(batch.noise.shape, (2, 16, 1, 2, 2))
            self.assertEqual(batch.context.shape, (2, 8, 32))
            self.assertEqual(batch.sigma.shape, (2,))


@unittest.skipUnless(HAS_VIDEO_LAB, "Requires the optional Video Lab runtime")
class TrainerBackendProtocolConformanceTests(unittest.TestCase):
    def test_mlx_dit_trainer_backend_conforms_to_trainer_protocol(self) -> None:
        from video_lab.trainer_protocol import (
            ProbeTrainingRequest,
            TrainerBackend,
            TrainerRegistry,
        )
        from video_lab.trainers.mlx_dit_runtime import (
            ACESTEP_MLX_BACKEND_ID,
            WAN_MLX_BACKEND_ID,
            MlxDitTrainerBackend,
        )

        acestep_backend = MlxDitTrainerBackend(family="acestep")
        wan_backend = MlxDitTrainerBackend(family="wan")
        self.assertIsInstance(acestep_backend, TrainerBackend)
        self.assertIsInstance(wan_backend, TrainerBackend)
        self.assertEqual(acestep_backend.backend_id, ACESTEP_MLX_BACKEND_ID)
        self.assertEqual(wan_backend.backend_id, WAN_MLX_BACKEND_ID)

        registry = TrainerRegistry(reviewer_id="rev-1")
        registry.register(acestep_backend, expected_id=ACESTEP_MLX_BACKEND_ID)
        registry.register(wan_backend, expected_id=WAN_MLX_BACKEND_ID)
        self.assertIs(registry.resolve("rev-1", ACESTEP_MLX_BACKEND_ID), acestep_backend)
        self.assertIs(registry.resolve("rev-1", WAN_MLX_BACKEND_ID), wan_backend)

        with TemporaryDirectory() as tmpdir:
            for backend in (acestep_backend, wan_backend):
                materials = _make_materials(backend.backend_digest)
                report = backend.probe(
                    ProbeTrainingRequest(
                        request_id="req-probe",
                        backend_id=backend.backend_id,
                        expected_backend_digest=backend.backend_digest,
                        materials=materials,
                        scratch_root=Path(tmpdir),
                    )
                )
                self.assertEqual(report.backend_id, backend.backend_id)
                self.assertEqual(report.supported, HAS_MLX_METAL)


def _build_synthetic_wan_model():
    import mlx.core as mx
    import mlx.nn as nn

    @dataclass
    class _TinyWanConfig:
        model_type: str = "t2v"
        model_version: str = "2.1"
        dual_model: bool = False
        in_dim: int = 16
        out_dim: int = 16
        patch_size: tuple[int, int, int] = (1, 2, 2)
        text_len: int = 8
        text_dim: int = 32
        num_train_timesteps: int = 1000
        dim: int = 32

    class _TinySelfAttn(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.q = nn.Linear(dim, dim, bias=False)
            self.k = nn.Linear(dim, dim, bias=False)
            self.v = nn.Linear(dim, dim, bias=False)
            self.o = nn.Linear(dim, dim, bias=False)

        def __call__(self, x):
            B, T, D = x.shape
            h = 4
            hd = D // h
            q = self.q(x).reshape(B, T, h, hd).transpose(0, 2, 1, 3)
            k = self.k(x).reshape(B, T, h, hd).transpose(0, 2, 1, 3)
            v = self.v(x).reshape(B, T, h, hd).transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)
            return self.o(out.transpose(0, 2, 1, 3).reshape(B, T, D))

    class _TinyWanBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.self_attn = _TinySelfAttn(dim)

        def __call__(self, x):
            return x + self.self_attn(x)

    class _TinyWanModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _TinyWanConfig()
            self.in_proj = nn.Linear(self.config.in_dim, self.config.dim)
            self.ctx_proj = nn.Linear(self.config.text_dim, self.config.dim)
            self.blocks = [_TinyWanBlock(self.config.dim)]
            self.out_proj = nn.Linear(self.config.dim, self.config.out_dim)

        def __call__(self, xs, timesteps, contexts, seq_len):
            outs = []
            for idx, (x, ctx) in enumerate(zip(xs, contexts)):
                # x: (C, F, H, W) -> tokens (F*H*W, C)
                c, f, h, w = x.shape
                tokens = x.transpose(1, 2, 3, 0).reshape(1, f * h * w, c)
                ctx_bias = mx.mean(self.ctx_proj(ctx), axis=0, keepdims=True)[None, :, :]
                t_scale = (timesteps[idx].astype(mx.float32) / 1000.0) * 0.1
                hidden = self.in_proj(tokens) + ctx_bias + t_scale
                for block in self.blocks:
                    hidden = block(hidden)
                pred = self.out_proj(hidden).reshape(f, h, w, c).transpose(3, 0, 1, 2)
                outs.append(pred)
            return outs

    mx.random.seed(19)
    model = _TinyWanModel()
    mx.eval(model.parameters())
    return model


@unittest.skipUnless(HAS_MLX_METAL, "Requires MLX with Apple Metal GPU")
class LiveMLXCompiledTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_acestep_compiled_lora_converges_monotonically_freezes_base_and_exports_peft(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from acestep_lora.encode_latents import EncodedTrack, TrackMetadata, compile_latent_shards
        from acestep_lora.shard_loader import LatentShardLoader
        from acestep_lora.trainer import (
            AceStepDiTConfig,
            AceStepMLXTrainingSession,
            PEFT_KEY_PREFIX,
            TrainableLoRALinear,
            build_acestep_dit,
            discover_lora_targets,
            inspect_peft_safetensors,
        )

        # 1. Build real native MLX ACE-Step 1.5 DiT (bf16 base, mx.fast.sdpa, SwiGLU, mx.checkpoint).
        cfg = AceStepDiTConfig(
            in_channels=16,
            hidden_size=64,
            num_heads=4,
            num_layers=2,
            ffn_dim=128,
            context_dim=32,
            use_gradient_checkpointing=True,
        )
        model = build_acestep_dit(cfg, seed=7, base_dtype="bfloat16")
        targets = discover_lora_targets(model)
        self.assertGreaterEqual(len(targets), 14)  # 2 layers * (4 self_attn + 4 cross_attn + 3 ffn) = 22
        self.assertTrue(any(t.endswith(".to_q") for t in targets))
        self.assertTrue(any(t.endswith(".gate_proj") for t in targets))

        session = AceStepMLXTrainingSession(
            model,
            targets=targets,
            rank=8,
            alpha=16,
            learning_rate=1.5e-3,
            weight_decay=0.0,
            max_grad_norm=2.0,
            seed=42,
            compile_step=True,
            cast_base_bf16=True,
        )

        # Verify TrainableLoRALinear is both an nn.Module and TrainableLoRALinear with bf16 base + fp32 LoRA.
        modules = dict(model.named_modules())
        sample_lora = modules[targets[0]]
        self.assertIsInstance(sample_lora, TrainableLoRALinear)
        self.assertIsInstance(sample_lora, nn.Module)
        self.assertEqual(sample_lora.linear.weight.dtype, mx.bfloat16)
        self.assertEqual(sample_lora.lora_a.dtype, mx.float32)
        self.assertEqual(sample_lora.lora_b.dtype, mx.float32)

        # Snapshot EVERY frozen base weight byte-for-byte before training.
        trainable_keys = {k for k, _ in tree_flatten(model.trainable_parameters())}
        frozen_before = {}
        for name, arr in tree_flatten(model.parameters()):
            if name in trainable_keys:
                continue
            mx.eval(arr)
            u8 = arr.reshape(-1).view(mx.uint8)
            mx.eval(u8)
            frozen_before[name] = memoryview(u8).tobytes()

        # 2. Fixed-batch compiled flow-matching convergence (explicit sigma & noise passed in).
        clean = mx.random.normal((2, 12, 16), key=mx.random.key(101))
        context = mx.random.normal((2, 6, 32), key=mx.random.key(102))
        noise = mx.random.normal((2, 12, 16), key=mx.random.key(103))
        sigma = mx.array([0.35, 0.65], dtype=mx.float32)

        losses: list[float] = []
        step_times_ms: list[float] = []
        for _ in range(12):
            metrics = session.train_step(clean, context, noise=noise, sigma=sigma)
            losses.append(metrics["loss"])
            step_times_ms.append(metrics["step_ms"])
            self.assertTrue(metrics["compiled"])
            self.assertGreater(metrics["gradient_norm"], 0.0)
            self.assertLessEqual(metrics["clipped_gradient_norm"], 2.0 + 1e-4)

        # Assert strict monotonic loss decrease across all 12 compiled steps!
        for idx in range(len(losses) - 1):
            self.assertLess(
                losses[idx + 1],
                losses[idx],
                msg=f"Expected monotonic loss decrease at step {idx + 1}: {losses}",
            )
        self.assertLess(losses[-1], losses[0] * 0.5)

        # Assert EVERY frozen base weight is bit-exact identical after training.
        self.assertTrue(session.verify_frozen_base_unchanged())
        for name, arr in tree_flatten(model.parameters()):
            if name in trainable_keys:
                continue
            mx.eval(arr)
            u8 = arr.reshape(-1).view(mx.uint8)
            mx.eval(u8)
            self.assertEqual(
                memoryview(u8).tobytes(),
                frozen_before[name],
                msg=f"Frozen base weight mutated: {name}",
            )

        # 3. Checkpoint / resume round-trip matches exact next step loss.
        ckpt_bytes = session.checkpoint_bytes()
        expected_next = session.train_step(clean, context, noise=noise, sigma=sigma)

        fresh_model = build_acestep_dit(cfg, seed=7, base_dtype="bfloat16")
        restored = AceStepMLXTrainingSession(
            fresh_model,
            targets=targets,
            rank=8,
            alpha=16,
            learning_rate=1.5e-3,
            weight_decay=0.0,
            max_grad_norm=2.0,
            seed=42,
            compile_step=True,
            cast_base_bf16=True,
        )
        restored.restore_checkpoint(ckpt_bytes)
        actual_next = restored.train_step(clean, context, noise=noise, sigma=sigma)
        self.assertAlmostEqual(actual_next["loss"], expected_next["loss"], places=5)

        # 4. Stream real compiled batches from F_NOCACHE LatentShardLoader with dynamic logit-normal sigma.
        tracks = [
            EncodedTrack(
                track_id=f"song-{i}",
                latent=mx.random.normal((12, 16), key=mx.random.key(200 + i)),
                context=mx.random.normal((6, 32), key=mx.random.key(300 + i)),
                metadata=TrackMetadata(
                    track_id=f"song-{i}",
                    caption=f"ambient electronic #{i}",
                    lyrics="[Instrumental]",
                    bpm=120,
                    key="D minor",
                    time_signature=4,
                    duration_seconds=10.0,
                ),
            )
            for i in range(4)
        ]
        shard_dir = self.root / "mlx_shards"
        compile_latent_shards(tracks, shard_dir, shard_size=2, dtype="F32")
        with LatentShardLoader(shard_dir, seed=99, direct_io=True) as loader:
            stream_steps = 0
            for batch in loader.iter_batches_mlx(epoch=0, batch_size=2, shuffle=True):
                res = session.train_step(
                    batch["latents"],
                    batch["context"],
                    mask=batch["latent_mask"],
                )
                self.assertTrue(math.isfinite(res["loss"]))
                self.assertEqual(res["batch_size"], 2)
                stream_steps += 1
            self.assertEqual(stream_steps, 2)

        # 5. PEFT .safetensors export + round-trip via stdlib inspector, mx.load, and safetensors.
        peft_dir = self.root / "peft_out"
        export_info = session.export_peft_safetensors(peft_dir, write_adapter_config=True)
        weights_file = Path(export_info["path"])
        config_file = Path(export_info["adapter_config_path"])
        self.assertTrue(weights_file.is_file())
        self.assertTrue(config_file.is_file())

        inspected = inspect_peft_safetensors(weights_file)
        self.assertEqual(inspected["tensor_count"], len(targets) * 2)
        self.assertEqual(inspected["metadata"]["peft_type"], "LORA")
        self.assertEqual(inspected["metadata"]["r"], "8")
        self.assertEqual(inspected["metadata"]["lora_alpha"], "16")
        self.assertEqual(inspected["metadata"]["base_model_fingerprint"], session.base_identity)

        loaded_mx = mx.load(str(weights_file))
        expected_peft = session.peft_adapter_weights()
        self.assertEqual(set(loaded_mx.keys()), set(expected_peft.keys()))
        for key, ref in expected_peft.items():
            self.assertTrue(key.startswith(PEFT_KEY_PREFIX))
            mx.eval(ref, loaded_mx[key])
            self.assertTrue(mx.array_equal(loaded_mx[key], ref).item())

        if HAS_SAFETENSORS:
            from safetensors import safe_open

            with safe_open(str(weights_file), framework="numpy") as sf:
                meta = sf.metadata()
                self.assertEqual(meta["peft_type"], "LORA")
                self.assertEqual(set(sf.keys()), set(expected_peft.keys()))

    def test_wan_mlx_training_session_multibatch_and_compiled_step(self) -> None:
        import mlx.core as mx
        from t2v.training import WanMLXTrainingSession

        targets = ("blocks.0.self_attn.k", "blocks.0.self_attn.q", "blocks.0.self_attn.v")
        for batch_size in (1, 2, 4):
            model = _build_synthetic_wan_model()
            session = WanMLXTrainingSession(
                model,
                targets=targets,
                rank=4,
                alpha=8,
                learning_rate=5e-3,
                seed=42,
                compile_step=True,
                max_grad_norm=5.0,
            )
            clean = mx.random.normal((batch_size, 16, 1, 4, 4), key=mx.random.key(10 + batch_size))
            noise = mx.random.normal((batch_size, 16, 1, 4, 4), key=mx.random.key(20 + batch_size))
            context = mx.random.normal((batch_size, 4, 32), key=mx.random.key(30 + batch_size))
            sigma = mx.linspace(0.2, 0.8, batch_size) if batch_size > 1 else mx.array([0.5], dtype=mx.float32)

            losses = []
            for _ in range(6):
                metrics = session.train_step(clean, noise, context, sigma)
                self.assertEqual(metrics["batch_size"], batch_size)
                self.assertTrue(metrics["compiled"])
                losses.append(metrics["loss"])

            self.assertLess(losses[-1], losses[0])
            self.assertTrue(session.verify_frozen_base_unchanged())

        # Verify checkpoint/resume across compiled Wan multi-batch session.
        m1 = _build_synthetic_wan_model()
        s1 = WanMLXTrainingSession(
            m1, targets=targets, rank=4, alpha=8, learning_rate=3e-3, seed=42, compile_step=True
        )
        batch = (
            mx.random.normal((2, 16, 1, 4, 4), key=mx.random.key(50)),
            mx.random.normal((2, 16, 1, 4, 4), key=mx.random.key(51)),
            mx.random.normal((2, 4, 32), key=mx.random.key(52)),
            mx.array([0.3, 0.7], dtype=mx.float32),
        )
        s1.train_step(*batch)
        ckpt = s1.checkpoint_bytes()
        expected = s1.train_step(*batch)

        m2 = _build_synthetic_wan_model()
        s2 = WanMLXTrainingSession(
            m2, targets=targets, rank=4, alpha=8, learning_rate=3e-3, seed=42, compile_step=True
        )
        s2.restore_checkpoint(ckpt)
        actual = s2.train_step(*batch)
        self.assertAlmostEqual(actual["loss"], expected["loss"], places=5)

    @unittest.skipUnless(HAS_VIDEO_LAB, "Requires the optional Video Lab runtime")
    def test_mlx_dit_trainer_backend_end_to_end_protocol_validation_both_families(self) -> None:
        import mlx.core as mx
        from acestep_lora.trainer import AceStepDiTConfig, build_acestep_dit, discover_lora_targets
        from video_lab.trainer_protocol import (
            CalibrationRequest,
            CancellationToken,
            LoRAConfiguration,
            OptimizerConfiguration,
            OptimizerParameter,
            TrainingCancelled,
            TrainingRequest,
            validate_cancelled_training_result,
            validate_training_result,
        )
        from video_lab.trainers.mlx_dit_runtime import MlxDitTrainerBackend

        # --- Family 1: ACE-Step 1.5 ---
        ace_cfg = AceStepDiTConfig(
            in_channels=16,
            hidden_size=32,
            num_heads=4,
            num_layers=1,
            ffn_dim=64,
            context_dim=16,
            use_gradient_checkpointing=True,
        )
        ace_probe_model = build_acestep_dit(ace_cfg, seed=5, base_dtype="bfloat16")
        ace_targets = discover_lora_targets(ace_probe_model)
        ace_clean = mx.random.normal((2, 8, 16), key=mx.random.key(71))
        ace_ctx = mx.random.normal((2, 4, 16), key=mx.random.key(72))

        ace_backend = MlxDitTrainerBackend(
            family="acestep",
            model_factory=lambda req: build_acestep_dit(ace_cfg, seed=req.seed, base_dtype="bfloat16"),
            batch_provider=lambda step, req: (ace_clean, ace_ctx),
            compile_step=True,
            batch_size=2,
        )
        ace_materials = _make_materials(ace_backend.backend_digest)
        ace_progress = []
        cal_res = ace_backend.calibrate(
            CalibrationRequest(
                request_id="cal-ace-1",
                run_id="run-ace-1",
                backend_id=ace_backend.backend_id,
                materials=ace_materials,
                scratch_root=self.root / "cal_ace",
                steps=3,
                trainable_targets=ace_targets,
                lora=LoRAConfiguration(rank=4, alpha=8, dropout=0.0),
                seed=7,
                deadline_seconds=120,
            ),
            progress=ace_progress.append,
            cancelled=lambda: False,
        )
        self.assertTrue(cal_res.finite_gradients)
        self.assertTrue(cal_res.frozen_parameters_unchanged)
        self.assertEqual(len(ace_progress), 3)

        ace_req = TrainingRequest(
            request_id="train-ace-1",
            run_id="run-ace-1",
            backend_id=ace_backend.backend_id,
            materials=ace_materials,
            scratch_root=self.root / "train_ace",
            total_steps=4,
            checkpoint_steps=(2, 4),
            trainable_targets=ace_targets,
            lora=LoRAConfiguration(rank=4, alpha=8, dropout=0.0),
            seed=7,
            deadline_seconds=120,
            optimizer=OptimizerConfiguration(
                algorithm="adamw",
                parameters=(OptimizerParameter(name="learning_rate", value=2e-3),),
            ),
        )
        ace_train_progress = []
        ace_result = ace_backend.train(
            ace_req, progress=ace_train_progress.append, cancelled=lambda: False
        )
        validate_training_result(ace_req, ace_result)
        self.assertEqual(len(ace_result.checkpoints), 2)
        self.assertTrue(ace_result.frozen_parameters_unchanged)

        # Cooperative cancellation at checkpoint boundary step=2.
        cancel_tok = CancellationToken()
        cancel_req = ace_req.model_copy(
            update={"request_id": "train-ace-cancel", "scratch_root": self.root / "train_ace_cancel"}
        )

        def _cancel_at_2(item) -> None:
            if item.step >= 2:
                cancel_tok.request()

        with self.assertRaises(TrainingCancelled) as caught:
            ace_backend.train(cancel_req, progress=_cancel_at_2, cancelled=cancel_tok.cancelled)
        self.assertEqual(caught.exception.boundary_step, 2)
        self.assertIsNotNone(caught.exception.result)
        validate_cancelled_training_result(cancel_req, caught.exception.result, 2)

        # --- Family 2: Wan 2.1 ---
        wan_targets = ("blocks.0.self_attn.q", "blocks.0.self_attn.v")
        wan_batch = (
            mx.random.normal((2, 16, 1, 4, 4), key=mx.random.key(81)),
            mx.random.normal((2, 16, 1, 4, 4), key=mx.random.key(82)),
            mx.random.normal((2, 4, 32), key=mx.random.key(83)),
            mx.array([0.4, 0.6], dtype=mx.float32),
        )
        wan_backend = MlxDitTrainerBackend(
            family="wan",
            model_factory=lambda req: _build_synthetic_wan_model(),
            batch_provider=lambda step, req: wan_batch,
            compile_step=True,
            batch_size=2,
        )
        wan_materials = _make_materials(wan_backend.backend_digest)
        wan_req = TrainingRequest(
            request_id="train-wan-1",
            run_id="run-wan-1",
            backend_id=wan_backend.backend_id,
            materials=wan_materials,
            scratch_root=self.root / "train_wan",
            total_steps=4,
            checkpoint_steps=(2, 4),
            trainable_targets=wan_targets,
            lora=LoRAConfiguration(rank=4, alpha=8, dropout=0.0),
            seed=11,
            deadline_seconds=120,
            optimizer=OptimizerConfiguration(
                algorithm="adamw",
                parameters=(OptimizerParameter(name="learning_rate", value=2e-3),),
            ),
        )
        wan_result = wan_backend.train(
            wan_req, progress=lambda item: None, cancelled=lambda: False
        )
        validate_training_result(wan_req, wan_result)
        self.assertEqual(len(wan_result.checkpoints), 2)
        self.assertTrue(wan_result.frozen_parameters_unchanged)

    def test_acestep_peft_config_uses_valid_null_task_type_and_xl_sft_targets(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        from acestep_lora import (
            AceStepMLXTrainingSession,
            checkpoint_module,
            discover_lora_targets,
        )

        class _XLStyleAttention(nn.Module):
            def __init__(self, dim: int = 16) -> None:
                super().__init__()
                self.q_proj = nn.Linear(dim, dim, bias=False)
                self.k_proj = nn.Linear(dim, dim, bias=False)
                self.v_proj = nn.Linear(dim, dim, bias=False)
                self.o_proj = nn.Linear(dim, dim, bias=False)
                self.gate_proj = nn.Linear(dim, dim, bias=False)
                self.up_proj = nn.Linear(dim, dim, bias=False)
                self.down_proj = nn.Linear(dim, dim, bias=False)

            def _impl(self, x: Any, sigma: Any, context: Any) -> Any:
                h = self.o_proj(self.q_proj(x) + self.k_proj(context) + self.v_proj(context))
                return self.down_proj(nn.silu(self.gate_proj(h)) * self.up_proj(h)) + sigma[:, None, None] * 0.0

            def __call__(self, x: Any, sigma: Any, context: Any) -> Any:
                return checkpoint_module(self, self._impl, x, sigma, context)

        model = _XLStyleAttention(dim=16)
        targets = discover_lora_targets(model)
        self.assertEqual(
            targets,
            ("down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"),
        )
        session = AceStepMLXTrainingSession(
            model,
            targets=targets,
            rank=4,
            alpha=8,
            require_nonzero_grad=True,
            compile_step=True,
        )
        # Valid PEFT adapter_config.json uses task_type=None (peft rejects 'AUDIO_GENERATION').
        self.assertIsNone(session.peft_config()["task_type"])
        clean = mx.random.normal((1, 8, 16), key=mx.random.key(101))
        context = mx.random.normal((1, 8, 16), key=mx.random.key(102))
        metrics = session.train_step(clean, context)
        self.assertGreater(metrics["gradient_norm"], 0.0)

    def test_require_nonzero_grad_fails_closed_on_closure_captured_mx_checkpoint(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        from acestep_lora import AceStepMLXTrainingSession

        class _BrokenClosureCheckpointedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = nn.Linear(8, 8, bias=False)

            def __call__(self, x: Any, sigma: Any, context: Any) -> Any:
                # Deliberately reproduces MLX closure-capture bug (params not threaded).
                return mx.checkpoint(lambda h: self.q_proj(h))(x) + sigma[:, None, None] * 0.0 + context * 0.0

        session = AceStepMLXTrainingSession(
            _BrokenClosureCheckpointedModel(),
            targets=("q_proj",),
            rank=2,
            alpha=4,
            require_nonzero_grad=True,
            compile_step=False,
        )
        clean = mx.random.normal((1, 4, 8), key=mx.random.key(201))
        context = mx.random.normal((1, 4, 8), key=mx.random.key(202))
        with self.assertRaisesRegex(ValueError, "Zero LoRA gradient norm"):
            session.train_step(clean, context)
        with self.assertRaisesRegex(ValueError, "Cannot export PEFT adapter after a failed optimizer update"):
            session.peft_safetensors_bytes()


if __name__ == "__main__":
    unittest.main()
