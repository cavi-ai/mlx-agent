"""Offline inputs for native MLX training on converted single-branch Wan.

Callers own compute admission and immutable source snapshots. These helpers
return tensors and content identities; they never download or publish files.
Supports caching T5 and VAE encoders once across multi-clip dataset encoding
with explicit stage-wise eviction to reclaim Unified RAM.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

MAX_SOURCE_BYTES = 24 * 1024 * 1024 * 1024
MAX_VIDEO_BYTES = 512 * 1024 * 1024
MAX_DECODED_PIXELS = 32 * 1024 * 1024


def _clear_mlx_cache_if_loaded() -> None:
    gc.collect()
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None:
        clear_fn = getattr(mlx_core, "clear_cache", None)
        if clear_fn is None:
            metal = getattr(mlx_core, "metal", None)
            clear_fn = getattr(metal, "clear_cache", None) if metal is not None else None
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass


def _digest_regular(path, limit):
    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("Training sources must be bounded regular files.")
        digest = hashlib.sha256()
        while chunk := os.read(descriptor, 8 * 1024 * 1024):
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise ValueError("Training source changed while reading.")
        return "sha256:" + digest.hexdigest()
    finally:
        os.close(descriptor)


def training_sources(path):
    """Validate the supported converted layout and hash every consumed source."""
    root = Path(path).expanduser()
    try:
        if root.is_symlink() or not root.is_dir():
            raise ValueError("A local converted model directory is required.")
        identities = {}
        for name in ("config.json", "model.safetensors", "t5_encoder.safetensors", "vae.safetensors"):
            identities[name] = _digest_regular(root / name, 65536 if name == "config.json" else MAX_SOURCE_BYTES)
        config = json.loads((root / "config.json").read_text())
        if (
            not isinstance(config, dict)
            or config.get("model_type") != "t2v"
            or config.get("model_version") != "2.1"
            or config.get("dual_model", False) is not False
            or config.get("in_dim", 16) != 16
            or config.get("out_dim", 16) != 16
            or config.get("vae_z_dim", 16) != 16
        ):
            raise ValueError("Only converted single-branch Wan 2.1 T2V is supported.")
        tokenizer = root / "tokenizer"
        if tokenizer.is_symlink() or not tokenizer.is_dir():
            raise ValueError("A converted local tokenizer is required.")
        files = []
        for directory, subdirs, names in os.walk(tokenizer, followlinks=False):
            for name in subdirs:
                if (Path(directory) / name).is_symlink():
                    raise ValueError("Tokenizer links are not supported.")
            for name in names:
                files.append(Path(directory) / name)
                if len(files) > 64:
                    raise ValueError("Tokenizer exceeds the supported file count.")
        if not files:
            raise ValueError("A converted local tokenizer is required.")
        for file in sorted(files):
            identities[file.relative_to(root).as_posix()] = _digest_regular(file, 64 * 1024 * 1024)
        if _digest_regular(root / "config.json", 65536) != identities["config.json"]:
            raise ValueError("Converted configuration changed while reading.")
        return config, identities
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Converted training sources are incomplete or unreadable.") from error


def _unchanged(root, identities):
    if training_sources(root)[1] != identities:
        raise ValueError("Converted training sources changed during loading.")


def _config(raw):
    from mlx_video.models.wan.config import WanModelConfig
    return WanModelConfig.from_dict(raw)


def load_training_session(
    path,
    *,
    targets,
    rank,
    alpha,
    learning_rate,
    seed=42,
    compile_step=True,
    max_grad_norm=None,
):
    """Strictly load the converted backbone before freezing it for LoRA."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_video.models.wan.model import WanModel
    from .training import WanMLXTrainingSession

    root = Path(path).expanduser()
    raw, identities = training_sources(root)
    model = WanModel(_config(raw))
    quantization = raw.get("quantization")
    if quantization:
        from mlx_video.convert_wan import _quantize_predicate
        nn.quantize(model, group_size=quantization["group_size"], bits=quantization["bits"],
                    class_predicate=lambda name, layer: _quantize_predicate(name, layer))
    weights = mx.load(root / "model.safetensors")
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    del weights
    _unchanged(root, identities)
    return WanMLXTrainingSession(
        model,
        targets=targets,
        rank=rank,
        alpha=alpha,
        learning_rate=learning_rate,
        seed=seed,
        compile_step=compile_step,
        max_grad_norm=max_grad_norm,
    )


def validate_video_shape(shape, config):
    """Reject incompatible media without inventing crop, resize or trim rules."""
    stride = config.get("vae_stride", [4, 8, 8])
    patch = config.get("patch_size", [1, 2, 2])
    if (
        len(shape) != 4 or any(type(value) is not int for value in shape)
        or not 5 <= shape[0] <= 241 or shape[3] != 3
        or any(not 16 <= value <= 1024 for value in shape[1:3])
        or len(stride) != 3 or len(patch) != 3
        or any(type(value) is not int or value <= 0 for value in (*stride, *patch))
        or (shape[0] - 1) % stride[0]
        or ((shape[0] - 1) // stride[0] + 1) % patch[0]
        or any(shape[index + 1] % (stride[index + 1] * patch[index + 1]) for index in range(2))
        or math.prod(shape[:3]) > MAX_DECODED_PIXELS
    ):
        raise ValueError("Training video dimensions or frame count are unsupported.")


def _decode_video(path, config):
    import cv2
    import numpy as np

    reader = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not reader.isOpened():
            raise ValueError("Training video could not be opened.")
        metadata = tuple(reader.get(key) for key in (
            cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_WIDTH
        ))
        if any(not math.isfinite(value) or value != int(value) for value in metadata):
            raise ValueError("Training video has invalid dimensions or frame count.")
        expected_frames, height, width = map(int, metadata)
        validate_video_shape((expected_frames, height, width, 3), config)
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            height, width, channels = frame.shape
            # Reject oversized decoding before retaining another frame.
            if channels != 3 or not 16 <= height <= 1024 or not 16 <= width <= 1024:
                raise ValueError("Training video dimensions are unsupported.")
            if len(frames) >= 241 or (len(frames) + 1) * height * width > MAX_DECODED_PIXELS:
                raise ValueError("Training video exceeds the decoded size limit.")
            if frames and frame.shape != frames[0].shape:
                raise ValueError("Training video dimensions changed.")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(frames) != expected_frames:
            raise ValueError("Training video could not be decoded completely.")
        shape = (len(frames), *frames[0].shape) if frames else (0, 0, 0, 3)
        validate_video_shape(shape, config)
        return np.stack(frames)
    finally:
        reader.release()


def _validate_caption_seed_sigma(caption, seed, sigma):
    if (
        type(caption) is not str or not caption.strip() or len(caption) > 2000
        or any(ord(value) < 32 and value not in "\n\t" for value in caption)
        or type(seed) is not int or not 0 <= seed < 2**32
        or type(sigma) not in (int, float) or not math.isfinite(sigma) or not 0 <= sigma <= 1
    ):
        raise ValueError("Invalid training caption, seed or sigma.")


@dataclass(frozen=True)
class PreparedTrainingBatch:
    clean: object
    noise: object
    context: object
    sigma: object
    source_identities: dict
    clip_digest: str
    caption_digest: str

    def tensors(self):
        return self.clean, self.noise, self.context, self.sigma


class WanEncoderCache:
    """Caches T5 text encoder + tokenizer and WanVAE once across dataset encoding.

    Supports stage-wise eviction (evict_t5 -> encode videos -> evict_vae) so large
    encoders are never reloaded per clip and never stay resident during DiT training.
    """

    def __init__(
        self,
        path,
        *,
        load_t5_fn: Optional[Callable[[Path, dict], Tuple[Any, Any, int]]] = None,
        load_vae_fn: Optional[Callable[[Path, dict], Any]] = None,
        encode_text_fn: Optional[Callable[[Any, Any, str, int], Any]] = None,
        encode_video_fn: Optional[Callable[[Any, Any], Any]] = None,
        decode_video_fn: Optional[Callable[[Path, dict], Any]] = None,
        require_metal: bool = True,
    ) -> None:
        self.root = Path(path).expanduser()
        self.raw_config, self.identities = training_sources(self.root)
        self._load_t5_fn = load_t5_fn
        self._load_vae_fn = load_vae_fn
        self._encode_text_fn = encode_text_fn
        self._encode_video_fn = encode_video_fn
        self._decode_video_fn = decode_video_fn
        self._require_metal = bool(require_metal)

        self._t5_encoder: Any = None
        self._tokenizer: Any = None
        self._text_len: Optional[int] = None
        self._vae: Any = None

        self.t5_load_count: int = 0
        self.vae_load_count: int = 0
        self.t5_evict_count: int = 0
        self.vae_evict_count: int = 0

    @property
    def has_t5(self) -> bool:
        return self._t5_encoder is not None

    @property
    def has_vae(self) -> bool:
        return self._vae is not None

    def _ensure_t5(self) -> Tuple[Any, Any, int]:
        if self._t5_encoder is not None:
            return self._t5_encoder, self._tokenizer, int(self._text_len or 0)
        if self._load_t5_fn is not None:
            encoder, tokenizer, text_len = self._load_t5_fn(self.root, self.raw_config)
            self._t5_encoder = encoder
            self._tokenizer = tokenizer
            self._text_len = int(text_len)
            self.t5_load_count += 1
            return encoder, tokenizer, self._text_len

        import mlx.core as mx
        from mlx_video.models.wan.text_encoder import T5Encoder
        from transformers import AutoTokenizer

        if self._require_metal and (not mx.metal.is_available() or mx.default_device() != mx.gpu):
            raise ValueError("Wan MLX training requires the Metal GPU.")
        config = _config(self.raw_config)
        encoder = T5Encoder(
            vocab_size=config.t5_vocab_size,
            dim=config.t5_dim,
            dim_attn=config.t5_dim_attn,
            dim_ffn=config.t5_dim_ffn,
            num_heads=config.t5_num_heads,
            num_layers=config.t5_num_layers,
            num_buckets=config.t5_num_buckets,
            shared_pos=False,
        )
        weights = mx.load(self.root / "t5_encoder.safetensors")
        encoder.load_weights(list(weights.items()), strict=True)
        mx.eval(encoder.parameters())
        del weights
        tokenizer = AutoTokenizer.from_pretrained(
            self.root / "tokenizer", local_files_only=True, trust_remote_code=False
        )
        self._t5_encoder = encoder
        self._tokenizer = tokenizer
        self._text_len = int(config.text_len)
        self.t5_load_count += 1
        return self._t5_encoder, self._tokenizer, self._text_len

    def _ensure_vae(self) -> Any:
        if self._vae is not None:
            return self._vae
        if self._load_vae_fn is not None:
            self._vae = self._load_vae_fn(self.root, self.raw_config)
            self.vae_load_count += 1
            return self._vae

        import mlx.core as mx
        from mlx_video.models.wan.vae import WanVAE

        if self._require_metal and (not mx.metal.is_available() or mx.default_device() != mx.gpu):
            raise ValueError("Wan MLX training requires the Metal GPU.")
        vae = WanVAE(z_dim=16, encoder=True)
        weights = mx.load(self.root / "vae.safetensors")
        # Converted VAE files contain learned tensors; normalization is model-defined.
        for name in ("mean", "std", "inv_std"):
            weights.setdefault(name, getattr(vae, name))
        vae.load_weights(list(weights.items()), strict=True)
        mx.eval(vae.parameters())
        del weights
        self._vae = vae
        self.vae_load_count += 1
        return self._vae

    def encode_caption(self, caption: str) -> Any:
        """Encode one caption using the cached T5 encoder (loads once)."""
        encoder, tokenizer, text_len = self._ensure_t5()
        if self._encode_text_fn is not None:
            return self._encode_text_fn(encoder, tokenizer, caption, text_len)

        import mlx.core as mx
        import numpy as np
        from mlx_video.models.wan.loading import encode_text

        context = encode_text(encoder, tokenizer, caption, text_len)
        mx.eval(context)
        return mx.array(np.asarray(context.astype(mx.float32)))[None, :, :]

    def encode_video(self, pixels: Any) -> Any:
        """Encode one decoded video tensor using the cached WanVAE (loads once)."""
        vae = self._ensure_vae()
        if self._encode_video_fn is not None:
            return self._encode_video_fn(vae, pixels)

        import mlx.core as mx
        import numpy as np

        video = mx.array(pixels.astype(np.float32) / 127.5 - 1).transpose(3, 0, 1, 2)[None, :, :, :, :]
        clean = vae.encode(video)
        mx.eval(clean)
        clean = mx.array(np.asarray(clean))
        del video
        return clean

    def decode_video(self, clip: Path) -> Any:
        if self._decode_video_fn is not None:
            return self._decode_video_fn(clip, self.raw_config)
        return _decode_video(clip, self.raw_config)

    def evict_t5(self) -> None:
        if self._t5_encoder is not None or self._tokenizer is not None:
            self._t5_encoder = None
            self._tokenizer = None
            self.t5_evict_count += 1
            _clear_mlx_cache_if_loaded()

    def evict_vae(self) -> None:
        if self._vae is not None:
            self._vae = None
            self.vae_evict_count += 1
            _clear_mlx_cache_if_loaded()

    def close(self) -> None:
        self.evict_t5()
        self.evict_vae()

    def __enter__(self) -> "WanEncoderCache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _concat_batch_tensors(items: Sequence[Any]) -> Any:
    if len(items) == 1:
        return items[0]
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None and isinstance(items[0], getattr(mlx_core, "array", ())):
        return mlx_core.concatenate(list(items), axis=0)
    numpy_mod = sys.modules.get("numpy")
    if numpy_mod is not None and isinstance(items[0], getattr(numpy_mod, "ndarray", ())):
        return numpy_mod.concatenate(list(items), axis=0)
    return list(items)


def _sample_noise_and_sigma(clean: Any, seed: int, sigma: float, batch_size: int) -> Tuple[Any, Any]:
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None and isinstance(clean, getattr(mlx_core, "array", ())):
        mx = mlx_core
        noise = mx.random.normal(clean.shape, key=mx.random.key(seed))
        flow_sigma = mx.full((batch_size,), float(sigma), dtype=mx.float32)
        mx.eval(clean, noise, flow_sigma)
        return noise, flow_sigma
    numpy_mod = sys.modules.get("numpy")
    if numpy_mod is not None and isinstance(clean, getattr(numpy_mod, "ndarray", ())):
        rng = numpy_mod.random.default_rng(seed)
        noise = rng.standard_normal(size=clean.shape).astype(numpy_mod.float32)
        flow_sigma = numpy_mod.full((batch_size,), float(sigma), dtype=numpy_mod.float32)
        return noise, flow_sigma
    return clean, [float(sigma)] * batch_size


def _assert_finite_tensor(value: Any) -> None:
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None and isinstance(value, getattr(mlx_core, "array", ())):
        if not mlx_core.all(mlx_core.isfinite(value)).item():
            raise ValueError("Converted encoders produced non-finite training tensors.")
        return
    numpy_mod = sys.modules.get("numpy")
    if numpy_mod is not None and isinstance(value, getattr(numpy_mod, "ndarray", ())):
        if not bool(numpy_mod.all(numpy_mod.isfinite(value))):
            raise ValueError("Converted encoders produced non-finite training tensors.")


def prepare_training_dataset(
    path,
    items: Sequence[Tuple[Any, str]],
    *,
    seed: int = 42,
    sigma: float = 0.5,
    batch_size: int = 1,
    evict_after_encode: bool = True,
    encoder_cache: Optional[WanEncoderCache] = None,
) -> List[PreparedTrainingBatch]:
    """Encode a dataset of (clip, caption) pairs loading T5 ONCE then VAE ONCE.

    Evicts T5 before loading VAE so both multi-GB encoders are never resident
    simultaneously, then packs encoded samples into batches of size batch_size.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if not items:
        raise ValueError("Dataset items must be non-empty.")

    validated: List[Tuple[Path, str, str]] = []
    for clip_raw, caption in items:
        _validate_caption_seed_sigma(caption, seed, sigma)
        clip_path = Path(clip_raw).expanduser()
        clip_digest = _digest_regular(clip_path, MAX_VIDEO_BYTES)
        validated.append((clip_path, caption, clip_digest))

    owns_cache = encoder_cache is None
    cache = encoder_cache if encoder_cache is not None else WanEncoderCache(path)
    try:
        # Stage 1: Load T5 ONCE and encode all captions, then evict T5.
        contexts = [cache.encode_caption(caption) for _, caption, _ in validated]
        if evict_after_encode:
            cache.evict_t5()

        # Stage 2: Load VAE ONCE and encode all clips, then evict VAE.
        cleans = []
        for clip_path, _, _ in validated:
            pixels = cache.decode_video(clip_path)
            cleans.append(cache.encode_video(pixels))
            del pixels
        if evict_after_encode:
            cache.evict_vae()

        _unchanged(cache.root, cache.identities)
        for clip_path, _, expected_digest in validated:
            if _digest_regular(clip_path, MAX_VIDEO_BYTES) != expected_digest:
                raise ValueError("Training media changed during encoding.")

        batches: List[PreparedTrainingBatch] = []
        for batch_idx, start in enumerate(range(0, len(validated), batch_size)):
            end = start + batch_size
            chunk_clean = _concat_batch_tensors(cleans[start:end])
            chunk_context = _concat_batch_tensors(contexts[start:end])
            cur_bsz = end - start if end <= len(validated) else len(validated) - start
            noise, flow_sigma = _sample_noise_and_sigma(
                chunk_clean, (seed + batch_idx) & 0xFFFFFFFF, sigma, cur_bsz
            )
            for tensor in (chunk_clean, noise, chunk_context):
                _assert_finite_tensor(tensor)

            chunk_meta = validated[start:end]
            if len(chunk_meta) == 1:
                clip_digest = chunk_meta[0][2]
                caption_digest = "sha256:" + hashlib.sha256(chunk_meta[0][1].encode()).hexdigest()
            else:
                clip_digest = "sha256:" + hashlib.sha256(
                    "|".join(item[2] for item in chunk_meta).encode()
                ).hexdigest()
                caption_digest = "sha256:" + hashlib.sha256(
                    "|".join(item[1] for item in chunk_meta).encode()
                ).hexdigest()
            batches.append(
                PreparedTrainingBatch(
                    clean=chunk_clean,
                    noise=noise,
                    context=chunk_context,
                    sigma=flow_sigma,
                    source_identities=cache.identities,
                    clip_digest=clip_digest,
                    caption_digest=caption_digest,
                )
            )
        return batches
    finally:
        if owns_cache or evict_after_encode:
            cache.close()


def prepare_training_batch(path, clip, caption, *, seed=42, sigma=0.5, encoder_cache=None):
    """Encode one complete clip and its caption using local converted weights."""
    _validate_caption_seed_sigma(caption, seed, sigma)
    root, clip_path = Path(path).expanduser(), Path(clip).expanduser()
    if encoder_cache is not None:
        return prepare_training_dataset(
            root,
            [(clip_path, caption)],
            seed=seed,
            sigma=sigma,
            batch_size=1,
            evict_after_encode=False,
            encoder_cache=encoder_cache,
        )[0]

    raw, identities = training_sources(root)
    clip_digest = _digest_regular(clip_path, MAX_VIDEO_BYTES)
    pixels = _decode_video(clip_path, raw)

    import mlx.core as mx
    import numpy as np
    from mlx_video.models.wan.loading import encode_text
    from mlx_video.models.wan.text_encoder import T5Encoder
    from mlx_video.models.wan.vae import WanVAE
    from transformers import AutoTokenizer

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Wan MLX training requires the Metal GPU.")
    config = _config(raw)
    encoder = T5Encoder(vocab_size=config.t5_vocab_size, dim=config.t5_dim,
                        dim_attn=config.t5_dim_attn, dim_ffn=config.t5_dim_ffn,
                        num_heads=config.t5_num_heads, num_layers=config.t5_num_layers,
                        num_buckets=config.t5_num_buckets, shared_pos=False)
    weights = mx.load(root / "t5_encoder.safetensors")
    encoder.load_weights(list(weights.items()), strict=True)
    mx.eval(encoder.parameters())
    del weights
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True,
                                               trust_remote_code=False)
    context = encode_text(encoder, tokenizer, caption, config.text_len)
    mx.eval(context)
    context = mx.array(np.asarray(context.astype(mx.float32)))[None, :, :]
    del encoder, tokenizer
    gc.collect()
    mx.clear_cache()

    vae = WanVAE(z_dim=16, encoder=True)
    weights = mx.load(root / "vae.safetensors")
    # Converted VAE files contain learned tensors; normalization is model-defined.
    for name in ("mean", "std", "inv_std"):
        weights.setdefault(name, getattr(vae, name))
    vae.load_weights(list(weights.items()), strict=True)
    mx.eval(vae.parameters())
    del weights
    video = mx.array(pixels.astype(np.float32) / 127.5 - 1).transpose(3, 0, 1, 2)[None, :, :, :, :]
    clean = vae.encode(video)
    mx.eval(clean)
    clean = mx.array(np.asarray(clean))
    del vae, video, pixels
    gc.collect()
    mx.clear_cache()
    noise = mx.random.normal(clean.shape, key=mx.random.key(seed))
    flow_sigma = mx.array([sigma], dtype=mx.float32)
    mx.eval(clean, noise, context, flow_sigma)
    if any(not mx.all(mx.isfinite(value)).item() for value in (clean, noise, context)):
        raise ValueError("Converted encoders produced non-finite training tensors.")
    _unchanged(root, identities)
    if _digest_regular(clip_path, MAX_VIDEO_BYTES) != clip_digest:
        raise ValueError("Training media changed during encoding.")
    return PreparedTrainingBatch(clean, noise, context, flow_sigma, identities, clip_digest,
                                  "sha256:" + hashlib.sha256(caption.encode()).hexdigest())
