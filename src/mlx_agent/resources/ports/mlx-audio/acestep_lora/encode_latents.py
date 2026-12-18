"""Offline 1-pass latent shard compiler and manifest writer for ACE-Step 1.5 LoRA.

Strictly stdlib-importable at top level (no top-level mlx or numpy imports).
Writes sharded .safetensors files and a manifest.json with musical metadata
(bpm, key, time_signature, caption, lyrics) using atomic POSIX writes, then
evicts encoder references to reclaim Unified RAM before DiT training begins.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import stat
import struct
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

__all__ = [
    "DEFAULT_LATENT_CHANNELS",
    "DEFAULT_SAMPLE_RATE",
    "DTYPE_BYTE_WIDTHS",
    "MANIFEST_SCHEMA",
    "SHARD_FORMAT",
    "VAE_HOP_FRAMES",
    "EncodedTrack",
    "TrackMetadata",
    "atomic_write_bytes",
    "compile_latent_shards",
    "evict_encoders",
    "load_manifest",
    "parse_safetensors_bytes",
    "serialize_safetensors",
]

MANIFEST_SCHEMA: str = "acestep-latent-manifest/1"
SHARD_FORMAT: str = "safetensors"
DEFAULT_LATENT_CHANNELS: int = 64
DEFAULT_SAMPLE_RATE: int = 48000
VAE_HOP_FRAMES: int = 1920  # 25 Hz ACE-Step audio VAE latents at 48 kHz

DTYPE_BYTE_WIDTHS: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
}

_NP_TO_ST_DTYPE: Dict[str, str] = {
    "bool": "BOOL",
    "uint8": "U8",
    "int8": "I8",
    "uint16": "U16",
    "int16": "I16",
    "float16": "F16",
    "uint32": "U32",
    "int32": "I32",
    "float32": "F32",
    "uint64": "U64",
    "int64": "I64",
}


def _sha256_prefixed(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _validate_text_field(name: str, value: Any, *, allow_empty: bool = True, max_len: int = 16384) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must be non-empty")
    if len(value) > max_len:
        raise ValueError(f"{name} exceeds maximum length ({max_len})")
    return value


@dataclass(frozen=True)
class TrackMetadata:
    """Musical metadata recorded for one ACE-Step 1.5 training track."""

    track_id: str
    caption: str
    lyrics: str = "[Instrumental]"
    bpm: Optional[int] = None
    key: str = ""
    time_signature: Optional[Union[int, str]] = None
    duration_seconds: Optional[float] = None
    audio_path: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "TrackMetadata":
        _validate_text_field("track_id", self.track_id, allow_empty=False, max_len=256)
        if "/" in self.track_id or "\\" in self.track_id or ".." in self.track_id:
            raise ValueError(f"track_id contains forbidden path characters: {self.track_id!r}")
        _validate_text_field("caption", self.caption, allow_empty=False, max_len=8192)
        _validate_text_field("lyrics", self.lyrics, allow_empty=True, max_len=32768)
        _validate_text_field("key", self.key, allow_empty=True, max_len=64)
        if self.bpm is not None:
            if type(self.bpm) is not int or not 1 <= self.bpm <= 400:
                raise ValueError(f"bpm must be an int in [1, 400], got {self.bpm!r}")
        if self.time_signature is not None:
            if isinstance(self.time_signature, bool):
                raise ValueError("time_signature cannot be bool")
            if isinstance(self.time_signature, int):
                if not 1 <= self.time_signature <= 32:
                    raise ValueError(f"time_signature int out of range: {self.time_signature!r}")
            elif isinstance(self.time_signature, str):
                _validate_text_field("time_signature", self.time_signature, allow_empty=False, max_len=16)
            else:
                raise ValueError(f"time_signature must be int or str, got {type(self.time_signature).__name__}")
        if self.duration_seconds is not None:
            if isinstance(self.duration_seconds, bool) or not isinstance(self.duration_seconds, (int, float)):
                raise ValueError("duration_seconds must be a finite positive number")
            if not math.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
                raise ValueError(f"duration_seconds must be positive finite, got {self.duration_seconds!r}")
        return self

    def to_manifest_dict(self) -> Dict[str, Any]:
        self.validate()
        result: Dict[str, Any] = {
            "bpm": self.bpm,
            "key": self.key,
            "time_signature": self.time_signature,
            "caption": self.caption,
            "lyrics": self.lyrics,
            "duration_seconds": float(self.duration_seconds) if self.duration_seconds is not None else None,
        }
        if self.audio_path is not None:
            result["audio_path"] = self.audio_path
        if self.extra:
            result["extra"] = dict(self.extra)
        return result


@dataclass(frozen=True)
class EncodedTrack:
    """One offline-encoded audio latent + text/lyrics conditioning tensor pair."""

    track_id: str
    latent: Any
    context: Any
    metadata: TrackMetadata
    latent_dtype: Optional[str] = None
    latent_shape: Optional[Tuple[int, ...]] = None
    context_dtype: Optional[str] = None
    context_shape: Optional[Tuple[int, ...]] = None
    audio_digest: Optional[str] = None


def _mlx_dtype_name(dtype_obj: Any) -> str:
    text = str(dtype_obj).lower()
    if "bfloat16" in text:
        return "BF16"
    if "float16" in text:
        return "F16"
    if "float32" in text:
        return "F32"
    if "uint8" in text:
        return "U8"
    if "int8" in text:
        return "I8"
    if "uint16" in text:
        return "U16"
    if "int16" in text:
        return "I16"
    if "uint32" in text:
        return "U32"
    if "int32" in text:
        return "I32"
    if "uint64" in text:
        return "U64"
    if "int64" in text:
        return "I64"
    if "bool" in text:
        return "BOOL"
    raise ValueError(f"Unsupported MLX dtype for safetensors encoding: {dtype_obj!r}")


def _coerce_tensor_raw(
    tensor: Any,
    *,
    dtype_hint: Optional[str] = None,
    shape_hint: Optional[Tuple[int, ...]] = None,
) -> Tuple[str, Tuple[int, ...], bytes]:
    """Convert raw bytes, MLX arrays, numpy arrays, or nested float lists to (dtype, shape, bytes)."""
    if isinstance(tensor, (bytes, bytearray, memoryview)):
        raw = bytes(tensor)
        if dtype_hint is None or shape_hint is None:
            raise ValueError("Raw byte tensors require explicit dtype_hint and shape_hint")
        dtype = dtype_hint.upper()
        if dtype not in DTYPE_BYTE_WIDTHS:
            raise ValueError(f"Unsupported safetensors dtype: {dtype!r}")
        shape = tuple(int(dim) for dim in shape_hint)
        if not shape or any(dim <= 0 for dim in shape):
            raise ValueError(f"Tensor shape must have positive dimensions, got {shape!r}")
        expected = math.prod(shape) * DTYPE_BYTE_WIDTHS[dtype]
        if len(raw) != expected:
            raise ValueError(
                f"Raw tensor byte size mismatch for {dtype}{shape}: expected {expected}, got {len(raw)}"
            )
        return dtype, shape, raw

    # Detect MLX arrays lazily without importing mlx if not already in use.
    mlx_core = sys.modules.get("mlx.core")
    if mlx_core is not None and isinstance(tensor, getattr(mlx_core, "array", ())):
        mx = mlx_core
        arr = tensor
        if dtype_hint is not None:
            target_map = {
                "F32": mx.float32,
                "F16": mx.float16,
                "BF16": mx.bfloat16,
                "U8": mx.uint8,
                "I8": mx.int8,
                "I32": mx.int32,
                "U32": mx.uint32,
            }
            target_mx = target_map.get(dtype_hint.upper())
            if target_mx is None:
                raise ValueError(f"Unsupported target dtype for MLX array: {dtype_hint!r}")
            if arr.dtype != target_mx:
                arr = arr.astype(target_mx)
        mx.eval(arr)
        dtype = _mlx_dtype_name(arr.dtype)
        shape = tuple(int(dim) for dim in arr.shape)
        raw_u8 = arr.reshape(-1).view(mx.uint8)
        mx.eval(raw_u8)
        raw = memoryview(raw_u8).tobytes()
        return dtype, shape, raw

    # Detect numpy arrays lazily without forcing numpy import.
    numpy_mod = sys.modules.get("numpy")
    if numpy_mod is not None and isinstance(tensor, getattr(numpy_mod, "ndarray", ())):
        np = numpy_mod
        arr = np.ascontiguousarray(tensor)
        if dtype_hint is not None:
            hint = dtype_hint.upper()
            if hint == "F32":
                arr = np.ascontiguousarray(arr, dtype=np.float32)
            elif hint == "F16":
                arr = np.ascontiguousarray(arr, dtype=np.float16)
            elif hint == "U8":
                arr = np.ascontiguousarray(arr, dtype=np.uint8)
            elif hint == "I32":
                arr = np.ascontiguousarray(arr, dtype=np.int32)
            elif hint == "BF16":
                f32 = np.ascontiguousarray(arr, dtype=np.float32)
                u32 = f32.view(np.uint32)
                bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(
                    np.uint16
                )
                return "BF16", tuple(int(d) for d in f32.shape), bf16.tobytes()
            else:
                raise ValueError(f"Unsupported numpy target dtype: {dtype_hint!r}")
        dtype_name = _NP_TO_ST_DTYPE.get(arr.dtype.name)
        if dtype_name is None:
            raise ValueError(f"Unsupported numpy dtype: {arr.dtype.name!r}")
        shape = tuple(int(dim) for dim in arr.shape)
        return dtype_name, shape, arr.tobytes()

    # Pure-stdlib nested Python sequence of floats -> F32 (or BF16).
    if isinstance(tensor, (list, tuple)):
        shape, flat = _flatten_nested_floats(tensor)
        hint = (dtype_hint or "F32").upper()
        f32_bytes = struct.pack(f"<{len(flat)}f", *flat)
        if hint == "F32":
            return "F32", shape, f32_bytes
        if hint == "BF16":
            u32_vals = struct.unpack(f"<{len(flat)}I", f32_bytes)
            bf16_vals = [((v + 0x7FFF + ((v >> 16) & 1)) >> 16) & 0xFFFF for v in u32_vals]
            return "BF16", shape, struct.pack(f"<{len(bf16_vals)}H", *bf16_vals)
        raise ValueError(f"Unsupported list coercion dtype: {hint!r}")

    raise TypeError(f"Unsupported tensor type for shard serialization: {type(tensor).__name__}")


def _flatten_nested_floats(seq: Any) -> Tuple[Tuple[int, ...], List[float]]:
    if not isinstance(seq, (list, tuple)) or len(seq) == 0:
        raise ValueError("Tensor sequences must be non-empty")
    first = seq[0]
    if isinstance(first, (list, tuple)):
        sub_shape: Optional[Tuple[int, ...]] = None
        out: List[float] = []
        for item in seq:
            s, vals = _flatten_nested_floats(item)
            if sub_shape is None:
                sub_shape = s
            elif s != sub_shape:
                raise ValueError("Ragged nested sequence cannot form a tensor")
            out.extend(vals)
        assert sub_shape is not None
        return (len(seq),) + sub_shape, out
    vals = []
    for item in seq:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Expected numeric value in tensor sequence, got {type(item).__name__}")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError("Non-finite float in tensor sequence")
        vals.append(f)
    return (len(vals),), vals


def serialize_safetensors(
    tensors: Mapping[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Mapping[str, str]] = None,
) -> bytes:
    """Serialize tensors into canonical SafeTensors binary format using pure stdlib."""
    if not tensors:
        raise ValueError("Cannot serialize empty safetensors payload")
    header: Dict[str, Any] = {}
    if metadata is not None:
        clean_meta: Dict[str, str] = {}
        for k, v in sorted(metadata.items()):
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("SafeTensors __metadata__ keys and values must be strings")
            clean_meta[k] = v
        if clean_meta:
            header["__metadata__"] = clean_meta

    chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError(f"Invalid tensor name: {name!r}")
        dtype, shape, raw = tensors[name]
        dtype_u = dtype.upper()
        if dtype_u not in DTYPE_BYTE_WIDTHS:
            raise ValueError(f"Unsupported safetensors dtype {dtype_u!r} for {name!r}")
        if not isinstance(shape, tuple) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for {name!r}")
        expected_bytes = math.prod(shape) * DTYPE_BYTE_WIDTHS[dtype_u]
        if len(raw) != expected_bytes:
            raise ValueError(
                f"Tensor {name!r} byte length mismatch: expected {expected_bytes}, got {len(raw)}"
            )
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_u,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    return len(header_bytes).to_bytes(8, "little") + header_bytes + b"".join(chunks)


def parse_safetensors_bytes(data: bytes) -> Tuple[Dict[str, Tuple[str, Tuple[int, ...], bytes]], Dict[str, str]]:
    """Pure-stdlib SafeTensors parser returning (tensors, metadata)."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 9:
        raise ValueError("Invalid safetensors buffer: too short")
    header_len = int.from_bytes(data[:8], "little")
    if header_len <= 0 or 8 + header_len > len(data):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("SafeTensors header must be a JSON object")
    payload = memoryview(data)[8 + header_len :]
    payload_len = len(payload)
    metadata: Dict[str, str] = {}
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in entry.items()
            ):
                raise ValueError("Invalid __metadata__ in safetensors header")
            metadata = dict(entry)
            continue
        if not isinstance(entry, dict) or set(entry.keys()) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"Malformed tensor entry for {name!r}")
        dtype = entry["dtype"]
        shape = tuple(entry["shape"])
        offsets = entry["data_offsets"]
        if dtype not in DTYPE_BYTE_WIDTHS:
            raise ValueError(f"Unsupported dtype {dtype!r} for {name!r}")
        if any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(o) is not int for o in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_len
        ):
            raise ValueError(f"Invalid data_offsets for {name!r}")
        expected = math.prod(shape) * DTYPE_BYTE_WIDTHS[dtype]
        if offsets[1] - offsets[0] != expected:
            raise ValueError(f"Byte length mismatch for {name!r}")
        tensors[name] = (dtype, shape, bytes(payload[offsets[0] : offsets[1]]))
    return tensors, metadata


def atomic_write_bytes(target_path: Union[str, Path], data: bytes, *, mode: int = 0o644) -> str:
    """Atomically write bytes to target_path via temp file + fsync + os.replace; returns sha256 digest."""
    target = Path(target_path)
    parent = target.parent
    if parent.is_symlink():
        raise ValueError(f"Refusing to write into symlinked directory: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink target: {target}")

    tmp_fd = -1
    tmp_path: Optional[Path] = None
    try:
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(parent))
        tmp_path = Path(tmp_name)
        os.chmod(tmp_fd, mode)
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.write(tmp_fd, view[written:])
            if n <= 0:
                raise OSError("Short write while atomically writing file")
            written += n
        os.fsync(tmp_fd)
        os.close(tmp_fd)
        tmp_fd = -1
        os.replace(tmp_path, target)
        tmp_path = None
        try:
            dir_fd = os.open(str(parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_fd >= 0:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return _sha256_prefixed(data)


def evict_encoders(*objects: Any) -> None:
    """Run GC and clear MLX Metal buffer cache (only if mlx.core is already imported)."""
    del objects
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


def compile_latent_shards(
    records: Iterable[Union[EncodedTrack, TrackMetadata, Mapping[str, Any]]],
    output_dir: Union[str, Path],
    *,
    encoder_fn: Optional[Callable[[Any], EncodedTrack]] = None,
    shard_size: int = 64,
    dtype: Optional[str] = "F32",
    evict_encoder: bool = True,
    encoder_refs: Optional[Sequence[Any]] = None,
    on_evict: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """1-pass offline dataset latent compiler writing sharded .safetensors + manifest.json.

    Parameters
    ----------
    records:
        Iterable of EncodedTrack instances, or raw TrackMetadata / dicts when
        encoder_fn is supplied.
    output_dir:
        Destination directory where shard-XXXXX.safetensors and
        manifest.json are written atomically.
    encoder_fn:
        Optional callable converting each raw record into an EncodedTrack.
    shard_size:
        Maximum number of tracks stored per safetensors shard (must be >= 1).
    dtype:
        Optional target safetensors dtype ("F32", "BF16", "F16", or None to preserve).
    evict_encoder:
        When True, releases encoder references and calls evict_encoders()
        after the 1-pass encoding completes.
    """
    if type(shard_size) is not int or shard_size < 1:
        raise ValueError(f"shard_size must be a positive int, got {shard_size!r}")
    out_root = Path(output_dir)
    if out_root.is_symlink():
        raise ValueError(f"Refusing symlinked output_dir: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    shards_meta: List[Dict[str, Any]] = []
    samples_meta: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    pending_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
    pending_samples: List[Dict[str, Any]] = []
    shard_index = 0

    def _flush_shard() -> None:
        nonlocal shard_index, pending_tensors, pending_samples
        if not pending_samples:
            return
        shard_name = f"shard-{shard_index:05d}.safetensors"
        shard_path = out_root / shard_name
        shard_header_meta = {
            "schema": MANIFEST_SCHEMA,
            "shard_index": str(shard_index),
            "sample_count": str(len(pending_samples)),
            "sample_ids": json.dumps([item["sample_id"] for item in pending_samples]),
        }
        payload = serialize_safetensors(pending_tensors, metadata=shard_header_meta)
        digest = atomic_write_bytes(shard_path, payload)
        shards_meta.append(
            {
                "filename": shard_name,
                "sha256": digest,
                "size_bytes": len(payload),
                "sample_count": len(pending_samples),
                "tensor_count": len(pending_tensors),
            }
        )
        for sample in pending_samples:
            sample["shard_file"] = shard_name
            samples_meta.append(sample)
        shard_index += 1
        pending_tensors = {}
        pending_samples = []

    try:
        for raw_record in records:
            if isinstance(raw_record, EncodedTrack):
                encoded = raw_record
            else:
                if encoder_fn is None:
                    raise TypeError(
                        "encoder_fn is required when records are not already EncodedTrack instances"
                    )
                encoded = encoder_fn(raw_record)
                if not isinstance(encoded, EncodedTrack):
                    raise TypeError(
                        f"encoder_fn must return EncodedTrack, got {type(encoded).__name__}"
                    )

            meta = encoded.metadata.validate()
            sample_id = encoded.track_id
            if sample_id != meta.track_id:
                raise ValueError(
                    f"EncodedTrack.track_id ({sample_id!r}) != metadata.track_id ({meta.track_id!r})"
                )
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate track_id in dataset: {sample_id!r}")
            seen_ids.add(sample_id)

            lat_dtype, lat_shape, lat_raw = _coerce_tensor_raw(
                encoded.latent,
                dtype_hint=encoded.latent_dtype or dtype,
                shape_hint=encoded.latent_shape,
            )
            ctx_dtype, ctx_shape, ctx_raw = _coerce_tensor_raw(
                encoded.context,
                dtype_hint=encoded.context_dtype or dtype,
                shape_hint=encoded.context_shape,
            )
            if len(lat_shape) != 2:
                raise ValueError(
                    f"Expected 2D audio latent (T, C) for {sample_id!r}, got shape {lat_shape!r}"
                )
            if len(ctx_shape) != 2:
                raise ValueError(
                    f"Expected 2D context embedding (S, D) for {sample_id!r}, got shape {ctx_shape!r}"
                )

            latent_key = f"sample.{sample_id}.latent"
            context_key = f"sample.{sample_id}.context"
            pending_tensors[latent_key] = (lat_dtype, lat_shape, lat_raw)
            pending_tensors[context_key] = (ctx_dtype, ctx_shape, ctx_raw)

            sample_entry: Dict[str, Any] = {
                "sample_id": sample_id,
                "latent_key": latent_key,
                "context_key": context_key,
                "latent_shape": list(lat_shape),
                "latent_dtype": lat_dtype,
                "context_shape": list(ctx_shape),
                "context_dtype": ctx_dtype,
                **meta.to_manifest_dict(),
            }
            if encoded.audio_digest is not None:
                sample_entry["audio_digest"] = encoded.audio_digest
            pending_samples.append(sample_entry)

            if len(pending_samples) >= shard_size:
                _flush_shard()

        _flush_shard()
        if not samples_meta:
            raise ValueError("Cannot compile latent shards from an empty dataset")

        manifest: Dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "format": SHARD_FORMAT,
            "created_at_unix": int(time.time()),
            "sample_count": len(samples_meta),
            "shard_count": len(shards_meta),
            "shards": shards_meta,
            "samples": samples_meta,
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        manifest_digest = atomic_write_bytes(out_root / "manifest.json", manifest_bytes)
        manifest["manifest_sha256"] = manifest_digest
        return manifest
    finally:
        if evict_encoder:
            encoder_fn = None
            if encoder_refs is not None:
                for ref in encoder_refs:
                    close_fn = getattr(ref, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
            if on_evict is not None:
                on_evict()
            evict_encoders()


def load_manifest(manifest_or_dir: Union[str, Path]) -> Dict[str, Any]:
    """Safely load and validate a compiled latent shard manifest.json (rejects symlinks)."""
    path = Path(manifest_or_dir)
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked manifest path: {path}")
    if path.is_dir():
        path = path / "manifest.json"
        if path.is_symlink():
            raise ValueError(f"Refusing symlinked manifest file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Manifest is not a regular file: {path}")
        if st.st_size <= 0 or st.st_size > 128 * 1024 * 1024:
            raise ValueError(f"Manifest size out of bounds: {st.st_size}")
        chunks: List[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)

    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(
            f"Unsupported or invalid manifest schema: {data.get('schema') if isinstance(data, dict) else type(data).__name__}"
        )
    shards = data.get("shards")
    samples = data.get("samples")
    if not isinstance(shards, list) or not shards or not isinstance(samples, list) or not samples:
        raise ValueError("Manifest must contain non-empty shards and samples lists")
    return data
