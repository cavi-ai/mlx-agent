"""F_NOCACHE pread_exact multi-epoch batched latent shard loader for ACE-Step 1.5.

Strictly stdlib-importable at top level (no top-level mlx or numpy imports).
Mirrors ssd_moe_streamer.py's POSIX safety invariants:
  - O_RDONLY | O_NONBLOCK | O_NOFOLLOW open flags
  - os.fstat S_ISREG regular-file verification (rejects symlinks, FIFOs, dirs, devices)
  - Darwin F_NOCACHE (fcntl=48) to bypass Unified-RAM page cache bloat during training
  - pread_exact partial-read reassembly + strict EOF / over-read rejection
  - Deterministic per-epoch shuffling and idempotent FD cleanup
"""

from __future__ import annotations

import json
import math
import os
import posixpath
import random
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None

from .encode_latents import DTYPE_BYTE_WIDTHS, MANIFEST_SCHEMA, load_manifest

__all__ = [
    "F_NOCACHE",
    "MAX_HEADER_BYTES",
    "LatentShardLoader",
    "ShardLoaderError",
    "ShardSample",
    "ShardTensorSlice",
    "parse_safetensors_header",
    "pread_exact",
]

MAX_HEADER_BYTES: int = 64 * 1024 * 1024

# macOS F_NOCACHE fcntl constant (48 on Darwin) to prevent Unified-RAM page cache bloat.
F_NOCACHE: Optional[int] = (
    getattr(_fcntl, "F_NOCACHE", 48 if sys.platform == "darwin" else None)
    if _fcntl is not None
    else None
)


class ShardLoaderError(RuntimeError):
    """Raised on shard integrity, security, lifecycle, or I/O errors."""


@dataclass(frozen=True)
class ShardTensorSlice:
    """Exact byte location of one tensor inside a .safetensors shard."""

    name: str
    dtype: str
    shape: Tuple[int, ...]
    file_offset: int
    nbytes: int


@dataclass(frozen=True)
class ShardSample:
    """Stdlib-only raw byte payload and metadata for one training sample."""

    sample_id: str
    latent_bytes: bytes
    latent_dtype: str
    latent_shape: Tuple[int, ...]
    context_bytes: bytes
    context_dtype: str
    context_shape: Tuple[int, ...]
    metadata: Dict[str, Any]


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exactly nbytes from fd at offset via POSIX os.pread.

    Reassembles partial reads and raises EOFError on premature EOF.
    """
    if not _is_strict_int(nbytes) or nbytes < 0:
        raise ValueError(f"nbytes must be a non-negative int, got {nbytes!r}")
    if not _is_strict_int(offset) or offset < 0:
        raise ValueError(f"offset must be a non-negative int, got {offset!r}")
    if nbytes == 0:
        return b""

    buf = os.pread(fd, nbytes, offset)
    got = len(buf)
    if got == nbytes:
        return buf
    if got == 0:
        raise EOFError(
            f"Unexpected EOF during os.pread: wanted {nbytes} bytes at offset {offset}, got 0"
        )
    if got > nbytes:
        raise ShardLoaderError(
            f"os.pread over-read: wanted {nbytes} bytes at offset {offset}, got {got}"
        )

    chunks: List[bytes] = [buf]
    remaining = nbytes - got
    cur_off = offset + got
    while remaining > 0:
        part = os.pread(fd, remaining, cur_off)
        part_len = len(part)
        if part_len == 0:
            raise EOFError(
                f"Unexpected EOF during os.pread: wanted {nbytes} bytes at offset {offset}, "
                f"got {nbytes - remaining}"
            )
        if part_len > remaining:
            raise ShardLoaderError(
                f"os.pread over-read: wanted {remaining} remaining bytes at offset {cur_off}, "
                f"got {part_len}"
            )
        chunks.append(part)
        remaining -= part_len
        cur_off += part_len
    return b"".join(chunks)


def parse_safetensors_header(
    fd: int, file_size: int
) -> Tuple[int, Dict[str, ShardTensorSlice], Dict[str, str]]:
    """Parse a .safetensors header via pread_exact and return (data_base, slices, metadata)."""
    if file_size < 9:
        raise ShardLoaderError(f"SafeTensors shard too small: {file_size} bytes")
    raw_len = pread_exact(fd, 8, 0)
    header_len = int.from_bytes(raw_len, "little")
    if header_len <= 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > file_size:
        raise ShardLoaderError(f"Invalid SafeTensors header size: {header_len} (file_size={file_size})")

    raw_header = pread_exact(fd, header_len, 8)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ShardLoaderError("Corrupt SafeTensors JSON header") from exc
    if not isinstance(header, dict):
        raise ShardLoaderError("SafeTensors header must be a JSON object")

    data_base = 8 + header_len
    payload_size = file_size - data_base
    metadata: Dict[str, str] = {}
    slices: Dict[str, ShardTensorSlice] = {}

    for name, entry in header.items():
        if name == "__metadata__":
            if isinstance(entry, dict):
                metadata = {str(k): str(v) for k, v in entry.items()}
            continue
        if not isinstance(entry, dict) or set(entry.keys()) != {"dtype", "shape", "data_offsets"}:
            raise ShardLoaderError(f"Malformed tensor header entry: {name!r}")
        dtype = entry["dtype"]
        shape = tuple(entry["shape"])
        offsets = entry["data_offsets"]
        if dtype not in DTYPE_BYTE_WIDTHS:
            raise ShardLoaderError(f"Unsupported tensor dtype {dtype!r} for {name!r}")
        if any(not _is_strict_int(d) or d < 0 for d in shape):
            raise ShardLoaderError(f"Invalid shape {shape!r} for {name!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not _is_strict_int(o) for o in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_size
        ):
            raise ShardLoaderError(f"Out-of-bounds data_offsets {offsets!r} for {name!r}")
        nbytes = offsets[1] - offsets[0]
        expected = math.prod(shape) * DTYPE_BYTE_WIDTHS[dtype]
        if nbytes != expected:
            raise ShardLoaderError(
                f"Tensor byte size mismatch for {name!r}: expected {expected}, got {nbytes}"
            )
        slices[name] = ShardTensorSlice(
            name=name,
            dtype=dtype,
            shape=shape,
            file_offset=data_base + offsets[0],
            nbytes=nbytes,
        )

    return data_base, slices, metadata


def _safe_shard_filename(filename: Any) -> str:
    if not isinstance(filename, str) or not filename:
        raise ShardLoaderError(f"Invalid shard filename: {filename!r}")
    normalized = posixpath.normpath(filename)
    if (
        normalized != filename
        or filename.startswith("/")
        or "/" in filename
        or "\\" in filename
        or filename in {".", ".."}
    ):
        raise ShardLoaderError(f"Unsafe shard filename escapes shard root: {filename!r}")
    return filename


def _import_mlx() -> Any:
    try:
        import mlx.core as mx
    except ImportError as exc:  # pragma: no cover - stdlib-only envs
        raise ShardLoaderError("mlx.core is required for MLX batch materialization") from exc
    return mx


def _mlx_dtype_map(mx: Any) -> Dict[str, Any]:
    return {
        "BOOL": mx.bool_,
        "U8": mx.uint8,
        "I8": mx.int8,
        "U16": mx.uint16,
        "I16": mx.int16,
        "U32": mx.uint32,
        "I32": mx.int32,
        "U64": mx.uint64,
        "I64": mx.int64,
        "F16": mx.float16,
        "BF16": mx.bfloat16,
        "F32": mx.float32,
    }


class LatentShardLoader:
    """F_NOCACHE pread_exact multi-epoch batched latent shard streamer."""

    def __init__(
        self,
        manifest_or_dir: Union[str, Path],
        *,
        seed: int = 42,
        direct_io: bool = True,
    ) -> None:
        if not _is_strict_int(seed) or not 0 <= seed < 2**32:
            raise ValueError(f"seed must be an int in [0, 2**32), got {seed!r}")

        root_path = Path(manifest_or_dir)
        if root_path.is_symlink():
            raise ShardLoaderError(f"Refusing symlinked shard root or manifest: {root_path}")
        if root_path.is_dir():
            self.shard_dir = root_path
            manifest_path = root_path / "manifest.json"
        else:
            self.shard_dir = root_path.parent
            manifest_path = root_path

        manifest = load_manifest(manifest_path)
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise ShardLoaderError(f"Unexpected manifest schema: {manifest.get('schema')!r}")

        self.manifest: Dict[str, Any] = manifest
        self.seed: int = seed
        self.direct_io: bool = bool(direct_io)
        self._fds: Dict[str, int] = {}
        self._shard_stats: Dict[str, Tuple[int, int, int, int]] = {}
        self._slices: Dict[str, Dict[str, ShardTensorSlice]] = {}
        self._nocache_shards: set[str] = set()
        self._close_lock = threading.Lock()
        self._closed: bool = False

        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            for shard_info in manifest["shards"]:
                shard_name = _safe_shard_filename(shard_info.get("filename"))
                if shard_name in self._fds:
                    raise ShardLoaderError(f"Duplicate shard entry in manifest: {shard_name!r}")
                shard_path = self.shard_dir / shard_name
                try:
                    fd = os.open(str(shard_path), open_flags)
                except OSError as exc:
                    raise ShardLoaderError(
                        f"Failed to open shard safely ({shard_name!r}): {exc}"
                    ) from exc
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise ShardLoaderError(
                            f"Shard path is not a regular file: {shard_path!r}"
                        )
                    expected_size = shard_info.get("size_bytes")
                    if expected_size is not None and st.st_size != expected_size:
                        raise ShardLoaderError(
                            f"Shard size mismatch for {shard_name!r}: expected {expected_size}, got {st.st_size}"
                        )
                    if self.direct_io and _fcntl is not None and F_NOCACHE is not None:
                        try:
                            _fcntl.fcntl(fd, F_NOCACHE, 1)
                            self._nocache_shards.add(shard_name)
                        except OSError:
                            pass
                    _, slices, _ = parse_safetensors_header(fd, st.st_size)
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
                self._fds[shard_name] = fd
                self._shard_stats[shard_name] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
                self._slices[shard_name] = slices

            self._samples: List[Dict[str, Any]] = []
            for sample in manifest["samples"]:
                shard_name = _safe_shard_filename(sample.get("shard_file"))
                if shard_name not in self._fds:
                    raise ShardLoaderError(
                        f"Sample {sample.get('sample_id')!r} references unknown shard {shard_name!r}"
                    )
                lat_key = sample.get("latent_key")
                ctx_key = sample.get("context_key")
                shard_slices = self._slices[shard_name]
                if lat_key not in shard_slices or ctx_key not in shard_slices:
                    raise ShardLoaderError(
                        f"Sample {sample.get('sample_id')!r} missing required tensors in {shard_name!r}"
                    )
                self._samples.append(sample)
        except BaseException:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def open_fd_count(self) -> int:
        return len(self._fds)

    @property
    def nocache_applied_count(self) -> int:
        return len(self._nocache_shards)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ShardLoaderError("LatentShardLoader is closed")

    def close(self) -> None:
        """Idempotently close all open shard file descriptors."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            fds = list(self._fds.values())
            self._fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "LatentShardLoader":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def epoch_order(self, epoch: int, *, shuffle: bool = True) -> List[int]:
        """Return deterministic sample index order for a given epoch."""
        if not _is_strict_int(epoch) or epoch < 0:
            raise ValueError(f"epoch must be a non-negative int, got {epoch!r}")
        order = list(range(len(self._samples)))
        if shuffle:
            rng = random.Random((self.seed + epoch * 0x9E3779B9) & 0xFFFFFFFF)
            rng.shuffle(order)
        return order

    def _verify_shard_identity(self, shard_name: str, fd: int) -> None:
        st = os.fstat(fd)
        ident = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if ident != self._shard_stats[shard_name]:
            raise ShardLoaderError(f"Shard {shard_name!r} changed on disk while streaming")

    def read_sample_raw(self, index: int) -> ShardSample:
        """Read one sample's latent and context bytes via pread_exact."""
        self._ensure_open()
        if not _is_strict_int(index) or not 0 <= index < len(self._samples):
            raise IndexError(f"Sample index out of range: {index!r}")
        sample = self._samples[index]
        shard_name = sample["shard_file"]
        fd = self._fds[shard_name]
        self._verify_shard_identity(shard_name, fd)
        lat_slice = self._slices[shard_name][sample["latent_key"]]
        ctx_slice = self._slices[shard_name][sample["context_key"]]
        lat_bytes = pread_exact(fd, lat_slice.nbytes, lat_slice.file_offset)
        ctx_bytes = pread_exact(fd, ctx_slice.nbytes, ctx_slice.file_offset)
        meta = {
            "bpm": sample.get("bpm"),
            "key": sample.get("key", ""),
            "time_signature": sample.get("time_signature"),
            "caption": sample.get("caption", ""),
            "lyrics": sample.get("lyrics", ""),
            "duration_seconds": sample.get("duration_seconds"),
        }
        return ShardSample(
            sample_id=sample["sample_id"],
            latent_bytes=lat_bytes,
            latent_dtype=lat_slice.dtype,
            latent_shape=lat_slice.shape,
            context_bytes=ctx_bytes,
            context_dtype=ctx_slice.dtype,
            context_shape=ctx_slice.shape,
            metadata=meta,
        )

    def iter_epoch_raw(
        self,
        epoch: int = 0,
        *,
        batch_size: int = 1,
        drop_last: bool = False,
        shuffle: bool = True,
    ) -> Iterator[List[ShardSample]]:
        """Yield batches of raw ShardSample objects for one epoch."""
        self._ensure_open()
        if not _is_strict_int(batch_size) or batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        order = self.epoch_order(epoch, shuffle=shuffle)
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            if drop_last and len(batch_indices) < batch_size:
                break
            yield [self.read_sample_raw(idx) for idx in batch_indices]

    def iter_epochs_raw(
        self,
        epochs: int,
        *,
        batch_size: int = 1,
        drop_last: bool = False,
        shuffle: bool = True,
        start_epoch: int = 0,
    ) -> Iterator[Tuple[int, List[ShardSample]]]:
        """Stream multiple epochs of raw ShardSample batches."""
        if not _is_strict_int(epochs) or epochs < 1:
            raise ValueError(f"epochs must be a positive int, got {epochs!r}")
        for ep in range(start_epoch, start_epoch + epochs):
            for batch in self.iter_epoch_raw(
                ep, batch_size=batch_size, drop_last=drop_last, shuffle=shuffle
            ):
                yield ep, batch

    def iter_batches_mlx(
        self,
        epoch: int = 0,
        *,
        batch_size: int = 1,
        drop_last: bool = False,
        shuffle: bool = True,
        pad_to_max: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        """Materialize batched MLX tensors directly from F_NOCACHE pread_exact slices."""
        mx = _import_mlx()
        dtype_map = _mlx_dtype_map(mx)

        def _bytes_to_mx(raw: bytes, dtype_name: str, shape: Tuple[int, ...]) -> Any:
            mx_dtype = dtype_map.get(dtype_name)
            if mx_dtype is None:
                raise ShardLoaderError(f"Unsupported MLX dtype: {dtype_name!r}")
            return mx.array(memoryview(raw), dtype=mx.uint8).view(mx_dtype).reshape(shape)

        def _stack_2d(items: List[Any]) -> Tuple[Any, Any]:
            if len(items) == 1:
                arr = items[0][None, :, :]
                mask = mx.ones((1, arr.shape[1]), dtype=mx.float32)
                return arr, mask
            channels = {int(x.shape[1]) for x in items}
            if len(channels) != 1:
                raise ShardLoaderError(f"Incompatible channel dimensions in batch: {channels}")
            max_len = max(int(x.shape[0]) for x in items)
            if not pad_to_max and any(int(x.shape[0]) != max_len for x in items):
                raise ShardLoaderError("Variable sequence lengths in batch with pad_to_max=False")
            padded = []
            masks = []
            c_dim = next(iter(channels))
            for x in items:
                seq_len = int(x.shape[0])
                if seq_len < max_len:
                    pad = mx.zeros((max_len - seq_len, c_dim), dtype=x.dtype)
                    padded.append(mx.concatenate([x, pad], axis=0))
                    m = mx.concatenate(
                        [mx.ones((seq_len,), dtype=mx.float32), mx.zeros((max_len - seq_len,), dtype=mx.float32)],
                        axis=0,
                    )
                else:
                    padded.append(x)
                    m = mx.ones((seq_len,), dtype=mx.float32)
                masks.append(m)
            return mx.stack(padded, axis=0), mx.stack(masks, axis=0)

        for raw_batch in self.iter_epoch_raw(
            epoch, batch_size=batch_size, drop_last=drop_last, shuffle=shuffle
        ):
            lat_list = [
                _bytes_to_mx(s.latent_bytes, s.latent_dtype, s.latent_shape) for s in raw_batch
            ]
            ctx_list = [
                _bytes_to_mx(s.context_bytes, s.context_dtype, s.context_shape) for s in raw_batch
            ]
            latents, latent_mask = _stack_2d(lat_list)
            context, context_mask = _stack_2d(ctx_list)
            yield {
                "latents": latents,
                "context": context,
                "latent_mask": latent_mask,
                "context_mask": context_mask,
                "sample_ids": [s.sample_id for s in raw_batch],
                "metadata": [s.metadata for s in raw_batch],
                "epoch": epoch,
            }
