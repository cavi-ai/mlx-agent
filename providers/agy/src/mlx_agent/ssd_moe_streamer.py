"""Scan-resistant 2Q Unified-RAM expert cache, QD=4 F_NOCACHE prefetcher, and lazy MLX SwitchGLU streamer.

Importing this module uses strictly Python standard library dependencies so
mlx-agent core remains dependency-free. mlx.core is imported lazily only inside
MLX tensor materialization and quantized execution helpers.
"""

from __future__ import annotations

import math
import os
import stat
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None

from .ssd_moe_index import (
    ExpertSlice,
    ProjectionSlices,
    SafeTensorsExpertIndex,
    TensorSlice,
)

__all__ = [
    "DEFAULT_IO_WORKERS",
    "DEFAULT_PROBATION_RATIO",
    "F_NOCACHE",
    "ExpertStreamer",
    "LoadedExpert",
    "LoadedProjection",
    "RawLoadedExpert",
    "RawLoadedProjection",
    "SsdMoeStreamerError",
    "StreamedSwitchGLU",
    "StreamerStats",
    "TwoQueueExpertCache",
    "forward_swiglu_layer",
    "load_expert_tensors",
    "pread_exact",
    "read_tensor_slice_to_mlx",
    "run_expert_swiglu",
]

DEFAULT_IO_WORKERS: int = 4
DEFAULT_PROBATION_RATIO: float = 0.25

# macOS F_NOCACHE fcntl constant (48 on Darwin) to bypass Unified-RAM page cache bloat.
F_NOCACHE: Optional[int] = (
    getattr(_fcntl, "F_NOCACHE", 48 if sys.platform == "darwin" else None)
    if _fcntl is not None
    else None
)

ExpertKey = Tuple[int, int]
CacheKey = Union[ExpertKey, Tuple[int, int, bool]]
Quantization = Tuple[int, int, str]


class SsdMoeStreamerError(RuntimeError):
    """Raised on streamer lifecycle, I/O bounds, or MLX materialization errors."""


def _import_mlx() -> Any:
    """Lazily import mlx.core only when MLX tensor execution is requested."""
    try:
        import mlx.core as mx
    except ImportError as exc:  # pragma: no cover - exercised in stdlib-only envs
        raise SsdMoeStreamerError(
            "mlx.core is required for MLX expert materialization and execution"
        ) from exc
    return mx


def _mlx_dtype_map(mx: Any) -> Dict[str, Any]:
    """Map SafeTensors dtype strings to MLX dtypes."""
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


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    """Read exactly nbytes from fd at offset via POSIX os.pread.

    Loops across POSIX partial reads and rejects short reads / unexpected EOF
    by raising EOFError. Never returns truncated buffers.
    """
    if not _is_strict_int(nbytes) or nbytes < 0:
        raise ValueError(f"nbytes must be a non-negative integer, got {nbytes!r}")
    if not _is_strict_int(offset) or offset < 0:
        raise ValueError(f"offset must be a non-negative integer, got {offset!r}")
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
        raise SsdMoeStreamerError(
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
            raise SsdMoeStreamerError(
                f"os.pread over-read: wanted {remaining} remaining bytes at offset {cur_off}, "
                f"got {part_len}"
            )
        chunks.append(part)
        remaining -= part_len
        cur_off += part_len
    return b"".join(chunks)


def _bytes_to_mlx_tensor(raw: bytes, tslice: TensorSlice) -> Any:
    """Convert raw safetensors bytes to an MLX array on the calling thread."""
    mx = _import_mlx()
    dtype_map = _mlx_dtype_map(mx)
    mx_dtype = dtype_map.get(tslice.dtype)
    if mx_dtype is None:
        raise ValueError(
            f"Unsupported safetensors dtype for MLX loading: {tslice.dtype!r}"
        )
    arr_u8 = mx.array(memoryview(raw), dtype=mx.uint8)
    return arr_u8.view(mx_dtype).reshape(tslice.shape)


def read_tensor_slice_to_mlx(fd: int, tslice: TensorSlice) -> Any:
    """Read a single TensorSlice via os.pread and convert directly to mx.array."""
    raw = pread_exact(fd, tslice.nbytes, tslice.file_offset)
    return _bytes_to_mlx_tensor(raw, tslice)


@dataclass(frozen=True)
class RawLoadedProjection:
    """Stdlib-only raw byte buffers for one expert projection."""

    weight: bytes
    scales: Optional[bytes] = None
    biases: Optional[bytes] = None
    nbytes: int = 0


@dataclass(frozen=True)
class RawLoadedExpert:
    """Stdlib-only raw byte buffers for one (layer_idx, expert_id)."""

    layer_idx: int
    expert_id: int
    projections: Dict[str, RawLoadedProjection]
    nbytes: int

    @property
    def gate_proj(self) -> Optional[RawLoadedProjection]:
        return self.projections.get("gate_proj")

    @property
    def up_proj(self) -> Optional[RawLoadedProjection]:
        return self.projections.get("up_proj")

    @property
    def down_proj(self) -> Optional[RawLoadedProjection]:
        return self.projections.get("down_proj")


@dataclass(frozen=True)
class LoadedProjection:
    """In-RAM MLX tensors for one expert projection (e.g. gate_proj)."""

    weight: Any
    scales: Optional[Any] = None
    biases: Optional[Any] = None
    nbytes: int = 0


@dataclass(frozen=True)
class LoadedExpert:
    """In-RAM MLX tensors for one (layer_idx, expert_id)."""

    layer_idx: int
    expert_id: int
    gate_proj: LoadedProjection
    up_proj: LoadedProjection
    down_proj: LoadedProjection
    nbytes: int


@dataclass
class StreamerStats:
    """Runtime telemetry for ExpertStreamer."""

    cache_hits: int = 0
    cache_misses: int = 0
    cache_promotions: int = 0
    cache_evictions: int = 0
    # Logical bytes for complete expert reads, independent of OS caching.
    bytes_read_ssd: int = 0
    demand_read_bytes: int = 0
    prefetch_read_bytes: int = 0
    prefetch_useful_bytes: int = 0
    prefetch_discarded_bytes: int = 0
    prefetch_cancelled: int = 0
    fetch_ms: float = 0.0
    bytes_served_ram: int = 0
    prefetch_submitted: int = 0
    prefetch_ready_on_use: int = 0
    prefetch_waited_on_use: int = 0
    io_wait_ms: float = 0.0
    compute_ms: float = 0.0
    tokens_processed: int = 0
    expert_evals: int = 0
    unique_expert_loads: int = 0

    @property
    def total_lookups(self) -> int:
        return self.cache_hits + self.cache_misses

    @property
    def hit_rate(self) -> float:
        total = self.total_lookups
        return (self.cache_hits / total) if total > 0 else 0.0

    @property
    def prefetch_overlap_rate(self) -> float:
        used = self.prefetch_ready_on_use + self.prefetch_waited_on_use
        return (self.prefetch_ready_on_use / used) if used > 0 else 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_promotions": self.cache_promotions,
            "cache_evictions": self.cache_evictions,
            "hit_rate_pct": round(self.hit_rate * 100.0, 2),
            "bytes_read_ssd": self.bytes_read_ssd,
            "read_basis": "logical_expert_bytes",
            "demand_read_bytes": self.demand_read_bytes,
            "prefetch_read_bytes": self.prefetch_read_bytes,
            "prefetch_useful_bytes": self.prefetch_useful_bytes,
            "prefetch_discarded_bytes": self.prefetch_discarded_bytes,
            "prefetch_cancelled": self.prefetch_cancelled,
            "fetch_ms": round(self.fetch_ms, 3),
            "bytes_served_ram": self.bytes_served_ram,
            "prefetch_submitted": self.prefetch_submitted,
            "prefetch_ready_on_use": self.prefetch_ready_on_use,
            "prefetch_waited_on_use": self.prefetch_waited_on_use,
            "prefetch_overlap_pct": round(self.prefetch_overlap_rate * 100.0, 2),
            "io_wait_ms": round(self.io_wait_ms, 3),
            "compute_ms": round(self.compute_ms, 3),
            "tokens_processed": self.tokens_processed,
            "expert_evals": self.expert_evals,
            "unique_expert_loads": self.unique_expert_loads,
        }


def _infer_entry_nbytes(value: Any, nbytes: Optional[int]) -> int:
    if nbytes is not None:
        if not _is_strict_int(nbytes) or nbytes < 0:
            raise ValueError(f"nbytes must be a non-negative integer, got {nbytes!r}")
        return nbytes
    attr = getattr(value, "nbytes", None)
    if _is_strict_int(attr) and attr >= 0:
        return attr
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    raise ValueError(
        "Cannot determine entry byte size; pass nbytes explicitly or store an object with .nbytes"
    )


class TwoQueueExpertCache:
    """Thread-safe scan-resistant 2Q Unified-RAM cache with strict byte budget.

    Partitioning:
    - Probation queue (A1in): FIFO queue absorbing first-touch misses and
      one-off scan bursts (default 25% of budget_bytes).
    - Protected queue (Am): LRU queue retaining repeatedly accessed hot
      experts (default 75% of budget_bytes).
    - Ghost history (A1out): metadata-only FIFO of recently evicted
      probation keys (zero tensor bytes) so warm experts pushed out of
      probation during a large K=4..8 burst promote directly to protected on
      their second access.

    Invariants:
    - bytes_resident == probation_bytes + protected_bytes <= budget_bytes.
    - One-off probation inserts never evict entries from _protected.
    """

    def __init__(
        self,
        budget_bytes: int,
        *,
        probation_ratio: float = DEFAULT_PROBATION_RATIO,
        ghost_max_entries: Optional[int] = None,
    ) -> None:
        if not _is_strict_int(budget_bytes) or budget_bytes < 0:
            raise ValueError(f"budget_bytes must be a non-negative integer, got {budget_bytes!r}")
        if (
            isinstance(probation_ratio, bool)
            or not isinstance(probation_ratio, (int, float))
            or not math.isfinite(probation_ratio)
            or probation_ratio <= 0.0
            or probation_ratio >= 1.0
        ):
            raise ValueError(
                f"probation_ratio must be a finite float in (0.0, 1.0), got {probation_ratio!r}"
            )
        if ghost_max_entries is not None and (
            not _is_strict_int(ghost_max_entries) or ghost_max_entries < 0
        ):
            raise ValueError(
                f"ghost_max_entries must be a non-negative integer or None, got {ghost_max_entries!r}"
            )

        self.budget_bytes: int = budget_bytes
        self.probation_ratio: float = float(probation_ratio)
        self.probation_budget_bytes: int = int(budget_bytes * self.probation_ratio)
        self.protected_budget_bytes: int = budget_bytes - self.probation_budget_bytes
        self._ghost_max_entries_override: Optional[int] = ghost_max_entries

        self._probation: "OrderedDict[CacheKey, Tuple[Any, int]]" = OrderedDict()
        self._protected: "OrderedDict[CacheKey, Tuple[Any, int]]" = OrderedDict()
        self._ghost: "OrderedDict[CacheKey, None]" = OrderedDict()

        self._probation_bytes: int = 0
        self._protected_bytes: int = 0
        self._peak_bytes_resident: int = 0
        self._last_entry_bytes: int = 0

        self._hits: int = 0
        self._misses: int = 0
        self._promotions: int = 0
        self._evictions: int = 0
        self._bytes_served_ram: int = 0
        self._lock = threading.Lock()

    @property
    def bytes_resident(self) -> int:
        with self._lock:
            return self._probation_bytes + self._protected_bytes

    @property
    def resident_bytes(self) -> int:
        """Compatibility alias for bytes_resident."""
        return self.bytes_resident

    @property
    def peak_bytes_resident(self) -> int:
        with self._lock:
            return self._peak_bytes_resident

    @property
    def peak_resident_bytes(self) -> int:
        """Compatibility alias for peak_bytes_resident."""
        return self.peak_bytes_resident

    @property
    def probation_bytes(self) -> int:
        with self._lock:
            return self._probation_bytes

    @property
    def protected_bytes(self) -> int:
        with self._lock:
            return self._protected_bytes

    @property
    def probation_count(self) -> int:
        with self._lock:
            return len(self._probation)

    @property
    def protected_count(self) -> int:
        with self._lock:
            return len(self._protected)

    @property
    def ghost_count(self) -> int:
        with self._lock:
            return len(self._ghost)

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def promotions(self) -> int:
        with self._lock:
            return self._promotions

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    @property
    def bytes_served_ram(self) -> int:
        with self._lock:
            return self._bytes_served_ram

    @property
    def hit_rate(self) -> float:
        with self._lock:
            total = self._hits + self._misses
            return (self._hits / total) if total > 0 else 0.0

    def __len__(self) -> int:
        with self._lock:
            return len(self._probation) + len(self._protected)

    def contains(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._protected or key in self._probation

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) not in (2, 3):
            return False
        return self.contains(key)  # type: ignore[arg-type]

    def in_protected(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._protected

    def in_probation(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._probation

    def _ghost_cap(self) -> int:
        if self._ghost_max_entries_override is not None:
            return self._ghost_max_entries_override
        if self.budget_bytes == 0:
            return 0
        est_slots = self.budget_bytes // max(1, self._last_entry_bytes or 1)
        return max(64, min(16384, est_slots * 2))

    def _record_ghost_locked(self, key: CacheKey) -> None:
        cap = self._ghost_cap()
        if cap <= 0:
            return
        if key in self._ghost:
            self._ghost.move_to_end(key)
        else:
            self._ghost[key] = None
        while len(self._ghost) > cap:
            self._ghost.popitem(last=False)

    def _update_peak_locked(self) -> None:
        total = self._probation_bytes + self._protected_bytes
        if total > self._peak_bytes_resident:
            self._peak_bytes_resident = total

    def _promote_entry_locked(self, key: CacheKey, value: Any, nbytes: int) -> int:
        """Insert (key, value, nbytes) into protected LRU; caller guarantees key not resident."""
        evicted = 0
        if nbytes > self.protected_budget_bytes:
            while self._probation and (
                self._probation_bytes + self._protected_bytes + nbytes > self.budget_bytes
            ):
                old_k, (_, old_sz) = self._probation.popitem(last=False)
                self._probation_bytes -= old_sz
                self._evictions += 1
                evicted += 1
                self._record_ghost_locked(old_k)
            if self._probation_bytes + self._protected_bytes + nbytes <= self.budget_bytes:
                self._probation[key] = (value, nbytes)
                self._probation_bytes += nbytes
                self._update_peak_locked()
            return evicted

        while self._protected and (self._protected_bytes + nbytes > self.protected_budget_bytes):
            _, (_, old_sz) = self._protected.popitem(last=False)
            self._protected_bytes -= old_sz
            self._evictions += 1
            evicted += 1

        while self._probation and (
            self._probation_bytes + self._protected_bytes + nbytes > self.budget_bytes
        ):
            old_k, (_, old_sz) = self._probation.popitem(last=False)
            self._probation_bytes -= old_sz
            self._evictions += 1
            evicted += 1
            self._record_ghost_locked(old_k)

        self._protected[key] = (value, nbytes)
        self._protected_bytes += nbytes
        self._promotions += 1
        self._update_peak_locked()
        return evicted

    def get(self, key: CacheKey, *, record_stats: bool = True) -> Optional[Any]:
        """Look up key. Hits in probation promote to protected LRU."""
        with self._lock:
            prot = self._protected.get(key)
            if prot is not None:
                value, nbytes = prot
                self._protected.move_to_end(key)
                if record_stats:
                    self._hits += 1
                    self._bytes_served_ram += nbytes
                return value

            prob = self._probation.get(key)
            if prob is not None:
                value, nbytes = prob
                self._probation.pop(key)
                self._probation_bytes -= nbytes
                self._ghost.pop(key, None)
                self._promote_entry_locked(key, value, nbytes)
                if record_stats:
                    self._hits += 1
                    self._bytes_served_ram += nbytes
                return value

            if record_stats:
                self._misses += 1
            return None

    def put(self, key: CacheKey, value: Any, nbytes: Optional[int] = None) -> int:
        """Insert (key, value) under strict budget_bytes; return eviction count."""
        size = _infer_entry_nbytes(value, nbytes)
        if self.budget_bytes == 0 or size > self.budget_bytes:
            return 0

        evicted = 0
        with self._lock:
            if size > 0:
                self._last_entry_bytes = size

            # Update existing protected entry in-place (preserving LRU MRU status).
            if key in self._protected:
                _, old_sz = self._protected.pop(key)
                self._protected_bytes -= old_sz
                if size <= self.protected_budget_bytes:
                    while self._protected and (
                        self._protected_bytes + size > self.protected_budget_bytes
                    ):
                        _, (_, vic_sz) = self._protected.popitem(last=False)
                        self._protected_bytes -= vic_sz
                        self._evictions += 1
                        evicted += 1
                    while self._probation and (
                        self._probation_bytes + self._protected_bytes + size > self.budget_bytes
                    ):
                        old_k, (_, vic_sz) = self._probation.popitem(last=False)
                        self._probation_bytes -= vic_sz
                        self._evictions += 1
                        evicted += 1
                        self._record_ghost_locked(old_k)
                    self._protected[key] = (value, size)
                    self._protected_bytes += size
                else:
                    # Updated entry exceeds protected_budget_bytes (but <= budget_bytes):
                    # demote to _probation without evicting unrelated hot _protected entries.
                    if self._protected_bytes + size <= self.budget_bytes:
                        while self._probation and (
                            self._probation_bytes + self._protected_bytes + size > self.budget_bytes
                        ):
                            old_k, (_, vic_sz) = self._probation.popitem(last=False)
                            self._probation_bytes -= vic_sz
                            self._evictions += 1
                            evicted += 1
                            self._record_ghost_locked(old_k)
                        self._probation[key] = (value, size)
                        self._probation_bytes += size
                    else:
                        self._record_ghost_locked(key)
                self._update_peak_locked()
                return evicted

            # Update existing probation entry in-place without synthetic promotion.
            if key in self._probation:
                _, old_sz = self._probation.pop(key)
                self._probation_bytes -= old_sz
                while self._probation and (
                    self._probation_bytes + self._protected_bytes + size > self.budget_bytes
                ):
                    old_k, (_, vic_sz) = self._probation.popitem(last=False)
                    self._probation_bytes -= vic_sz
                    self._evictions += 1
                    evicted += 1
                    self._record_ghost_locked(old_k)
                if self._probation_bytes + self._protected_bytes + size <= self.budget_bytes:
                    self._probation[key] = (value, size)
                    self._probation_bytes += size
                    self._update_peak_locked()
                return evicted

            # Ghost hit (2nd access after probation eviction): promote directly to protected.
            if key in self._ghost:
                self._ghost.pop(key, None)
                evicted += self._promote_entry_locked(key, value, size)
                return evicted

            # First-touch miss: insert into probation FIFO; NEVER evict protected hot experts.
            while self._probation and (
                self._probation_bytes + self._protected_bytes + size > self.budget_bytes
            ):
                old_k, (_, vic_sz) = self._probation.popitem(last=False)
                self._probation_bytes -= vic_sz
                self._evictions += 1
                evicted += 1
                self._record_ghost_locked(old_k)

            if self._probation_bytes + self._protected_bytes + size <= self.budget_bytes:
                self._probation[key] = (value, size)
                self._probation_bytes += size
                self._update_peak_locked()
            else:
                # Tiny budget where protected leaves less than 1 item of slack:
                # protect hot entries from 1-hit scan eviction, record in ghost so
                # a genuine 2nd access can promote and displace LRU protected.
                self._record_ghost_locked(key)

        return evicted

    def clear(self) -> None:
        with self._lock:
            self._probation.clear()
            self._protected.clear()
            self._ghost.clear()
            self._probation_bytes = 0
            self._protected_bytes = 0

    def reset_stats(self) -> None:
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._promotions = 0
            self._evictions = 0
            self._bytes_served_ram = 0

    def to_dict(self) -> Dict[str, object]:
        with self._lock:
            total = self._hits + self._misses
            rate = (self._hits / total) if total > 0 else 0.0
            return {
                "budget_bytes": self.budget_bytes,
                "probation_ratio": self.probation_ratio,
                "probation_budget_bytes": self.probation_budget_bytes,
                "protected_budget_bytes": self.protected_budget_bytes,
                "bytes_resident": self._probation_bytes + self._protected_bytes,
                "peak_bytes_resident": self._peak_bytes_resident,
                "probation_bytes": self._probation_bytes,
                "protected_bytes": self._protected_bytes,
                "probation_count": len(self._probation),
                "protected_count": len(self._protected),
                "ghost_count": len(self._ghost),
                "hits": self._hits,
                "misses": self._misses,
                "promotions": self._promotions,
                "evictions": self._evictions,
                "hit_rate": round(rate, 6),
                "bytes_served_ram": self._bytes_served_ram,
            }


def _linear_or_qmm(
    mx: Any,
    x: Any,
    proj: LoadedProjection,
    quantization: Quantization,
) -> Any:
    if proj.scales is not None:
        bits, group_size, mode = quantization
        return mx.quantized_matmul(
            x,
            proj.weight,
            proj.scales,
            proj.biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
    return mx.matmul(x, proj.weight.T)


def run_expert_swiglu(
    x: Any,
    expert: LoadedExpert,
    *,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
    projection_quantization: Optional[Mapping[str, Quantization]] = None,
) -> Any:
    """Execute one SwiGLU MoE expert on x using mx.quantized_matmul."""
    mx = _import_mlx()
    default = (bits, group_size, mode)
    overrides = projection_quantization or {}
    gate = _linear_or_qmm(mx, x, expert.gate_proj, overrides.get("gate_proj", default))
    up = _linear_or_qmm(mx, x, expert.up_proj, overrides.get("up_proj", default))
    activated = (gate * mx.sigmoid(gate)) * up
    return _linear_or_qmm(
        mx, activated, expert.down_proj, overrides.get("down_proj", default)
    )


def _load_projection_mlx(fds: Mapping[str, int], ps: ProjectionSlices) -> LoadedProjection:
    w = read_tensor_slice_to_mlx(fds[ps.weight.shard_path], ps.weight)
    s = (
        read_tensor_slice_to_mlx(fds[ps.scales.shard_path], ps.scales)
        if ps.scales is not None
        else None
    )
    b = (
        read_tensor_slice_to_mlx(fds[ps.biases.shard_path], ps.biases)
        if ps.biases is not None
        else None
    )
    return LoadedProjection(weight=w, scales=s, biases=b, nbytes=ps.nbytes)


def _materialize_projection_mlx(
    raw_proj: RawLoadedProjection,
    ps: ProjectionSlices,
) -> LoadedProjection:
    w = _bytes_to_mlx_tensor(raw_proj.weight, ps.weight)
    s = (
        _bytes_to_mlx_tensor(raw_proj.scales, ps.scales)
        if ps.scales is not None and raw_proj.scales is not None
        else None
    )
    b = (
        _bytes_to_mlx_tensor(raw_proj.biases, ps.biases)
        if ps.biases is not None and raw_proj.biases is not None
        else None
    )
    return LoadedProjection(weight=w, scales=s, biases=b, nbytes=ps.nbytes)


def _materialize_raw_expert_to_mlx(
    entry: ExpertSlice,
    raw_expert: RawLoadedExpert,
) -> LoadedExpert:
    """Materialize a RawLoadedExpert into MLX tensors strictly on the calling thread."""
    for required in ("gate_proj", "up_proj", "down_proj"):
        if required not in entry.projections or required not in raw_expert.projections:
            raise SsdMoeStreamerError(
                f"Expert ({entry.layer_idx}, {entry.expert_id}) missing required projection {required!r}"
            )
    gate = _materialize_projection_mlx(raw_expert.projections["gate_proj"], entry.projections["gate_proj"])
    up = _materialize_projection_mlx(raw_expert.projections["up_proj"], entry.projections["up_proj"])
    down = _materialize_projection_mlx(raw_expert.projections["down_proj"], entry.projections["down_proj"])
    return LoadedExpert(
        layer_idx=entry.layer_idx,
        expert_id=entry.expert_id,
        gate_proj=gate,
        up_proj=up,
        down_proj=down,
        nbytes=entry.nbytes,
    )


def _load_expert_slice_mlx(fds: Mapping[str, int], entry: ExpertSlice) -> LoadedExpert:
    for required in ("gate_proj", "up_proj", "down_proj"):
        if required not in entry.projections:
            raise SsdMoeStreamerError(
                f"Expert ({entry.layer_idx}, {entry.expert_id}) missing required projection {required!r}"
            )
    gate = _load_projection_mlx(fds, entry.projections["gate_proj"])
    up = _load_projection_mlx(fds, entry.projections["up_proj"])
    down = _load_projection_mlx(fds, entry.projections["down_proj"])
    return LoadedExpert(
        layer_idx=entry.layer_idx,
        expert_id=entry.expert_id,
        gate_proj=gate,
        up_proj=up,
        down_proj=down,
        nbytes=entry.nbytes,
    )


def load_expert_tensors(
    source: Union["ExpertStreamer", Mapping[str, int]],
    layer_or_entry: Union[int, ExpertSlice],
    expert_id: Optional[int] = None,
) -> LoadedExpert:
    """Lazily load one expert's MLX tensors from SSD via persistent shard FDs.

    Accepts either:
    - load_expert_tensors(streamer, layer_idx, expert_id)
    - load_expert_tensors(streamer, expert_slice)
    - load_expert_tensors(fds_mapping, expert_slice)
    """
    if isinstance(source, ExpertStreamer):
        if isinstance(layer_or_entry, ExpertSlice):
            return source._load_expert_slice_mlx(layer_or_entry)
        if expert_id is None:
            raise TypeError("expert_id is required when passing (streamer, layer_idx, expert_id)")
        return source.load_expert_tensors(int(layer_or_entry), int(expert_id))
    if not isinstance(layer_or_entry, ExpertSlice):
        raise TypeError("layer_or_entry must be an ExpertSlice when source is an FD mapping")
    return _load_expert_slice_mlx(source, layer_or_entry)


class ExpertStreamer:
    """Streams MoE experts from SSD via persistent F_NOCACHE FDs, 2Q cache, and QD=4 async pread."""

    def __init__(
        self,
        index: SafeTensorsExpertIndex,
        *,
        ram_budget_bytes: int = 0,
        probation_ratio: float = DEFAULT_PROBATION_RATIO,
        io_workers: int = DEFAULT_IO_WORKERS,
        direct_io: bool = True,
    ) -> None:
        if not isinstance(index, SafeTensorsExpertIndex):
            raise TypeError(
                f"index must be a SafeTensorsExpertIndex, got {type(index).__name__}"
            )
        if not _is_strict_int(io_workers) or io_workers < 1:
            raise ValueError(f"io_workers must be a positive integer, got {io_workers!r}")

        self.index: SafeTensorsExpertIndex = index
        self.direct_io: bool = bool(direct_io)
        self.io_workers: int = io_workers
        self.cache: TwoQueueExpertCache = TwoQueueExpertCache(
            ram_budget_bytes,
            probation_ratio=probation_ratio,
        )
        self.stats: StreamerStats = StreamerStats()

        self._fds: Dict[str, int] = {}
        self._inflight: Dict[ExpertKey, Future[RawLoadedExpert]] = {}
        self._inflight_lock = threading.Lock()
        # Attribute late completions to the interval in which they were submitted.
        self._prefetch_stats: Dict[Future[RawLoadedExpert], StreamerStats] = {}
        self._stats_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._closed: bool = False

        open_flags = (
            os.O_RDONLY
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            for shard_path in dict.fromkeys(index.shard_paths):
                fd = os.open(shard_path, open_flags)
                try:
                    shard_stat = os.fstat(fd)
                    if not stat.S_ISREG(shard_stat.st_mode):
                        raise ValueError(
                            f"Shard path is not a regular file: {shard_path!r}"
                        )
                    if not index._shard_matches(shard_path, shard_stat):
                        raise SsdMoeStreamerError(
                            f"Shard changed since indexing: {shard_path!r}"
                        )
                    if self.direct_io and _fcntl is not None and F_NOCACHE is not None:
                        try:
                            _fcntl.fcntl(fd, F_NOCACHE, 1)
                        except OSError:
                            pass
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
                self._fds[shard_path] = fd

            self._executor = ThreadPoolExecutor(
                max_workers=self.io_workers,
                thread_name_prefix="ssd-moe-io",
            )
        except BaseException:
            self.close()
            raise

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def open_fd_count(self) -> int:
        return len(self._fds)

    def _ensure_open(self) -> None:
        if self._closed:
            raise SsdMoeStreamerError("ExpertStreamer is closed")

    def close(self) -> None:
        """Idempotently shut down the I/O executor and close all persistent shard FDs."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            executor = self._executor
            self._executor = None
            self.cache.clear()

        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

        with self._inflight_lock:
            for future in self._inflight.values():
                self._retire_prefetch(future, used=False)
            self._inflight.clear()

        fds_to_close = list(self._fds.values())
        self._fds.clear()
        for fd in fds_to_close:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "ExpertStreamer":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset_stats(self, *, clear_cache: bool = False) -> None:
        if clear_cache:
            self.cache.clear()
        self.cache.reset_stats()
        with self._stats_lock:
            self.stats = StreamerStats()

    def read_slice_bytes(self, tslice: TensorSlice) -> bytes:
        """Read exact raw bytes for a TensorSlice using persistent shard FDs."""
        self._ensure_open()
        fd = self._fds.get(tslice.shard_path)
        if fd is None:
            raise SsdMoeStreamerError(f"No open FD for shard {tslice.shard_path!r}")
        return pread_exact(fd, tslice.nbytes, tslice.file_offset)

    def read_expert_raw(self, layer_idx: int, expert_id: int) -> RawLoadedExpert:
        """Read all projection byte buffers for (layer_idx, expert_id) (pure stdlib)."""
        self._ensure_open()
        entry = self.index.get_expert(layer_idx, expert_id)
        projs: Dict[str, RawLoadedProjection] = {}
        for proj_name, ps in entry.projections.items():
            w = self.read_slice_bytes(ps.weight)
            s = self.read_slice_bytes(ps.scales) if ps.scales is not None else None
            b = self.read_slice_bytes(ps.biases) if ps.biases is not None else None
            projs[proj_name] = RawLoadedProjection(weight=w, scales=s, biases=b, nbytes=ps.nbytes)
        return RawLoadedExpert(
            layer_idx=layer_idx,
            expert_id=expert_id,
            projections=projs,
            nbytes=entry.nbytes,
        )

    def _load_expert_slice_mlx(self, entry: ExpertSlice) -> LoadedExpert:
        self._ensure_open()
        return _load_expert_slice_mlx(self._fds, entry)

    def load_expert_tensors(self, layer_idx: int, expert_id: int) -> LoadedExpert:
        """Read a single expert from SSD via os.pread and materialize MLX tensors."""
        self._ensure_open()
        entry = self.index.get_expert(layer_idx, expert_id)
        return _load_expert_slice_mlx(self._fds, entry)

    def load_expert_from_ssd(self, layer_idx: int, expert_id: int) -> LoadedExpert:
        """Alias for load_expert_tensors."""
        return self.load_expert_tensors(layer_idx, expert_id)

    def _read_for_fetch(self, layer, eid, stats, *, speculative=False, raw=True):
        loader = self.read_expert_raw if raw else self.load_expert_tensors
        expert = loader(layer, eid)
        with self._stats_lock:
            stats.bytes_read_ssd += expert.nbytes
            if speculative:
                stats.prefetch_read_bytes += expert.nbytes
            else:
                stats.demand_read_bytes += expert.nbytes
        return expert

    def _retire_prefetch(self, future, *, used):
        """Classify an issued prediction once, including already running discarded reads."""
        stats = self._prefetch_stats.pop(future)

        def finished(done):
            with self._stats_lock:
                if done.cancelled():
                    stats.prefetch_cancelled += 1
                elif done.exception() is None:
                    if used:
                        stats.prefetch_useful_bytes += done.result().nbytes
                    else:
                        stats.prefetch_discarded_bytes += done.result().nbytes

        future.add_done_callback(finished)

    def prefetch_layer(
        self,
        layer_idx: int,
        expert_ids: Iterable[int],
        *,
        raw: bool = False,
    ) -> int:
        """Prefetch up to the configured I/O depth, including completed unread prefetches."""
        lidx = int(layer_idx)
        submitted = 0
        with self._close_lock:
            self._ensure_open()
            executor = self._executor
            if executor is None:
                raise SsdMoeStreamerError("ExpertStreamer I/O executor is not initialized")
            with self._inflight_lock:
                for eid in expert_ids:
                    if len(self._inflight) >= self.io_workers:
                        break
                    eid = int(eid)
                    key = (lidx, eid)
                    if key in self._inflight or self.cache.contains((lidx, eid, raw)):
                        continue
                    stats = self.stats
                    future = executor.submit(self._read_for_fetch, lidx, eid, stats, speculative=True)
                    self._inflight[key] = future
                    self._prefetch_stats[future] = stats
                    submitted += 1
        with self._stats_lock:
            self.stats.prefetch_submitted += submitted
        return submitted

    def wait_all_prefetches(self) -> None:
        """Drain all pending prefetch futures and surface any background I/O errors."""
        with self._inflight_lock:
            futs = list(self._inflight.values())
            for future in futs:
                self._retire_prefetch(future, used=False)
            self._inflight.clear()
        for fut in futs:
            fut.result()

    def get_experts(
        self,
        layer_idx: int,
        expert_ids: Sequence[int],
        *,
        parallel_io: bool = True,
        raw: bool = False,
    ) -> Dict[int, Any]:
        """Fetch unique experts for layer_idx from 2Q RAM cache, in-flight prefetch, or SSD."""
        self._ensure_open()
        t_io0 = time.perf_counter()
        lidx = int(layer_idx)
        unique_ids = list(dict.fromkeys(int(e) for e in expert_ids))
        stats = self.stats

        def await_read(future):
            if future.done():
                return future.result()
            started = time.perf_counter()
            try:
                return future.result()
            finally:
                waited = (time.perf_counter() - started) * 1000.0
                with self._stats_lock:
                    stats.io_wait_ms += waited

        result: Dict[int, Any] = {}
        from_prefetch: List[Tuple[int, Future[RawLoadedExpert]]] = []
        missing: List[int] = []

        for eid in unique_ids:
            prom_before = self.cache.promotions
            cached = self.cache.get((lidx, eid, raw), record_stats=True)
            prom_delta = self.cache.promotions - prom_before
            if cached is not None:
                result[eid] = cached
                with self._stats_lock:
                    self.stats.cache_hits += 1
                    self.stats.cache_promotions += prom_delta
                    self.stats.bytes_served_ram += cached.nbytes
                continue
            with self._inflight_lock:
                fut = self._inflight.pop((lidx, eid), None)
                if fut is not None:
                    self._retire_prefetch(fut, used=True)
            if fut is not None:
                from_prefetch.append((eid, fut))
            else:
                missing.append(eid)

        # The actual route supersedes unused predictions for this layer.
        with self._inflight_lock:
            for key in tuple(self._inflight):
                if key[0] == lidx:
                    future = self._inflight.pop(key)
                    self._retire_prefetch(future, used=False)
                    future.cancel()

        def _finalize_raw(
            eid_val: int, raw_exp: RawLoadedExpert
        ) -> Union[RawLoadedExpert, LoadedExpert]:
            if raw:
                return raw_exp
            entry = self.index.get_expert(lidx, eid_val)
            return _materialize_raw_expert_to_mlx(entry, raw_exp)

        def _store(
            eid: int,
            expert: Union[RawLoadedExpert, LoadedExpert],
            prefetched: Optional[bool] = None,
        ) -> None:
            with self._close_lock:
                self._ensure_open()
                prom_before = self.cache.promotions
                evictions = self.cache.put((lidx, eid, raw), expert)
                promotions = self.cache.promotions - prom_before
            with self._stats_lock:
                if prefetched is True:
                    self.stats.prefetch_ready_on_use += 1
                elif prefetched is False:
                    self.stats.prefetch_waited_on_use += 1
                self.stats.cache_misses += 1
                self.stats.unique_expert_loads += 1
                self.stats.cache_evictions += evictions
                self.stats.cache_promotions += promotions
            result[eid] = expert

        for eid, fut in from_prefetch:
            already_done = fut.done()
            _store(eid, _finalize_raw(eid, await_read(fut)), already_done)
        from_prefetch.clear()

        if parallel_io and len(missing) > 1 and self.io_workers > 1:
            for start in range(0, len(missing), self.io_workers):
                with self._close_lock:
                    self._ensure_open()
                    executor = self._executor
                    assert executor is not None
                    batch = [
                        (eid, executor.submit(self._read_for_fetch, lidx, eid, stats))
                        for eid in missing[start : start + self.io_workers]
                    ]
                for eid, fut in batch:
                    _store(eid, _finalize_raw(eid, await_read(fut)))
                batch.clear()
        else:
            for eid in missing:
                _store(eid, self._read_for_fetch(lidx, eid, stats, raw=raw))

        elapsed_ms = (time.perf_counter() - t_io0) * 1000.0
        with self._stats_lock:
            stats.fetch_ms += elapsed_ms
        return result

    def forward_swiglu_layer(
        self,
        x: Any,
        layer_idx: int,
        token_expert_ids: Sequence[Sequence[int]],
        routing_weights: Optional[Sequence[Sequence[float]]] = None,
        *,
        next_layer_prefetch: Optional[Tuple[int, Sequence[int]]] = None,
        parallel_io: bool = True,
        sync_eval: bool = True,
    ) -> Any:
        """Run a K-token MoE SwiGLU layer with batched expert execution and layer-ahead prefetch."""
        return forward_swiglu_layer(
            x,
            self,
            layer_idx,
            token_expert_ids,
            routing_weights,
            next_layer_prefetch=next_layer_prefetch,
            parallel_io=parallel_io,
            sync_eval=sync_eval,
        )

    def run_moe_layer(
        self,
        x: Any,
        layer_idx: int,
        token_expert_ids: Sequence[Sequence[int]],
        routing_weights: Optional[Sequence[Sequence[float]]] = None,
        *,
        next_layer_prefetch: Optional[Tuple[int, Sequence[int]]] = None,
        parallel_io: bool = True,
        sync_eval: bool = True,
    ) -> Any:
        """Compatibility alias for forward_swiglu_layer."""
        return self.forward_swiglu_layer(
            x,
            layer_idx,
            token_expert_ids,
            routing_weights,
            next_layer_prefetch=next_layer_prefetch,
            parallel_io=parallel_io,
            sync_eval=sync_eval,
        )


def forward_swiglu_layer(
    x: Any,
    streamer: ExpertStreamer,
    layer_idx: int,
    token_expert_ids: Sequence[Sequence[int]],
    routing_weights: Optional[Sequence[Sequence[float]]] = None,
    *,
    next_layer_prefetch: Optional[Tuple[int, Sequence[int]]] = None,
    parallel_io: bool = True,
    sync_eval: bool = True,
) -> Any:
    """Execute a K-token MoE SwiGLU layer using ExpertStreamer and mx.quantized_matmul."""
    mx = _import_mlx()
    k_tokens = len(token_expert_ids)
    if k_tokens == 0:
        raise ValueError("token_expert_ids must be non-empty")

    expert_routes: Dict[int, List[Tuple[int, float]]] = {}
    for tok_idx, eids in enumerate(token_expert_ids):
        w_row = routing_weights[tok_idx] if routing_weights is not None else None
        default_w = 1.0 / max(1, len(eids))
        for pos, eid in enumerate(eids):
            w = float(w_row[pos]) if w_row is not None else default_w
            expert_routes.setdefault(int(eid), []).append((tok_idx, w))

    unique_eids = list(expert_routes.keys())
    loaded = streamer.get_experts(layer_idx, unique_eids, parallel_io=parallel_io)

    if next_layer_prefetch is not None:
        nl_idx, nl_eids = next_layer_prefetch
        streamer.prefetch_layer(nl_idx, nl_eids)

    t_comp0 = time.perf_counter()
    bits = streamer.index.quant_bits
    group_size = streamer.index.quant_group_size
    mode = streamer.index.quant_mode

    if k_tokens == 1:
        acc: Optional[Any] = None
        for eid, pairs in expert_routes.items():
            for _, w in pairs:
                y = (
                    run_expert_swiglu(
                        x, loaded[eid], bits=bits, group_size=group_size, mode=mode
                    )
                    * w
                )
                acc = y if acc is None else (acc + y)
        out = acc if acc is not None else mx.zeros(x.shape, dtype=x.dtype)
    else:
        tok_acc: List[Optional[Any]] = [None] * k_tokens
        for eid, pairs in expert_routes.items():
            tok_indices = [p[0] for p in pairs]
            weights = [p[1] for p in pairs]
            if len(tok_indices) == k_tokens and tok_indices == list(range(k_tokens)):
                x_sub = x
            else:
                x_sub = x[mx.array(tok_indices, dtype=mx.int32)]
            y_sub = run_expert_swiglu(
                x_sub, loaded[eid], bits=bits, group_size=group_size, mode=mode
            )
            for local_i, (t_idx, w) in enumerate(zip(tok_indices, weights)):
                contrib = y_sub[local_i] * w
                prev = tok_acc[t_idx]
                tok_acc[t_idx] = contrib if prev is None else (prev + contrib)
        sample = next((a for a in tok_acc if a is not None), None)
        if sample is None:
            out = mx.zeros(x.shape, dtype=x.dtype)
        else:
            zero_row = mx.zeros(sample.shape, dtype=sample.dtype)
            out = mx.stack([a if a is not None else zero_row for a in tok_acc], axis=0)

    if sync_eval:
        mx.eval(out)
    comp_ms = (time.perf_counter() - t_comp0) * 1000.0
    with streamer._stats_lock:
        streamer.stats.compute_ms += comp_ms
        streamer.stats.tokens_processed += k_tokens
        streamer.stats.expert_evals += sum(len(e) for e in token_expert_ids)
    return out


def _flatten_indices(indices: Any) -> Tuple[Tuple[int, ...], int, List[List[int]]]:
    """Normalize MLX array or nested Python indices of shape (*batch, top_k) to (batch_shape, top_k, rows)."""
    if hasattr(indices, "tolist") and hasattr(indices, "shape"):
        shape = tuple(int(d) for d in indices.shape)
        raw = indices.tolist()
    else:
        raw = indices
        shape_list: List[int] = []
        cur = raw
        while isinstance(cur, (list, tuple)):
            shape_list.append(len(cur))
            if not cur:
                break
            cur = cur[0]
        shape = tuple(shape_list)

    if len(shape) == 0:
        raise ValueError("indices must have at least 1 dimension (*batch, top_k)")

    if len(shape) == 1:
        batch_shape: Tuple[int, ...] = ()
        top_k = shape[0]
        rows = [[int(e) for e in raw]]
        return batch_shape, top_k, rows

    batch_shape = shape[:-1]
    top_k = shape[-1]
    rows_out: List[List[int]] = []

    def _collect(node: Any, depth: int) -> None:
        if not isinstance(node, (list, tuple)) or len(node) != shape[depth]:
            raise ValueError("indices must have a rectangular shape (*batch, top_k)")
        if depth == len(batch_shape):
            rows_out.append([int(e) for e in node])
            return
        for child in node:
            _collect(child, depth + 1)

    _collect(raw, 0)
    return batch_shape, top_k, rows_out


class StreamedSwitchGLU:
    """Lazy-MLX drop-in SwitchGLU wrapper backed by ExpertStreamer + mx.quantized_matmul.

    Follows the mlx_lm.models.switch_layers.SwitchGLU calling convention:
    - Input x has shape (*batch_dims, hidden_size).
    - Input indices has shape (*batch_dims, top_k).
    - Returns (*batch_dims, top_k, hidden_size) when routing_weights is None,
      or the weighted reduction (*batch_dims, hidden_size) when routing_weights
      is supplied.
    """

    def __init__(
        self,
        streamer: ExpertStreamer,
        layer_idx: int,
        *,
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
        mode: Optional[str] = None,
        parallel_io: bool = True,
        max_experts_per_batch: Optional[int] = None,
        projection_quantization: Optional[Mapping[str, Quantization]] = None,
        prefetch_predictor: Optional[Any] = None,
        next_layer_idx: Optional[int] = None,
    ) -> None:
        if not isinstance(streamer, ExpertStreamer):
            raise TypeError(
                f"streamer must be an ExpertStreamer, got {type(streamer).__name__}"
            )
        self.streamer: ExpertStreamer = streamer
        self.layer_idx: int = int(layer_idx)
        self.bits: int = int(bits) if bits is not None else streamer.index.quant_bits
        self.group_size: int = (
            int(group_size) if group_size is not None else streamer.index.quant_group_size
        )
        self.mode: str = str(mode) if mode is not None else streamer.index.quant_mode
        self.parallel_io: bool = bool(parallel_io)
        if max_experts_per_batch is not None and (
            not _is_strict_int(max_experts_per_batch) or max_experts_per_batch < 1
        ):
            raise ValueError("max_experts_per_batch must be a positive integer")
        if next_layer_idx is not None and (
            not _is_strict_int(next_layer_idx) or next_layer_idx < 0
        ):
            raise ValueError("next_layer_idx must be a non-negative integer")
        self.max_experts_per_batch = max_experts_per_batch
        self.projection_quantization = dict(projection_quantization or {})
        self.prefetch_predictor: Optional[Any] = prefetch_predictor
        self.next_layer_idx: Optional[int] = next_layer_idx

    def _predict_next_layer_experts(
        self, next_layer_idx: int, limit: int
    ) -> List[int]:
        predictor = self.prefetch_predictor
        if predictor is None or limit <= 0:
            return []
        is_cached = lambda eid: self.streamer.cache.contains(
            (next_layer_idx, int(eid), False)
        )
        predict_fn = getattr(predictor, "predict", None)
        if callable(predict_fn):
            try:
                candidates = predict_fn(next_layer_idx, limit, is_cached=is_cached)
            except TypeError:
                candidates = predict_fn(next_layer_idx, limit)
        elif callable(predictor):
            try:
                candidates = predictor(next_layer_idx, limit, is_cached=is_cached)
            except TypeError:
                candidates = predictor(next_layer_idx, limit)
        else:
            return []
        uncached: List[int] = []
        seen: set[int] = set()
        for raw_eid in candidates:
            eid = int(raw_eid)
            if eid in seen or is_cached(eid):
                continue
            seen.add(eid)
            uncached.append(eid)
            if len(uncached) >= limit:
                break
        return uncached

    def __call__(
        self,
        x: Any,
        indices: Any,
        *,
        routing_weights: Optional[Any] = None,
        next_layer_prefetch: Optional[Tuple[int, Sequence[int]]] = None,
        sync_eval: bool = False,
    ) -> Any:
        mx = _import_mlx()
        batch_shape, top_k, idx_rows = _flatten_indices(indices)
        hidden_size = int(x.shape[-1])
        x_batch_shape = tuple(int(d) for d in x.shape[:-1])
        if x_batch_shape != batch_shape:
            raise ValueError(
                f"Batch shape mismatch between x {x.shape} and indices {batch_shape + (top_k,)}"
            )

        k_tokens = len(idx_rows)
        if k_tokens == 0 or top_k == 0:
            out_shape = batch_shape + (
                (hidden_size,) if routing_weights is not None else (top_k, hidden_size)
            )
            return mx.zeros(out_shape, dtype=x.dtype)

        x_flat = x.reshape((k_tokens, hidden_size))

        # Group (token_idx, slot_idx) pairs by expert_id to amortize quantized_matmul per unique expert.
        expert_slots: Dict[int, List[Tuple[int, int]]] = {}
        for tok_idx, row in enumerate(idx_rows):
            for slot_idx, eid in enumerate(row):
                expert_slots.setdefault(eid, []).append((tok_idx, slot_idx))

        unique_eids = list(expert_slots.keys())
        batch_size = self.max_experts_per_batch or len(unique_eids)
        prefetch_limit = min(batch_size, self.streamer.io_workers)
        comp_ms = 0.0
        grid: List[List[Optional[Any]]] = [[None] * top_k for _ in range(k_tokens)]
        for start in range(0, len(unique_eids), batch_size):
            batch_ids = unique_eids[start : start + batch_size]
            loaded = self.streamer.get_experts(
                self.layer_idx, batch_ids, parallel_io=self.parallel_io,
            )
            next_batch_ids = unique_eids[start + batch_size : start + 2 * batch_size]
            if next_batch_ids:
                # Overlap NVMe/SSD reads for strictly the next batch with GPU compute
                # on the current batch (staging <= 2 * batch_size * max_expert_bytes).
                self.streamer.prefetch_layer(self.layer_idx, next_batch_ids)
            else:
                if self.prefetch_predictor is not None:
                    record_fn = getattr(self.prefetch_predictor, "record", None)
                    if callable(record_fn):
                        record_fn(self.layer_idx, unique_eids)
                if next_layer_prefetch is not None:
                    nl_idx, nl_eids = next_layer_prefetch
                    self.streamer.prefetch_layer(nl_idx, nl_eids)
                elif (
                    self.prefetch_predictor is not None
                    and self.next_layer_idx is not None
                ):
                    predicted = self._predict_next_layer_experts(
                        self.next_layer_idx, prefetch_limit
                    )
                    if predicted:
                        self.streamer.prefetch_layer(self.next_layer_idx, predicted)

            t_comp0 = time.perf_counter()
            batch_outputs = []
            for eid in batch_ids:
                pairs = expert_slots[eid]
                tok_indices = [p[0] for p in pairs]
                if len(tok_indices) == k_tokens and tok_indices == list(range(k_tokens)):
                    x_sub = x_flat
                else:
                    x_sub = x_flat[mx.array(tok_indices, dtype=mx.int32)]
                y_sub = run_expert_swiglu(
                    x_sub,
                    loaded[eid],
                    bits=self.bits,
                    group_size=self.group_size,
                    mode=self.mode,
                    projection_quantization=self.projection_quantization,
                )
                batch_outputs.append(y_sub)
                for local_i, (t_idx, slot_idx) in enumerate(pairs):
                    grid[t_idx][slot_idx] = y_sub[local_i]

            # Finish the batch before loading more experts so the lazy graph
            # releases evicted weights while retaining the output activations.
            if self.max_experts_per_batch is not None:
                mx.eval(*batch_outputs)
            del loaded
            comp_ms += (time.perf_counter() - t_comp0) * 1000.0

        t_comp0 = time.perf_counter()
        token_stacks = [
            mx.stack([cell for cell in row if cell is not None], axis=0)
            for row in grid
        ]
        out = mx.stack(token_stacks, axis=0).reshape(batch_shape + (top_k, hidden_size))

        if routing_weights is not None:
            weights_arr = (
                routing_weights
                if isinstance(routing_weights, mx.array)
                else mx.array(routing_weights, dtype=out.dtype)
            )
            out = (out * weights_arr[..., None]).sum(axis=-2)

        if sync_eval:
            mx.eval(out)

        comp_ms += (time.perf_counter() - t_comp0) * 1000.0
        with self.streamer._stats_lock:
            self.streamer.stats.compute_ms += comp_ms
            self.streamer.stats.tokens_processed += k_tokens
            self.streamer.stats.expert_evals += k_tokens * top_k
        return out
