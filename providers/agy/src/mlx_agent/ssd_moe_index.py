"""Zero-copy SafeTensors MoE expert header indexer and Unified-RAM tier planner.

100% Python standard library (zero MLX or third-party imports). Parses sharded
.safetensors JSON headers directly in milliseconds without splitting
checkpoints or duplicating bytes on disk. Supports both:

1. Packed 3D switch_mlp tensors (shape [num_experts, out, in]) via
   axis-0 byte-offset slicing: base_offset + expert_id * expert_stride_bytes.
2. Unpacked per-expert tensors (...layers.{L}.mlp.experts.{e}.{proj}.*).

Security hardening includes:
- 100 MiB SafeTensors JSON header cap and strict 64-bit / st_size offset
  bounds and shape-product overflow checks.
- os.lstat regular-file / FIFO / symlink checks before opening files, plus
  O_NONBLOCK / O_NOFOLLOW + os.fstat verification on open FDs.
- Strict allow_symlinks=False default, plus safe allow_hf_cache_symlinks=True
  confinement verifying symlink targets resolve strictly inside the sibling
  blobs/ directory of a HuggingFace Hub snapshot repository.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import re
import stat
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "BYTES_PER_GIB",
    "DEFAULT_KV_RESERVE_BYTES",
    "DEFAULT_SAFETY_HEADROOM_BYTES",
    "INTERACTIVE_MIN_COVERAGE_RATIO",
    "MAX_HEADER_BYTES",
    "SAFETENSORS_DTYPE_NBYTES",
    "VALID_TIERS",
    "ExpertSlice",
    "ProjectionSlices",
    "SafeTensorsExpertIndex",
    "SsdMoeIndexError",
    "SsdMoeTierPlan",
    "TensorSlice",
    "plan_ssd_moe_budget",
    "read_safetensors_header",
    "validate_shard_path",
]

# SafeTensors dtype -> byte size per element
SAFETENSORS_DTYPE_NBYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

# Maximum accepted SafeTensors JSON header size (100 MiB)
MAX_HEADER_BYTES: int = 100 * 1024 * 1024

# Maximum accepted advisory config.json size (10 MiB)
_MAX_CONFIG_BYTES: int = 10 * 1024 * 1024

# Maximum signed 64-bit POSIX file offset (off_t ceiling for os.pread)
_MAX_OFF_T: int = (1 << 63) - 1

# Binary GiB divisor (1024**3) used for *_gb summary fields and byte reserves
BYTES_PER_GIB: int = 1024 * 1024 * 1024

# Default budget reserves for plan_ssd_moe_budget()
DEFAULT_KV_RESERVE_BYTES: int = 4 * BYTES_PER_GIB
DEFAULT_SAFETY_HEADROOM_BYTES: int = 2 * BYTES_PER_GIB
INTERACTIVE_MIN_COVERAGE_RATIO: float = 0.20

VALID_TIERS: Tuple[str, ...] = (
    "resident",
    "interactive_tiered",
    "async_task_tiered",
    "insufficient_ram",
)

# Canonical projection name mapping (supports gate/up/down and w1/w2/w3)
_PROJ_ALIASES: Dict[str, str] = {
    "gate_proj": "gate_proj",
    "up_proj": "up_proj",
    "down_proj": "down_proj",
    "w1": "gate_proj",
    "w3": "up_proj",
    "w2": "down_proj",
}

# Packed 3D switch_mlp / experts pattern:
#   e.g. language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight
#        model.layers.0.mlp.switch_mlp.down_proj.scales
_PACKED_RE = re.compile(
    r"^(?:.+\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\."
    r"(?:switch_mlp|experts)\."
    r"(gate_proj|up_proj|down_proj|w1|w2|w3)\."
    r"(weight|scales|biases)$"
)

# Unpacked per-expert pattern:
#   e.g. model.layers.0.mlp.experts.42.gate_proj.weight
_UNPACKED_RE = re.compile(
    r"^(?:.+\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\."
    r"experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj|w1|w2|w3)\."
    r"(weight|scales|biases)$"
)


class SsdMoeIndexError(ValueError):
    """Raised on path-security, SafeTensors header, bounds, or tier-plan errors."""


@dataclass(frozen=True)
class TensorSlice:
    """Exact byte slice within a canonical .safetensors file."""

    shard_path: str
    tensor_name: str
    dtype: str
    shape: Tuple[int, ...]
    file_offset: int
    nbytes: int
    is_packed_slice: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "shard_path": self.shard_path,
            "tensor_name": self.tensor_name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "file_offset": self.file_offset,
            "nbytes": self.nbytes,
            "is_packed_slice": self.is_packed_slice,
        }


@dataclass(frozen=True)
class _PackedTensorTemplate:
    """Compact descriptor for a packed 3D [E, ...] tensor enabling O(1) slicing."""

    shard_path: str
    tensor_name: str
    dtype: str
    num_experts: int
    slice_shape: Tuple[int, ...]
    base_file_offset: int
    expert_stride_bytes: int

    def slice_for_expert(self, expert_id: int) -> TensorSlice:
        if expert_id < 0 or expert_id >= self.num_experts:
            raise IndexError(
                f"expert_id {expert_id} out of range [0, {self.num_experts}) "
                f"for {self.tensor_name}"
            )
        return TensorSlice(
            shard_path=self.shard_path,
            tensor_name=f"{self.tensor_name}[{expert_id}]",
            dtype=self.dtype,
            shape=self.slice_shape,
            file_offset=self.base_file_offset + expert_id * self.expert_stride_bytes,
            nbytes=self.expert_stride_bytes,
            is_packed_slice=True,
        )


@dataclass(frozen=True)
class ProjectionSlices:
    """Weight plus optional quantization scales/biases slices for one projection."""

    weight: TensorSlice
    scales: Optional[TensorSlice] = None
    biases: Optional[TensorSlice] = None

    @property
    def nbytes(self) -> int:
        total = self.weight.nbytes
        if self.scales is not None:
            total += self.scales.nbytes
        if self.biases is not None:
            total += self.biases.nbytes
        return total

    def iter_slices(self) -> Tuple[TensorSlice, ...]:
        items = [self.weight]
        if self.scales is not None:
            items.append(self.scales)
        if self.biases is not None:
            items.append(self.biases)
        return tuple(items)


@dataclass(frozen=True)
class ExpertSlice:
    """All projection byte slices for a single (layer_idx, expert_id)."""

    layer_idx: int
    expert_id: int
    projections: Dict[str, ProjectionSlices]
    nbytes: int

    @property
    def gate_proj(self) -> Optional[ProjectionSlices]:
        return self.projections.get("gate_proj")

    @property
    def up_proj(self) -> Optional[ProjectionSlices]:
        return self.projections.get("up_proj")

    @property
    def down_proj(self) -> Optional[ProjectionSlices]:
        return self.projections.get("down_proj")

    def iter_slices(self) -> Tuple[TensorSlice, ...]:
        items: List[TensorSlice] = []
        for proj_name in sorted(self.projections.keys()):
            items.extend(self.projections[proj_name].iter_slices())
        return tuple(items)

    def to_dict(self) -> Dict[str, object]:
        projs: Dict[str, object] = {}
        for name in sorted(self.projections.keys()):
            proj = self.projections[name]
            projs[name] = {
                "weight": proj.weight.to_dict(),
                "scales": proj.scales.to_dict() if proj.scales is not None else None,
                "biases": proj.biases.to_dict() if proj.biases is not None else None,
                "nbytes": proj.nbytes,
            }
        return {
            "layer_idx": self.layer_idx,
            "expert_id": self.expert_id,
            "nbytes": self.nbytes,
            "projections": projs,
        }


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _reject_json_constant(token: str) -> Any:
    raise SsdMoeIndexError(f"Non-standard JSON constant in SafeTensors header: {token!r}")


def _assert_within_dir(real_path: str, real_root: str, *, original_path: str, label: str) -> None:
    """Verify real_path is strictly inside real_root."""
    try:
        common = os.path.commonpath([real_path, real_root])
    except ValueError as exc:
        raise SsdMoeIndexError(
            f"Path {original_path!r} resolves to {real_path!r}, outside {label} {real_root!r}"
        ) from exc
    if common != real_root or real_path == real_root:
        raise SsdMoeIndexError(
            f"Path {original_path!r} resolves to {real_path!r}, escaping {label} {real_root!r}"
        )


def _resolve_hf_blobs_dir(snapshot_dir: str) -> str:
    """Verify snapshot_dir is <hf-repo>/snapshots/<rev> and return canonical blobs/."""
    real_snapshot_dir = os.path.realpath(snapshot_dir)
    snapshots_parent = os.path.dirname(real_snapshot_dir)
    if os.path.basename(snapshots_parent) != "snapshots":
        raise SsdMoeIndexError(
            f"HF cache symlink rejected: {snapshot_dir!r} is not inside a 'snapshots/' directory"
        )
    hf_repo_root = os.path.dirname(snapshots_parent)
    blobs_candidate = os.path.join(hf_repo_root, "blobs")
    try:
        blobs_lstat = os.lstat(blobs_candidate)
    except OSError as exc:
        raise SsdMoeIndexError(
            f"HF cache symlink rejected: sibling blobs directory missing at {blobs_candidate!r}"
        ) from exc
    if stat.S_ISLNK(blobs_lstat.st_mode) or not stat.S_ISDIR(blobs_lstat.st_mode):
        raise SsdMoeIndexError(
            f"HF cache symlink rejected: {blobs_candidate!r} must be a real directory, not a symlink"
        )
    return os.path.realpath(blobs_candidate)


def _infer_allowed_root(model_dir: str, allowed_root: Optional[str]) -> str:
    """Determine the canonical root directory allowed for symlink targets."""
    if allowed_root is not None:
        return os.path.realpath(allowed_root)
    real_dir = os.path.realpath(model_dir)
    parent = os.path.dirname(real_dir)
    if os.path.basename(parent) == "snapshots":
        return os.path.dirname(parent)
    return real_dir


def validate_shard_path(
    path: str,
    *,
    allow_symlinks: bool = False,
    allow_hf_cache_symlinks: bool = False,
    allowed_root: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> Tuple[str, int]:
    """Validate shard path safety and return (canonical_realpath, file_size).

    Checks performed:
    1. os.lstat check: rejects non-existent paths, FIFOs, directories,
       sockets, device nodes, and symlinks when symlinks are not enabled.
    2. When allow_hf_cache_symlinks=True (and allow_symlinks=False),
       symlink targets are permitted ONLY if the containing directory is
       <hf-repo>/snapshots/<rev> and the resolved target lies strictly
       inside the real sibling <hf-repo>/blobs/ directory.
    3. When allow_symlinks=True, resolves realpath and enforces
       confinement within allowed_root (or inferred model root).
    4. os.stat check on resolved path requires a regular file (S_ISREG).
    """
    if not isinstance(path, str) or not path or "\x00" in path:
        raise SsdMoeIndexError(f"Invalid shard path: {path!r}")

    try:
        lst = os.lstat(path)
    except OSError as exc:
        raise SsdMoeIndexError(f"Cannot lstat shard {path!r}: {exc}") from exc

    is_link = stat.S_ISLNK(lst.st_mode)

    if is_link:
        if not allow_symlinks and not allow_hf_cache_symlinks:
            raise SsdMoeIndexError(
                f"Symlink shard rejected (allow_symlinks=False): {path!r}"
            )

        real_path = os.path.realpath(path)

        if allow_hf_cache_symlinks and not allow_symlinks:
            base_dir = model_dir if model_dir is not None else os.path.dirname(os.path.abspath(path))
            real_blobs = _resolve_hf_blobs_dir(base_dir)
            _assert_within_dir(
                real_path,
                real_blobs,
                original_path=path,
                label="HF cache blobs directory",
            )
            if allowed_root is not None:
                _assert_within_dir(
                    real_path,
                    os.path.realpath(allowed_root),
                    original_path=path,
                    label="allowed root",
                )
        else:
            if allowed_root is not None:
                real_root = os.path.realpath(allowed_root)
            elif model_dir is not None:
                real_root = _infer_allowed_root(model_dir, None)
            else:
                real_root = None
            if real_root is not None:
                _assert_within_dir(
                    real_path,
                    real_root,
                    original_path=path,
                    label="allowed root",
                )

        try:
            st = os.stat(real_path)
        except OSError as exc:
            raise SsdMoeIndexError(
                f"Cannot stat resolved shard {real_path!r}: {exc}"
            ) from exc

        if not stat.S_ISREG(st.st_mode):
            raise SsdMoeIndexError(
                f"Resolved shard {real_path!r} is not a regular file (mode={oct(st.st_mode)})"
            )
        file_size = st.st_size
    else:
        if not stat.S_ISREG(lst.st_mode):
            raise SsdMoeIndexError(
                f"Shard {path!r} is not a regular file (mode={oct(lst.st_mode)})"
            )
        real_path = os.path.realpath(path)
        if allowed_root is not None:
            _assert_within_dir(
                real_path,
                os.path.realpath(allowed_root),
                original_path=path,
                label="allowed root",
            )
        elif model_dir is not None:
            _assert_within_dir(
                real_path,
                os.path.realpath(model_dir),
                original_path=path,
                label="model directory",
            )
        file_size = lst.st_size

    if file_size < 0 or file_size > _MAX_OFF_T:
        raise SsdMoeIndexError(
            f"Shard file size {file_size} out of bounds for {real_path!r}"
        )

    return real_path, file_size


def _open_regular_readonly(real_path: str) -> Tuple[int, os.stat_result]:
    """Open a canonical regular file read-only with O_NONBLOCK + O_NOFOLLOW."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(real_path, flags)
    except OSError as exc:
        raise SsdMoeIndexError(f"Cannot open regular file {real_path!r}: {exc}") from exc

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise SsdMoeIndexError(
                f"Opened path {real_path!r} is not a regular file (mode={oct(fst.st_mode)})"
            )
    except Exception:
        os.close(fd)
        raise

    return fd, fst


def read_safetensors_header(
    real_path: str,
    file_size: Optional[int] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Read and validate only the JSON header of a canonical .safetensors file."""
    data_base, header, _ = _read_safetensors_header(real_path, file_size)
    return data_base, header


def _shard_fingerprint(file_stat: os.stat_result) -> Tuple[int, int, int, int]:
    return file_stat.st_dev, file_stat.st_ino, file_stat.st_size, file_stat.st_mtime_ns


def _read_safetensors_header(
    real_path: str,
    file_size: Optional[int] = None,
) -> Tuple[int, Dict[str, Any], os.stat_result]:
    fd, fst = _open_regular_readonly(real_path)
    fingerprint = _shard_fingerprint(fst)
    try:
        eff_size = fst.st_size if file_size is None else min(int(file_size), fst.st_size)
        if eff_size < 8 or eff_size > _MAX_OFF_T:
            raise SsdMoeIndexError(
                f"Truncated or invalid safetensors file ({eff_size} bytes): {real_path!r}"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                raise SsdMoeIndexError(
                    f"Short read on safetensors header length: {real_path!r}"
                )
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0:
                raise SsdMoeIndexError(
                    f"Empty safetensors header (header_len=0): {real_path!r}"
                )
            if header_len > MAX_HEADER_BYTES:
                raise SsdMoeIndexError(
                    f"Safetensors header_len={header_len} exceeds {MAX_HEADER_BYTES} byte cap: {real_path!r}"
                )
            if header_len > eff_size - 8:
                raise SsdMoeIndexError(
                    f"Safetensors header_len={header_len} exceeds file_size={eff_size}: {real_path!r}"
                )
            header_bytes = fh.read(header_len)
            if len(header_bytes) != header_len:
                raise SsdMoeIndexError(
                    f"Short read on safetensors header JSON: {real_path!r}"
                )
            if _shard_fingerprint(os.fstat(fh.fileno())) != fingerprint:
                raise SsdMoeIndexError(f"Shard changed while indexing: {real_path!r}")
    finally:
        if fd >= 0:
            os.close(fd)

    try:
        header_text = header_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SsdMoeIndexError(
            f"Safetensors header is not valid UTF-8 in {real_path!r}: {exc}"
        ) from exc

    try:
        header = json.loads(header_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise SsdMoeIndexError(
            f"Corrupt safetensors JSON header in {real_path!r}: {exc}"
        ) from exc

    if not isinstance(header, dict):
        raise SsdMoeIndexError(
            f"Safetensors header is not a JSON object: {real_path!r}"
        )

    data_base = 8 + header_len
    return data_base, header, fst


def _parse_tensor_entry(
    tensor_name: str,
    meta: object,
    *,
    data_base: int,
    file_size: int,
    real_path: str,
) -> Tuple[str, Tuple[int, ...], int, int]:
    """Validate one SafeTensors header entry and return (dtype, shape, start_off, nbytes)."""
    if not isinstance(meta, dict):
        raise SsdMoeIndexError(
            f"Malformed metadata entry for tensor {tensor_name!r} in {real_path!r}"
        )

    dtype = meta.get("dtype")
    raw_shape = meta.get("shape")
    raw_offsets = meta.get("data_offsets")

    if not isinstance(dtype, str) or not dtype:
        raise SsdMoeIndexError(
            f"Invalid or missing dtype for tensor {tensor_name!r} in {real_path!r}"
        )

    if not isinstance(raw_shape, list):
        raise SsdMoeIndexError(
            f"Invalid or missing shape for tensor {tensor_name!r} in {real_path!r}"
        )

    shape_list: List[int] = []
    for dim in raw_shape:
        if not _is_strict_int(dim) or dim < 0:
            raise SsdMoeIndexError(
                f"Invalid shape dimension {dim!r} for tensor {tensor_name!r} in {real_path!r}"
            )
        shape_list.append(dim)
    shape = tuple(shape_list)

    if not isinstance(raw_offsets, list) or len(raw_offsets) != 2:
        raise SsdMoeIndexError(
            f"Invalid data_offsets {raw_offsets!r} for tensor {tensor_name!r} in {real_path!r}"
        )

    start_off, end_off = raw_offsets
    if not _is_strict_int(start_off) or not _is_strict_int(end_off):
        raise SsdMoeIndexError(
            f"Non-integer data_offsets {raw_offsets!r} for tensor {tensor_name!r} in {real_path!r}"
        )

    if (
        start_off < 0
        or end_off < start_off
        or start_off > _MAX_OFF_T
        or end_off > _MAX_OFF_T
        or data_base + end_off > _MAX_OFF_T
        or data_base + end_off > file_size
    ):
        raise SsdMoeIndexError(
            f"Out-of-bounds tensor offsets [{start_off}, {end_off}] "
            f"for {tensor_name!r} in {real_path!r} (data_base={data_base}, file_size={file_size})"
        )

    nbytes = end_off - start_off
    dtype_nbytes = SAFETENSORS_DTYPE_NBYTES.get(dtype)
    if dtype_nbytes is not None:
        if 0 in shape:
            expected_bytes = 0
        else:
            elem_count = 1
            max_elems = file_size // dtype_nbytes
            for dim in shape:
                if dim > max_elems or elem_count > max_elems // dim:
                    raise SsdMoeIndexError(
                        f"Tensor shape overflow for {tensor_name!r}: shape={shape} dtype={dtype} "
                        f"exceeds file_size={file_size} in {real_path!r}"
                    )
                elem_count *= dim
            expected_bytes = elem_count * dtype_nbytes
        if expected_bytes != nbytes:
            raise SsdMoeIndexError(
                f"Byte length mismatch for {tensor_name!r}: "
                f"header={nbytes} vs shape*dtype={expected_bytes} in {real_path!r}"
            )

    return dtype, shape, start_off, nbytes


def _read_optional_config(
    model_dir: str,
    *,
    allow_symlinks: bool,
    allow_hf_cache_symlinks: bool,
    allowed_root: Optional[str],
) -> Dict[str, Any]:
    """Safely read optional config.json for quantization / routing metadata."""
    cfg_path = os.path.join(model_dir, "config.json")
    if not os.path.lexists(cfg_path):
        return {}

    real_cfg, cfg_size = validate_shard_path(
        cfg_path,
        allow_symlinks=allow_symlinks,
        allow_hf_cache_symlinks=allow_hf_cache_symlinks,
        allowed_root=allowed_root,
        model_dir=model_dir,
    )
    if cfg_size > _MAX_CONFIG_BYTES:
        return {}

    fd, fst = _open_regular_readonly(real_cfg)
    try:
        if fst.st_size > _MAX_CONFIG_BYTES:
            return {}
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(_MAX_CONFIG_BYTES + 1)
    except (OSError, SsdMoeIndexError):
        return {}
    finally:
        if fd >= 0:
            os.close(fd)

    if len(raw) > _MAX_CONFIG_BYTES:
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


@dataclass
class SafeTensorsExpertIndex:
    """Zero-copy byte-offset index for sharded MoE .safetensors checkpoints."""

    model_dir: str
    shard_paths: List[str]
    index_time_ms: float
    total_checkpoint_bytes: int
    pinned_dense_bytes: int
    expert_pool_bytes: int
    layout: str
    quant_bits: int = 4
    quant_group_size: int = 64
    quant_mode: str = "affine"
    hidden_size: Optional[int] = None
    moe_intermediate_size: Optional[int] = None
    num_experts_per_tok: Optional[int] = None
    extra_disk_bytes: int = 0
    _packed_layers: Dict[int, Dict[str, Dict[str, _PackedTensorTemplate]]] = field(
        default_factory=dict, repr=False
    )
    _unpacked_experts: Dict[Tuple[int, int], Dict[str, Dict[str, TensorSlice]]] = field(
        default_factory=dict, repr=False
    )
    _layer_expert_counts: Dict[int, int] = field(default_factory=dict, repr=False)
    _unpacked_layer_ids: Dict[int, Tuple[int, ...]] = field(default_factory=dict, repr=False)
    _entry_cache: Dict[Tuple[int, int], ExpertSlice] = field(
        default_factory=dict, repr=False
    )
    _shard_fingerprints: Dict[str, Tuple[int, int, int, int]] = field(
        default_factory=dict, repr=False
    )
    additive_expert_bias: Optional[str] = None

    def _shard_matches(self, path: str, file_stat: os.stat_result) -> bool:
        expected = self._shard_fingerprints.get(path)
        return expected is None or expected == _shard_fingerprint(file_stat)

    @property
    def shard_count(self) -> int:
        return len(self.shard_paths)

    @property
    def layer_indices(self) -> List[int]:
        return sorted(self._layer_expert_counts.keys())

    @property
    def num_layers(self) -> int:
        return len(self._layer_expert_counts)

    @property
    def num_experts_per_layer(self) -> int:
        if not self._layer_expert_counts:
            return 0
        return max(self._layer_expert_counts.values())

    @property
    def total_expert_slots(self) -> int:
        return sum(self._layer_expert_counts.values())

    @property
    def per_expert_bytes(self) -> int:
        if not self._layer_expert_counts:
            return 0
        first_layer = min(self._layer_expert_counts.keys())
        expert_ids = self.expert_ids_for_layer(first_layer)
        if not expert_ids:
            return 0
        return self.get_expert(first_layer, expert_ids[0]).nbytes

    def _active_expert_bytes(self, top_k: int) -> int:
        """Calculate the largest possible active expert set in any single layer."""
        largest = 0
        for layer, projections in self._packed_layers.items():
            expert_bytes = sum(
                part.expert_stride_bytes
                for parts in projections.values()
                for part in parts.values()
            )
            active = min(top_k, self._layer_expert_counts[layer])
            largest = max(largest, active * expert_bytes)

        for layer, ids in self._unpacked_layer_ids.items():
            sizes = (
                sum(
                    part.nbytes
                    for parts in self._unpacked_experts[(layer, eid)].values()
                    for part in parts.values()
                )
                for eid in ids
            )
            largest = max(largest, sum(heapq.nlargest(top_k, sizes)))
        return largest

    @property
    def max_expert_bytes(self) -> int:
        """Return the largest individual routed expert's stored size."""
        return self._active_expert_bytes(1)

    @property
    def expert_bytes(self) -> int:
        """Compatibility alias for per_expert_bytes."""
        return self.per_expert_bytes

    @property
    def total_expert_bytes(self) -> int:
        """Compatibility alias for expert_pool_bytes."""
        return self.expert_pool_bytes

    @property
    def non_expert_bytes(self) -> int:
        """Compatibility alias for pinned_dense_bytes."""
        return self.pinned_dense_bytes

    @property
    def expert_fraction(self) -> float:
        if self.total_checkpoint_bytes == 0:
            return 0.0
        return self.expert_pool_bytes / self.total_checkpoint_bytes

    def expert_ids_for_layer(self, layer_idx: int) -> Tuple[int, ...]:
        """Return sorted valid expert IDs for layer_idx."""
        if layer_idx in self._packed_layers:
            count = self._layer_expert_counts[layer_idx]
            return tuple(range(count))
        if layer_idx in self._unpacked_layer_ids:
            return self._unpacked_layer_ids[layer_idx]
        raise KeyError(f"Unknown MoE layer {layer_idx}")

    def has_expert(self, layer_idx: int, expert_id: int) -> bool:
        """Return True if (layer_idx, expert_id) exists in this index."""
        if layer_idx in self._packed_layers:
            count = self._layer_expert_counts.get(layer_idx, 0)
            return 0 <= expert_id < count
        return (layer_idx, expert_id) in self._unpacked_experts

    def get_expert(self, layer_idx: int, expert_id: int) -> ExpertSlice:
        """Return O(1) byte-offset descriptor for (layer_idx, expert_id)."""
        key = (layer_idx, expert_id)
        cached = self._entry_cache.get(key)
        if cached is not None:
            return cached

        projections: Dict[str, ProjectionSlices] = {}

        if layer_idx in self._packed_layers:
            for proj_name, parts in self._packed_layers[layer_idx].items():
                w_tpl = parts.get("weight")
                if w_tpl is None:
                    raise KeyError(
                        f"Missing weight template for layer={layer_idx} proj={proj_name}"
                    )
                s_tpl = parts.get("scales")
                b_tpl = parts.get("biases")
                projections[proj_name] = ProjectionSlices(
                    weight=w_tpl.slice_for_expert(expert_id),
                    scales=s_tpl.slice_for_expert(expert_id) if s_tpl is not None else None,
                    biases=b_tpl.slice_for_expert(expert_id) if b_tpl is not None else None,
                )
        elif key in self._unpacked_experts:
            for proj_name, parts in self._unpacked_experts[key].items():
                w_slice = parts.get("weight")
                if w_slice is None:
                    raise KeyError(
                        f"Missing weight slice for layer={layer_idx} expert={expert_id} proj={proj_name}"
                    )
                projections[proj_name] = ProjectionSlices(
                    weight=w_slice,
                    scales=parts.get("scales"),
                    biases=parts.get("biases"),
                )
        else:
            raise KeyError(f"Unknown expert ({layer_idx}, {expert_id})")

        nbytes = sum(p.nbytes for p in projections.values())
        entry = ExpertSlice(
            layer_idx=layer_idx,
            expert_id=expert_id,
            projections=projections,
            nbytes=nbytes,
        )
        self._entry_cache[key] = entry
        return entry

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_dir": self.model_dir,
            "layout": self.layout,
            "shard_count": self.shard_count,
            "index_time_ms": round(self.index_time_ms, 3),
            "extra_disk_bytes": self.extra_disk_bytes,
            "num_layers": self.num_layers,
            "num_experts_per_layer": self.num_experts_per_layer,
            "num_experts_per_tok": self.num_experts_per_tok,
            "total_expert_slots": self.total_expert_slots,
            "per_expert_bytes": self.per_expert_bytes,
            "pinned_dense_bytes": self.pinned_dense_bytes,
            "expert_pool_bytes": self.expert_pool_bytes,
            "total_checkpoint_bytes": self.total_checkpoint_bytes,
            "total_checkpoint_gb": round(self.total_checkpoint_bytes / BYTES_PER_GIB, 3),
            "expert_pool_gb": round(self.expert_pool_bytes / BYTES_PER_GIB, 3),
            "pinned_dense_gb": round(self.pinned_dense_bytes / BYTES_PER_GIB, 3),
            "expert_fraction_pct": round(self.expert_fraction * 100.0, 2),
            "quantization": {
                "bits": self.quant_bits,
                "group_size": self.quant_group_size,
                "mode": self.quant_mode,
            },
        }

    def summary(self) -> Dict[str, object]:
        """Return summary dictionary of indexed checkpoint layout and sizes."""
        return self.to_dict()

    @classmethod
    def from_directory(
        cls,
        model_dir: str,
        *,
        allow_symlinks: bool = False,
        allow_hf_cache_symlinks: bool = False,
        allowed_root: Optional[str] = None,
        shard_files: Optional[Sequence[str]] = None,
    ) -> "SafeTensorsExpertIndex":
        """Build an expert byte-offset index by parsing only .safetensors headers."""
        t0 = time.perf_counter()

        if not isinstance(model_dir, str) or not model_dir or "\x00" in model_dir:
            raise SsdMoeIndexError(f"Invalid model directory: {model_dir!r}")
        if not os.path.isdir(model_dir):
            raise SsdMoeIndexError(f"Model directory does not exist: {model_dir!r}")

        if shard_files is None:
            try:
                entries = sorted(os.listdir(model_dir))
            except OSError as exc:
                raise SsdMoeIndexError(
                    f"Cannot list model directory {model_dir!r}: {exc}"
                ) from exc
            raw_shards = [
                os.path.join(model_dir, fn)
                for fn in entries
                if fn.endswith(".safetensors")
            ]
        else:
            raw_shards = [
                p if os.path.isabs(p) else os.path.join(model_dir, p)
                for p in shard_files
            ]

        if not raw_shards:
            raise SsdMoeIndexError(f"No .safetensors files found in {model_dir!r}")

        validated: List[str] = []
        for sp in raw_shards:
            real_path, _ = validate_shard_path(
                sp,
                allow_symlinks=allow_symlinks,
                allow_hf_cache_symlinks=allow_hf_cache_symlinks,
                allowed_root=allowed_root,
                model_dir=model_dir,
            )
            validated.append(real_path)

        quant_bits = 4
        quant_group_size = 64
        quant_mode = "affine"
        hidden_size: Optional[int] = None
        moe_intermediate_size: Optional[int] = None
        num_experts_per_tok: Optional[int] = None

        cfg = _read_optional_config(
            model_dir,
            allow_symlinks=allow_symlinks,
            allow_hf_cache_symlinks=allow_hf_cache_symlinks,
            allowed_root=allowed_root,
        )
        if cfg:
            try:
                qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
                if isinstance(qcfg, dict):
                    if "bits" in qcfg:
                        quant_bits = int(qcfg["bits"])
                    if "group_size" in qcfg:
                        quant_group_size = int(qcfg["group_size"])
                    if "mode" in qcfg:
                        quant_mode = str(qcfg["mode"])
                tcfg = (
                    cfg.get("text_config")
                    if isinstance(cfg.get("text_config"), dict)
                    else cfg
                )
                if "hidden_size" in tcfg:
                    hidden_size = int(tcfg["hidden_size"])
                if "moe_intermediate_size" in tcfg:
                    moe_intermediate_size = int(tcfg["moe_intermediate_size"])
                if "num_experts_per_tok" in tcfg:
                    num_experts_per_tok = int(tcfg["num_experts_per_tok"])
            except (ValueError, TypeError):
                pass

        packed_layers: Dict[int, Dict[str, Dict[str, _PackedTensorTemplate]]] = {}
        packed_layer_counts: Dict[int, int] = {}
        unpacked_experts: Dict[Tuple[int, int], Dict[str, Dict[str, TensorSlice]]] = {}
        unpacked_layer_id_sets: Dict[int, set] = {}

        total_checkpoint_bytes = 0
        expert_pool_bytes = 0
        pinned_dense_bytes = 0
        additive_expert_bias = None
        saw_packed = False
        saw_unpacked = False

        shard_fingerprints: Dict[str, Tuple[int, int, int, int]] = {}
        for real_path in validated:
            data_base, header, header_stat = _read_safetensors_header(real_path)
            shard_fingerprints[real_path] = _shard_fingerprint(header_stat)
            file_size = header_stat.st_size
            total_checkpoint_bytes += file_size

            for tensor_name, meta in header.items():
                if tensor_name == "__metadata__":
                    continue

                dtype, shape, start_off, nbytes = _parse_tensor_entry(
                    tensor_name,
                    meta,
                    data_base=data_base,
                    file_size=file_size,
                    real_path=real_path,
                )

                m_unpacked = _UNPACKED_RE.match(tensor_name)
                if m_unpacked and len(shape) == 2:
                    layer_idx = int(m_unpacked.group(1))
                    expert_id = int(m_unpacked.group(2))
                    proj = _PROJ_ALIASES[m_unpacked.group(3)]
                    kind = m_unpacked.group(4)

                    proj_bucket = unpacked_experts.setdefault(
                        (layer_idx, expert_id), {}
                    ).setdefault(proj, {})
                    if kind in proj_bucket:
                        raise SsdMoeIndexError(
                            f"Duplicate unpacked expert tensor for layer={layer_idx} "
                            f"expert={expert_id} proj={proj} kind={kind}: {tensor_name!r}"
                        )
                    proj_bucket[kind] = TensorSlice(
                        shard_path=real_path,
                        tensor_name=tensor_name,
                        dtype=dtype,
                        shape=shape,
                        file_offset=data_base + start_off,
                        nbytes=nbytes,
                        is_packed_slice=False,
                    )
                    unpacked_layer_id_sets.setdefault(layer_idx, set()).add(expert_id)
                    expert_pool_bytes += nbytes
                    saw_unpacked = True
                    continue

                m_packed = _PACKED_RE.match(tensor_name)
                if m_packed and len(shape) == 3:
                    layer_idx = int(m_packed.group(1))
                    proj = _PROJ_ALIASES[m_packed.group(2)]
                    kind = m_packed.group(3)
                    num_experts = shape[0]
                    slice_shape = shape[1:]
                    if num_experts <= 0 or nbytes == 0 or nbytes % num_experts != 0:
                        raise SsdMoeIndexError(
                            f"Packed tensor {tensor_name!r} shape={shape} nbytes={nbytes} "
                            f"not evenly divisible by E={num_experts}"
                        )
                    existing_count = packed_layer_counts.get(layer_idx)
                    if existing_count is not None and existing_count != num_experts:
                        raise SsdMoeIndexError(
                            f"Inconsistent num_experts in layer {layer_idx}: "
                            f"{existing_count} vs {num_experts} ({tensor_name!r})"
                        )
                    packed_layer_counts[layer_idx] = num_experts

                    proj_bucket = packed_layers.setdefault(layer_idx, {}).setdefault(
                        proj, {}
                    )
                    if kind in proj_bucket:
                        raise SsdMoeIndexError(
                            f"Duplicate packed expert tensor for layer={layer_idx} "
                            f"proj={proj} kind={kind}: {tensor_name!r}"
                        )

                    expert_stride_bytes = nbytes // num_experts
                    proj_bucket[kind] = _PackedTensorTemplate(
                        shard_path=real_path,
                        tensor_name=tensor_name,
                        dtype=dtype,
                        num_experts=num_experts,
                        slice_shape=slice_shape,
                        base_file_offset=data_base + start_off,
                        expert_stride_bytes=expert_stride_bytes,
                    )
                    expert_pool_bytes += nbytes
                    saw_packed = True
                    continue

                if additive_expert_bias is None and tensor_name.endswith(".bias"):
                    projection_weight = tensor_name.removesuffix(".bias") + ".weight"
                    if _PACKED_RE.match(projection_weight) or _UNPACKED_RE.match(projection_weight):
                        additive_expert_bias = tensor_name
                pinned_dense_bytes += nbytes

        mixed_same_layers = sorted(
            set(packed_layers.keys()) & set(unpacked_layer_id_sets.keys())
        )
        if mixed_same_layers:
            raise SsdMoeIndexError(
                "Mixed packed and unpacked expert tensors on the same layer(s): "
                f"{mixed_same_layers}"
            )

        for layer_idx, projs in sorted(packed_layers.items()):
            for proj_name, parts in sorted(projs.items()):
                if "weight" not in parts:
                    present = ", ".join(sorted(parts.keys()))
                    raise SsdMoeIndexError(
                        f"Missing weight tensor for packed expert projection "
                        f"layer={layer_idx} proj={proj_name} (found: {present})"
                    )

        for (layer_idx, expert_id), projs in sorted(unpacked_experts.items()):
            for proj_name, parts in sorted(projs.items()):
                if "weight" not in parts:
                    present = ", ".join(sorted(parts.keys()))
                    raise SsdMoeIndexError(
                        f"Missing weight tensor for unpacked expert projection "
                        f"layer={layer_idx} expert={expert_id} proj={proj_name} "
                        f"(found: {present})"
                    )

        unpacked_layer_ids: Dict[int, Tuple[int, ...]] = {
            lidx: tuple(sorted(eids))
            for lidx, eids in unpacked_layer_id_sets.items()
        }
        layer_expert_counts: Dict[int, int] = dict(packed_layer_counts)
        for lidx, eids in unpacked_layer_ids.items():
            layer_expert_counts[lidx] = len(eids)

        if saw_packed and saw_unpacked:
            layout = "mixed"
        elif saw_packed:
            layout = "packed_3d_switch_mlp"
        elif saw_unpacked:
            layout = "unpacked_per_expert"
        else:
            layout = "none"

        index_time_ms = (time.perf_counter() - t0) * 1000.0

        return cls(
            model_dir=os.path.abspath(model_dir),
            shard_paths=validated,
            index_time_ms=index_time_ms,
            total_checkpoint_bytes=total_checkpoint_bytes,
            pinned_dense_bytes=pinned_dense_bytes,
            expert_pool_bytes=expert_pool_bytes,
            layout=layout,
            quant_bits=quant_bits,
            quant_group_size=quant_group_size,
            quant_mode=quant_mode,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_experts_per_tok=num_experts_per_tok,
            extra_disk_bytes=0,
            _packed_layers=packed_layers,
            _unpacked_experts=unpacked_experts,
            _layer_expert_counts=layer_expert_counts,
            _unpacked_layer_ids=unpacked_layer_ids,
            _shard_fingerprints=shard_fingerprints,
            additive_expert_bias=additive_expert_bias,
        )


@dataclass(frozen=True)
class SsdMoeTierPlan:
    """Deterministic Unified-RAM budget and serving-tier classification."""

    tier: str
    usable_ram_bytes: int
    pinned_dense_bytes: int
    expert_pool_bytes: int
    kv_reserve_bytes: int
    safety_headroom_bytes: int
    ram_budget_bytes: int
    coverage_ratio: float
    per_expert_bytes: int
    max_resident_experts: int
    total_expert_slots: int
    interactive_min_coverage: float
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "tier": self.tier,
            "usable_ram_bytes": self.usable_ram_bytes,
            "pinned_dense_bytes": self.pinned_dense_bytes,
            "expert_pool_bytes": self.expert_pool_bytes,
            "kv_reserve_bytes": self.kv_reserve_bytes,
            "safety_headroom_bytes": self.safety_headroom_bytes,
            "ram_budget_bytes": self.ram_budget_bytes,
            "coverage_ratio": round(self.coverage_ratio, 6),
            "coverage_pct": round(self.coverage_ratio * 100.0, 2),
            "per_expert_bytes": self.per_expert_bytes,
            "max_resident_experts": self.max_resident_experts,
            "total_expert_slots": self.total_expert_slots,
            "interactive_min_coverage": self.interactive_min_coverage,
            "reason": self.reason,
        }


def plan_ssd_moe_budget(
    index: SafeTensorsExpertIndex,
    usable_ram_bytes: int,
    kv_reserve_bytes: int = DEFAULT_KV_RESERVE_BYTES,
    safety_headroom_bytes: int = DEFAULT_SAFETY_HEADROOM_BYTES,
    *,
    interactive_min_coverage: float = INTERACTIVE_MIN_COVERAGE_RATIO,
) -> SsdMoeTierPlan:
    """Classify a checkpoint into one of 4 deterministic memory tiers.

    Tiers:
    - resident: Pinned dense + KV reserve + safety headroom + entire expert
      pool fit within usable_ram_bytes (coverage_ratio == 1.0).
    - interactive_tiered: Expert pool exceeds remaining RAM, but remaining
      ram_budget_bytes covers at least interactive_min_coverage (default 20%)
      of expert_pool_bytes and holds at least one active token's experts.
    - async_task_tiered: Pinned dense + reserves fit and remaining RAM holds
      at least one active token's routed experts, with coverage below
      interactive_min_coverage (best suited for async tasks batching).
    - insufficient_ram: Usable RAM cannot fit pinned dense weights +
      reserves, or remaining expert budget cannot fit one active step.
    """
    if not isinstance(index, SafeTensorsExpertIndex):
        raise SsdMoeIndexError(
            f"index must be a SafeTensorsExpertIndex, got {type(index).__name__}"
        )

    for arg_name, arg_val in (
        ("usable_ram_bytes", usable_ram_bytes),
        ("kv_reserve_bytes", kv_reserve_bytes),
        ("safety_headroom_bytes", safety_headroom_bytes),
    ):
        if not _is_strict_int(arg_val) or arg_val < 0:
            raise SsdMoeIndexError(
                f"{arg_name} must be a non-negative integer, got {arg_val!r}"
            )

    if (
        isinstance(interactive_min_coverage, bool)
        or not isinstance(interactive_min_coverage, (int, float))
        or not math.isfinite(interactive_min_coverage)
        or interactive_min_coverage <= 0.0
        or interactive_min_coverage > 1.0
    ):
        raise SsdMoeIndexError(
            "interactive_min_coverage must be a finite float in (0.0, 1.0], "
            f"got {interactive_min_coverage!r}"
        )

    pinned_dense_bytes = index.pinned_dense_bytes
    expert_pool_bytes = index.expert_pool_bytes
    per_expert_bytes = index.per_expert_bytes
    total_expert_slots = index.total_expert_slots

    fixed_bytes = pinned_dense_bytes + kv_reserve_bytes + safety_headroom_bytes
    raw_budget_bytes = usable_ram_bytes - fixed_bytes
    ram_budget_bytes = max(0, raw_budget_bytes)

    if raw_budget_bytes < 0:
        tier = "insufficient_ram"
        coverage_ratio = 0.0
        max_resident_experts = 0
        reason = (
            f"Usable RAM ({usable_ram_bytes} B) cannot fit pinned dense weights + "
            f"KV reserve + headroom ({fixed_bytes} B)."
        )
    elif expert_pool_bytes == 0:
        tier = "resident"
        coverage_ratio = 1.0
        max_resident_experts = 0
        reason = "No routed MoE experts; entire checkpoint fits in Unified RAM."
    elif ram_budget_bytes >= expert_pool_bytes:
        tier = "resident"
        coverage_ratio = 1.0
        max_resident_experts = total_expert_slots
        reason = "Full checkpoint (pinned dense + all routed experts) fits in Unified RAM."
    else:
        coverage_ratio = ram_budget_bytes / expert_pool_bytes
        max_resident_experts = (
            min(total_expert_slots, ram_budget_bytes // per_expert_bytes)
            if per_expert_bytes > 0
            else 0
        )
        min_active_experts = max(1, index.num_experts_per_tok or 1)
        active_expert_bytes = index._active_expert_bytes(min_active_experts)
        if ram_budget_bytes < active_expert_bytes:
            tier = "insufficient_ram"
            reason = (
                f"Remaining expert RAM budget ({ram_budget_bytes} B) cannot fit "
                f"the largest active set of routed experts ({active_expert_bytes} B)."
            )
        elif coverage_ratio >= float(interactive_min_coverage):
            tier = "interactive_tiered"
            reason = (
                f"Expert RAM budget covers {coverage_ratio * 100.0:.1f}% of expert pool "
                f"(>= {interactive_min_coverage * 100.0:.0f}% interactive threshold)."
            )
        else:
            tier = "async_task_tiered"
            reason = (
                f"Expert RAM budget covers {coverage_ratio * 100.0:.1f}% of expert pool "
                f"(< {interactive_min_coverage * 100.0:.0f}% interactive threshold); "
                "route to async tasks tier."
            )

    return SsdMoeTierPlan(
        tier=tier,
        usable_ram_bytes=usable_ram_bytes,
        pinned_dense_bytes=pinned_dense_bytes,
        expert_pool_bytes=expert_pool_bytes,
        kv_reserve_bytes=kv_reserve_bytes,
        safety_headroom_bytes=safety_headroom_bytes,
        ram_budget_bytes=ram_budget_bytes,
        coverage_ratio=coverage_ratio,
        per_expert_bytes=per_expert_bytes,
        max_resident_experts=max_resident_experts,
        total_expert_slots=total_expert_slots,
        interactive_min_coverage=float(interactive_min_coverage),
        reason=reason,
    )
