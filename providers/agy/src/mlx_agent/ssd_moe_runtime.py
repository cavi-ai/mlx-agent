"""Source-bound MLX-LM SSD-MoE worker runtime and pinned-only model loader.

Stdlib-only at import time: importing this module never imports mlx or
mlx_lm and never touches the GPU. All MLX and MLX-LM imports occur lazily
inside load_ssd_moe_model() and main() after source-fingerprint verification.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import re
import stat
import struct
import sys
import threading
from collections import deque
from concurrent.futures import Future, wait as wait_futures
from pathlib import Path
from typing import Any, Callable, Deque, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

if __package__:
    from .prefill_runtime import can_wrap_runtime
    from .ssd_moe_index import (
        MAX_HEADER_BYTES,
        SafeTensorsExpertIndex,
        SsdMoeIndexError,
        TensorSlice,
        _parse_tensor_entry,
        _reject_json_constant,
    )
    from .ssd_moe_streamer import (
        DEFAULT_IO_WORKERS,
        DEFAULT_PROBATION_RATIO,
        ExpertStreamer,
        StreamedSwitchGLU,
        _bytes_to_mlx_tensor,
        pread_exact,
    )
else:
    _src_root = str(Path(__file__).resolve().parent.parent)
    if _src_root not in sys.path:
        sys.path.insert(0, _src_root)
    from mlx_agent.prefill_runtime import can_wrap_runtime
    from mlx_agent.ssd_moe_index import (
        MAX_HEADER_BYTES,
        SafeTensorsExpertIndex,
        SsdMoeIndexError,
        TensorSlice,
        _parse_tensor_entry,
        _reject_json_constant,
    )
    from mlx_agent.ssd_moe_streamer import (
        DEFAULT_IO_WORKERS,
        DEFAULT_PROBATION_RATIO,
        ExpertStreamer,
        StreamedSwitchGLU,
        _bytes_to_mlx_tensor,
        pread_exact,
    )

__all__ = [
    "SOURCE_FILES",
    "VERSION_PACKAGES",
    "LayerPrefetchPredictor",
    "SsdMoeRuntimeError",
    "can_wrap_runtime",
    "identity",
    "is_routed_expert_tensor_name",
    "patch_mlx_lm_moe_model",
    "load_ssd_moe_model",
    "main",
]

_MAX_OFF_T: int = (1 << 63) - 1
_SUPPORTED_MLX_DTYPES: FrozenSet[str] = frozenset({
    "BOOL",
    "U8",
    "I8",
    "U16",
    "I16",
    "U32",
    "I32",
    "U64",
    "I64",
    "F16",
    "BF16",
    "F32",
})


class SsdMoeRuntimeError(RuntimeError):
    """Raised on SSD-MoE runtime invariant, shard verification, or pinned load errors."""


class LayerPrefetchPredictor:
    """Thread-safe sliding-window predictor of per-layer recent/hot experts.

    Pure stdlib and deterministic: ranks candidates for *layer_idx* by recent
    frequency (descending), most-recently-seen step (descending), and expert ID
    (ascending). External cache-check predicates run outside the internal lock.
    """

    def __init__(self, *, window_size: int = 32) -> None:
        if not _is_strict_int(window_size) or window_size < 1:
            raise ValueError(
                f"window_size must be a positive integer, got {window_size!r}"
            )
        self.window_size: int = window_size
        self._lock = threading.Lock()
        self._history: Dict[int, Deque[Tuple[int, ...]]] = {}
        self._counts: Dict[int, Dict[int, int]] = {}
        self._last_seen: Dict[int, Dict[int, int]] = {}
        self._step: Dict[int, int] = {}

    def record(self, layer_idx: int, expert_ids: Iterable[int]) -> None:
        """Record observed unique expert IDs for *layer_idx*."""
        unique = tuple(dict.fromkeys(int(eid) for eid in expert_ids))
        if not unique:
            return
        lidx = int(layer_idx)
        with self._lock:
            history = self._history.setdefault(lidx, deque())
            counts = self._counts.setdefault(lidx, {})
            last_seen = self._last_seen.setdefault(lidx, {})
            step = self._step.get(lidx, 0) + 1
            self._step[lidx] = step

            if len(history) >= self.window_size:
                oldest = history.popleft()
                for old_eid in oldest:
                    rem = counts.get(old_eid, 0) - 1
                    if rem <= 0:
                        counts.pop(old_eid, None)
                        last_seen.pop(old_eid, None)
                    else:
                        counts[old_eid] = rem

            history.append(unique)
            for eid in unique:
                counts[eid] = counts.get(eid, 0) + 1
                last_seen[eid] = step

    def predict(
        self,
        layer_idx: int,
        limit: int,
        *,
        is_cached: Optional[Callable[[int], bool]] = None,
    ) -> List[int]:
        """Predict up to *limit* experts (skipping cached ones if *is_cached* is given)."""
        if not _is_strict_int(limit) or limit <= 0:
            return []
        lidx = int(layer_idx)
        with self._lock:
            counts = self._counts.get(lidx)
            if not counts:
                return []
            last_seen = self._last_seen[lidx]
            ranked = sorted(
                counts.keys(),
                key=lambda eid: (-counts[eid], -last_seen[eid], eid),
            )
        if is_cached is None:
            return ranked[:limit]
        selected: List[int] = []
        for eid in ranked:
            if is_cached(eid):
                continue
            selected.append(eid)
            if len(selected) >= limit:
                break
        return selected

    def reset(self) -> None:
        """Clear all recorded per-layer routing history."""
        with self._lock:
            self._history.clear()
            self._counts.clear()
            self._last_seen.clear()
            self._step.clear()

VERSION_PACKAGES: Tuple[str, ...] = ("mlx", "mlx-metal", "mlx-lm")
SOURCE_FILES: Tuple[str, ...] = (
    "ssd_moe_runtime.py",
    "ssd_moe_index.py",
    "ssd_moe_streamer.py",
)

# Exact 1-to-1 match with SafeTensorsExpertIndex routed-expert tensor patterns.
# Never matches shared_expert / shared_experts / routers / dense MLP / attention.
_ROUTED_PACKED_RE = re.compile(
    r"^(?:.+\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\."
    r"(?:switch_mlp|experts)\."
    r"(gate_proj|up_proj|down_proj|w1|w2|w3)\."
    r"(weight|scales|biases)$"
)
_ROUTED_UNPACKED_RE = re.compile(
    r"^(?:.+\.)?layers\.(\d+)\.(?:mlp|block_sparse_moe|feed_forward)\."
    r"experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj|w1|w2|w3)\."
    r"(weight|scales|biases)$"
)


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def identity() -> Dict[str, Any]:
    """Read source/dependency identities without importing MLX or touching the GPU."""
    versions: Dict[str, Optional[str]] = {}
    for name in VERSION_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    root = Path(__file__).resolve().parent
    sources = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }
    facts: Dict[str, Any] = {
        "name": "ssd-moe-runtime-v1",
        "versions": versions,
        "sources": sources,
    }
    facts["fingerprint"] = hashlib.sha256(
        json.dumps(facts, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return facts


def is_routed_expert_tensor_name(name: str) -> bool:
    """Return True iff *name* is a routed MoE expert tensor streamed from SSD.

    Matches packed switch_mlp / experts 3D tensors and unpacked experts.<idx>
    tensors across mlp, block_sparse_moe, and feed_forward containers.
    Explicitly never matches shared_expert, shared_experts, routers (gate),
    dense MLP layers, attention, norms, or embeddings so all non-routed
    weights remain pinned in MLX unified RAM.
    """
    if not isinstance(name, str) or not name:
        return False
    if "shared_expert" in name:
        return False
    return bool(_ROUTED_PACKED_RE.match(name) or _ROUTED_UNPACKED_RE.match(name))


def _resolve_model_layers(model: Any) -> Optional[Sequence[Any]]:
    """Locate the transformer decoder layers sequence on an MLX-LM model."""
    candidates = (
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
        getattr(
            getattr(getattr(model, "language_model", None), "model", None),
            "layers",
            None,
        ),
    )
    for layers in candidates:
        if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes)):
            return layers
    return None


def _is_switch_glu_like(module: Any) -> bool:
    if isinstance(module, StreamedSwitchGLU):
        return True
    return (
        module is not None
        and hasattr(module, "gate_proj")
        and hasattr(module, "up_proj")
        and hasattr(module, "down_proj")
    )


def patch_mlx_lm_moe_model(
    model: Any,
    streamer: ExpertStreamer,
    *,
    bits: Optional[int] = 4,
    group_size: Optional[int] = 64,
    mode: Optional[str] = "affine",
    quantization: Optional[Dict[str, Any]] = None,
    prefetch_predictor: Optional[Any] = None,
) -> int:
    """Replace routed MoE switch_mlp modules with StreamedSwitchGLU.

    Preserves non-MoE dense layers, routers (gate), and shared_expert /
    shared_experts modules untouched. Wires a shared LayerPrefetchPredictor
    across all patched MoE layers with next_layer_idx pointing to the next
    patched MoE layer (and None on the final patched layer). Returns the
    number of patched layers.
    """
    if not isinstance(streamer, ExpertStreamer):
        raise TypeError(
            f"streamer must be an ExpertStreamer, got {type(streamer).__name__}"
        )
    layers = _resolve_model_layers(model)
    if layers is None:
        return 0

    indexed_layers = set(streamer.index.layer_indices)
    predictor = (
        prefetch_predictor
        if prefetch_predictor is not None
        else LayerPrefetchPredictor()
    )
    named_modules = getattr(model, "named_modules", None)
    module_paths = (
        {id(module): name for name, module in named_modules()}
        if quantization and callable(named_modules)
        else {}
    )

    def replacement(current: Any, layer_idx: int) -> StreamedSwitchGLU:
        path = module_paths.get(id(current))
        overrides = {}
        if path is not None and quantization is not None:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                settings = quantization.get(f"{path}.{projection}")
                if isinstance(settings, dict):
                    # MLX passes override dictionaries directly to SwitchLinear.to_quantized.
                    overrides[projection] = (
                        int(settings.get("bits", 4)),
                        int(settings.get("group_size", 64)),
                        str(settings.get("mode", "affine")),
                    )
        return StreamedSwitchGLU(
            streamer, layer_idx, bits=bits, group_size=group_size, mode=mode,
            max_experts_per_batch=streamer.io_workers,
            projection_quantization=overrides,
            prefetch_predictor=predictor,
        )

    patched_switches: List[StreamedSwitchGLU] = []

    for layer_idx, layer in enumerate(layers):
        if layer_idx not in indexed_layers:
            continue

        new_switch: Optional[StreamedSwitchGLU] = None
        for attr in ("mlp", "block_sparse_moe", "feed_forward"):
            container = getattr(layer, attr, None)
            if container is None:
                continue
            switch = getattr(container, "switch_mlp", None)
            if switch is not None:
                new_switch = replacement(switch, layer_idx)
                container.switch_mlp = new_switch
                break
            experts = getattr(container, "experts", None)
            if _is_switch_glu_like(experts):
                new_switch = replacement(experts, layer_idx)
                container.experts = new_switch
                break

        if new_switch is None:
            switch = getattr(layer, "switch_mlp", None)
            if switch is not None:
                new_switch = replacement(switch, layer_idx)
                layer.switch_mlp = new_switch

        if new_switch is not None:
            patched_switches.append(new_switch)

    for pos in range(len(patched_switches) - 1):
        patched_switches[pos].next_layer_idx = patched_switches[pos + 1].layer_idx

    return len(patched_switches)


def _read_verified_safetensors_header(
    fd: int,
    shard_path: str,
    file_size: int,
) -> Tuple[int, Dict[str, Any]]:
    """Read and validate a SafeTensors JSON header directly from a verified FD."""
    if file_size < 8 or file_size > _MAX_OFF_T:
        raise SsdMoeIndexError(
            f"Truncated or invalid safetensors file ({file_size} bytes): {shard_path!r}"
        )
    try:
        raw_len = pread_exact(fd, 8, 0)
    except (EOFError, OSError) as exc:
        raise SsdMoeIndexError(
            f"Short read on safetensors header length: {shard_path!r}"
        ) from exc
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len == 0:
        raise SsdMoeIndexError(
            f"Empty safetensors header (header_len=0): {shard_path!r}"
        )
    if header_len > MAX_HEADER_BYTES:
        raise SsdMoeIndexError(
            f"Safetensors header_len={header_len} exceeds {MAX_HEADER_BYTES} byte cap: {shard_path!r}"
        )
    if header_len > file_size - 8:
        raise SsdMoeIndexError(
            f"Safetensors header_len={header_len} exceeds file_size={file_size}: {shard_path!r}"
        )
    try:
        header_bytes = pread_exact(fd, header_len, 8)
    except (EOFError, OSError) as exc:
        raise SsdMoeIndexError(
            f"Short read on safetensors header JSON: {shard_path!r}"
        ) from exc
    try:
        header_text = header_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SsdMoeIndexError(
            f"Safetensors header is not valid UTF-8 in {shard_path!r}: {exc}"
        ) from exc
    try:
        header = json.loads(header_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise SsdMoeIndexError(
            f"Corrupt safetensors JSON header in {shard_path!r}: {exc}"
        ) from exc
    if not isinstance(header, dict):
        raise SsdMoeIndexError(
            f"Safetensors header is not a JSON object: {shard_path!r}"
        )
    return 8 + header_len, header


def _drain_pending_futures(
    pending: List[Optional[Tuple[TensorSlice, Future[bytes]]]],
) -> None:
    """Cancel queued shard reads and wait for all active worker reads to exit."""
    active = [item[1] for item in pending if item is not None]
    pending.clear()
    # An executor can remove a cancelled job from its queue without notifying wait().
    wait_futures([future for future in active if not future.cancel()])


def _load_pinned_weights(
    index: SafeTensorsExpertIndex,
    streamer: Optional[ExpertStreamer] = None,
) -> Dict[str, Any]:
    """Load only non-routed-expert tensors from TOCTOU-verified shards via pread.

    When *streamer* provides a multi-worker executor, raw pread_exact reads run
    in bounded batches on worker threads (pure bytes only) while
    _bytes_to_mlx_tensor runs strictly on the calling thread. All shard futures
    are drained/cancelled before post-load os.fstat(fd) TOCTOU verification and
    before os.close(fd).

    Never falls back to mx.load(shard_path), which would materialize routed MoE
    expert weights into unified RAM. Fails closed on shard mismatch, non-regular
    files, corrupt headers/entries, or unsupported dtypes.
    """
    executor = None
    max_workers = 1
    if streamer is not None:
        if getattr(streamer, "is_closed", False):
            raise SsdMoeRuntimeError("ExpertStreamer is closed")
        cand_executor = getattr(streamer, "_executor", None)
        io_workers = getattr(streamer, "io_workers", 1)
        if cand_executor is not None and _is_strict_int(io_workers) and io_workers > 1:
            executor = cand_executor
            max_workers = io_workers

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    pinned_weights: Dict[str, Any] = {}
    for shard_path in dict.fromkeys(index.shard_paths):
        try:
            fd = os.open(shard_path, open_flags)
        except OSError as exc:
            raise SsdMoeIndexError(
                f"Cannot open shard {shard_path!r}: {exc}"
            ) from exc
        pending: List[Optional[Tuple[TensorSlice, Future[bytes]]]] = []
        try:
            shard_stat = os.fstat(fd)
            if not stat.S_ISREG(shard_stat.st_mode):
                raise SsdMoeIndexError(
                    f"Shard path is not a regular file: {shard_path!r} "
                    f"(mode={oct(shard_stat.st_mode)})"
                )
            if not index._shard_matches(shard_path, shard_stat):
                raise SsdMoeRuntimeError(
                    f"Shard changed since indexing: {shard_path!r}"
                )
            file_size = shard_stat.st_size
            data_base, header = _read_verified_safetensors_header(
                fd, shard_path, file_size
            )
            slices: List[TensorSlice] = []
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                dtype, shape, start_off, nbytes = _parse_tensor_entry(
                    name,
                    meta,
                    data_base=data_base,
                    file_size=file_size,
                    real_path=shard_path,
                )
                if is_routed_expert_tensor_name(name):
                    continue
                if dtype not in _SUPPORTED_MLX_DTYPES:
                    raise SsdMoeRuntimeError(
                        f"Unsupported safetensors dtype {dtype!r} for pinned tensor "
                        f"{name!r} in {shard_path!r}"
                    )
                slices.append(
                    TensorSlice(
                        shard_path=shard_path,
                        tensor_name=name,
                        dtype=dtype,
                        shape=shape,
                        file_offset=data_base + start_off,
                        nbytes=nbytes,
                    )
                )

            if executor is not None and len(slices) > 1:
                for start in range(0, len(slices), max_workers):
                    batch = slices[start : start + max_workers]
                    for tslice in batch:
                        fut = executor.submit(
                            pread_exact, fd, tslice.nbytes, tslice.file_offset
                        )
                        pending.append((tslice, fut))
                    for i in range(len(pending)):
                        item = pending[i]
                        assert item is not None
                        tslice, fut = item
                        try:
                            raw = fut.result()
                        except (EOFError, OSError, ValueError) as exc:
                            raise SsdMoeRuntimeError(
                                f"Failed to read pinned tensor {tslice.tensor_name!r} "
                                f"from {shard_path!r}: {exc}"
                            ) from exc
                        pending[i] = None
                        try:
                            pinned_weights[tslice.tensor_name] = _bytes_to_mlx_tensor(
                                raw, tslice
                            )
                        except ValueError as exc:
                            raise SsdMoeRuntimeError(
                                f"Unsupported dtype or corrupt pinned tensor {tslice.tensor_name!r} "
                                f"(dtype={tslice.dtype!r}, shape={tslice.shape!r}) "
                                f"in {shard_path!r}: {exc}"
                            ) from exc
                        del raw
                    pending.clear()
            else:
                for tslice in slices:
                    try:
                        raw = pread_exact(fd, tslice.nbytes, tslice.file_offset)
                    except (EOFError, OSError, ValueError) as exc:
                        raise SsdMoeRuntimeError(
                            f"Failed to read pinned tensor {tslice.tensor_name!r} "
                            f"from {shard_path!r}: {exc}"
                        ) from exc
                    try:
                        pinned_weights[tslice.tensor_name] = _bytes_to_mlx_tensor(
                            raw, tslice
                        )
                    except ValueError as exc:
                        raise SsdMoeRuntimeError(
                            f"Unsupported dtype or corrupt pinned tensor {tslice.tensor_name!r} "
                            f"(dtype={tslice.dtype!r}, shape={tslice.shape!r}) "
                            f"in {shard_path!r}: {exc}"
                        ) from exc
                    del raw

            # All shard futures are already completed before post-load TOCTOU fstat.
            _drain_pending_futures(pending)
            if not index._shard_matches(shard_path, os.fstat(fd)):
                raise SsdMoeRuntimeError(
                    f"Shard changed while loading pinned weights: {shard_path!r}"
                )
        finally:
            _drain_pending_futures(pending)
            os.close(fd)
    return pinned_weights


def _resolve_quantization_config(config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    quantization = config.get("quantization")
    if isinstance(quantization, dict):
        return quantization

    qcfg = config.get("quantization_config")
    if not isinstance(qcfg, dict):
        return None

    quant_method = qcfg.get("quant_method")
    if quant_method == "mxfp4":
        resolved = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
        config["quantization"] = resolved
        config["quantization_config"] = resolved
        return resolved
    if quant_method == "compressed-tensors":
        resolved = {"group_size": 32, "bits": 4, "mode": "affine"}
        config["quantization"] = resolved
        config["quantization_config"] = resolved
        return resolved
    if "bits" in qcfg and "group_size" in qcfg:
        return qcfg
    return None


def load_ssd_moe_model(
    model_path: str | os.PathLike[str],
    *,
    expert_memory_bytes: int,
    io_workers: int = DEFAULT_IO_WORKERS,
    allow_hf_cache_symlinks: bool = False,
    probation_ratio: float = DEFAULT_PROBATION_RATIO,
    tokenizer_config: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    adapter_path: Optional[str] = None,
    lazy: bool = False,
    revision: Optional[str] = None,
) -> Tuple[Any, Any, ExpertStreamer]:
    """Load an MLX-LM MoE model with pinned dense weights and SSD-streamed experts.

    Returns (model, tokenizer, streamer). Routed expert tensors are never
    loaded into MLX unified RAM; on any initialization error, the opened
    ExpertStreamer (and all persistent shard FDs) is closed before raising.
    """
    if not _is_strict_int(expert_memory_bytes) or expert_memory_bytes < 0:
        raise ValueError(
            f"expert_memory_bytes must be a non-negative integer, got {expert_memory_bytes!r}"
        )
    if adapter_path is not None:
        raise ValueError("SSD-MoE runtime does not support adapter_path")

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import utils as mlx_lm_utils

    raw_path = os.fspath(model_path)
    candidate_dir = Path(raw_path)
    if candidate_dir.exists():
        resolved_dir = candidate_dir
    else:
        resolved_dir = Path(mlx_lm_utils._download(raw_path, revision=revision))

    index = SafeTensorsExpertIndex.from_directory(
        str(resolved_dir),
        allow_symlinks=False,
        allow_hf_cache_symlinks=bool(allow_hf_cache_symlinks),
    )
    if index.num_layers == 0:
        raise ValueError(
            f"Model directory {str(resolved_dir)!r} contains no indexed routed MoE layers"
        )
    if index.additive_expert_bias is not None:
        raise SsdMoeRuntimeError(
            f"SSD-MoE does not support additive expert bias {index.additive_expert_bias!r}"
        )

    streamer = ExpertStreamer(
        index,
        ram_budget_bytes=min(expert_memory_bytes, index.expert_pool_bytes),
        probation_ratio=probation_ratio,
        io_workers=io_workers,
    )
    try:
        config = dict(mlx_lm_utils.load_config(resolved_dir))
        if model_config is not None:
            config.update(model_config)

        pinned_weights = _load_pinned_weights(index, streamer)

        model_class, model_args_class = mlx_lm_utils._get_classes(config=config)
        model_args = model_args_class.from_dict(config)
        model = model_class(model_args)

        if hasattr(model, "sanitize"):
            pinned_weights = model.sanitize(pinned_weights)

        quantization = _resolve_quantization_config(config)
        stream_bits = int(
            quantization.get("bits", index.quant_bits)
            if isinstance(quantization, dict)
            else index.quant_bits
        )
        stream_group_size = int(
            quantization.get("group_size", index.quant_group_size)
            if isinstance(quantization, dict)
            else index.quant_group_size
        )
        stream_mode = str(
            quantization.get("mode", index.quant_mode)
            if isinstance(quantization, dict)
            else index.quant_mode
        )

        # Detach SwitchGLU before quantization and weight loading so routed
        # expert placeholders are never evaluated or allocated in MLX RAM.
        patched_layers = patch_mlx_lm_moe_model(
            model,
            streamer,
            bits=stream_bits,
            group_size=stream_group_size,
            mode=stream_mode,
            quantization=quantization,
        )
        if patched_layers == 0:
            raise ValueError(
                f"No MoE switch_mlp layers patched on {type(model).__name__} "
                f"(indexed layers: {index.layer_indices})"
            )

        if isinstance(quantization, dict):
            q_group_size = int(quantization["group_size"])
            q_bits = int(quantization["bits"])
            q_mode = str(quantization.get("mode", "affine"))

            def class_predicate(p: str, m: Any) -> Any:
                if p in quantization:
                    return quantization[p]
                if not hasattr(m, "to_quantized"):
                    return False
                return f"{p}.scales" in pinned_weights

            nn.quantize(
                model,
                group_size=q_group_size,
                bits=q_bits,
                mode=q_mode,
                class_predicate=class_predicate,
            )
        elif (
            isinstance(config.get("quantization_config"), dict)
            and config["quantization_config"].get("quant_method") == "bitnet"
        ):
            from mlx_lm.models.bitlinear_layers import bitnet_quantize

            model = bitnet_quantize(model, config["quantization_config"])

        model.load_weights(list(pinned_weights.items()), strict=True)

        if not lazy:
            mx.eval(model.parameters())
        model.eval()

        tokenizer = mlx_lm_utils.load_tokenizer(
            resolved_dir,
            tokenizer_config,
            eos_token_ids=config.get("eos_token_id", None),
        )
        return model, tokenizer, streamer
    except BaseException:
        streamer.close()
        raise


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Source-fingerprinted mlx_lm.server wrapper with SSD-MoE streaming."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--expected-ssd-moe-fingerprint", required=True)
    parser.add_argument("--ssd-moe-expert-memory-bytes", type=int, required=True)
    parser.add_argument(
        "--ssd-moe-allow-hf-cache-symlinks",
        action="store_true",
        default=False,
    )
    args, remaining = parser.parse_known_args(argv)

    if args.ssd_moe_expert_memory_bytes < 0:
        parser.error("--ssd-moe-expert-memory-bytes must be a non-negative integer.")

    evidence = identity()
    if evidence["fingerprint"] != args.expected_ssd_moe_fingerprint:
        parser.error(
            "SSD-MoE runtime source or dependencies changed; review a fresh serve preview."
        )

    from mlx_lm import server

    original_load = server.load
    active_streamers: List[ExpertStreamer] = []
    logger = logging.getLogger(__name__)

    def _close_active_streamers() -> None:
        while active_streamers:
            st = active_streamers.pop()
            try:
                st.close()
            except Exception:
                logger.exception("Failed to close SSD-MoE ExpertStreamer")

    def _wrapped_load(
        path_or_hf_repo: str,
        tokenizer_config: Optional[Dict[str, Any]] = None,
        model_config: Optional[Dict[str, Any]] = None,
        adapter_path: Optional[str] = None,
        lazy: bool = False,
        return_config: bool = False,
        revision: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> Any:
        if trust_remote_code:
            raise SsdMoeRuntimeError("SSD-MoE only supports built-in MLX-LM model code.")
        _close_active_streamers()
        model, tokenizer, streamer = load_ssd_moe_model(
            path_or_hf_repo,
            expert_memory_bytes=args.ssd_moe_expert_memory_bytes,
            allow_hf_cache_symlinks=args.ssd_moe_allow_hf_cache_symlinks,
            tokenizer_config=tokenizer_config,
            model_config=model_config,
            adapter_path=adapter_path,
            lazy=lazy,
            revision=revision,
        )
        active_streamers.append(streamer)
        idx = getattr(streamer, "index", None)
        if idx is not None:
            logger.warning(
                "SSD-MoE streaming active: %d MoE layers, %d experts/layer, budget=%d bytes.",
                getattr(idx, "num_layers", 0),
                getattr(idx, "num_experts_per_layer", 0),
                args.ssd_moe_expert_memory_bytes,
            )
        if return_config:
            from mlx_lm import utils as mlx_lm_utils

            resolved = Path(getattr(idx, "model_dir", path_or_hf_repo))
            cfg = dict(mlx_lm_utils.load_config(resolved)) if resolved.exists() else {}
            if model_config is not None:
                cfg.update(model_config)
            return model, tokenizer, cfg
        return model, tokenizer

    server.load = _wrapped_load
    previous = sys.argv
    try:
        sys.argv = [previous[0]] + list(remaining)
        server.main()
    finally:
        sys.argv = previous
        server.load = original_load
        _close_active_streamers()


if __name__ == "__main__":
    main()
