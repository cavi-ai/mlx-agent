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
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__:
    from .prefill_runtime import can_wrap_runtime
    from .ssd_moe_index import SafeTensorsExpertIndex, TensorSlice, read_safetensors_header
    from .ssd_moe_streamer import (
        DEFAULT_IO_WORKERS,
        DEFAULT_PROBATION_RATIO,
        ExpertStreamer,
        StreamedSwitchGLU,
        read_tensor_slice_to_mlx,
    )
else:
    from prefill_runtime import can_wrap_runtime
    from ssd_moe_index import SafeTensorsExpertIndex, TensorSlice, read_safetensors_header
    from ssd_moe_streamer import (
        DEFAULT_IO_WORKERS,
        DEFAULT_PROBATION_RATIO,
        ExpertStreamer,
        StreamedSwitchGLU,
        read_tensor_slice_to_mlx,
    )

__all__ = [
    "SOURCE_FILES",
    "VERSION_PACKAGES",
    "can_wrap_runtime",
    "identity",
    "is_routed_expert_tensor_name",
    "patch_mlx_lm_moe_model",
    "load_ssd_moe_model",
    "main",
]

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
) -> int:
    """Replace routed MoE switch_mlp modules with StreamedSwitchGLU.

    Preserves non-MoE dense layers, routers (gate), and shared_expert /
    shared_experts modules untouched. Returns the number of patched layers.
    """
    if not isinstance(streamer, ExpertStreamer):
        raise TypeError(
            f"streamer must be an ExpertStreamer, got {type(streamer).__name__}"
        )
    layers = _resolve_model_layers(model)
    if layers is None:
        return 0

    indexed_layers = set(streamer.index.layer_indices)
    patched = 0

    for layer_idx, layer in enumerate(layers):
        if layer_idx not in indexed_layers:
            continue

        layer_patched = False
        for attr in ("mlp", "block_sparse_moe", "feed_forward"):
            container = getattr(layer, attr, None)
            if container is None:
                continue
            if getattr(container, "switch_mlp", None) is not None:
                setattr(
                    container,
                    "switch_mlp",
                    StreamedSwitchGLU(
                        streamer,
                        layer_idx,
                        bits=bits,
                        group_size=group_size,
                        mode=mode,
                    ),
                )
                layer_patched = True
                break
            experts = getattr(container, "experts", None)
            if _is_switch_glu_like(experts):
                setattr(
                    container,
                    "experts",
                    StreamedSwitchGLU(
                        streamer,
                        layer_idx,
                        bits=bits,
                        group_size=group_size,
                        mode=mode,
                    ),
                )
                layer_patched = True
                break

        if not layer_patched and getattr(layer, "switch_mlp", None) is not None:
            setattr(
                layer,
                "switch_mlp",
                StreamedSwitchGLU(
                    streamer,
                    layer_idx,
                    bits=bits,
                    group_size=group_size,
                    mode=mode,
                ),
            )
            layer_patched = True

        if layer_patched:
            patched += 1

    return patched


def _load_pinned_weights(
    index: SafeTensorsExpertIndex,
    streamer: ExpertStreamer,
) -> Dict[str, Any]:
    """Load only non-routed-expert tensors from validated shards via pread."""
    import mlx.core as mx

    pinned_weights: Dict[str, Any] = {}
    for shard_path in dict.fromkeys(index.shard_paths):
        data_base, header = read_safetensors_header(shard_path)
        fd = streamer._fds[shard_path]
        fallback_shard: Optional[Dict[str, Any]] = None
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            if is_routed_expert_tensor_name(name):
                continue
            dtype = str(meta["dtype"])
            shape = tuple(int(d) for d in meta["shape"])
            start, end = meta["data_offsets"]
            tslice = TensorSlice(
                shard_path=shard_path,
                tensor_name=name,
                dtype=dtype,
                shape=shape,
                file_offset=data_base + int(start),
                nbytes=int(end) - int(start),
            )
            try:
                pinned_weights[name] = read_tensor_slice_to_mlx(fd, tslice)
            except ValueError:
                if fallback_shard is None:
                    fallback_shard = mx.load(shard_path)
                pinned_weights[name] = fallback_shard[name]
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

    streamer = ExpertStreamer(
        index,
        ram_budget_bytes=expert_memory_bytes,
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
    ) -> Any:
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
