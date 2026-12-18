"""Native Apple Silicon MLX ACE-Step 1.5 flow-matching DiT LoRA trainer package.

Strictly stdlib-importable at top level; MLX is imported lazily on GPU execution.
"""

from __future__ import annotations

from .encode_latents import (
    DEFAULT_LATENT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    MANIFEST_SCHEMA,
    SHARD_FORMAT,
    VAE_HOP_FRAMES,
    EncodedTrack,
    TrackMetadata,
    atomic_write_bytes,
    compile_latent_shards,
    evict_encoders,
    load_manifest,
    parse_safetensors_bytes,
    serialize_safetensors,
)
from .shard_loader import (
    F_NOCACHE,
    MAX_HEADER_BYTES,
    LatentShardLoader,
    ShardLoaderError,
    ShardSample,
    ShardTensorSlice,
    parse_safetensors_header,
    pread_exact,
)
from .trainer import (
    DEFAULT_ACESTEP_LORA_SUFFIXES,
    MAX_CHECKPOINT_BYTES,
    PEFT_KEY_PREFIX,
    AceStepDiTConfig,
    AceStepMLXTrainingSession,
    TrainableLoRALinear,
    build_acestep_dit,
    checkpoint_module,
    discover_lora_targets,
    inspect_peft_safetensors,
)

__all__ = [
    "DEFAULT_ACESTEP_LORA_SUFFIXES",
    "DEFAULT_LATENT_CHANNELS",
    "DEFAULT_SAMPLE_RATE",
    "F_NOCACHE",
    "MANIFEST_SCHEMA",
    "MAX_CHECKPOINT_BYTES",
    "MAX_HEADER_BYTES",
    "PEFT_KEY_PREFIX",
    "SHARD_FORMAT",
    "VAE_HOP_FRAMES",
    "AceStepDiTConfig",
    "AceStepMLXTrainingSession",
    "EncodedTrack",
    "LatentShardLoader",
    "ShardLoaderError",
    "ShardSample",
    "ShardTensorSlice",
    "TrackMetadata",
    "TrainableLoRALinear",
    "atomic_write_bytes",
    "build_acestep_dit",
    "checkpoint_module",
    "compile_latent_shards",
    "discover_lora_targets",
    "evict_encoders",
    "inspect_peft_safetensors",
    "load_manifest",
    "parse_safetensors_bytes",
    "parse_safetensors_header",
    "pread_exact",
    "serialize_safetensors",
]
