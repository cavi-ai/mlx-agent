"""Compiled native Apple Silicon MLX ACE-Step 1.5 DiT LoRA trainer.

Strictly stdlib-importable at top level (zero top-level mlx or numpy imports).
Key Apple Silicon MLX training primitives:
  - TrainableLoRALinear: frozen bf16/quantized base linear + fp32 LoRA master weights
  - AceStepDiT: native MLX DiT using mx.fast.scaled_dot_product_attention,
    SwiGLU FFN, AdaLN timestep modulation, and mx.checkpoint gradient checkpointing
  - AceStepMLXTrainingSession: dynamic logit-normal sigma flow-matching loss,
    @mx.compile(inputs=state, outputs=state) over nn.value_and_grad with explicit
    sigma/noise tensor inputs, global L2 gradient clipping, AdamW, checkpoint/resume,
    and PEFT-compatible .safetensors adapter export.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import stat
import time
import zipfile
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .encode_latents import (
    _mlx_dtype_name,
    atomic_write_bytes,
    parse_safetensors_bytes,
    serialize_safetensors,
)

__all__ = [
    "DEFAULT_ACESTEP_LORA_SUFFIXES",
    "MAX_CHECKPOINT_BYTES",
    "PEFT_KEY_PREFIX",
    "AceStepDiTConfig",
    "AceStepMLXTrainingSession",
    "TrainableLoRALinear",
    "build_acestep_dit",
    "checkpoint_module",
    "discover_lora_targets",
    "inspect_peft_safetensors",
]

MAX_CHECKPOINT_BYTES: int = 512 * 1024 * 1024
PEFT_KEY_PREFIX: str = "base_model.model."
DEFAULT_ACESTEP_LORA_SUFFIXES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "to_q",
    "to_k",
    "to_v",
    "to_out",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_REAL_LORA_LINEAR_CLS: Optional[type] = None


def _import_mlx_training() -> Tuple[Any, Any, Any, Any, Any, Any]:
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_map, tree_unflatten
    except ImportError as exc:  # pragma: no cover - stdlib-only envs
        raise RuntimeError(
            "MLX is required for AceStepMLXTrainingSession execution"
        ) from exc
    return mx, nn, optim, tree_flatten, tree_map, tree_unflatten


def _get_real_lora_linear_cls(*, allow_missing: bool = False) -> Optional[type]:
    global _REAL_LORA_LINEAR_CLS
    if _REAL_LORA_LINEAR_CLS is not None:
        return _REAL_LORA_LINEAR_CLS
    try:
        mx, nn, _, _, _, _ = _import_mlx_training()
    except RuntimeError:
        if allow_missing:
            return None
        raise

    class _MLXTrainableLoRALinear(nn.Module):
        """Frozen bf16/quantized base linear + fp32 LoRA master weights."""

        def __init__(
            self,
            linear: Any,
            rank: int,
            alpha: int,
            key: Any,
            *,
            dropout: float = 0.0,
            cast_base_bf16: bool = True,
        ) -> None:
            super().__init__()
            if not isinstance(linear, (nn.Linear, nn.QuantizedLinear)):
                raise TypeError(
                    f"TrainableLoRALinear requires nn.Linear or nn.QuantizedLinear, got {type(linear).__name__}"
                )
            out_features, in_features = linear.weight.shape
            if isinstance(linear, nn.QuantizedLinear):
                in_features = in_features * 32 // linear.bits
            elif cast_base_bf16 and linear.weight.dtype in (mx.float32, mx.float16):
                linear.weight = linear.weight.astype(mx.bfloat16)
                if getattr(linear, "bias", None) is not None and linear.bias.dtype in (
                    mx.float32,
                    mx.float16,
                ):
                    linear.bias = linear.bias.astype(mx.bfloat16)

            linear.freeze()
            self.linear = linear
            self.rank = int(rank)
            self.alpha = int(alpha)
            self.scale = float(alpha) / float(rank)
            self.dropout = float(dropout)
            bound = 1.0 / math.sqrt(in_features)
            self.lora_a = mx.random.uniform(
                low=-bound,
                high=bound,
                shape=(self.rank, in_features),
                dtype=mx.float32,
                key=key,
            )
            self.lora_b = mx.zeros((out_features, self.rank), dtype=mx.float32)

        def __call__(self, x: Any) -> Any:
            baseline = self.linear(x)
            x_f32 = x.astype(mx.float32)
            update = (x_f32 @ self.lora_a.T) @ self.lora_b.T
            return baseline + (self.scale * update).astype(baseline.dtype)

    _REAL_LORA_LINEAR_CLS = _MLXTrainableLoRALinear
    return _REAL_LORA_LINEAR_CLS


class _LazyTrainableLoRALinearMeta(type):
    def __instancecheck__(cls, instance: object) -> bool:
        real = _get_real_lora_linear_cls(allow_missing=True)
        if real is not None and isinstance(instance, real):
            return True
        return super().__instancecheck__(instance)


class TrainableLoRALinear(metaclass=_LazyTrainableLoRALinearMeta):
    """Frozen bf16/quantized base linear + fp32 LoRA master weights (lazy mlx.nn.Module)."""

    def __new__(
        cls,
        linear: Any,
        rank: int,
        alpha: int,
        key: Any,
        *,
        dropout: float = 0.0,
        cast_base_bf16: bool = True,
    ) -> Any:
        real = _get_real_lora_linear_cls(allow_missing=False)
        assert real is not None
        return real(
            linear,
            rank,
            alpha,
            key,
            dropout=dropout,
            cast_base_bf16=cast_base_bf16,
        )


@dataclass(frozen=True)
class AceStepDiTConfig:
    """Configuration for the native MLX ACE-Step 1.5 flow-matching DiT."""

    in_channels: int = 64
    hidden_size: int = 256
    num_heads: int = 4
    num_layers: int = 4
    ffn_dim: int = 512
    context_dim: int = 128
    use_gradient_checkpointing: bool = True
    architecture: str = "acestep-1.5-dit"

    def validate(self) -> "AceStepDiTConfig":
        for name in ("in_channels", "hidden_size", "num_heads", "num_layers", "ffn_dim", "context_dim"):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})"
            )
        return self


def build_acestep_dit(
    config: AceStepDiTConfig,
    *,
    seed: int = 0,
    base_dtype: str = "bfloat16",
) -> Any:
    """Build a native MLX ACE-Step 1.5 DiT using mx.fast.sdpa, SwiGLU, and mx.checkpoint."""
    cfg = config.validate()
    mx, nn, _, _, tree_map, _ = _import_mlx_training()
    mx.random.seed(int(seed))

    class _AceStepAttention(nn.Module):
        def __init__(self, hidden_size: int, num_heads: int, kv_dim: Optional[int] = None) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.scale = self.head_dim ** -0.5
            in_kv = kv_dim if kv_dim is not None else hidden_size
            self.to_q = nn.Linear(hidden_size, hidden_size, bias=False)
            self.to_k = nn.Linear(in_kv, hidden_size, bias=False)
            self.to_v = nn.Linear(in_kv, hidden_size, bias=False)
            self.to_out = nn.Linear(hidden_size, hidden_size, bias=False)

        def __call__(self, x: Any, context: Optional[Any] = None) -> Any:
            bsz, seq_len, _ = x.shape
            kv_src = x if context is None else context
            kv_len = kv_src.shape[1]
            q = self.to_q(x).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.to_k(kv_src).reshape(bsz, kv_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.to_v(kv_src).reshape(bsz, kv_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.hidden_size)
            return self.to_out(merged)

    class _AceStepSwiGLU(nn.Module):
        def __init__(self, hidden_size: int, ffn_dim: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
            self.up_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
            self.down_proj = nn.Linear(ffn_dim, hidden_size, bias=False)

        def __call__(self, x: Any) -> Any:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _AceStepDiTBlock(nn.Module):
        def __init__(self, c: AceStepDiTConfig) -> None:
            super().__init__()
            self.use_gradient_checkpointing = bool(c.use_gradient_checkpointing)
            self.norm1 = nn.RMSNorm(c.hidden_size)
            self.self_attn = _AceStepAttention(c.hidden_size, c.num_heads)
            self.norm2 = nn.RMSNorm(c.hidden_size)
            self.cross_attn = _AceStepAttention(c.hidden_size, c.num_heads, kv_dim=c.hidden_size)
            self.norm3 = nn.RMSNorm(c.hidden_size)
            self.ffn = _AceStepSwiGLU(c.hidden_size, c.ffn_dim)
            self.adaln_shift = nn.Linear(c.hidden_size, c.hidden_size, bias=True)
            self.adaln_scale = nn.Linear(c.hidden_size, c.hidden_size, bias=True)

        def _forward_impl(self, x: Any, ctx: Any, t_emb: Any) -> Any:
            shift = self.adaln_shift(t_emb)[:, None, :]
            scale = self.adaln_scale(t_emb)[:, None, :]
            h = self.norm1(x) * (1.0 + scale) + shift
            x = x + self.self_attn(h)
            x = x + self.cross_attn(self.norm2(x), ctx)
            x = x + self.ffn(self.norm3(x))
            return x

        def __call__(self, x: Any, ctx: Any, t_emb: Any) -> Any:
            if not self.use_gradient_checkpointing:
                return self._forward_impl(x, ctx, t_emb)
            return checkpoint_module(self, self._forward_impl, x, ctx, t_emb)

    class _AceStepDiT(nn.Module):
        def __init__(self, c: AceStepDiTConfig) -> None:
            super().__init__()
            self.config = c
            self.in_proj = nn.Linear(c.in_channels, c.hidden_size, bias=True)
            self.context_proj = nn.Linear(c.context_dim, c.hidden_size, bias=True)
            self.time_in = nn.Linear(c.hidden_size, c.hidden_size, bias=True)
            self.time_out = nn.Linear(c.hidden_size, c.hidden_size, bias=True)
            self.blocks = [_AceStepDiTBlock(c) for _ in range(c.num_layers)]
            self.final_norm = nn.RMSNorm(c.hidden_size)
            self.out_proj = nn.Linear(c.hidden_size, c.in_channels, bias=True)

        def _timestep_embedding(self, sigma: Any) -> Any:
            half = self.config.hidden_size // 2
            freqs = mx.exp(
                -math.log(10000.0)
                * mx.arange(half, dtype=mx.float32)
                / max(1, half - 1)
            )
            args = (sigma.astype(mx.float32)[:, None] * 1000.0) * freqs[None, :]
            emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
            if emb.shape[-1] < self.config.hidden_size:
                pad = mx.zeros((emb.shape[0], self.config.hidden_size - emb.shape[-1]), dtype=mx.float32)
                emb = mx.concatenate([emb, pad], axis=-1)
            target_dtype = self.in_proj.weight.dtype
            return emb.astype(target_dtype)

        def __call__(self, x: Any, sigma: Any, context: Any) -> Any:
            target_dtype = self.in_proj.weight.dtype
            h = self.in_proj(x.astype(target_dtype))
            ctx = self.context_proj(context.astype(target_dtype))
            t_emb = self.time_out(nn.silu(self.time_in(self._timestep_embedding(sigma))))
            for block in self.blocks:
                h = block(h, ctx, t_emb)
            return self.out_proj(self.final_norm(h))

    model = _AceStepDiT(cfg)
    dtype_map = {
        "bfloat16": mx.bfloat16,
        "bf16": mx.bfloat16,
        "float16": mx.float16,
        "fp16": mx.float16,
        "float32": mx.float32,
        "fp32": mx.float32,
    }
    mx_dtype = dtype_map.get(base_dtype.lower())
    if mx_dtype is None:
        raise ValueError(f"Unsupported base_dtype: {base_dtype!r}")
    if mx_dtype != mx.float32:
        casted = tree_map(
            lambda v: v.astype(mx_dtype) if getattr(v, "dtype", None) == mx.float32 else v,
            model.parameters(),
        )
        model.update(casted)
    mx.eval(model.parameters())
    return model


def checkpoint_module(module: Any, fn: Any, *args: Any) -> Any:
    """Safely apply mx.checkpoint to a module call while preserving trainable parameter gradients.

    MLX's mx.checkpoint only differentiates through explicit positional arguments.
    Wrapping a Python closure that captures an nn.Module silently drops parameter
    gradients (grad_norm == 0.0). Threading module.trainable_parameters() explicitly
    preserves exact LoRA gradients through recomputation. Positional arguments
    only (*args), matching mx.checkpoint's contract.
    """
    mx, _, _, _, _, _ = _import_mlx_training()
    trainable = module.trainable_parameters()

    def _wrapped(params: Any, *inner_args: Any) -> Any:
        if params:
            module.update(params)
        return fn(*inner_args)

    return mx.checkpoint(_wrapped)(trainable, *args)


def discover_lora_targets(
    model: Any,
    suffixes: Sequence[str] = DEFAULT_ACESTEP_LORA_SUFFIXES,
) -> Tuple[str, ...]:
    """Return sorted unique linear submodule names matching ACE-Step DiT LoRA suffixes."""
    _, nn, _, _, _, _ = _import_mlx_training()
    suffix_set = set(suffixes)
    found = []
    for name, module in model.named_modules():
        if not name:
            continue
        if isinstance(module, (nn.Linear, nn.QuantizedLinear)):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in suffix_set:
                found.append(name)
    return tuple(sorted(set(found)))


def _array_raw_bytes(arr: Any, mx: Any) -> bytes:
    mx.eval(arr)
    u8 = arr.reshape(-1).view(mx.uint8)
    mx.eval(u8)
    return memoryview(u8).tobytes()


def _fingerprint_frozen_parameters(model: Any, targets: Tuple[str, ...], mx: Any, tree_flatten: Any) -> str:
    """Bit-exact SHA-256 fingerprint over every non-LoRA frozen base parameter."""
    trainable_keys = {
        name + suffix for name in targets for suffix in (".lora_a", ".lora_b")
    }
    digest = hashlib.sha256()
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "__dataclass_fields__"):
        digest.update(json.dumps(asdict(cfg), sort_keys=True).encode("utf-8"))
    for name, value in sorted(tree_flatten(model.parameters())):
        if name in trainable_keys:
            continue
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(value.dtype).encode("utf-8") + b"\0")
        digest.update(str(tuple(int(d) for d in value.shape)).encode("utf-8") + b"\0")
        digest.update(_array_raw_bytes(value, mx))
    return "sha256:" + digest.hexdigest()


class AceStepMLXTrainingSession:
    """Compiled native Apple Silicon MLX flow-matching DiT LoRA training session."""

    def __init__(
        self,
        model: Any,
        *,
        targets: Optional[Tuple[str, ...]] = None,
        rank: int = 16,
        alpha: int = 32,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        max_grad_norm: Optional[float] = 1.0,
        dropout: float = 0.0,
        seed: int = 42,
        logit_normal_mean: float = 0.0,
        logit_normal_std: float = 1.0,
        compile_step: bool = True,
        cast_base_bf16: bool = True,
        require_metal: bool = True,
        require_nonzero_grad: bool = False,
    ) -> None:
        mx, nn, optim, tree_flatten, tree_map, tree_unflatten = _import_mlx_training()
        if require_metal and (not mx.metal.is_available() or mx.default_device() != mx.gpu):
            raise ValueError("ACE-Step MLX training requires the Apple Metal GPU.")
        if (
            type(rank) is not int
            or not 1 <= rank <= 256
            or type(alpha) is not int
            or not 1 <= alpha <= 4096
            or type(seed) is not int
            or not 0 <= seed < 2**32
            or type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate)
            or not 0 < learning_rate <= 1
            or type(weight_decay) not in (int, float)
            or not math.isfinite(weight_decay)
            or weight_decay < 0
            or type(dropout) not in (int, float)
            or not math.isfinite(dropout)
            or not 0 <= dropout < 1
            or type(logit_normal_mean) not in (int, float)
            or not math.isfinite(logit_normal_mean)
            or type(logit_normal_std) not in (int, float)
            or not math.isfinite(logit_normal_std)
            or logit_normal_std <= 0
        ):
            raise ValueError("Invalid ACE-Step MLX LoRA training configuration.")
        if max_grad_norm is not None:
            if (
                type(max_grad_norm) not in (int, float)
                or not math.isfinite(max_grad_norm)
                or max_grad_norm <= 0
            ):
                raise ValueError("max_grad_norm must be a finite positive float or None.")

        if targets is None:
            targets = discover_lora_targets(model)
        if (
            type(targets) is not tuple
            or not targets
            or targets != tuple(sorted(set(targets)))
            or any(type(name) is not str or not name for name in targets)
        ):
            raise ValueError("Targets must be a non-empty, sorted, unique tuple of module names.")

        modules = dict(model.named_modules())
        if any(
            name not in modules
            or not isinstance(modules[name], (nn.Linear, nn.QuantizedLinear))
            for name in targets
        ):
            raise ValueError("An unsupported or missing ACE-Step LoRA target was requested.")

        self._mx = mx
        self._nn = nn
        self._tree_flatten = tree_flatten
        self._tree_map = tree_map
        self._tree_unflatten = tree_unflatten

        self.model = model
        self.targets = targets
        self.rank = rank
        self.alpha = alpha
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else None
        self.dropout = float(dropout)
        self.seed = seed
        self.logit_normal_mean = float(logit_normal_mean)
        self.logit_normal_std = float(logit_normal_std)
        self.compile_step = bool(compile_step)
        self.require_nonzero_grad = bool(require_nonzero_grad)
        self.steps = 0
        self._rng_step = 0
        self._failed = False

        keys = mx.random.split(mx.random.key(seed), len(targets))
        replacements = [
            (
                name,
                TrainableLoRALinear(
                    modules[name],
                    rank,
                    alpha,
                    keys[idx],
                    dropout=dropout,
                    cast_base_bf16=cast_base_bf16,
                ),
            )
            for idx, name in enumerate(targets)
        ]
        model.freeze()
        model.update_modules(tree_unflatten(replacements))
        mx.eval(model.parameters())

        self.base_identity = _fingerprint_frozen_parameters(model, targets, mx, tree_flatten)
        self._metadata = {
            "schema": "acestep-mlx-training-state/1",
            "base": self.base_identity,
            "targets": list(targets),
            "rank": rank,
            "alpha": alpha,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "seed": seed,
        }

        self.optimizer = optim.AdamW(
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.optimizer.init(self.model.trainable_parameters())
        mx.eval(self.model.state, self.optimizer.state)
        self._require_trainable_boundary()
        self._value_and_grad = nn.value_and_grad(self.model, self._flow_matching_loss)
        self._step_fn: Any = None
        self._compiled_state: Any = None
        self._bind_step_fn()

    def _require_trainable_boundary(self) -> Dict[str, Any]:
        expected = {
            name + suffix for name in self.targets for suffix in (".lora_a", ".lora_b")
        }
        actual = dict(self._tree_flatten(self.model.trainable_parameters()))
        if set(actual) != expected:
            raise ValueError("The frozen ACE-Step base boundary changed.")
        return actual

    def verify_frozen_base_unchanged(self) -> bool:
        """Re-hash every frozen base parameter and verify bit-exact equality with init."""
        current = _fingerprint_frozen_parameters(
            self.model, self.targets, self._mx, self._tree_flatten
        )
        return current == self.base_identity

    def _flow_matching_loss(
        self,
        model: Any,
        clean: Any,
        noise: Any,
        context: Any,
        sigma: Any,
        mask: Any,
    ) -> Any:
        mx = self._mx
        # Rectified flow interpolation: x_t = (1 - sigma) * x_0 + sigma * eps; velocity target v = eps - x_0.
        sigma_b = sigma.astype(mx.float32)
        while sigma_b.ndim < clean.ndim:
            sigma_b = sigma_b[..., None]
        clean_f32 = clean.astype(mx.float32)
        noise_f32 = noise.astype(mx.float32)
        mixture = (1.0 - sigma_b) * clean_f32 + sigma_b * noise_f32
        target_v = noise_f32 - clean_f32
        prediction = model(mixture, sigma.astype(mx.float32), context)
        sq_err = mx.square(prediction.astype(mx.float32) - target_v)
        # Apply sequence mask (B, T) -> broadcast over channel dim.
        mask_f32 = mask.astype(mx.float32)
        while mask_f32.ndim < sq_err.ndim:
            mask_f32 = mask_f32[..., None]
        denom = mx.maximum(mx.sum(mask_f32) * float(sq_err.shape[-1]), mx.array(1.0, dtype=mx.float32))
        return mx.sum(sq_err * mask_f32) / denom

    def _bind_step_fn(self) -> None:
        mx = self._mx
        tree_flatten = self._tree_flatten
        tree_map = self._tree_map
        max_norm = self.max_grad_norm

        def _raw_step(clean: Any, noise: Any, context: Any, sigma: Any, mask: Any) -> Tuple[Any, Any, Any]:
            loss, grads = self._value_and_grad(self.model, clean, noise, context, sigma, mask)
            flat = dict(tree_flatten(grads))
            grad_norm = mx.sqrt(
                sum(mx.sum(mx.square(v.astype(mx.float32))) for v in flat.values())
            )
            if max_norm is not None:
                clip_coeff = mx.minimum(
                    mx.array(1.0, dtype=mx.float32),
                    mx.array(max_norm, dtype=mx.float32) / (grad_norm + mx.array(1e-6, dtype=mx.float32)),
                )
                clipped_grads = tree_map(lambda g: g * clip_coeff.astype(g.dtype), grads)
                clipped_norm = grad_norm * clip_coeff
            else:
                clipped_grads = grads
                clipped_norm = grad_norm
            self.optimizer.update(self.model, clipped_grads)
            return loss, grad_norm, clipped_norm

        self._compiled_state = [self.model.state, self.optimizer.state]
        if self.compile_step:
            self._step_fn = partial(
                mx.compile,
                inputs=self._compiled_state,
                outputs=self._compiled_state,
            )(_raw_step)
        else:
            self._step_fn = _raw_step

    def sample_flow_inputs(
        self,
        clean: Any,
        *,
        sigma: Optional[Any] = None,
        noise: Optional[Any] = None,
        step_index: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        """Deterministically sample explicit (noise, logit-normal sigma) OUTSIDE @mx.compile."""
        mx = self._mx
        idx = self._rng_step if step_index is None else int(step_index)
        base_key = mx.random.key((self.seed + idx * 0x9E3779B9) & 0xFFFFFFFF)
        k_noise, k_sigma = mx.random.split(base_key, 2)
        if noise is None:
            noise = mx.random.normal(clean.shape, dtype=mx.float32, key=k_noise)
        if sigma is None:
            z = mx.random.normal((clean.shape[0],), dtype=mx.float32, key=k_sigma)
            raw_sigma = mx.sigmoid(self.logit_normal_mean + self.logit_normal_std * z)
            sigma = mx.clip(raw_sigma, 1e-4, 1.0 - 1e-4)
        return noise, sigma

    def train_step(
        self,
        clean: Any,
        context: Any,
        *,
        noise: Optional[Any] = None,
        sigma: Optional[Any] = None,
        mask: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run one compiled (or eager) flow-matching DiT LoRA optimization step."""
        if self._failed:
            raise ValueError("Restore a valid checkpoint after a failed optimizer update.")
        self._require_trainable_boundary()
        mx = self._mx

        if clean.ndim != 3 or clean.shape[0] < 1 or clean.shape[1] < 1:
            raise ValueError(f"clean latents must be 3D (B, T, C) with B>=1, got {clean.shape!r}")
        if context.ndim != 3 or context.shape[0] != clean.shape[0] or context.shape[1] < 1:
            raise ValueError(
                f"context must be 3D (B, S, D) matching batch size {clean.shape[0]}, got {context.shape!r}"
            )

        noise, sigma = self.sample_flow_inputs(clean, sigma=sigma, noise=noise)
        if noise.shape != clean.shape:
            raise ValueError(f"noise shape {noise.shape!r} != clean shape {clean.shape!r}")
        if sigma.shape != (clean.shape[0],):
            raise ValueError(f"sigma shape {sigma.shape!r} != ({clean.shape[0]},)")
        if mask is None:
            mask = mx.ones((clean.shape[0], clean.shape[1]), dtype=mx.float32)
        elif mask.shape != (clean.shape[0], clean.shape[1]):
            raise ValueError(f"mask shape {mask.shape!r} != ({clean.shape[0]}, {clean.shape[1]})")

        for tensor in (clean, noise, context, sigma, mask):
            if (
                tensor.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                or not mx.all(mx.isfinite(tensor)).item()
            ):
                raise ValueError("Training inputs must be finite floating-point tensors.")
        if not mx.all((sigma >= 0) & (sigma <= 1)).item():
            raise ValueError("Flow-matching sigma must lie in [0, 1].")

        started = time.perf_counter()
        try:
            loss, grad_norm, clipped_norm = self._step_fn(clean, noise, context, sigma, mask)
            mx.eval(loss, grad_norm, clipped_norm, self._compiled_state)
        except Exception:
            self._failed = True
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        loss_val = float(loss.item())
        norm_val = float(grad_norm.item())
        clipped_val = float(clipped_norm.item())
        if not math.isfinite(loss_val) or not math.isfinite(norm_val):
            self._failed = True
            raise ValueError("Non-finite ACE-Step training measurement.")
        if self.require_nonzero_grad and norm_val <= 0.0:
            self._failed = True
            raise ValueError(
                "Zero LoRA gradient norm detected (check mx.checkpoint parameter threading or frozen graph)."
            )

        self.steps += 1
        self._rng_step += 1
        return {
            "step": self.steps,
            "loss": loss_val,
            "gradient_norm": norm_val,
            "clipped_gradient_norm": clipped_val,
            "step_ms": elapsed_ms,
            "batch_size": int(clean.shape[0]),
            "compiled": self.compile_step,
        }

    def adapter_weights(self) -> Dict[str, Any]:
        """Return trainable LoRA tensors keyed by module path."""
        parameters = self._require_trainable_boundary()
        mx = self._mx
        result: Dict[str, Any] = {}
        for name in self.targets:
            result[name + ".lora_A.weight"] = parameters[name + ".lora_a"]
            result[name + ".lora_B.weight"] = parameters[name + ".lora_b"]
            result[name + ".alpha"] = mx.array(self.alpha, dtype=mx.float32)
        return result

    def peft_adapter_weights(self) -> Dict[str, Any]:
        """Return PEFT-formatted LoRA weight tensors (base_model.model.<target>.lora_{A,B}.weight)."""
        parameters = self._require_trainable_boundary()
        result: Dict[str, Any] = {}
        for name in self.targets:
            result[f"{PEFT_KEY_PREFIX}{name}.lora_A.weight"] = parameters[name + ".lora_a"]
            result[f"{PEFT_KEY_PREFIX}{name}.lora_B.weight"] = parameters[name + ".lora_b"]
        return result

    def peft_metadata(self) -> Dict[str, str]:
        """Return string-valued SafeTensors __metadata__ for PEFT adapter export."""
        cfg = getattr(self.model, "config", None)
        arch = getattr(cfg, "architecture", "acestep-1.5-dit") if cfg is not None else "acestep-1.5-dit"
        return {
            "format": "pt",
            "peft_type": "LORA",
            "architecture": str(arch),
            "r": str(self.rank),
            "lora_alpha": str(self.alpha),
            "lora_dropout": str(self.dropout),
            "target_modules": json.dumps(list(self.targets)),
            "base_model_fingerprint": self.base_identity,
            "completed_steps": str(self.steps),
            "trainer": "acestep-mlx-lora/1",
        }

    def peft_config(self) -> Dict[str, Any]:
        """Return HuggingFace PEFT adapter_config.json dictionary."""
        return {
            "peft_type": "LORA",
            "auto_mapping": None,
            "base_model_name_or_path": "",
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "init_lora_weights": True,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "r": self.rank,
            "target_modules": list(self.targets),
            "task_type": None,
        }

    def peft_safetensors_bytes(self) -> bytes:
        """Serialize PEFT adapter weights + metadata into canonical .safetensors bytes."""
        if self._failed:
            raise ValueError("Cannot export PEFT adapter after a failed optimizer update.")
        mx = self._mx
        weights = self.peft_adapter_weights()
        raw_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
        for name, arr in weights.items():
            dtype = _mlx_dtype_name(arr.dtype)
            shape = tuple(int(d) for d in arr.shape)
            raw_tensors[name] = (dtype, shape, _array_raw_bytes(arr, mx))
        return serialize_safetensors(raw_tensors, metadata=self.peft_metadata())

    def export_peft_safetensors(
        self,
        output_path: Union[str, Path],
        *,
        write_adapter_config: bool = True,
    ) -> Dict[str, Any]:
        """Atomically export PEFT-compatible adapter_model.safetensors (+ adapter_config.json)."""
        target = Path(output_path)
        if target.suffix == ".safetensors":
            weights_path = target
            config_dir = target.parent
        else:
            config_dir = target
            weights_path = config_dir / "adapter_model.safetensors"

        payload = self.peft_safetensors_bytes()
        digest = atomic_write_bytes(weights_path, payload)
        result: Dict[str, Any] = {
            "path": str(weights_path),
            "sha256": digest,
            "size_bytes": len(payload),
            "tensor_count": len(self.targets) * 2,
            "metadata": self.peft_metadata(),
        }
        if write_adapter_config:
            cfg_path = config_dir / "adapter_config.json"
            cfg_bytes = json.dumps(self.peft_config(), indent=2, sort_keys=True).encode("utf-8") + b"\n"
            cfg_digest = atomic_write_bytes(cfg_path, cfg_bytes)
            result["adapter_config_path"] = str(cfg_path)
            result["adapter_config_sha256"] = cfg_digest
        return result

    def _state(self) -> Dict[str, Any]:
        mx = self._mx
        result: Dict[str, Any] = {
            "adapter." + key: value
            for key, value in self._tree_flatten(self.model.trainable_parameters())
        }
        result.update(
            {
                "optimizer." + key: value
                for key, value in self._tree_flatten(self.optimizer.state)
            }
        )
        result["completed_steps"] = mx.array(self.steps, dtype=mx.uint64)
        result["rng_step"] = mx.array(self._rng_step, dtype=mx.uint64)
        return result

    def checkpoint_bytes(self) -> bytes:
        """Serialize trainable LoRA weights, optimizer state, and step metadata as npz bytes."""
        if self._failed:
            raise ValueError("A failed optimizer update cannot be checkpointed.")
        self._require_trainable_boundary()
        mx = self._mx
        values = self._state()
        metadata = json.dumps(self._metadata, sort_keys=True).encode("utf-8")
        values["metadata"] = mx.array(list(metadata), dtype=mx.uint8)
        output = io.BytesIO()
        mx.savez(output, **values)
        payload = output.getvalue()
        if len(payload) > MAX_CHECKPOINT_BYTES:
            raise ValueError("ACE-Step MLX checkpoint exceeds its supported size.")
        return payload

    def save_checkpoint(self, path: Union[str, Path]) -> str:
        """Atomically write checkpoint_bytes() to disk and return sha256 digest."""
        return atomic_write_bytes(path, self.checkpoint_bytes())

    def restore_checkpoint(self, payload: bytes) -> None:
        """Strictly validate and restore trainable weights, optimizer state, and RNG counter."""
        mx = self._mx
        if type(payload) is not bytes or len(payload) > MAX_CHECKPOINT_BYTES:
            raise ValueError("Invalid ACE-Step MLX checkpoint.")
        expected = self._state()
        expected["metadata"] = mx.zeros(
            (len(json.dumps(self._metadata, sort_keys=True).encode("utf-8")),),
            dtype=mx.uint8,
        )
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = archive.infolist()
                names = [entry.filename for entry in entries]
                if (
                    set(names) != {key + ".npy" for key in expected}
                    or len(names) != len(expected)
                    or any(entry.compress_type != zipfile.ZIP_STORED for entry in entries)
                    or sum(entry.file_size for entry in entries) > MAX_CHECKPOINT_BYTES
                ):
                    raise ValueError("Checkpoint archive entries mismatch.")
                for entry in entries:
                    reference = expected[entry.filename[:-4]]
                    if entry.file_size > reference.size * reference.dtype.size + 4096:
                        raise ValueError("Checkpoint entry exceeds expected tensor size.")
            restored = mx.load(io.BytesIO(payload), format="npz")
            for key, reference in expected.items():
                value = restored[key]
                if value.shape != reference.shape or value.dtype != reference.dtype:
                    raise ValueError(f"Checkpoint tensor shape/dtype mismatch for {key!r}")
                if (
                    value.dtype in (mx.float16, mx.bfloat16, mx.float32)
                    and not mx.all(mx.isfinite(value)).item()
                ):
                    raise ValueError(f"Non-finite value in checkpoint tensor {key!r}")
            metadata = bytes(restored["metadata"].tolist()).decode("utf-8")
            if json.loads(metadata) != self._metadata:
                raise ValueError("Checkpoint metadata does not match session.")
            step = int(restored["completed_steps"].item())
            rng_step = int(restored["rng_step"].item())
            if step != int(restored["optimizer.step"].item()):
                raise ValueError("Checkpoint completed_steps != optimizer.step.")
            parameters = [
                (key[len("adapter.") :], value)
                for key, value in restored.items()
                if key.startswith("adapter.")
            ]
            optimizer_items = [
                (key[len("optimizer.") :], value)
                for key, value in restored.items()
                if key.startswith("optimizer.")
            ]
        except Exception as error:
            raise ValueError("Invalid or incompatible ACE-Step MLX checkpoint.") from error

        self.model.update(self._tree_unflatten(parameters))
        self.optimizer.state = self._tree_unflatten(optimizer_items)
        mx.eval(self.model.state, self.optimizer.state)
        self.steps = step
        self._rng_step = rng_step
        self._failed = False
        self._require_trainable_boundary()
        self._bind_step_fn()

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Safely read a regular checkpoint file (rejecting symlinks) and restore."""
        p = Path(path)
        if p.is_symlink():
            raise ValueError(f"Refusing symlinked checkpoint path: {p}")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(p), flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= MAX_CHECKPOINT_BYTES:
                raise ValueError("Checkpoint must be a bounded regular file.")
            chunks = []
            while True:
                chunk = os.read(fd, 4 * 1024 * 1024)
                if not chunk:
                    break
                chunks.append(chunk)
            payload = b"".join(chunks)
        finally:
            os.close(fd)
        self.restore_checkpoint(payload)


def inspect_peft_safetensors(path: Union[str, Path]) -> Dict[str, Any]:
    """Pure-stdlib inspector for PEFT-exported .safetensors adapter files."""
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing symlinked PEFT file: {p}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(p), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise ValueError(f"PEFT adapter is not a non-empty regular file: {p}")
        chunks = []
        while True:
            chunk = os.read(fd, 4 * 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)

    tensors, metadata = parse_safetensors_bytes(raw)
    summary_tensors = {
        name: {"dtype": dtype, "shape": list(shape), "nbytes": len(buf)}
        for name, (dtype, shape, buf) in sorted(tensors.items())
    }
    return {
        "path": str(p),
        "size_bytes": len(raw),
        "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "metadata": metadata,
        "tensors": summary_tensors,
        "tensor_count": len(summary_tensors),
    }
