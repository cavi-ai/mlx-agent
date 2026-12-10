"""Native MLX LoRA optimization for a converted single-branch Wan backbone.

The caller owns dataset preparation, compute admission, and durable artifacts.
This runtime never changes converted model files or writes checkpoint paths.
Strictly stdlib-importable at top level (mlx is imported lazily on execution).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import zipfile
from dataclasses import asdict, is_dataclass
from functools import partial
from typing import Any, Optional

MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024

_REAL_WAN_LORA_LINEAR_CLS: Optional[type] = None


def _import_mlx():
    try:
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx import nn
        from mlx.utils import tree_flatten, tree_map, tree_unflatten
    except ImportError as exc:  # pragma: no cover - stdlib-only envs
        raise RuntimeError("MLX is required for WanMLXTrainingSession.") from exc
    return mx, nn, optim, tree_flatten, tree_map, tree_unflatten


def _get_real_lora_linear_cls(*, allow_missing: bool = False) -> Optional[type]:
    global _REAL_WAN_LORA_LINEAR_CLS
    if _REAL_WAN_LORA_LINEAR_CLS is not None:
        return _REAL_WAN_LORA_LINEAR_CLS
    try:
        mx, nn, _, _, _, _ = _import_mlx()
    except RuntimeError:
        if allow_missing:
            return None
        raise

    class _MLXTrainableLoRALinear(nn.Module):
        def __init__(self, linear, rank, alpha, key):
            super().__init__()
            out_features, in_features = linear.weight.shape
            if isinstance(linear, nn.QuantizedLinear):
                in_features = in_features * 32 // linear.bits
            linear.freeze()
            self.linear = linear
            self.scale = alpha / rank
            bound = 1 / math.sqrt(in_features)
            self.lora_a = mx.random.uniform(
                low=-bound, high=bound, shape=(rank, in_features), dtype=mx.float32, key=key
            )
            self.lora_b = mx.zeros((out_features, rank), dtype=mx.float32)

        def __call__(self, x):
            baseline = self.linear(x)
            update = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
            return baseline + (self.scale * update).astype(baseline.dtype)

    _REAL_WAN_LORA_LINEAR_CLS = _MLXTrainableLoRALinear
    return _REAL_WAN_LORA_LINEAR_CLS


class _LazyWanLoRALinearMeta(type):
    def __instancecheck__(cls, instance: object) -> bool:
        real = _get_real_lora_linear_cls(allow_missing=True)
        if real is not None and isinstance(instance, real):
            return True
        return super().__instancecheck__(instance)


class TrainableLoRALinear(metaclass=_LazyWanLoRALinearMeta):
    """Frozen Wan base linear + fp32 LoRA master weights (lazy mlx.nn.Module)."""

    def __new__(cls, linear, rank, alpha, key):
        real = _get_real_lora_linear_cls(allow_missing=False)
        assert real is not None
        return real(linear, rank, alpha, key)


def _array_bytes(value, mx):
    material = value.astype(mx.float32) if value.dtype == mx.bfloat16 else value
    mx.eval(material)
    raw = material.reshape(-1).view(mx.uint8)
    mx.eval(raw)
    return memoryview(raw).tobytes()


def _config_dict(config):
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, dict):
        return config
    return {
        k: v
        for k, v in vars(config).items()
        if isinstance(v, (str, int, float, bool, list, tuple, dict, type(None)))
    }


def _fingerprint(model, *, exclude_keys=()):
    mx, _, _, tree_flatten, _, _ = _import_mlx()
    excluded = set(exclude_keys)
    digest = hashlib.sha256()
    digest.update(json.dumps(_config_dict(model.config), sort_keys=True).encode())
    for name, value in sorted(tree_flatten(model.parameters())):
        if name in excluded:
            continue
        digest.update(name.encode() + b"\0")
        digest.update(str(value.dtype).encode() + b"\0")
        digest.update(str(value.shape).encode() + b"\0")
        digest.update(_array_bytes(value, mx))
    return "sha256:" + digest.hexdigest()


class WanMLXTrainingSession:
    def __init__(
        self,
        model,
        *,
        targets,
        rank,
        alpha,
        learning_rate,
        seed=42,
        compile_step=True,
        max_grad_norm=None,
    ):
        mx, nn, optim, tree_flatten, tree_map, tree_unflatten = _import_mlx()
        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            raise ValueError("Wan MLX training requires the Metal GPU.")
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
        ):
            raise ValueError("Invalid MLX LoRA configuration.")
        if max_grad_norm is not None and (
            type(max_grad_norm) not in (int, float)
            or not math.isfinite(max_grad_norm)
            or max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be a finite positive float or None.")
        if (
            model.config.model_type != "t2v"
            or model.config.model_version != "2.1"
            or model.config.dual_model
            or model.config.in_dim != model.config.out_dim
        ):
            raise ValueError("Only converted single-branch Wan 2.1 T2V is supported.")
        if (
            type(targets) is not tuple
            or not targets
            or targets != tuple(sorted(set(targets)))
            or any(type(name) is not str or not name for name in targets)
        ):
            raise ValueError("Targets must be explicit, sorted and unique.")
        modules = dict(model.named_modules())
        if any(
            name not in modules
            or not isinstance(modules[name], (nn.Linear, nn.QuantizedLinear))
            for name in targets
        ):
            raise ValueError("An unsupported LoRA target was requested.")

        self._mx = mx
        self._nn = nn
        self._tree_flatten = tree_flatten
        self._tree_map = tree_map
        self._tree_unflatten = tree_unflatten

        self.base_identity = _fingerprint(model)
        self.model = model
        self.targets = targets
        self.rank, self.alpha = rank, alpha
        self.compile_step = bool(compile_step)
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else None
        self.steps = 0
        self._failed = False
        self._metadata = {
            "schema": "wan-mlx-training-state/1",
            "base": self.base_identity,
            "targets": list(targets),
            "rank": rank,
            "alpha": alpha,
            "learning_rate": float(learning_rate),
            "seed": seed,
        }
        keys = mx.random.split(mx.random.key(seed), len(targets))
        replacements = [
            (name, TrainableLoRALinear(modules[name], rank, alpha, keys[index]))
            for index, name in enumerate(targets)
        ]
        model.freeze()
        model.update_modules(tree_unflatten(replacements))
        self._frozen_identity = _fingerprint(
            model,
            exclude_keys={
                name + suffix for name in targets for suffix in (".lora_a", ".lora_b")
            },
        )
        self.optimizer = optim.AdamW(learning_rate=learning_rate, weight_decay=0)
        self.optimizer.init(model.trainable_parameters())
        mx.eval(self.model.state, self.optimizer.state)
        self._require_trainable_boundary()
        self._gradient = nn.value_and_grad(model, self._loss)
        self._step_fn: Any = None
        self._compiled_state: Any = None
        self._bind_step_fn()

    def _require_trainable_boundary(self):
        expected = {
            name + suffix for name in self.targets for suffix in (".lora_a", ".lora_b")
        }
        actual = dict(self._tree_flatten(self.model.trainable_parameters()))
        if set(actual) != expected:
            raise ValueError("The frozen base boundary changed.")
        return actual

    def verify_frozen_base_unchanged(self) -> bool:
        """Re-hash every frozen base parameter and verify bit-exact equality."""
        current = _fingerprint(
            self.model,
            exclude_keys={
                name + suffix for name in self.targets for suffix in (".lora_a", ".lora_b")
            },
        )
        return current == self._frozen_identity

    def _loss(self, model, clean, noise, context, sigma):
        mx = self._mx
        sigma_b = sigma.astype(mx.float32)[:, None, None, None, None]
        mixture = (1.0 - sigma_b) * clean + sigma_b * noise
        patch = model.config.patch_size
        seq_len = math.prod(
            clean.shape[index + 2] // patch[index] for index in range(3)
        )
        outputs = model(
            list(mixture),
            sigma * model.config.num_train_timesteps,
            list(context),
            seq_len,
        )
        prediction = mx.stack(outputs)
        return mx.mean(mx.square(prediction.astype(mx.float32) - (noise - clean)))

    def _bind_step_fn(self) -> None:
        mx = self._mx
        tree_flatten = self._tree_flatten
        tree_map = self._tree_map
        max_norm = self.max_grad_norm

        def _raw_step(clean, noise, context, sigma):
            loss, gradients = self._gradient(self.model, clean, noise, context, sigma)
            flat = dict(tree_flatten(gradients))
            norm = mx.sqrt(
                sum(mx.sum(mx.square(value.astype(mx.float32))) for value in flat.values())
            )
            if max_norm is not None:
                clip_coeff = mx.minimum(
                    mx.array(1.0, dtype=mx.float32),
                    mx.array(max_norm, dtype=mx.float32) / (norm + mx.array(1e-6, dtype=mx.float32)),
                )
                gradients = tree_map(lambda g: g * clip_coeff.astype(g.dtype), gradients)
            self.optimizer.update(self.model, gradients)
            return loss, norm

        self._compiled_state = [self.model.state, self.optimizer.state]
        if self.compile_step:
            self._step_fn = partial(
                mx.compile,
                inputs=self._compiled_state,
                outputs=self._compiled_state,
            )(_raw_step)
        else:
            self._step_fn = _raw_step

    def train_step(self, clean, noise, context, sigma):
        mx = self._mx
        if self._failed:
            raise ValueError(
                "Restore a valid checkpoint after a failed optimizer update."
            )
        self._require_trainable_boundary()
        patch = self.model.config.patch_size
        if (
            clean.ndim != 5
            or clean.shape != noise.shape
            or clean.shape[0] < 1
            or clean.shape[1] != self.model.config.in_dim
            or any(
                value <= 0 or value % stride
                for value, stride in zip(clean.shape[2:], patch)
            )
            or context.ndim != 3
            or context.shape[0] != clean.shape[0]
            or not 0 < context.shape[1] <= self.model.config.text_len
            or context.shape[2] != self.model.config.text_dim
            or sigma.shape != (clean.shape[0],)
        ):
            raise ValueError("Invalid Wan training batch shape.")
        for value in (clean, noise, context, sigma):
            if (
                value.dtype not in (mx.float16, mx.bfloat16, mx.float32)
                or not mx.all(mx.isfinite(value)).item()
            ):
                raise ValueError(
                    "Training inputs must be finite floating-point tensors."
                )
        if not mx.all((sigma >= 0) & (sigma <= 1)).item():
            raise ValueError("Flow-matching sigma must be between zero and one.")

        started = time.perf_counter()
        if self.compile_step:
            try:
                loss, norm = self._step_fn(clean, noise, context, sigma)
                mx.eval(loss, norm, self._compiled_state)
            except Exception:
                self._failed = True
                raise
            loss_val = float(loss.item())
            norm_val = float(norm.item())
            if not math.isfinite(loss_val) or not math.isfinite(norm_val):
                self._failed = True
                raise ValueError("Non-finite Wan training measurement.")
        else:
            loss, gradients = self._gradient(self.model, clean, noise, context, sigma)
            flat = dict(self._tree_flatten(gradients))
            if set(flat) != set(self._require_trainable_boundary()):
                raise ValueError("Unexpected optimizer parameters.")
            norm = mx.sqrt(
                sum(mx.sum(mx.square(value.astype(mx.float32))) for value in flat.values())
            )
            mx.eval(loss, norm, gradients)
            loss_val = float(loss.item())
            norm_val = float(norm.item())
            if not math.isfinite(loss_val) or not math.isfinite(norm_val):
                raise ValueError("Non-finite Wan training measurement.")
            if self.max_grad_norm is not None:
                clip_coeff = mx.minimum(
                    mx.array(1.0, dtype=mx.float32),
                    mx.array(self.max_grad_norm, dtype=mx.float32)
                    / (norm + mx.array(1e-6, dtype=mx.float32)),
                )
                gradients = self._tree_map(lambda g: g * clip_coeff.astype(g.dtype), gradients)
            try:
                self.optimizer.update(self.model, gradients)
                mx.eval(self.model.trainable_parameters(), self.optimizer.state)
            except Exception:
                self._failed = True
                raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.steps += 1
        return {
            "step": self.steps,
            "loss": loss_val,
            "gradient_norm": norm_val,
            "batch_size": int(clean.shape[0]),
            "step_ms": elapsed_ms,
            "compiled": self.compile_step,
        }

    def adapter_weights(self):
        mx = self._mx
        parameters = self._require_trainable_boundary()
        result = {}
        for name in self.targets:
            result[name + ".lora_A.weight"] = parameters[name + ".lora_a"]
            result[name + ".lora_B.weight"] = parameters[name + ".lora_b"]
            result[name + ".alpha"] = mx.array(self.alpha, dtype=mx.float32)
        return result

    def _state(self):
        mx = self._mx
        result = {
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
        return result

    def checkpoint_bytes(self):
        mx = self._mx
        if self._failed:
            raise ValueError("A failed optimizer update cannot be checkpointed.")
        self._require_trainable_boundary()
        values = self._state()
        metadata = json.dumps(self._metadata, sort_keys=True).encode()
        values["metadata"] = mx.array(list(metadata), dtype=mx.uint8)
        output = io.BytesIO()
        mx.savez(output, **values)
        payload = output.getvalue()
        if len(payload) > MAX_CHECKPOINT_BYTES:
            raise ValueError("MLX checkpoint exceeds its supported size.")
        return payload

    def restore_checkpoint(self, payload):
        mx = self._mx
        if type(payload) is not bytes or len(payload) > MAX_CHECKPOINT_BYTES:
            raise ValueError("Invalid MLX checkpoint.")
        expected = self._state()
        expected["metadata"] = mx.zeros(
            (len(json.dumps(self._metadata, sort_keys=True).encode()),), dtype=mx.uint8
        )
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                entries = archive.infolist()
                names = [entry.filename for entry in entries]
                if (
                    set(names) != {key + ".npy" for key in expected}
                    or len(names) != len(expected)
                    or any(
                        entry.compress_type != zipfile.ZIP_STORED for entry in entries
                    )
                    or sum(entry.file_size for entry in entries) > MAX_CHECKPOINT_BYTES
                ):
                    raise ValueError
                for entry in entries:
                    reference = expected[entry.filename[:-4]]
                    if entry.file_size > reference.size * reference.dtype.size + 4096:
                        raise ValueError
            restored = mx.load(io.BytesIO(payload), format="npz")
            for key, reference in expected.items():
                value = restored[key]
                if value.shape != reference.shape or value.dtype != reference.dtype:
                    raise ValueError
                if (
                    value.dtype in (mx.float16, mx.bfloat16, mx.float32)
                    and not mx.all(mx.isfinite(value)).item()
                ):
                    raise ValueError
            metadata = bytes(restored["metadata"].tolist()).decode()
            if json.loads(metadata) != self._metadata:
                raise ValueError
            step = int(restored["completed_steps"].item())
            if step != int(restored["optimizer.step"].item()):
                raise ValueError
            parameters = [
                (key[len("adapter.") :], value)
                for key, value in restored.items()
                if key.startswith("adapter.")
            ]
            optimizer = [
                (key[len("optimizer.") :], value)
                for key, value in restored.items()
                if key.startswith("optimizer.")
            ]
        except Exception as error:
            raise ValueError("Invalid or incompatible MLX checkpoint.") from error
        self.model.update(self._tree_unflatten(parameters))
        self.optimizer.state = self._tree_unflatten(optimizer)
        mx.eval(self.model.state, self.optimizer.state)
        self.steps = step
        self._failed = False
        self._require_trainable_boundary()
        self._bind_step_fn()
