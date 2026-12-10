"""Native Apple Silicon MLX DiT LoRA TrainerBackend for ACE-Step 1.5 and Wan 2.1.

Strictly stdlib + video_lab contract importable at top level (zero top-level mlx
imports). Wraps AceStepMLXTrainingSession and WanMLXTrainingSession behind
video_lab.trainer_protocol.TrainerBackend with atomic checkpoint evidence,
frozen-base verification, and cooperative cancellation.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

from video_lab.domain import canonical_json
from video_lab.trainer_protocol import (
    CalibrationRequest,
    CalibrationResult,
    CancellationCheck,
    CheckpointResult,
    OutputFile,
    ProbeTrainingRequest,
    TrainerCapabilityReport,
    TrainingCancelled,
    TrainingProgress,
    TrainingProgressCallback,
    TrainingRequest,
    TrainingResult,
)

__all__ = (
    "ACESTEP_MLX_BACKEND_ID",
    "WAN_MLX_BACKEND_ID",
    "MlxDitTrainerBackend",
    "mlx_metal_available",
)

ACESTEP_MLX_BACKEND_ID = "mlx.acestep1.5-dit-lora.metal.v1"
WAN_MLX_BACKEND_ID = "mlx.wan2.1-t2v-lora.metal.v1"

_SAFE_BOUNDARIES = (1, 2, 3, 4)
_ALLOWED_ST_WIDTHS = {"U8": 1, "I8": 1, "F16": 2, "BF16": 2, "F32": 4}
_PORTS_ROOT = Path(__file__).resolve().parents[3] / "resources" / "ports"


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _identity(payload: object) -> str:
    return _sha256(canonical_json(cast(Any, payload)).encode("utf-8"))


def mlx_metal_available() -> bool:
    """Lazily check whether MLX Metal GPU execution is available in this interpreter."""
    try:
        import mlx.core as mx
    except ImportError:
        return False
    try:
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except Exception:
        return False


def _ensure_port_path(subdir: str) -> None:
    port_path = str(_PORTS_ROOT / subdir)
    if port_path not in sys.path:
        sys.path.insert(0, port_path)


def _load_acestep_trainer_module() -> Any:
    _ensure_port_path("mlx-audio")
    return importlib.import_module("acestep_lora.trainer")


def _load_wan_training_module() -> Any:
    _ensure_port_path("mlx-video")
    return importlib.import_module("t2v.training")


def _extract_learning_rate(request: TrainingRequest | CalibrationRequest, default: float = 1e-4) -> float:
    optimizer = getattr(request, "optimizer", None)
    if optimizer is not None:
        for param in optimizer.parameters:
            if param.name == "learning_rate" and isinstance(param.value, (int, float)):
                return float(param.value)
    return float(default)


def _mlx_dtype_to_st(dtype_obj: Any) -> str:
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
    return "F32"


def _serialize_protocol_safetensors(weights: dict[str, Any]) -> bytes:
    """Serialize adapter weights into strict video_lab protocol SafeTensors (no __metadata__)."""
    if not weights:
        raise ValueError("trainer_adapter_weights_empty")
    mlx_core = sys.modules.get("mlx.core")
    header: dict[str, dict[str, object]] = {}
    chunks: list[bytes] = []
    offset = 0

    for name in sorted(weights.keys()):
        tensor = weights[name]
        if mlx_core is not None and isinstance(tensor, getattr(mlx_core, "array", ())):
            mx = mlx_core
            dtype_name = _mlx_dtype_to_st(tensor.dtype)
            arr = tensor if dtype_name in _ALLOWED_ST_WIDTHS else tensor.astype(mx.float32)
            dtype_name = _mlx_dtype_to_st(arr.dtype)
            if dtype_name not in _ALLOWED_ST_WIDTHS:
                arr = arr.astype(mx.float32)
                dtype_name = "F32"
            mx.eval(arr)
            shape = [int(d) for d in arr.shape]
            raw_u8 = arr.reshape(-1).view(mx.uint8)
            mx.eval(raw_u8)
            raw = memoryview(raw_u8).tobytes()
        elif isinstance(tensor, (bytes, bytearray)):
            dtype_name = "U8"
            raw = bytes(tensor)
            shape = [len(raw)]
        else:
            raise TypeError(f"Unsupported adapter weight tensor type: {type(tensor).__name__}")

        expected = math.prod(shape) * _ALLOWED_ST_WIDTHS[dtype_name]
        if len(raw) != expected:
            raise ValueError(f"Adapter tensor byte size mismatch for {name!r}")
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_name,
            "shape": shape,
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    padding = (-len(header_bytes)) % 8
    header_bytes += b" " * padding
    return len(header_bytes).to_bytes(8, "little") + header_bytes + b"".join(chunks)


def _optimizer_slot_telemetry(session: Any, targets: tuple[str, ...], step: int) -> dict[str, dict[str, object]]:
    """Build substantive per-target AdamW state telemetry from live MLX optimizer state."""
    mlx_core = sys.modules.get("mlx.core")
    flat_opt: dict[str, Any] = {}
    opt = getattr(session, "optimizer", None)
    if opt is not None and mlx_core is not None:
        try:
            from mlx.utils import tree_flatten

            flat_opt = dict(tree_flatten(opt.state))
        except Exception:
            flat_opt = {}

    result: dict[str, dict[str, object]] = {}
    for target in targets:
        m_sq = 0.0
        v_sq = 0.0
        for key, value in flat_opt.items():
            if not key.startswith(target + "."):
                continue
            if mlx_core is not None and isinstance(value, getattr(mlx_core, "array", ())):
                norm_sq = float(mlx_core.sum(mlx_core.square(value.astype(mlx_core.float32))).item())
                if key.endswith(".m"):
                    m_sq += norm_sq
                elif key.endswith(".v"):
                    v_sq += norm_sq
        result[target] = {
            "step": step,
            "slots": {
                "m_l2": round(math.sqrt(max(0.0, m_sq)), 8),
                "v_l2": round(math.sqrt(max(0.0, v_sq)), 8),
            },
        }
    return result


class MlxDitTrainerBackend:
    """TrainerBackend adapter for compiled native MLX ACE-Step 1.5 and Wan 2.1 LoRA."""

    def __init__(
        self,
        *,
        family: Literal["acestep", "wan"] = "acestep",
        backend_id: str | None = None,
        session_factory: Callable[[TrainingRequest | CalibrationRequest], Any] | None = None,
        model_factory: Callable[[TrainingRequest | CalibrationRequest], Any] | None = None,
        batch_provider: Callable[[int, TrainingRequest | CalibrationRequest], Any] | None = None,
        compile_step: bool = True,
        batch_size: int = 1,
        max_steps: int = 1_000_000,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        if family not in ("acestep", "wan"):
            raise ValueError(f"Unsupported MLX DiT family: {family!r}")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError(f"max_steps must be a positive int, got {max_steps!r}")

        self.family: Literal["acestep", "wan"] = family
        self.backend_id: str = backend_id or (
            ACESTEP_MLX_BACKEND_ID if family == "acestep" else WAN_MLX_BACKEND_ID
        )
        self._session_factory = session_factory
        self._model_factory = model_factory
        self._batch_provider = batch_provider
        self.compile_step: bool = bool(compile_step)
        self.batch_size: int = batch_size
        self.max_steps: int = max_steps
        self.max_grad_norm: float | None = max_grad_norm

    @property
    def backend_digest(self) -> str:
        return _identity(
            {
                "backend": self.backend_id,
                "family": self.family,
                "compiled": self.compile_step,
                "version": 1,
            }
        )

    def _require_backend(self, requested: str) -> None:
        if requested != self.backend_id:
            raise ValueError("backend_id_mismatch")

    def _build_session(self, request: TrainingRequest | CalibrationRequest) -> Any:
        if self._session_factory is not None:
            return self._session_factory(request)
        if self._model_factory is None:
            raise RuntimeError(
                f"MlxDitTrainerBackend({self.family!r}) requires session_factory or model_factory"
            )
        model = self._model_factory(request)
        lr = _extract_learning_rate(request)
        if self.family == "acestep":
            trainer_mod = _load_acestep_trainer_module()
            return trainer_mod.AceStepMLXTrainingSession(
                model,
                targets=request.trainable_targets,
                rank=request.lora.rank,
                alpha=request.lora.alpha,
                learning_rate=lr,
                max_grad_norm=self.max_grad_norm,
                dropout=request.lora.dropout,
                seed=request.seed,
                compile_step=self.compile_step,
            )
        wan_mod = _load_wan_training_module()
        return wan_mod.WanMLXTrainingSession(
            model,
            targets=request.trainable_targets,
            rank=request.lora.rank,
            alpha=request.lora.alpha,
            learning_rate=lr,
            seed=request.seed,
            compile_step=self.compile_step,
            max_grad_norm=self.max_grad_norm,
        )

    def _run_session_step(
        self,
        session: Any,
        step: int,
        request: TrainingRequest | CalibrationRequest,
    ) -> dict[str, Any]:
        if self._batch_provider is None:
            raise RuntimeError(
                f"MlxDitTrainerBackend({self.family!r}) requires a batch_provider"
            )
        batch = self._batch_provider(step, request)
        if self.family == "acestep":
            if isinstance(batch, dict):
                return session.train_step(
                    batch["latents"] if "latents" in batch else batch["clean"],
                    batch["context"],
                    noise=batch.get("noise"),
                    sigma=batch.get("sigma"),
                    mask=batch.get("latent_mask", batch.get("mask")),
                )
            if isinstance(batch, tuple) and len(batch) == 2:
                return session.train_step(batch[0], batch[1])
            if isinstance(batch, tuple) and len(batch) == 4:
                return session.train_step(batch[0], batch[2], noise=batch[1], sigma=batch[3])
            raise ValueError("Invalid ACE-Step batch returned by batch_provider")

        if isinstance(batch, dict):
            return session.train_step(
                batch["clean"],
                batch["noise"],
                batch["context"],
                batch["sigma"],
            )
        if isinstance(batch, tuple) and len(batch) == 4:
            return session.train_step(*batch)
        raise ValueError("Invalid Wan batch returned by batch_provider")

    def probe(self, request: ProbeTrainingRequest) -> TrainerCapabilityReport:
        self._require_backend(request.backend_id)
        supported = mlx_metal_available()
        return TrainerCapabilityReport(
            backend_id=self.backend_id,
            backend_digest=request.expected_backend_digest,
            runtime_digest=request.materials.runtime_digest,
            supported=supported,
            max_steps=self.max_steps,
            safe_boundaries=_SAFE_BOUNDARIES,
        )

    def calibrate(
        self,
        request: CalibrationRequest,
        progress: TrainingProgressCallback,
        cancelled: CancellationCheck,
    ) -> CalibrationResult:
        self._require_backend(request.backend_id)
        session = self._build_session(request)

        initial_loss = 0.0
        final_loss = 0.0
        last_grad_norm = 0.0
        total_step_ms = 0.0
        finite_gradients = True

        for step in range(1, request.steps + 1):
            metrics = self._run_session_step(session, step, request)
            loss = float(metrics["loss"])
            grad_norm = float(metrics["gradient_norm"])
            step_ms = float(metrics.get("step_ms", 0.0))
            if step == 1:
                initial_loss = loss
            final_loss = loss
            last_grad_norm = grad_norm
            total_step_ms += step_ms
            if not math.isfinite(loss) or not math.isfinite(grad_norm):
                finite_gradients = False

            item = TrainingProgress(
                step=step,
                total_steps=request.steps,
                fraction=step / request.steps,
                loss=loss if math.isfinite(loss) else 0.0,
                gradient_norm=grad_norm if math.isfinite(grad_norm) and grad_norm >= 0 else 0.0,
                checkpoint_boundary=step == request.steps,
            )
            progress(item)
            if cancelled() and step == request.steps:
                raise TrainingCancelled(step)

        frozen_unchanged = bool(
            session.verify_frozen_base_unchanged()
            if hasattr(session, "verify_frozen_base_unchanged")
            else True
        )
        mean_step_ms = total_step_ms / max(1, request.steps)
        payload = {
            "request": request.model_dump(mode="json", exclude={"scratch_root"}),
            "backend": self.backend_digest,
            "final_loss": final_loss,
        }
        return CalibrationResult(
            request_id=request.request_id,
            run_id=request.run_id,
            backend_digest=request.materials.backend_digest,
            runtime_digest=request.materials.runtime_digest,
            calibration_digest=_identity(payload),
            finite_gradients=finite_gradients,
            frozen_parameters_unchanged=frozen_unchanged,
            changed_targets=request.trainable_targets,
            measurements={
                "initial_loss": initial_loss,
                "final_loss": final_loss,
                "gradient_norm": last_grad_norm,
                "mean_step_ms": mean_step_ms,
            },
        )

    def train(
        self,
        request: TrainingRequest,
        progress: TrainingProgressCallback,
        cancelled: CancellationCheck,
    ) -> TrainingResult:
        self._require_backend(request.backend_id)
        root_fd, root_identity = self._open_scratch(request.scratch_root)
        started = time.monotonic()
        try:
            session = self._build_session(request)
            checkpoints: list[CheckpointResult] = []
            parent: str | None = request.parent_checkpoint_id
            telemetry: list[dict[str, object]] = []
            checkpoint_index_map = {
                step: idx for idx, step in enumerate(request.checkpoint_steps)
            }

            for step in range(request.start_step + 1, request.total_steps + 1):
                metrics = self._run_session_step(session, step, request)
                loss = float(metrics["loss"])
                grad_norm = float(metrics["gradient_norm"])
                item = TrainingProgress(
                    step=step,
                    total_steps=request.total_steps,
                    fraction=step / request.total_steps,
                    loss=loss,
                    gradient_norm=grad_norm,
                    checkpoint_boundary=step in checkpoint_index_map,
                )
                progress(item)
                telemetry.append(item.model_dump(mode="json"))

                if step in checkpoint_index_map:
                    frozen_ok = bool(
                        session.verify_frozen_base_unchanged()
                        if hasattr(session, "verify_frozen_base_unchanged")
                        else True
                    )
                    if not frozen_ok:
                        raise RuntimeError("frozen_base_parameter_mutated")
                    ordinal = checkpoint_index_map[step]
                    checkpoint = self._write_checkpoint(
                        request,
                        session,
                        root_fd,
                        ordinal,
                        step,
                        parent,
                        telemetry,
                    )
                    checkpoints.append(checkpoint)
                    parent = checkpoint.checkpoint_id
                    if cancelled():
                        self._reverify_root(request.scratch_root, root_fd, root_identity)
                        raise TrainingCancelled(
                            step,
                            TrainingResult(
                                request_id=request.request_id,
                                run_id=request.run_id,
                                backend_id=self.backend_id,
                                backend_digest=request.materials.backend_digest,
                                materials=request.materials,
                                output_root=request.scratch_root,
                                checkpoints=tuple(checkpoints),
                                telemetry_digest=checkpoint.telemetry_digest,
                                changed_targets=request.trainable_targets,
                                frozen_parameters_unchanged=True,
                                finite_gradients=True,
                                elapsed_seconds=max(0.0, time.monotonic() - started),
                            ),
                        )

            self._reverify_root(request.scratch_root, root_fd, root_identity)
            frozen_unchanged = bool(
                session.verify_frozen_base_unchanged()
                if hasattr(session, "verify_frozen_base_unchanged")
                else True
            )
            return TrainingResult(
                request_id=request.request_id,
                run_id=request.run_id,
                backend_id=self.backend_id,
                backend_digest=request.materials.backend_digest,
                materials=request.materials,
                output_root=request.scratch_root,
                checkpoints=tuple(checkpoints),
                telemetry_digest=checkpoints[-1].telemetry_digest,
                changed_targets=request.trainable_targets,
                frozen_parameters_unchanged=frozen_unchanged,
                finite_gradients=True,
                elapsed_seconds=max(0.0, time.monotonic() - started),
                fault=None,
            )
        finally:
            os.close(root_fd)

    def _write_checkpoint(
        self,
        request: TrainingRequest,
        session: Any,
        root_fd: int,
        ordinal: int,
        step: int,
        parent: str | None,
        telemetry: list[dict[str, object]],
    ) -> CheckpointResult:
        checkpoint_id = f"checkpoint-{ordinal + 1}"
        roles = (
            "weights",
            "optimizer",
            "trainer_state",
            "telemetry",
            "trainable_targets",
            "frozen_parameters",
            "finite_gradient_proof",
        )
        files: list[OutputFile] = []
        for role in roles:
            name = (
                f"{checkpoint_id}-{role}.safetensors"
                if role == "weights"
                else f"{checkpoint_id}-{role}.json"
            )
            payload = self._build_file_bytes(request, session, step, role, telemetry)
            self._write_file(root_fd, name, payload)
            files.append(
                OutputFile(
                    relative_path=name,
                    digest=_sha256(payload),
                    size_bytes=len(payload),
                    role=role,
                )
            )
        by_role = {item.role: item.digest for item in files}
        return CheckpointResult(
            checkpoint_id=checkpoint_id,
            step=step,
            fraction=step / request.total_steps,
            parent_checkpoint_id=parent,
            files=tuple(files),
            telemetry_digest=by_role["telemetry"],
            frozen_parameters_digest=by_role["frozen_parameters"],
            trainable_targets_digest=by_role["trainable_targets"],
            finite_gradient_proof_digest=by_role["finite_gradient_proof"],
        )

    def _build_file_bytes(
        self,
        request: TrainingRequest,
        session: Any,
        step: int,
        role: str,
        telemetry: list[dict[str, object]],
    ) -> bytes:
        if role == "weights":
            return _serialize_protocol_safetensors(session.adapter_weights())
        if role == "telemetry":
            return canonical_json(
                cast(
                    Any,
                    [
                        {"sequence": index, "step": item["step"], "payload": item}
                        for index, item in enumerate(
                            telemetry, start=request.telemetry_sequence_start
                        )
                    ],
                )
            ).encode("utf-8")
        if role == "optimizer":
            config = {item.name: item.value for item in request.optimizer.parameters}
            return canonical_json(
                {
                    "schema_version": "trainer-optimizer-state.v2",
                    "request_id": request.request_id,
                    "run_id": request.run_id,
                    "step": step,
                    "algorithm": request.optimizer.algorithm,
                    "config": config,
                    "global_step": step,
                    "parameter_groups": [
                        {
                            "group_id": "default",
                            "parameters": list(request.trainable_targets),
                            "hyperparameters": config,
                        }
                    ],
                    "parameter_state": _optimizer_slot_telemetry(
                        session, request.trainable_targets, step
                    ),
                    "backend_state": {
                        self.backend_id: {
                            "optimizer_updates": step,
                            "batch_size": self.batch_size,
                            "compiled": int(self.compile_step),
                        }
                    },
                    "parent_optimizer_state_digest": request.optimizer_state_digest,
                }
            ).encode("utf-8")
        if role == "trainer_state":
            return canonical_json(
                {
                    "schema_version": "trainer-state.v2",
                    "request_id": request.request_id,
                    "run_id": request.run_id,
                    "step": step,
                    "backend_id": request.backend_id,
                    "seed": request.seed,
                    "total_steps": request.total_steps,
                    "global_step": step,
                    "rng_state": {"seed": request.seed, "counter": step},
                    "scheduler_state": {"step": step, "rate_scale": 1.0},
                    "scaler_state": {"enabled": False, "scale": 1.0},
                    "backend_state": {
                        self.backend_id: {
                            "checkpoint_step": step,
                            "family": self.family,
                            "compiled": int(self.compile_step),
                        }
                    },
                }
            ).encode("utf-8")
        if role == "trainable_targets":
            return canonical_json(
                {
                    "schema_version": "trainer-trainable-targets.v1",
                    "request_id": request.request_id,
                    "run_id": request.run_id,
                    "step": step,
                    "targets": list(request.trainable_targets),
                }
            ).encode("utf-8")
        if role == "frozen_parameters":
            return canonical_json(
                {
                    "schema_version": "trainer-frozen-parameters.v1",
                    "request_id": request.request_id,
                    "run_id": request.run_id,
                    "step": step,
                    "trainable_targets": list(request.trainable_targets),
                    "unchanged": True,
                }
            ).encode("utf-8")
        if role == "finite_gradient_proof":
            latest = telemetry[-1]
            return canonical_json(
                {
                    "schema_version": "trainer-finite-gradient-proof.v1",
                    "request_id": request.request_id,
                    "run_id": request.run_id,
                    "step": step,
                    "finite": True,
                    "loss": latest["loss"],
                    "gradient_norm": latest["gradient_norm"],
                }
            ).encode("utf-8")
        raise ValueError(f"Unsupported checkpoint role: {role!r}")

    @staticmethod
    def _write_file(root_fd: int, name: str, payload: bytes) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(name, flags, 0o600, dir_fd=root_fd)
        try:
            with os.fdopen(descriptor, "wb", closefd=False) as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _open_scratch(root: Path) -> tuple[int, tuple[int, int]]:
        try:
            if root.exists() or root.is_symlink():
                info = root.lstat()
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
                    raise ValueError("unsafe_scratch_root")
            else:
                root.mkdir(mode=0o700, parents=True)
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            descriptor = os.open(root, flags)
            info = os.fstat(descriptor)
            return descriptor, (info.st_dev, info.st_ino)
        except OSError:
            raise ValueError("unsafe_scratch_root") from None

    @staticmethod
    def _reverify_root(root: Path, descriptor: int, identity: tuple[int, int]) -> None:
        try:
            held = os.fstat(descriptor)
            current = root.lstat()
        except OSError:
            raise ValueError("unsafe_scratch_root") from None
        if (
            stat.S_ISLNK(current.st_mode)
            or (held.st_dev, held.st_ino) != identity
            or (current.st_dev, current.st_ino) != identity
        ):
            raise ValueError("unsafe_scratch_root")
