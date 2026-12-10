"""Confirmation-gated LoRA fuse jobs on the convert machinery."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .convert import (
    _read_receipt,
    _write_receipt,
    receipts_root,
)
from .serve import _argv_matches, _pid_alive, _pid_command
from .wiring import _MODEL


FUSE_RECEIPT_SCHEMA_VERSION = "1.0"
FUSE_RECEIPT_KIND = "fuse"
EXECUTABLE = "mlx_lm.fuse"


class FuseError(RuntimeError):
    """Classified fuse failure safe to surface in a result envelope."""

    def __init__(self, code, message, remediation):
        super().__init__(message)
        self.code = code
        self.remediation = remediation


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_adapter(adapter_path):
    """Confirm the adapter directory looks like an mlx_lm LoRA output."""
    root = Path(adapter_path)
    if not root.is_dir():
        raise FuseError(
            "adapter_invalid",
            "The adapter path is not a directory: {0}".format(adapter_path),
            "Point --adapter at a completed lora output directory.",
        )
    config = root / "adapter_config.json"
    if not config.is_file():
        raise FuseError(
            "adapter_invalid",
            "The adapter directory lacks adapter_config.json.",
            "Point --adapter at a completed lora output directory.",
        )
    try:
        value = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise FuseError(
            "adapter_invalid",
            "adapter_config.json could not be parsed: {0}".format(error),
            "Repair or regenerate the adapter before fusing.",
        )
    if not isinstance(value, dict):
        raise FuseError(
            "adapter_invalid",
            "adapter_config.json must contain a JSON object.",
            "Repair or regenerate the adapter before fusing.",
        )
    return {"adapter_config": True}


def _fuse_base_identity(snapshot):
    from .jit_serve import model_fingerprint

    return {
        "path": str(snapshot),
        "revision": snapshot.name,
        "fingerprint": model_fingerprint(snapshot),
    }


def _validate_safetensors_file(path):
    """Validate safetensors framing and tensor data_offsets without loading weights."""
    if path.is_symlink() or not path.is_file():
        return False
    size = path.stat().st_size
    if size <= 8:
        return False
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            return False
        length = struct.unpack("<Q", prefix)[0]
        if length == 0 or length > 16 * 1024 * 1024 or length + 8 >= size:
            return False
        header_bytes = stream.read(length)
        if len(header_bytes) != length:
            return False
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        return False
    entries = [value for key, value in header.items() if key != "__metadata__"]
    if not entries:
        return False
    payload_size = size - 8 - length
    for value in entries:
        if not isinstance(value, dict):
            return False
        offsets = value.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
            return False
        if not 0 <= offsets[0] < offsets[1] <= payload_size:
            return False
    return True


def fused_model_identity(output):
    """Verify fused model safetensors headers and return immutable content identities."""
    root = Path(output)
    try:
        if root.is_symlink() or not root.is_dir():
            return None
        shards = sorted(root.glob("*.safetensors"))
        if not shards or len(shards) > 256:
            return None
        shard_names = set()
        for shard in shards:
            if not _validate_safetensors_file(shard):
                return None
            shard_names.add(shard.name)
        config = root / "config.json"
        if config.exists():
            if config.is_symlink() or not config.is_file() or config.stat().st_size > 1024 * 1024:
                return None
            parsed_config = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(parsed_config, dict):
                return None
        index_file = root / "model.safetensors.index.json"
        if index_file.exists():
            if index_file.is_symlink() or not index_file.is_file() or index_file.stat().st_size > 16 * 1024 * 1024:
                return None
            parsed_index = json.loads(index_file.read_text(encoding="utf-8"))
            if not isinstance(parsed_index, dict):
                return None
            weight_map = parsed_index.get("weight_map")
            if isinstance(weight_map, dict):
                referenced = set(weight_map.values())
                if not referenced or not referenced.issubset(shard_names):
                    return None
        identities = {}
        files_to_hash = list(shards)
        if config.exists():
            files_to_hash.append(config)
        for path in files_to_hash:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            identities[path.name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
        return identities
    except (OSError, ValueError, TypeError, KeyError, AttributeError, UnicodeDecodeError):
        return None


def plan_fuse(repo, adapter, out=None, hf_cache=None):
    """Validate inputs and render the exact fuse plan; side-effect free."""
    if not isinstance(repo, str) or not _MODEL.fullmatch(repo):
        raise FuseError(
            "invalid_repo",
            "fuse requires a safe publisher/model base identifier.",
            "Pass --repo as publisher/model exactly as it appears in the Hugging Face cache.",
        )
    validate_adapter(adapter)
    from .convert import cached_snapshot

    snapshot = cached_snapshot(repo, hf_cache)
    base = _fuse_base_identity(snapshot) if snapshot else None
    if out is None:
        out = "{0}-fused".format(repo.split("/", 1)[1])
    plan = {
        "repo": repo,
        "base_identity": base,
        "adapter": str(adapter),
        "out": str(out),
        "argv": [
            EXECUTABLE,
            "--model", repo,
            "--adapter-path", str(adapter),
            "--save-path", str(out),
        ],
    }
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"))
    plan["preview_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return plan


def start_fuse(plan, receipts_dir=None, confirm=False, preview_hash=None,
               which=None, model_present=None, spawn=None, now=_utc_now,
               pid_alive=None):
    """Execute a reviewed fuse plan; the only mutating entry point."""
    from .serve import _default_spawn, _default_which

    which = which or _default_which
    native_spawn = spawn is None
    spawn = spawn or _default_spawn
    pid_alive = pid_alive or _pid_alive
    root = receipts_root(receipts_dir, FUSE_RECEIPT_KIND)

    if not confirm:
        return {"status": "preview", "plan": plan, "requires_confirmation": True}
    if not preview_hash:
        raise FuseError(
            "preview_hash_required",
            "--confirm requires the hash from a reviewed fuse preview.",
            "Run fuse start without --confirm, inspect the plan, then pass --preview-hash.",
        )
    if preview_hash != plan["preview_hash"]:
        raise FuseError(
            "preview_stale",
            "The supplied preview hash does not match this fuse plan.",
            "Re-run fuse start without --confirm and review the fresh plan.",
        )
    if which(EXECUTABLE) is None:
        raise FuseError(
            "runtime_not_installed",
            "The {0} executable is not installed.".format(EXECUTABLE),
            "Install mlx-lm yourself (pip install mlx-lm); fuse never installs runtimes.",
        )
    if model_present is not None and not model_present(plan["repo"]):
        raise FuseError(
            "model_not_local",
            "The base model is not present in the local Hugging Face cache.",
            "Download it with the runtime's own pull command first; fuse never downloads.",
        )
    if Path(plan["out"]).exists():
        raise FuseError(
            "output_exists",
            "The fused output path already exists: {0}".format(plan["out"]),
            "Pick a fresh --out path; fuse never overwrites.",
        )
    for receipt_path in sorted(root.glob("*.json")) if root.is_dir() else []:
        existing = _read_receipt(receipt_path, FUSE_RECEIPT_KIND)
        if existing is None or existing.get("completed_at"):
            continue
        if pid_alive(existing["pid"]):
            raise FuseError(
                "job_in_progress",
                "A fuse job is still running (pid {0}).".format(existing["pid"]),
                "Wait for it to finish (fuse status) before starting another.",
            )

    if plan.get("base_identity"):
        from .jit_serve import model_fingerprint

        if model_fingerprint(plan["base_identity"]["path"]) != plan["base_identity"]["fingerprint"]:
            raise FuseError(
                "preview_stale",
                "Base model changed after preview.",
                "Re-run fuse start without --confirm and review the fresh plan.",
            )

    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    name = "{0}-{1}-fuse".format(plan["repo"].split("/", 1)[1], run_id)
    log_path = root / (name + ".log")
    result_path = root / (name + ".result")
    argv = list(plan["argv"])
    if plan.get("base_identity"):
        argv[argv.index("--model") + 1] = plan["base_identity"]["path"]
    fuse_argv = list(argv)
    if native_spawn:
        argv = [
            sys.executable,
            str(Path(__file__).with_name("training_runner.py")),
            "--result",
            str(result_path),
            "--",
            *argv,
        ]
    pid = spawn(argv, str(log_path))
    receipt = {
        "schema_version": FUSE_RECEIPT_SCHEMA_VERSION,
        "kind": FUSE_RECEIPT_KIND,
        "run_id": run_id,
        "runner": "training_runner" if native_spawn else "custom",
        "base_identity": plan.get("base_identity"),
        "result_path": str(result_path),
        "repo": plan["repo"],
        "adapter": plan["adapter"],
        "out": plan["out"],
        "argv": fuse_argv,
        "pid": pid,
        "log_path": str(log_path),
        "started_at": now(),
        "preview_hash": plan["preview_hash"],
        "completed_at": None,
        "exit_status": None,
    }
    _write_receipt(root, receipt, name + ".json")
    return {"status": "started", "receipt": receipt}


def status_fuse(receipts_dir=None, pid_alive=_pid_alive, pid_command=_pid_command,
                now=_utc_now):
    """Cross-check fuse receipts against live processes; marks exits once."""
    root = receipts_root(receipts_dir, FUSE_RECEIPT_KIND)
    entries = []
    if not root.is_dir():
        return entries
    for path in sorted(root.glob("*.json")):
        receipt = _read_receipt(path, FUSE_RECEIPT_KIND)
        if receipt is None:
            continue
        entry = {
            "receipt": str(path),
            "repo": receipt["repo"],
            "adapter": receipt.get("adapter"),
            "out": receipt["out"],
            "pid": receipt["pid"],
            "log_path": receipt.get("log_path"),
            "started_at": receipt.get("started_at"),
            "completed_at": receipt.get("completed_at"),
        }
        if receipt.get("completed_at"):
            if "fused_identity" in receipt:
                entry["fused_identity"] = receipt.get("fused_identity")
            entry["state"] = receipt.get("exit_status") or "done"
            entries.append(entry)
            continue
        if pid_alive(receipt["pid"]):
            command = pid_command(receipt["pid"])
            model_token = (
                receipt["base_identity"]["path"]
                if isinstance(receipt.get("base_identity"), dict) and receipt["base_identity"].get("path")
                else receipt["repo"]
            )
            entry["state"] = "running" if _argv_matches(
                {"argv": receipt["argv"], "port": None, "repo": None, "path": model_token},
                command,
                require_port=False,
            ) else "unknown"
            entries.append(entry)
            continue

        result = None
        result_path_str = receipt.get("result_path")
        result_exists = False
        if result_path_str:
            candidate = Path(result_path_str)
            try:
                if candidate.exists() or candidate.is_symlink():
                    result_exists = True
                    if not candidate.is_symlink() and candidate.stat().st_size <= 4096:
                        result = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                result = None

        if receipt.get("runner") == "training_runner" or result_exists:
            if not isinstance(result, dict) or type(result.get("exit_code")) is not int:
                if result_exists:
                    receipt["completed_at"] = now()
                    receipt["exit_status"] = "failed"
                    receipt["fused_identity"] = None
                    _write_receipt(root, receipt, path.name)
                    entry["state"] = "failed"
                    entry["completed_at"] = receipt["completed_at"]
                    entry["fused_identity"] = None
                else:
                    entry["state"] = "unknown"
                entries.append(entry)
                continue
            fused = fused_model_identity(receipt["out"]) if result["exit_code"] == 0 else None
            exit_status = "done" if result["exit_code"] == 0 and fused else "failed"
            receipt["fused_identity"] = fused
            receipt["process_exit_code"] = result["exit_code"]
            receipt["completed_at"] = now()
            receipt["exit_status"] = exit_status
            _write_receipt(root, receipt, path.name)
            entry["fused_identity"] = fused
            entry["state"] = exit_status
            entry["completed_at"] = receipt["completed_at"]
            entries.append(entry)
            continue

        out_path = Path(receipt["out"])
        if not out_path.exists():
            exit_status = "failed"
            fused = None
        elif out_path.is_dir() and any(out_path.glob("*.safetensors")):
            fused = fused_model_identity(out_path)
            exit_status = "done" if fused else "failed"
        else:
            fused = None
            exit_status = "done"
        receipt["fused_identity"] = fused
        receipt["completed_at"] = now()
        receipt["exit_status"] = exit_status
        _write_receipt(root, receipt, path.name)
        entry["fused_identity"] = fused
        entry["state"] = exit_status
        entry["completed_at"] = receipt["completed_at"]
        entries.append(entry)
    return entries
