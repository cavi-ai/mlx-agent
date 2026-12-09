"""Non-mutating CLI inspection for zero-copy SSD-tiered MoE checkpoints.

100% Python standard library (zero MLX or third-party imports). Uses
SafeTensorsExpertIndex and plan_ssd_moe_budget to report checkpoint layout,
pinned dense size, routed expert pool size, Unified-RAM LRU/2Q budget,
coverage ratio, and recommended serving tier without writing to disk.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from typing import Any, Callable, Dict, Optional, Tuple, Union

from .host import HostInventory
from .ssd_moe_index import (
    SafeTensorsExpertIndex,
    SsdMoeIndexError,
    plan_ssd_moe_budget,
)

__all__ = [
    "BYTES_PER_GIB",
    "DEFAULT_KV_RESERVE_GB",
    "DEFAULT_SAFETY_HEADROOM_GB",
    "DEFAULT_USABLE_RAM_FRACTION",
    "MAX_BUDGET_GB",
    "add_inspect_ssd_moe_subcommand",
    "detect_host_total_ram_bytes",
    "detect_host_usable_ram_bytes",
    "format_inspect_ssd_moe_human",
    "inspect_ssd_moe",
    "run_inspect_ssd_moe",
]

BYTES_PER_GIB: int = 1024 * 1024 * 1024
DEFAULT_KV_RESERVE_GB: float = 4.0
DEFAULT_SAFETY_HEADROOM_GB: float = 2.0
DEFAULT_USABLE_RAM_FRACTION: float = 0.75
MAX_BUDGET_GB: float = 16384.0
OPERATION_NAME: str = "serve-inspect-ssd-moe"


def _skip_http(*_args: object, **_kwargs: object) -> None:
    raise RuntimeError("HTTP runtime probe skipped for host RAM inspection.")


def _validate_gb(value: object, name: str, *, allow_zero: bool = False) -> float:
    """Strictly validate a finite gigabyte budget value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in GB, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number in GB, got {value!r}")
    if allow_zero:
        if numeric < 0.0 or numeric > MAX_BUDGET_GB:
            raise ValueError(
                f"{name} must be between 0 and {int(MAX_BUDGET_GB)} GB, got {value!r}"
            )
    else:
        if numeric <= 0.0 or numeric > MAX_BUDGET_GB:
            raise ValueError(
                f"{name} must be > 0 and <= {int(MAX_BUDGET_GB)} GB, got {value!r}"
            )
    return numeric


def detect_host_total_ram_bytes(
    check_output: Optional[Callable[..., Any]] = None,
) -> int:
    """Detect total host physical RAM in bytes via sysctl hw.memsize / host.py."""
    runner = check_output or subprocess.check_output
    try:
        raw = runner(["sysctl", "-n", "hw.memsize"])
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="strict")
        total_bytes = int(str(raw).strip())
        if total_bytes > 0:
            return total_bytes
    except Exception:
        pass

    try:
        inventory = HostInventory.detect(_skip_http, check_output=runner)
        ram_gb = inventory.ram_gb
        if (
            not isinstance(ram_gb, bool)
            and isinstance(ram_gb, (int, float))
            and math.isfinite(ram_gb)
            and ram_gb > 0
        ):
            return int(round(float(ram_gb) * BYTES_PER_GIB))
    except Exception:
        pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        total_bytes = int(page_size) * int(phys_pages)
        if total_bytes > 0:
            return total_bytes
    except (AttributeError, OSError, ValueError):
        pass

    raise SsdMoeIndexError(
        "Unable to detect host RAM; pass --ram-budget-gb explicitly."
    )


def detect_host_usable_ram_bytes(
    *,
    usable_fraction: float = DEFAULT_USABLE_RAM_FRACTION,
    check_output: Optional[Callable[..., Any]] = None,
) -> Tuple[int, int]:
    """Return (total_ram_bytes, usable_ram_bytes) using usable_fraction of host RAM."""
    if (
        isinstance(usable_fraction, bool)
        or not isinstance(usable_fraction, (int, float))
        or not math.isfinite(usable_fraction)
        or usable_fraction <= 0.0
        or usable_fraction > 1.0
    ):
        raise ValueError(
            f"usable_fraction must be a finite float in (0, 1], got {usable_fraction!r}"
        )
    total_bytes = detect_host_total_ram_bytes(check_output=check_output)
    usable_bytes = max(1, int(total_bytes * float(usable_fraction)))
    return total_bytes, usable_bytes


def inspect_ssd_moe(
    path: Union[str, os.PathLike[str]],
    *,
    ram_budget_gb: Optional[float] = None,
    kv_reserve_gb: float = DEFAULT_KV_RESERVE_GB,
    safety_headroom_gb: float = DEFAULT_SAFETY_HEADROOM_GB,
    allow_hf_cache_symlinks: bool = False,
) -> Dict[str, Any]:
    """Inspect a local MoE checkpoint and compute its Unified-RAM tiering plan."""
    if isinstance(path, os.PathLike):
        model_dir: object = os.fspath(path)
    else:
        model_dir = path
    if not isinstance(model_dir, str) or not model_dir.strip() or "\x00" in model_dir:
        raise ValueError(f"path must be a non-empty directory path, got {path!r}")
    if not isinstance(allow_hf_cache_symlinks, bool):
        raise ValueError(
            f"allow_hf_cache_symlinks must be a bool, got {allow_hf_cache_symlinks!r}"
        )

    kv_gb = _validate_gb(kv_reserve_gb, "kv_reserve_gb", allow_zero=True)
    headroom_gb = _validate_gb(
        safety_headroom_gb, "safety_headroom_gb", allow_zero=True
    )

    host_total_ram_bytes: Optional[int] = None
    if ram_budget_gb is not None:
        usable_gb = _validate_gb(ram_budget_gb, "ram_budget_gb", allow_zero=False)
        usable_ram_bytes = int(round(usable_gb * BYTES_PER_GIB))
        ram_budget_source = "explicit"
    else:
        host_total_ram_bytes, usable_ram_bytes = detect_host_usable_ram_bytes()
        ram_budget_source = "auto_detected_host_75pct"

    index = SafeTensorsExpertIndex.from_directory(
        model_dir,
        allow_symlinks=False,
        allow_hf_cache_symlinks=allow_hf_cache_symlinks,
    )

    kv_reserve_bytes = int(round(kv_gb * BYTES_PER_GIB))
    safety_headroom_bytes = int(round(headroom_gb * BYTES_PER_GIB))
    plan = plan_ssd_moe_budget(
        index,
        usable_ram_bytes=usable_ram_bytes,
        kv_reserve_bytes=kv_reserve_bytes,
        safety_headroom_bytes=safety_headroom_bytes,
    )

    pinned_dense_gb = round(index.pinned_dense_bytes / BYTES_PER_GIB, 3)
    expert_pool_gb = round(index.expert_pool_bytes / BYTES_PER_GIB, 3)
    total_checkpoint_gb = round(index.total_checkpoint_bytes / BYTES_PER_GIB, 3)
    usable_ram_gb = round(plan.usable_ram_bytes / BYTES_PER_GIB, 3)
    lru_budget_gb = round(plan.ram_budget_bytes / BYTES_PER_GIB, 3)

    index_dict = index.to_dict()
    plan_dict = plan.to_dict()
    plan_dict["usable_ram_gb"] = usable_ram_gb
    plan_dict["kv_reserve_gb"] = round(plan.kv_reserve_bytes / BYTES_PER_GIB, 3)
    plan_dict["safety_headroom_gb"] = round(
        plan.safety_headroom_bytes / BYTES_PER_GIB, 3
    )
    plan_dict["lru_budget_gb"] = lru_budget_gb
    plan_dict["pinned_dense_gb"] = pinned_dense_gb
    plan_dict["expert_pool_gb"] = expert_pool_gb

    return {
        "ok": True,
        "operation": OPERATION_NAME,
        "model_dir": index.model_dir,
        "layout": index.layout,
        "num_layers": index.num_layers,
        "num_experts_per_layer": index.num_experts_per_layer,
        "total_expert_slots": index.total_expert_slots,
        "num_experts_per_tok": index.num_experts_per_tok,
        "shard_count": index.shard_count,
        "index_time_ms": round(index.index_time_ms, 3),
        "extra_disk_bytes": index.extra_disk_bytes,
        "pinned_dense_bytes": index.pinned_dense_bytes,
        "pinned_dense_gb": pinned_dense_gb,
        "expert_pool_bytes": index.expert_pool_bytes,
        "expert_pool_gb": expert_pool_gb,
        "total_checkpoint_bytes": index.total_checkpoint_bytes,
        "total_checkpoint_gb": total_checkpoint_gb,
        "usable_ram_bytes": plan.usable_ram_bytes,
        "usable_ram_gb": usable_ram_gb,
        "kv_reserve_gb": round(plan.kv_reserve_bytes / BYTES_PER_GIB, 3),
        "safety_headroom_gb": round(plan.safety_headroom_bytes / BYTES_PER_GIB, 3),
        "lru_budget_bytes": plan.ram_budget_bytes,
        "lru_budget_gb": lru_budget_gb,
        "coverage_ratio": round(plan.coverage_ratio, 6),
        "coverage_pct": round(plan.coverage_ratio * 100.0, 2),
        "max_resident_experts": plan.max_resident_experts,
        "tier": plan.tier,
        "reason": plan.reason,
        "ram_budget_source": ram_budget_source,
        "host_total_ram_bytes": host_total_ram_bytes,
        "host_total_ram_gb": (
            round(host_total_ram_bytes / BYTES_PER_GIB, 3)
            if host_total_ram_bytes is not None
            else None
        ),
        "index": index_dict,
        "plan": plan_dict,
    }


def format_inspect_ssd_moe_human(report: Dict[str, Any]) -> str:
    """Render a concise human-readable summary of an inspect_ssd_moe report."""
    top_k = report.get("num_experts_per_tok")
    top_k_suffix = f", top-{top_k}" if top_k is not None else ""
    lines = [
        f"SSD MoE inspection: {report['model_dir']}",
        f"  tier:            {report['tier']}",
        (
            f"  layout:          {report['layout']} "
            f"({report['shard_count']} shard(s), "
            f"{report['extra_disk_bytes']} B extra disk, "
            f"{report['index_time_ms']:.2f} ms)"
        ),
        f"  layers:          {report['num_layers']}",
        (
            f"  experts:         {report['num_experts_per_layer']}/layer "
            f"({report['total_expert_slots']} total slots{top_k_suffix})"
        ),
        f"  pinned dense:    {report['pinned_dense_gb']:.3f} GB",
        f"  expert pool:     {report['expert_pool_gb']:.3f} GB",
        (
            f"  usable RAM:      {report['usable_ram_gb']:.3f} GB "
            f"({report['ram_budget_source']}; "
            f"KV reserve {report['kv_reserve_gb']:.3f} GB, "
            f"headroom {report['safety_headroom_gb']:.3f} GB)"
        ),
        (
            f"  LRU budget:      {report['lru_budget_gb']:.3f} GB "
            f"(max {report['max_resident_experts']} resident experts)"
        ),
        (
            f"  coverage ratio:  {report['coverage_ratio']:.4f} "
            f"({report['coverage_pct']:.2f}%)"
        ),
        f"  reason:          {report['reason']}",
    ]
    return "\n".join(lines)


def add_inspect_ssd_moe_subcommand(
    serve_subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """Register the read-only serve inspect-ssd-moe subcommand."""
    inspector = serve_subparsers.add_parser(
        "inspect-ssd-moe",
        help="inspect a local MoE checkpoint and compute its zero-copy SSD-tiering plan",
    )
    inspector.add_argument(
        "--path",
        required=True,
        help="local model directory containing .safetensors shards",
    )
    inspector.add_argument(
        "--ram-budget-gb",
        type=float,
        default=None,
        help="usable Unified RAM budget in GB (default: 75%% of detected host RAM)",
    )
    inspector.add_argument(
        "--kv-reserve-gb",
        type=float,
        default=DEFAULT_KV_RESERVE_GB,
        help="RAM reserved for KV cache in GB (default: 4.0)",
    )
    inspector.add_argument(
        "--safety-headroom-gb",
        type=float,
        default=DEFAULT_SAFETY_HEADROOM_GB,
        help="RAM reserved for OS and Metal safety headroom in GB (default: 2.0)",
    )
    inspector.add_argument(
        "--allow-hf-cache-symlinks",
        action="store_true",
        default=False,
        help="allow Hugging Face Hub snapshot symlinks confined to sibling blobs/",
    )
    inspector.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit structured JSON output",
    )
    return inspector


def _emit_error(code: str, message: str, *, as_json: bool) -> int:
    if as_json:
        payload = {
            "ok": False,
            "operation": OPERATION_NAME,
            "error": {
                "code": code,
                "message": message,
            },
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(f"serve inspect-ssd-moe error [{code}]: {message}", file=sys.stderr)
    return 1


def run_inspect_ssd_moe(arguments: argparse.Namespace) -> int:
    """Execute mlx-agent serve inspect-ssd-moe and return exit code 0 or 1."""
    as_json = bool(getattr(arguments, "json", False))
    try:
        report = inspect_ssd_moe(
            getattr(arguments, "path", None),
            ram_budget_gb=getattr(arguments, "ram_budget_gb", None),
            kv_reserve_gb=getattr(arguments, "kv_reserve_gb", DEFAULT_KV_RESERVE_GB),
            safety_headroom_gb=getattr(
                arguments, "safety_headroom_gb", DEFAULT_SAFETY_HEADROOM_GB
            ),
            allow_hf_cache_symlinks=bool(
                getattr(arguments, "allow_hf_cache_symlinks", False)
            ),
        )
    except SsdMoeIndexError as exc:
        return _emit_error("ssd_moe_index_error", str(exc), as_json=as_json)
    except (ValueError, TypeError) as exc:
        return _emit_error("invalid_arguments", str(exc), as_json=as_json)
    except OSError as exc:
        return _emit_error("io_error", str(exc), as_json=as_json)

    if as_json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_inspect_ssd_moe_human(report))
    return 0
