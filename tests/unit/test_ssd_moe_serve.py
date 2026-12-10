"""Unit tests for SSD-tiered MoE serve/JIT planning, residency sizing, and CLI wiring."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import struct
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent import residency as residency_module, serving_plan as serving_plan_module
from mlx_agent.cli import build_parser, main as cli_main
from mlx_agent.identity_pass import recheck_bound_identity
from mlx_agent.jit_serve import GatewayError, ModelWorker
from mlx_agent.memory_policy import reservation, validate as validate_memory_policy
from mlx_agent.residency import MemoryRegistry
from mlx_agent.serve import ServeError, load_recipes, plan_start, start_serve, status_serve
from mlx_agent.serving_plan import memory_basis, receipt_fields, worker_config
from mlx_agent.ssd_moe_index import BYTES_PER_GIB, SafeTensorsExpertIndex, SsdMoeTierPlan


RECIPES = load_recipes()
FAKE_FINGERPRINT = "a" * 64


def _write_safetensors(path: Path, tensors: dict) -> int:
    """Write a minimal valid SafeTensors shard and return total file bytes."""
    header = {}
    chunks = []
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        end = offset + len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(payload)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.write_bytes(raw)
    return len(raw)


def _make_moe_checkpoint(
    root: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    packed: bool = True,
    expert_bias: bool = False,
) -> Path:
    """Create a local SafeTensors MoE checkpoint directory."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": num_layers,
                "num_local_experts": num_experts,
                "num_experts_per_tok": num_experts_per_tok,
                "hidden_size": 16,
                "moe_intermediate_size": 8,
            }
        ),
        encoding="utf-8",
    )
    tensors = {
        "model.embed_tokens.weight": ("F16", [16, 16], b"\x00" * (16 * 16 * 2)),
        "model.norm.weight": ("F16", [16], b"\x00" * (16 * 2)),
    }
    for layer in range(num_layers):
        tensors[f"model.layers.{layer}.mlp.gate.weight"] = (
            "F16",
            [num_experts, 16],
            b"\x00" * (num_experts * 16 * 2),
        )
        if packed:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tensors[f"model.layers.{layer}.mlp.switch_mlp.{proj}.weight"] = (
                    "U8",
                    [num_experts, 8, 16],
                    b"\x01" * (num_experts * 8 * 16),
                )
                if expert_bias:
                    tensors[f"model.layers.{layer}.mlp.switch_mlp.{proj}.bias"] = (
                        "F16", [num_experts, 8], bytes(num_experts * 8 * 2),
                    )
        else:
            for eid in range(num_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    tensors[f"model.layers.{layer}.mlp.experts.{eid}.{proj}.weight"] = (
                        "U8",
                        [8, 16],
                        b"\x01" * (8 * 16),
                    )
    _write_safetensors(root / "model.safetensors", tensors)
    return root


def _make_dense_checkpoint(root: Path) -> Path:
    """Create a local SafeTensors dense (non-MoE) checkpoint directory."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "num_hidden_layers": 1, "hidden_size": 16}),
        encoding="utf-8",
    )
    _write_safetensors(
        root / "model.safetensors",
        {
            "model.embed_tokens.weight": ("F16", [16, 16], b"\x00" * (16 * 16 * 2)),
            "model.layers.0.mlp.gate_proj.weight": ("F16", [16, 16], b"\x00" * (16 * 16 * 2)),
        },
    )
    return root


def _make_hf_cache_moe_snapshot(hf_cache: Path, repo: str) -> Path:
    """Create a Hugging Face Hub cache snapshot with blobs/ symlinks."""
    org, name = repo.split("/", 1)
    repo_dir = hf_cache / f"models--{org}--{name}"
    blobs_dir = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / ("b" * 40)
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    staging = hf_cache / "_staging"
    _make_moe_checkpoint(staging)

    for filename in ("config.json", "model.safetensors"):
        data = (staging / filename).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        blob_path = blobs_dir / digest
        blob_path.write_bytes(data)
        os.symlink(os.path.join("..", "..", "blobs", digest), snap_dir / filename)

    return snap_dir


@contextlib.contextmanager
def _runtime_contract(*, can_wrap: bool = True, fingerprint: str = FAKE_FINGERPRINT):
    """Provide or patch mlx_agent.ssd_moe_runtime using the shared Lane 1/2 contract."""
    has_real = importlib.util.find_spec("mlx_agent.ssd_moe_runtime") is not None
    if has_real:
        from mlx_agent import ssd_moe_runtime

        real_identity = ssd_moe_runtime.identity()
        with patch("mlx_agent.ssd_moe_runtime.can_wrap_runtime", return_value=can_wrap):
            if fingerprint != FAKE_FINGERPRINT:
                tampered = dict(real_identity, fingerprint=fingerprint)
                with patch("mlx_agent.ssd_moe_runtime.identity", return_value=tampered):
                    yield tampered
            else:
                yield real_identity
        return

    stub_identity = {
        "name": "mlx-lm-ssd-moe-v1",
        "versions": {"mlx": None, "mlx-metal": None, "mlx-lm": None},
        "sources": {"ssd_moe_runtime.py": fingerprint},
        "fingerprint": fingerprint,
    }
    stub = types.ModuleType("mlx_agent.ssd_moe_runtime")
    stub.identity = lambda: dict(stub_identity)
    stub.can_wrap_runtime = lambda _exe: can_wrap
    with patch.dict(sys.modules, {"mlx_agent.ssd_moe_runtime": stub}):
        yield stub_identity


class SsdMoeServePlanTests(unittest.TestCase):
    def test_preview_hash_is_unchanged_when_ssd_moe_unset(self):
        with TemporaryDirectory() as folder:
            model = _make_moe_checkpoint(Path(folder) / "model")
            baseline = plan_start(None, "mlx_lm", RECIPES, path=str(model), jit=True, receipts_dir=folder)
            explicit_none = plan_start(
                None,
                "mlx_lm",
                RECIPES,
                path=str(model),
                jit=True,
                receipts_dir=folder,
                ssd_moe_expert_memory_gb=None,
            )
            self.assertNotIn("ssd_moe_profile", baseline)
            self.assertNotIn("ssd_moe_profile", explicit_none)
            self.assertEqual(baseline["preview_hash"], explicit_none["preview_hash"])
            self.assertEqual(baseline, explicit_none)

    def test_plan_start_builds_ssd_moe_profile_and_wraps_worker_argv(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True) as expected_id:
            model = _make_moe_checkpoint(Path(folder) / "model", num_layers=2, num_experts=8)
            stock = plan_start(None, "mlx_lm", RECIPES, path=str(model), jit=True, receipts_dir=folder)
            plan = plan_start(
                None,
                "mlx_lm",
                RECIPES,
                path=str(model),
                jit=True,
                receipts_dir=folder,
                ssd_moe_expert_memory_gb=1.0,
            )
            self.assertNotEqual(stock["preview_hash"], plan["preview_hash"])
            profile = plan["ssd_moe_profile"]
            expected_bytes = int(round(1.0 * BYTES_PER_GIB))
            self.assertEqual(profile["fingerprint"], expected_id["fingerprint"])
            self.assertEqual(profile["name"], expected_id["name"])
            self.assertTrue(profile["adapter_enabled"])
            self.assertEqual(profile["expert_memory_gb"], 1.0)
            self.assertEqual(profile["expert_memory_bytes"], expected_bytes)
            self.assertGreater(profile["pinned_dense_bytes"], 0)
            self.assertGreater(profile["expert_pool_bytes"], 0)
            self.assertEqual(
                profile["estimated_resident_bytes"],
                profile["pinned_dense_bytes"] + profile["expert_pool_bytes"] + 3072,
            )
            self.assertEqual(profile["expert_staging_bytes"], 3072)
            self.assertEqual(profile["layout"], "packed_3d_switch_mlp")
            self.assertEqual(profile["num_layers"], 2)
            self.assertEqual(profile["num_experts"], 8)
            self.assertIn(profile["tier"], ("resident", "interactive_tiered", "async_task_tiered"))
            self.assertGreaterEqual(profile["coverage_ratio"], 0.0)
            self.assertLessEqual(profile["coverage_ratio"], 1.0)

            runtime_script = str(
                Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_runtime.py"
            )
            worker = plan["worker_argv"]
            self.assertEqual(
                worker[:6],
                [
                    sys.executable,
                    runtime_script,
                    "--expected-ssd-moe-fingerprint",
                    profile["fingerprint"],
                    "--ssd-moe-expert-memory-bytes",
                    str(expected_bytes),
                ],
            )
            self.assertNotIn("--ssd-moe-allow-hf-cache-symlinks", worker)
            self.assertEqual(worker[worker.index("--model") + 1], str(model.resolve()))
            self.assertEqual(worker[worker.index("--port") + 1], "{worker_port}")

    def test_hf_cache_repo_enables_confined_symlinks_and_flag(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            hf_cache = Path(folder) / "hf"
            snap = _make_hf_cache_moe_snapshot(hf_cache, "pub/moe-model")
            plan = plan_start(
                "pub/moe-model",
                "mlx_lm",
                RECIPES,
                jit=True,
                hf_cache=str(hf_cache),
                receipts_dir=folder,
                ssd_moe_expert_memory_gb=0.5,
            )
            profile = plan["ssd_moe_profile"]
            self.assertTrue(profile["allow_hf_cache_symlinks"])
            worker = plan["worker_argv"]
            self.assertIn("--ssd-moe-allow-hf-cache-symlinks", worker)
            idx = worker.index("--ssd-moe-allow-hf-cache-symlinks")
            self.assertEqual(worker[idx + 1], "--model")
            self.assertEqual(worker[idx + 2], str(snap.resolve()))

    def test_foreign_runtime_keeps_native_worker_argv(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=False):
            model = _make_moe_checkpoint(Path(folder) / "model")
            plan = plan_start(
                None,
                "mlx_lm",
                RECIPES,
                path=str(model),
                jit=True,
                receipts_dir=folder,
                runtime_executable="/foreign/bin/mlx_lm.server",
                ssd_moe_expert_memory_gb=1.0,
            )
            self.assertFalse(plan["ssd_moe_profile"]["adapter_enabled"])
            self.assertEqual(plan["worker_argv"][0], "/foreign/bin/mlx_lm.server")
            self.assertNotIn("--expected-ssd-moe-fingerprint", plan["worker_argv"])

    def test_flag_validation_rejects_invalid_values(self):
        with TemporaryDirectory() as folder:
            model = _make_moe_checkpoint(Path(folder) / "model")
            for bad in (True, False, float("nan"), float("inf"), float("-inf"), 0, 0.0, -2.5, 0.09, 4096.1, "8"):
                with self.subTest(bad=bad), self.assertRaises(ServeError) as caught:
                    plan_start(
                        None,
                        "mlx_lm",
                        RECIPES,
                        path=str(model),
                        jit=True,
                        receipts_dir=folder,
                        ssd_moe_expert_memory_gb=bad,
                    )
                self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_accepts_boundary_expert_memory_values(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "model")
            for gb in (0.1, 4096, 4096.0):
                with self.subTest(gb=gb):
                    plan = plan_start(
                        None,
                        "mlx_lm",
                        RECIPES,
                        path=str(model),
                        jit=True,
                        receipts_dir=folder,
                        ssd_moe_expert_memory_gb=gb,
                    )
                    self.assertEqual(plan["ssd_moe_profile"]["expert_memory_gb"], float(gb))

    def test_requires_mlx_lm_and_jit(self):
        with TemporaryDirectory() as folder:
            model = _make_moe_checkpoint(Path(folder) / "model")
            for runtime in ("mlx-vlm", "strata", "splash", "tasks"):
                with self.subTest(runtime=runtime), self.assertRaises(ServeError) as caught:
                    plan_start(
                        None,
                        runtime,
                        RECIPES,
                        path=str(model),
                        jit=True,
                        receipts_dir=folder,
                        ssd_moe_expert_memory_gb=4.0,
                    )
                self.assertEqual(caught.exception.code, "invalid_arguments")

            with self.assertRaises(ServeError) as caught:
                plan_start(
                    None,
                    "mlx_lm",
                    RECIPES,
                    path=str(model),
                    jit=False,
                    receipts_dir=folder,
                    ssd_moe_expert_memory_gb=4.0,
                )
            self.assertIn(caught.exception.code, ("jit_required", "invalid_arguments"))

    def test_refuses_conflicting_runtime_options(self):
        with TemporaryDirectory() as folder:
            model = _make_moe_checkpoint(Path(folder) / "model")
            conflicts = (
                {"adapter_path": str(Path(folder) / "adapter")},
                {"training_receipt": str(Path(folder) / "receipt.json")},
                {"m5_prefill": True},
                {"prompt_lookup": True},
                {"vision_cache": True},
                {"shared_prefix_cache_mib": 64},
            )
            for kwargs in conflicts:
                with self.subTest(conflict=kwargs), self.assertRaises(ServeError) as caught:
                    plan_start(
                        None,
                        "mlx_lm",
                        RECIPES,
                        path=str(model),
                        jit=True,
                        receipts_dir=folder,
                        ssd_moe_expert_memory_gb=4.0,
                        **kwargs,
                    )
                self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_fails_closed_on_non_moe_checkpoint(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            dense = _make_dense_checkpoint(Path(folder) / "dense")
            with self.assertRaises(ServeError) as caught:
                plan_start(
                    None,
                    "mlx_lm",
                    RECIPES,
                    path=str(dense),
                    jit=True,
                    receipts_dir=folder,
                    ssd_moe_expert_memory_gb=2.0,
                )
            self.assertEqual(caught.exception.code, "ssd_moe_not_moe")

    def test_preview_rejects_additive_expert_biases(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "biased", expert_bias=True)
            with self.assertRaises(ServeError) as failure:
                plan_start(None, "mlx_lm", RECIPES, path=str(model), jit=True,
                           receipts_dir=folder, ssd_moe_expert_memory_gb=0.1)
            self.assertEqual(failure.exception.code, "ssd_moe_unsupported_checkpoint")
            self.assertIn("additive expert bias", str(failure.exception))

    def test_fails_closed_on_insufficient_ram_tier(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "model")
            insufficient = SsdMoeTierPlan(
                tier="insufficient_ram",
                usable_ram_bytes=100,
                pinned_dense_bytes=10,
                expert_pool_bytes=500_000_000_000,
                kv_reserve_bytes=0,
                safety_headroom_bytes=0,
                ram_budget_bytes=90,
                coverage_ratio=0.0,
                per_expert_bytes=100_000_000,
                max_resident_experts=0,
                total_expert_slots=5000,
                interactive_min_coverage=0.20,
                reason="Remaining expert RAM budget cannot fit active experts.",
            )
            with patch("mlx_agent.ssd_moe_index.plan_ssd_moe_budget", return_value=insufficient):
                with self.assertRaises(ServeError) as caught:
                    plan_start(
                        None,
                        "mlx_lm",
                        RECIPES,
                        path=str(model),
                        jit=True,
                        receipts_dir=folder,
                        ssd_moe_expert_memory_gb=0.1,
                    )
            self.assertEqual(caught.exception.code, "insufficient_ram")

    def test_fails_closed_on_symlink_shard_for_local_path(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            real_dir = _make_moe_checkpoint(Path(folder) / "real")
            linked_dir = Path(folder) / "linked"
            linked_dir.mkdir()
            (linked_dir / "config.json").write_text((real_dir / "config.json").read_text())
            os.symlink(real_dir / "model.safetensors", linked_dir / "model.safetensors")
            with self.assertRaises(ServeError) as caught:
                plan_start(
                    None,
                    "mlx_lm",
                    RECIPES,
                    path=str(linked_dir),
                    jit=True,
                    receipts_dir=folder,
                    ssd_moe_expert_memory_gb=1.0,
                )
            self.assertEqual(caught.exception.code, "ssd_moe_index_error")

    def test_start_serve_rechecks_fingerprint_and_persists_receipt_and_status(self):
        from tests.unit.test_serve import _isolate_ownership

        _isolate_ownership(self)
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "model")
            plan = plan_start(
                None,
                "mlx_lm",
                RECIPES,
                path=str(model),
                jit=True,
                receipts_dir=folder,
                ssd_moe_expert_memory_gb=2.0,
            )
            result = start_serve(
                plan,
                receipts_dir=folder,
                confirm=True,
                preview_hash=plan["preview_hash"],
                which=lambda _: "/python",
                port_free=lambda _: True,
                spawn=lambda *_: 4242,
                readiness=lambda *_: True,
            )
            status = status_serve(folder, pid_alive=lambda _: False)[0]
            self.assertEqual(result["receipt"]["ssd_moe_profile"], plan["ssd_moe_profile"])
            self.assertEqual(status["ssd_moe_profile"], plan["ssd_moe_profile"])

            with _runtime_contract(can_wrap=True, fingerprint="f" * 64):
                with self.assertRaises(ServeError) as caught:
                    start_serve(
                        plan,
                        receipts_dir=folder,
                        confirm=True,
                        preview_hash=plan["preview_hash"],
                    )
            self.assertEqual(caught.exception.code, "ssd_moe_profile_changed")


class SsdMoeServingPlanAndResidencyTests(unittest.TestCase):
    def _tiered_plan(self, local_path: str, *, pinned: int, expert_mem: int, pool: int) -> dict:
        estimated = pinned + expert_mem
        return {
            "runtime": "mlx_lm",
            "jit": True,
            "local_path": local_path,
            "path": local_path,
            "repo": None,
            "fingerprint": "c" * 64,
            "max_tokens": 8192,
            "worker_argv": [sys.executable, "/path/ssd_moe_runtime.py", "--model", local_path],
            "ssd_moe_profile": {
                "name": "mlx-lm-ssd-moe-v1",
                "versions": {"mlx": None},
                "sources": {"ssd_moe_runtime.py": FAKE_FINGERPRINT},
                "fingerprint": FAKE_FINGERPRINT,
                "adapter_enabled": True,
                "runtime_executable": "mlx_lm.server",
                "expert_memory_gb": round(expert_mem / BYTES_PER_GIB, 3),
                "expert_memory_bytes": expert_mem,
                "pinned_dense_bytes": pinned,
                "expert_pool_bytes": pool,
                "estimated_resident_bytes": estimated,
                "coverage_ratio": round(expert_mem / pool, 6),
                "tier": "interactive_tiered",
                "layout": "packed_3d_switch_mlp",
                "num_layers": 48,
                "num_experts": 128,
                "allow_hf_cache_symlinks": False,
            },
        }

    def test_serving_plan_projections_include_ssd_moe_profile(self):
        pinned = 4 * BYTES_PER_GIB
        expert_mem = 12 * BYTES_PER_GIB
        pool = 200 * BYTES_PER_GIB
        plan = self._tiered_plan("/models/big-moe", pinned=pinned, expert_mem=expert_mem, pool=pool)

        basis = memory_basis(plan)
        self.assertIs(type(basis.kind), str)
        self.assertEqual(basis.kind, "ssd_moe")
        self.assertNotEqual(basis.kind, "splash")
        self.assertEqual(basis.weights, pinned + expert_mem)
        self.assertEqual(basis.allocation_bytes, pinned + expert_mem)
        self.assertEqual(basis.estimate_bytes, pinned + expert_mem)
        self.assertIsNone(basis.cap_gb)
        self.assertFalse(hasattr(serving_plan_module, "_PrecomputedWeightKind"))
        self.assertFalse(hasattr(residency_module, "planned_resident_bytes"))
        self.assertFalse(hasattr(MemoryRegistry, "reserve_plan"))

        config = worker_config(plan, control_token="tok", state_path="/state")
        self.assertEqual(config["ssd_moe_profile"], plan["ssd_moe_profile"])

        receipt = receipt_fields(plan)
        self.assertEqual(receipt["ssd_moe_profile"], plan["ssd_moe_profile"])

    def test_memory_policy_reservation_uses_tiered_resident_bytes_not_disk_size(self):
        pinned = 4 * BYTES_PER_GIB
        expert_mem = 12 * BYTES_PER_GIB
        pool = 200 * BYTES_PER_GIB
        plan = self._tiered_plan("/models/big-moe", pinned=pinned, expert_mem=expert_mem, pool=pool)
        config = worker_config(plan, control_token="tok", state_path="/state")

        # Even if on-disk checkpoint size is 204 GiB, tiered reservation must use
        # pinned_dense_bytes + expert_memory_bytes (16 GiB) + overhead + runtime allowance.
        with patch("mlx_agent.memory_policy._weight_bytes", return_value=pinned + pool):
            outcome = reservation(validate_memory_policy(None), config)

        self.assertIsNotNone(outcome)
        from mlx_agent.memory_policy import WEIGHT_OVERHEAD_RATIO
        expected_size = math.ceil((pinned + expert_mem) * (1 + WEIGHT_OVERHEAD_RATIO) + 1_500_000_000)
        self.assertEqual(outcome["size"], expected_size)
        self.assertLess(outcome["size"], pinned + pool)

    def test_memory_basis_and_reservation_fall_back_to_local_when_adapter_disabled(self):
        pinned = 4 * BYTES_PER_GIB
        expert_mem = 12 * BYTES_PER_GIB
        pool = 200 * BYTES_PER_GIB
        disk_bytes = pinned + pool

        for disabled_value in (False, None, 1, "true"):
            with self.subTest(adapter_enabled=disabled_value):
                plan = self._tiered_plan("/models/big-moe", pinned=pinned, expert_mem=expert_mem, pool=pool)
                if disabled_value is None:
                    plan["ssd_moe_profile"].pop("adapter_enabled", None)
                else:
                    plan["ssd_moe_profile"]["adapter_enabled"] = disabled_value
                basis = memory_basis(plan)
                self.assertEqual(basis.kind, "local")
                self.assertIsNone(basis.weights)

                config = worker_config(plan, control_token="tok", state_path="/state")
                with patch("mlx_agent.memory_policy._weight_bytes", return_value=disk_bytes):
                    outcome = reservation(validate_memory_policy(None), config)
                self.assertIsNotNone(outcome)
                from mlx_agent.memory_policy import WEIGHT_OVERHEAD_RATIO
                expected_local_size = math.ceil(disk_bytes * (1 + WEIGHT_OVERHEAD_RATIO) + 1_500_000_000)
                self.assertEqual(outcome["size"], expected_local_size)
                self.assertGreater(outcome["size"], disk_bytes)

    def test_residency_reserve_admits_over_ram_moe_using_memory_policy_reservation(self):
        pinned = 4 * BYTES_PER_GIB
        expert_mem = 12 * BYTES_PER_GIB
        pool = 200 * BYTES_PER_GIB
        plan = self._tiered_plan("/models/big-moe", pinned=pinned, expert_mem=expert_mem, pool=pool)
        config = worker_config(plan, control_token="tok", state_path="/state")

        with patch("mlx_agent.memory_policy._weight_bytes", return_value=pinned + pool):
            outcome = reservation(validate_memory_policy(None), config)
        self.assertIsNotNone(outcome)

        with TemporaryDirectory() as folder:
            registry = MemoryRegistry(Path(folder) / "memory")
            # Host has 24 GiB available: far below 204 GiB on-disk checkpoint,
            # but enough for 16 GiB tiered resident (+ 10% overhead + 1.5 GiB workspace) + 2 GiB headroom.
            available = 24 * BYTES_PER_GIB
            result = registry.reserve(
                "moe-route",
                "d" * 64,
                outcome["reserve_bytes"],
                outcome["workspace_bytes"],
                headroom_bytes=2 * BYTES_PER_GIB,
                probe=lambda: available,
                growth_bytes=outcome["growth_bytes"],
            )
            self.assertEqual(result["allocation"]["resident_bytes"], outcome["reserve_bytes"])
            self.assertEqual(result["allocation"]["reserved_bytes"], outcome["size"])
            self.assertLess(result["allocation"]["reserved_bytes"], pinned + pool)

    def test_recheck_bound_identity_and_jit_worker_fail_closed_on_tampered_ssd_moe(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "model")
            plan = plan_start(
                None,
                "mlx_lm",
                RECIPES,
                path=str(model),
                jit=True,
                receipts_dir=folder,
                ssd_moe_expert_memory_gb=1.0,
            )
            config = worker_config(
                plan,
                control_token="tok",
                state_path=str(Path(folder) / "state.json"),
            )
            # Valid plan and JIT worker config pass identity recheck.
            recheck_bound_identity(plan)
            recheck_bound_identity(config)

            worker = ModelWorker(config)
            try:
                worker._match_serving_plan()

                # Tampered fingerprint fails closed in both recheck_bound_identity and JIT cold-load/reload.
                with _runtime_contract(can_wrap=True, fingerprint="e" * 64):
                    with self.assertRaises(ServeError) as direct_err:
                        recheck_bound_identity(config)
                    self.assertEqual(direct_err.exception.code, "ssd_moe_profile_changed")

                    with self.assertRaises(GatewayError) as jit_err:
                        worker._match_serving_plan()
                    self.assertEqual(jit_err.exception.status, 503)
                    self.assertEqual(jit_err.exception.code, "ssd_moe_profile_changed")
            finally:
                worker.close()

            # Wrapper executable becoming unwrappable also fails closed.
            with _runtime_contract(can_wrap=False):
                with self.assertRaises(ServeError) as wrap_err:
                    recheck_bound_identity(config)
                self.assertEqual(wrap_err.exception.code, "ssd_moe_profile_changed")

            # Malformed ssd_moe_profile fails closed instead of raising AttributeError.
            malformed = dict(config, ssd_moe_profile="corrupted")
            with self.assertRaises(ServeError) as malformed_err:
                recheck_bound_identity(malformed)
            self.assertEqual(malformed_err.exception.code, "ssd_moe_profile_changed")


class SsdMoeCliWiringTests(unittest.TestCase):
    def test_parser_accepts_ssd_moe_expert_memory_gb(self):
        args = build_parser().parse_args(
            [
                "serve",
                "start",
                "--path",
                "/tmp/moe",
                "--runtime",
                "mlx_lm",
                "--jit",
                "--ssd-moe-expert-memory-gb",
                "16.5",
                "--json",
            ]
        )
        self.assertEqual(args.ssd_moe_expert_memory_gb, 16.5)

    def test_cli_serve_start_preview_wires_ssd_moe_expert_memory_gb(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "model")
            stdout = io.StringIO()
            with patch(
                "mlx_agent.serve.resolve_serve_runtime",
                return_value=("mlx_lm", "mlx_lm.server"),
            ), contextlib.redirect_stdout(stdout):
                code = cli_main(
                    [
                        "serve",
                        "start",
                        "--path",
                        str(model),
                        "--runtime",
                        "mlx_lm",
                        "--jit",
                        "--ssd-moe-expert-memory-gb",
                        "2.0",
                        "--receipts-dir",
                        folder,
                        "--json",
                    ]
                )
            self.assertEqual(code, 2)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["status"], "ok")
            plan = payload["data"]["plan"]
            self.assertIn("ssd_moe_profile", plan)
            self.assertEqual(plan["ssd_moe_profile"]["expert_memory_gb"], 2.0)

    def test_unpacked_per_expert_layout_is_supported(self):
        with TemporaryDirectory() as folder, _runtime_contract(can_wrap=True):
            model = _make_moe_checkpoint(Path(folder) / "unpacked", packed=False, num_layers=2, num_experts=4)
            plan = plan_start(
                None,
                "mlx_lm",
                RECIPES,
                path=str(model),
                jit=True,
                receipts_dir=folder,
                ssd_moe_expert_memory_gb=1.0,
            )
            profile = plan["ssd_moe_profile"]
            self.assertEqual(profile["layout"], "unpacked_per_expert")
            self.assertEqual(profile["num_layers"], 2)
            self.assertEqual(profile["num_experts"], 4)


if __name__ == "__main__":
    unittest.main()
