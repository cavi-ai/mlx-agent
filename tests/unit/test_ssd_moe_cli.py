"""Unit tests for non-mutating serve inspect-ssd-moe CLI and helper API."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mlx_agent.cli import build_parser, main as cli_main
from mlx_agent.host import HostInventory
from mlx_agent.ssd_moe_cli import (
    BYTES_PER_GIB,
    DEFAULT_USABLE_RAM_FRACTION,
    add_inspect_ssd_moe_subcommand,
    detect_host_total_ram_bytes,
    detect_host_usable_ram_bytes,
    format_inspect_ssd_moe_human,
    inspect_ssd_moe,
    run_inspect_ssd_moe,
)
from mlx_agent.ssd_moe_index import SafeTensorsExpertIndex, SsdMoeIndexError, TensorSlice


def _write_safetensors(
    path: str,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
) -> None:
    header: dict[str, object] = {}
    offset = 0
    payloads: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payloads.append(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in payloads:
            handle.write(chunk)


def _create_packed_moe_checkpoint(model_dir: str, *, num_layers: int = 2, num_experts: int = 4) -> None:
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.embed_tokens.weight": ("BF16", (4, 8), b"\xaa" * 64),
    }
    for layer in range(num_layers):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"model.layers.{layer}.mlp.switch_mlp.{proj}.weight"] = (
                "U32",
                (num_experts, 2, 4),
                b"\x11" * (num_experts * 2 * 4 * 4),
            )
    _write_safetensors(os.path.join(model_dir, "model-00001-of-00001.safetensors"), tensors)
    config = {
        "num_experts_per_tok": 2,
        "hidden_size": 128,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    }
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle)


def _make_sized_index(
    *,
    pinned_dense_bytes: int,
    expert_pool_bytes: int,
    num_layers: int = 4,
    num_experts: int = 16,
    num_experts_per_tok: int = 2,
) -> SafeTensorsExpertIndex:
    total_slots = num_layers * num_experts
    per_expert = expert_pool_bytes // total_slots if total_slots else 0
    unpacked: dict[tuple[int, int], dict[str, dict[str, TensorSlice]]] = {}
    layer_counts: dict[int, int] = {}
    layer_ids: dict[int, tuple[int, ...]] = {}
    for lidx in range(num_layers):
        layer_counts[lidx] = num_experts
        layer_ids[lidx] = tuple(range(num_experts))
        for eid in range(num_experts):
            unpacked[(lidx, eid)] = {
                "gate_proj": {
                    "weight": TensorSlice(
                        shard_path="/synthetic/model.safetensors",
                        tensor_name=f"model.layers.{lidx}.mlp.experts.{eid}.gate_proj.weight",
                        dtype="U8",
                        shape=(per_expert,),
                        file_offset=0,
                        nbytes=per_expert,
                        is_packed_slice=False,
                    )
                }
            }
    return SafeTensorsExpertIndex(
        model_dir="/synthetic/moe-model",
        shard_paths=["/synthetic/model.safetensors"],
        index_time_ms=0.75,
        total_checkpoint_bytes=pinned_dense_bytes + expert_pool_bytes,
        pinned_dense_bytes=pinned_dense_bytes,
        expert_pool_bytes=expert_pool_bytes,
        layout="packed_3d_switch_mlp",
        num_experts_per_tok=num_experts_per_tok,
        _unpacked_experts=unpacked,
        _layer_expert_counts=layer_counts,
        _unpacked_layer_ids=layer_ids,
    )


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        code = cli_main(argv)
    return code, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestSsdMoeCliStdlibPurity(unittest.TestCase):
    """Verify ssd_moe_cli.py uses only stdlib and local mlx_agent modules."""

    def test_only_stdlib_and_relative_imports(self) -> None:
        src_path = Path(__file__).resolve().parents[2] / "src" / "mlx_agent" / "ssd_moe_cli.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        external: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in sys.stdlib_module_names:
                        external.add(root)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                if node.module:
                    root = node.module.split(".")[0]
                    if root not in sys.stdlib_module_names and root != "__future__":
                        external.add(root)
        self.assertEqual(external, set())


class TestHostRamDetection(unittest.TestCase):
    def test_detects_exact_bytes_via_sysctl(self) -> None:
        fake_bytes = 64 * BYTES_PER_GIB
        total, usable = detect_host_usable_ram_bytes(
            check_output=lambda _cmd: f"{fake_bytes}\n".encode("utf-8")
        )
        self.assertEqual(total, fake_bytes)
        self.assertEqual(usable, int(fake_bytes * DEFAULT_USABLE_RAM_FRACTION))

    def test_falls_back_to_host_inventory_when_sysctl_fails(self) -> None:
        def fail_sysctl(_cmd):
            raise FileNotFoundError("sysctl missing")

        with mock.patch.object(
            HostInventory, "detect", return_value=HostInventory(ram_gb=32)
        ):
            total = detect_host_total_ram_bytes(check_output=fail_sysctl)
        self.assertEqual(total, 32 * BYTES_PER_GIB)

    def test_raises_when_all_ram_probes_fail(self) -> None:
        def fail_sysctl(_cmd):
            raise OSError("no sysctl")

        with (
            mock.patch.object(HostInventory, "detect", return_value=HostInventory(ram_gb=None)),
            mock.patch("os.sysconf", side_effect=OSError("no sysconf")),
        ):
            with self.assertRaises(SsdMoeIndexError):
                detect_host_total_ram_bytes(check_output=fail_sysctl)


class TestInspectSsdMoeValidationAndTiers(unittest.TestCase):
    def test_rejects_invalid_budget_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_packed_moe_checkpoint(tmpdir)
            for bad_ram in (True, False, float("nan"), float("inf"), float("-inf"), 0, 0.0, -4.0, 16384.01, "16"):
                with self.subTest(bad_ram=bad_ram):
                    with self.assertRaises(ValueError):
                        inspect_ssd_moe(tmpdir, ram_budget_gb=bad_ram)  # type: ignore[arg-type]

            for bad_reserve in (True, False, float("nan"), float("inf"), float("-inf"), -0.1, 16384.5, "4"):
                with self.subTest(bad_kv=bad_reserve):
                    with self.assertRaises(ValueError):
                        inspect_ssd_moe(tmpdir, ram_budget_gb=16.0, kv_reserve_gb=bad_reserve)  # type: ignore[arg-type]
                with self.subTest(bad_headroom=bad_reserve):
                    with self.assertRaises(ValueError):
                        inspect_ssd_moe(tmpdir, ram_budget_gb=16.0, safety_headroom_gb=bad_reserve)  # type: ignore[arg-type]

    def test_accepts_zero_reserves_and_upper_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_packed_moe_checkpoint(tmpdir)
            report = inspect_ssd_moe(
                tmpdir,
                ram_budget_gb=16384.0,
                kv_reserve_gb=0.0,
                safety_headroom_gb=0.0,
            )
            self.assertEqual(report["tier"], "resident")
            self.assertEqual(report["kv_reserve_gb"], 0.0)
            self.assertEqual(report["safety_headroom_gb"], 0.0)
            self.assertEqual(report["usable_ram_gb"], 16384.0)

    def test_tier_classification_across_custom_ram_and_kv_budgets(self) -> None:
        # Pinned dense = 2 GiB, expert pool = 20 GiB (64 slots -> 320 MiB/expert, top-2 -> 640 MiB min)
        synthetic = _make_sized_index(
            pinned_dense_bytes=2 * BYTES_PER_GIB,
            expert_pool_bytes=20 * BYTES_PER_GIB,
        )
        with mock.patch.object(SafeTensorsExpertIndex, "from_directory", return_value=synthetic):
            resident = inspect_ssd_moe(
                "/synthetic/moe-model",
                ram_budget_gb=30.0,
                kv_reserve_gb=4.0,
                safety_headroom_gb=2.0,
            )
            self.assertEqual(resident["tier"], "resident")
            self.assertEqual(resident["coverage_ratio"], 1.0)
            self.assertEqual(resident["lru_budget_gb"], 22.0)

            interactive = inspect_ssd_moe(
                "/synthetic/moe-model",
                ram_budget_gb=18.0,
                kv_reserve_gb=4.0,
                safety_headroom_gb=2.0,
            )
            self.assertEqual(interactive["tier"], "interactive_tiered")
            self.assertEqual(interactive["lru_budget_gb"], 10.0)
            self.assertAlmostEqual(interactive["coverage_ratio"], 0.5, places=4)

            async_tier = inspect_ssd_moe(
                "/synthetic/moe-model",
                ram_budget_gb=10.0,
                kv_reserve_gb=4.0,
                safety_headroom_gb=2.0,
            )
            self.assertEqual(async_tier["tier"], "async_task_tiered")
            self.assertEqual(async_tier["lru_budget_gb"], 2.0)
            self.assertAlmostEqual(async_tier["coverage_ratio"], 0.1, places=4)

            insufficient = inspect_ssd_moe(
                "/synthetic/moe-model",
                ram_budget_gb=7.0,
                kv_reserve_gb=4.0,
                safety_headroom_gb=2.0,
            )
            self.assertEqual(insufficient["tier"], "insufficient_ram")
            self.assertEqual(insufficient["lru_budget_gb"], 0.0)

            # High KV reserve pushes interactive checkpoint into insufficient_ram
            kv_squeezed = inspect_ssd_moe(
                "/synthetic/moe-model",
                ram_budget_gb=18.0,
                kv_reserve_gb=15.0,
                safety_headroom_gb=2.0,
            )
            self.assertEqual(kv_squeezed["tier"], "insufficient_ram")

    def test_auto_detects_host_ram_when_budget_omitted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_packed_moe_checkpoint(tmpdir)
            with mock.patch(
                "mlx_agent.ssd_moe_cli.detect_host_usable_ram_bytes",
                return_value=(32 * BYTES_PER_GIB, 24 * BYTES_PER_GIB),
            ):
                report = inspect_ssd_moe(tmpdir)
            self.assertEqual(report["ram_budget_source"], "auto_detected_host_75pct")
            self.assertEqual(report["host_total_ram_gb"], 32.0)
            self.assertEqual(report["usable_ram_gb"], 24.0)
            self.assertEqual(report["tier"], "resident")

    def test_hf_cache_symlink_confinement(self) -> None:
        with tempfile.TemporaryDirectory() as root_tmp:
            repo_dir = os.path.join(root_tmp, "models--org--demo")
            blobs_dir = os.path.join(repo_dir, "blobs")
            snap_dir = os.path.join(repo_dir, "snapshots", "rev1")
            os.makedirs(blobs_dir)
            os.makedirs(snap_dir)
            blob_file = os.path.join(blobs_dir, "abc123")
            _write_safetensors(
                blob_file,
                {
                    "model.embed_tokens.weight": ("BF16", (2, 4), b"\x01" * 16),
                    "model.layers.0.mlp.switch_mlp.gate_proj.weight": ("U32", (4, 2, 2), b"\x02" * 64),
                },
            )
            os.symlink(
                os.path.join("..", "..", "blobs", "abc123"),
                os.path.join(snap_dir, "model.safetensors"),
            )
            with self.assertRaises(SsdMoeIndexError):
                inspect_ssd_moe(snap_dir, ram_budget_gb=16.0)
            report = inspect_ssd_moe(
                snap_dir, ram_budget_gb=16.0, allow_hf_cache_symlinks=True
            )
            self.assertEqual(report["layout"], "packed_3d_switch_mlp")
            self.assertEqual(report["extra_disk_bytes"], 0)


class TestServeInspectSsdMoeCliEndToEnd(unittest.TestCase):
    def test_parser_registers_inspect_ssd_moe_subcommand(self) -> None:
        parser = build_parser("serve")
        args = parser.parse_args([
            "serve", "inspect-ssd-moe",
            "--path", "/tmp/demo",
            "--ram-budget-gb", "24",
            "--kv-reserve-gb", "3.5",
            "--safety-headroom-gb", "1.5",
            "--allow-hf-cache-symlinks",
            "--json",
        ])
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.serve_command, "inspect-ssd-moe")
        self.assertEqual(args.path, "/tmp/demo")
        self.assertEqual(args.ram_budget_gb, 24.0)
        self.assertEqual(args.kv_reserve_gb, 3.5)
        self.assertEqual(args.safety_headroom_gb, 1.5)
        self.assertTrue(args.allow_hf_cache_symlinks)
        self.assertTrue(args.json)

    def test_cli_json_output_and_zero_disk_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_packed_moe_checkpoint(tmpdir, num_layers=3, num_experts=8)
            before_entries = sorted(os.listdir(tmpdir))
            code, out, err = _run_cli([
                "serve", "inspect-ssd-moe",
                "--path", tmpdir,
                "--ram-budget-gb", "24",
                "--kv-reserve-gb", "4",
                "--json",
            ])
            after_entries = sorted(os.listdir(tmpdir))
            self.assertEqual(before_entries, after_entries)
            self.assertEqual(code, 0, err)
            self.assertEqual(err, "")
            payload = json.loads(out)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["operation"], "serve-inspect-ssd-moe")
            self.assertEqual(payload["layout"], "packed_3d_switch_mlp")
            self.assertEqual(payload["num_layers"], 3)
            self.assertEqual(payload["num_experts_per_layer"], 8)
            self.assertEqual(payload["total_expert_slots"], 24)
            self.assertEqual(payload["extra_disk_bytes"], 0)
            self.assertEqual(payload["tier"], "resident")
            self.assertEqual(payload["usable_ram_gb"], 24.0)
            self.assertIn("index", payload)
            self.assertIn("plan", payload)
            self.assertEqual(payload["expert_pool_gb"], payload["index"]["expert_pool_gb"])
            self.assertEqual(payload["pinned_dense_gb"], payload["index"]["pinned_dense_gb"])
            self.assertEqual(
                payload["total_checkpoint_gb"], payload["index"]["total_checkpoint_gb"]
            )

    def test_cli_json_gb_fields_use_binary_gib_and_match_index(self) -> None:
        synthetic = _make_sized_index(
            pinned_dense_bytes=2 * BYTES_PER_GIB,
            expert_pool_bytes=20 * BYTES_PER_GIB,
        )
        with mock.patch.object(
            SafeTensorsExpertIndex, "from_directory", return_value=synthetic
        ):
            code, out, err = _run_cli([
                "serve", "inspect-ssd-moe",
                "--path", "/synthetic/moe-model",
                "--ram-budget-gb", "18",
                "--kv-reserve-gb", "4",
                "--safety-headroom-gb", "2",
                "--json",
            ])
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(payload["expert_pool_gb"], 20.0)
        self.assertEqual(payload["pinned_dense_gb"], 2.0)
        self.assertEqual(payload["total_checkpoint_gb"], 22.0)
        self.assertEqual(payload["expert_pool_gb"], payload["index"]["expert_pool_gb"])
        self.assertEqual(payload["expert_pool_gb"], payload["plan"]["expert_pool_gb"])
        self.assertEqual(payload["pinned_dense_gb"], payload["index"]["pinned_dense_gb"])
        self.assertEqual(payload["pinned_dense_gb"], payload["plan"]["pinned_dense_gb"])
        self.assertEqual(
            payload["total_checkpoint_gb"], payload["index"]["total_checkpoint_gb"]
        )

    def test_cli_missing_weight_projection_reports_index_error_not_key_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_safetensors(
                os.path.join(tmpdir, "broken.safetensors"),
                {
                    "model.layers.0.mlp.switch_mlp.gate_proj.scales": (
                        "BF16",
                        (2, 2, 1),
                        b"\x00" * 8,
                    ),
                },
            )
            code, out, err = _run_cli([
                "serve", "inspect-ssd-moe",
                "--path", tmpdir,
                "--ram-budget-gb", "16",
                "--json",
            ])
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "ssd_moe_index_error")
        self.assertIn("Missing weight tensor", payload["error"]["message"])

    def test_cli_human_output_contains_required_summary_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_packed_moe_checkpoint(tmpdir, num_layers=2, num_experts=4)
            code, out, err = _run_cli([
                "serve", "inspect-ssd-moe",
                "--path", tmpdir,
                "--ram-budget-gb", "16",
            ])
            self.assertEqual(code, 0, err)
            self.assertEqual(err, "")
            for expected in (
                "tier:",
                "resident",
                "layout:",
                "packed_3d_switch_mlp",
                "layers:",
                "experts:",
                "pinned dense:",
                "expert pool:",
                "LRU budget:",
                "coverage ratio:",
            ):
                self.assertIn(expected, out)

    def test_cli_error_exit_code_1_on_missing_path_and_invalid_budgets(self) -> None:
        code, out, err = _run_cli([
            "serve", "inspect-ssd-moe",
            "--path", "/nonexistent/ssd-moe-model-dir",
            "--ram-budget-gb", "16",
            "--json",
        ])
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "ssd_moe_index_error")
        self.assertIn("does not exist", payload["error"]["message"])

        code_human, out_human, err_human = _run_cli([
            "serve", "inspect-ssd-moe",
            "--path", "/nonexistent/ssd-moe-model-dir",
            "--ram-budget-gb", "16",
        ])
        self.assertEqual(code_human, 1)
        self.assertEqual(out_human, "")
        self.assertIn("ssd_moe_index_error", err_human)

        with tempfile.TemporaryDirectory() as tmpdir:
            _create_packed_moe_checkpoint(tmpdir)
            for bad_args in (
                ["--ram-budget-gb", "nan"],
                ["--ram-budget-gb", "inf"],
                ["--ram-budget-gb", "0"],
                ["--ram-budget-gb", "-8"],
                ["--ram-budget-gb", "20000"],
                ["--ram-budget-gb", "16", "--kv-reserve-gb", "-1"],
                ["--ram-budget-gb", "16", "--safety-headroom-gb", "nan"],
            ):
                with self.subTest(bad_args=bad_args):
                    c, o, e = _run_cli([
                        "serve", "inspect-ssd-moe", "--path", tmpdir, *bad_args, "--json"
                    ])
                    self.assertEqual(c, 1)
                    self.assertEqual(e, "")
                    err_payload = json.loads(o)
                    self.assertFalse(err_payload["ok"])
                    self.assertEqual(err_payload["error"]["code"], "invalid_arguments")


if __name__ == "__main__":
    unittest.main()
