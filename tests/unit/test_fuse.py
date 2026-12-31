import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.fuse import (
    FuseError,
    plan_fuse,
    start_fuse,
    status_fuse,
    validate_adapter,
)


def _adapter(root):
    path = Path(root) / "adapter"
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora"}))
    return path


class ValidateAdapterTests(unittest.TestCase):
    def test_valid_adapter(self):
        with TemporaryDirectory() as directory:
            adapter = _adapter(directory)
            self.assertEqual(validate_adapter(adapter), {"adapter_config": True})

    def test_missing_directory(self):
        with self.assertRaises(FuseError) as caught:
            validate_adapter("/tmp/definitely-not-here")
        self.assertEqual(caught.exception.code, "adapter_invalid")

    def test_missing_config(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FuseError) as caught:
                validate_adapter(directory)
            self.assertIn("adapter_config.json", str(caught.exception))

    def test_broken_config(self):
        with TemporaryDirectory() as directory:
            adapter = Path(directory) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("nope")
            with self.assertRaises(FuseError):
                validate_adapter(adapter)


class PlanFuseTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.adapter = _adapter(self.directory.name)

    def test_default_plan(self):
        plan = plan_fuse("pub/model", str(self.adapter))
        self.assertEqual(plan["out"], "model-fused")
        self.assertEqual(
            plan["argv"],
            ["mlx_lm.fuse", "--model", "pub/model", "--adapter-path", str(self.adapter), "--save-path", "model-fused"],
        )
        self.assertEqual(len(plan["preview_hash"]), 64)

    def test_invalid_repo(self):
        with self.assertRaises(FuseError) as caught:
            plan_fuse("bad", str(self.adapter))
        self.assertEqual(caught.exception.code, "invalid_repo")

    def test_dequantize_flag_changes_argv_and_preview_hash(self):
        quantized = plan_fuse("pub/model", str(self.adapter))
        dequantized = plan_fuse("pub/model", str(self.adapter), dequantize=True)
        self.assertFalse(quantized["dequantize"])
        self.assertNotIn("--dequantize", quantized["argv"])
        self.assertTrue(dequantized["dequantize"])
        self.assertIn("--dequantize", dequantized["argv"])
        self.assertNotEqual(quantized["preview_hash"], dequantized["preview_hash"])

    def test_cli_fuse_start_preview_supports_dequantize(self):
        import contextlib
        import io
        from mlx_agent.cli import main

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main([
                "fuse", "start",
                "--repo", "pub/model",
                "--adapter", str(self.adapter),
                "--dequantize",
                "--json",
            ])
        self.assertEqual(code, 2)
        payload = json.loads(buf.getvalue())
        plan = payload["data"]["plan"]
        self.assertTrue(plan["dequantize"])
        self.assertIn("--dequantize", plan["argv"])


class StartFuseTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.adapter = _adapter(self.directory.name)
        self.plan = plan_fuse(
            "pub/model", str(self.adapter), out=str(self.root / "fused")
        )

    def _start(self, **overrides):
        kwargs = {
            "receipts_dir": str(self.root),
            "confirm": True,
            "preview_hash": self.plan["preview_hash"],
            "which": lambda executable: "/usr/local/bin/" + executable,
            "model_present": lambda repo: True,
            "spawn": lambda argv, log_path: 9999,
            "now": lambda: "2026-07-27T00:00:00+00:00",
        }
        kwargs.update(overrides)
        return start_fuse(self.plan, **kwargs)

    def test_preview_without_confirm(self):
        outcome = start_fuse(self.plan, receipts_dir=str(self.root))
        self.assertEqual(outcome["status"], "preview")

    def test_confirm_requires_preview_hash(self):
        with self.assertRaises(FuseError) as caught:
            self._start(preview_hash=None)
        self.assertEqual(caught.exception.code, "preview_hash_required")

    def test_stale_preview_hash(self):
        with self.assertRaises(FuseError) as caught:
            self._start(preview_hash="0" * 64)
        self.assertEqual(caught.exception.code, "preview_stale")

    def test_missing_executable(self):
        with self.assertRaises(FuseError) as caught:
            self._start(which=lambda executable: None)
        self.assertEqual(caught.exception.code, "runtime_not_installed")

    def test_model_gate(self):
        with self.assertRaises(FuseError) as caught:
            self._start(model_present=lambda repo: False)
        self.assertEqual(caught.exception.code, "model_not_local")

    def test_output_exists_gate(self):
        (self.root / "fused").mkdir()
        with self.assertRaises(FuseError) as caught:
            self._start()
        self.assertEqual(caught.exception.code, "output_exists")

    def test_success_writes_receipt(self):
        outcome = self._start()
        self.assertEqual(outcome["status"], "started")
        self.assertEqual(outcome["receipt"]["kind"], "fuse")
        receipts = list((self.root / ".mlx-agent-receipts" / "fuse").glob("*.json"))
        self.assertEqual(len(receipts), 1)

    def test_dequantize_writes_flag_to_receipt_argv(self):
        deq_plan = plan_fuse(
            "pub/model",
            str(self.adapter),
            out=str(self.root / "fused-bf16"),
            dequantize=True,
        )
        outcome = start_fuse(
            deq_plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=deq_plan["preview_hash"],
            which=lambda executable: "/usr/local/bin/" + executable,
            model_present=lambda repo: True,
            spawn=lambda argv, log_path: 9999,
            now=lambda: "2026-07-27T00:00:00+00:00",
        )
        self.assertIn("--dequantize", outcome["receipt"]["argv"])

    def test_running_job_blocks_second_start(self):
        self._start(pid_alive=lambda pid: True)
        with self.assertRaises(FuseError) as caught:
            self._start(pid_alive=lambda pid: True)
        self.assertEqual(caught.exception.code, "job_in_progress")

    def test_recycled_pid_does_not_block_new_fuse_start(self):
        import os
        self._start(spawn=lambda argv, log_path: os.getpid())
        outcome = self._start(spawn=lambda argv, log_path: os.getpid())
        self.assertEqual(outcome["status"], "started")
        with self.assertRaises(FuseError) as caught:
            self._start(
                pid_alive=lambda pid: True,
                pid_command=lambda pid: "mlx_lm.fuse --model pub/model --adapter-path adapter --save-path fused",
            )
        self.assertEqual(caught.exception.code, "job_in_progress")

    def test_native_fuse_guard_requires_the_recorded_result_path(self):
        outcome = self._start()
        receipt = dict(outcome["receipt"], runner="training_runner")
        Path(outcome["receipt_path"]).write_text(json.dumps(receipt))
        command = "python training_runner.py --result {0} --start-fd 3 -- {1}".format(
            receipt["result_path"], " ".join(receipt["argv"]),
        )
        with self.assertRaises(FuseError) as caught:
            self._start(pid_alive=lambda pid: True, pid_command=lambda pid: command)
        self.assertEqual(caught.exception.code, "job_in_progress")
        other = command.replace(receipt["result_path"], receipt["result_path"] + ".other")
        self.assertEqual(self._start(pid_alive=lambda pid: True, pid_command=lambda pid: other)["status"], "started")


class StatusFuseTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        adapter = _adapter(self.directory.name)
        plan = plan_fuse("pub/model", str(adapter), out=str(self.root / "fused"))
        start_fuse(
            plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=plan["preview_hash"],
            which=lambda executable: "/bin/x",
            spawn=lambda argv, log_path: 9999,
            now=lambda: "2026-07-27T00:00:00+00:00",
        )

    _COMMAND = "mlx_lm.fuse --model pub/model --adapter-path adapter --save-path fused"

    def test_running_job(self):
        entries = status_fuse(
            str(self.root),
            pid_alive=lambda pid: True,
            pid_command=lambda pid: self._COMMAND,
        )
        self.assertEqual(entries[0]["state"], "running")

    def test_completed_marks_done(self):
        (self.root / "fused").mkdir()
        entries = status_fuse(str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(entries[0]["state"], "done")

    def test_missing_output_marks_failed(self):
        entries = status_fuse(str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(entries[0]["state"], "failed")


if __name__ == "__main__":
    unittest.main()
