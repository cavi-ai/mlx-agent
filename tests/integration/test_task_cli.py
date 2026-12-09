import io
import json
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from mlx_agent.cli import main
from mlx_agent.backends import BackendError, load_manifests
from mlx_agent.mcp_server import TOOL_NAME, handle_request
from mlx_agent.task_identity import capture_identity
from mlx_agent.task_store import TaskStore, default_root
from tests.task_fixtures import identity_evidence
from tests.unit.test_coding_capture_contracts import context as capture_context, reference as capture_reference

ROOT = Path(__file__).resolve().parents[2]


class TaskCliTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.state = self.root / "state with spaces"
        self.store = TaskStore(self.state)
        self.request = {"schema": "task-request/1", "kind": "classification", "model_path": "/model", "parameters": {"state": "PRIVATE INPUT", "questions": {"route": {"type": "choice", "instructions": "Which team should handle this request?", "criteria": ["billing", "other"]}}}}

    def run_cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["task", *args, "--state-dir", str(self.state), "--json"])
        return code, json.loads(output.getvalue())

    def create(self, result=None, identity=None):
        record = self.store.create(self.request, identity or identity_evidence(self.request["model_path"]))
        if result is not None:
            self.store.transition(record["id"], ("starting",), {"supervisor": {"pid": 42, "identity": "supervisor"}})
            record = self.store.transition(record["id"], ("starting",), {
                "state": "running", "execution": {"pid": 43, "identity": "worker"}})
            reference = self.store.write_result(record["id"], result)
            record = self.store.transition(record["id"], ("running",), {"state": "succeeded", "result": reference})
        return record

    def test_capabilities_and_empty_history_do_not_create_store(self):
        code, value = self.run_cli("capabilities")
        self.assertEqual(code, 0)
        self.assertEqual(value["operation"], "task.capabilities")
        tasks = {task["kind"]: task for task in value["data"]["tasks"]}
        self.assertEqual(set(tasks), {"classification", "music_generation", "transcribe", "speak", "image_generation", "image_understanding",
                                      "video_generation", "video_understanding", "mesh_generation", "embedding", "image_segmentation",
                                      "source_separation"})
        self.assertEqual((tasks["transcribe"]["request_schema"], tasks["transcribe"]["run_schema"]),
                         ("task-request/2", "task-run/2"))
        self.assertEqual((tasks["speak"]["request_schema"], tasks["speak"]["run_schema"]),
                         ("task-request/2", "task-run/2"))
        self.assertEqual((tasks["image_understanding"]["request_schema"], tasks["image_understanding"]["run_schema"],
                          tasks["image_understanding"]["result_schema"]),
                         ("task-request/2", "task-run/2", "describe/1"))
        self.assertTrue(all(task["model_verification"] for task in value["data"]["tasks"]))
        code, value = self.run_cli("list")
        self.assertEqual(value["data"], {"tasks": [], "has_more": False})

    def test_model_capabilities_are_read_only_and_bound_to_config(self):
        model = self.root / "local model"
        model.mkdir()
        (model / "config.json").write_text('{"model_type":"triposg"}')
        with patch("mlx_agent.task_cli.TaskStore", side_effect=AssertionError("read-only capabilities")):
            code, value = self.run_cli("capabilities", "--model-path", str(model))
        self.assertEqual(code, 0)
        self.assertEqual(value["data"]["model"]["path"], str(model))
        tasks = {task["kind"]: task for task in value["data"]["tasks"]}
        self.assertEqual(tasks["mesh_generation"]["denoiser_cache"]["modes"], ["off", "adaptive"])
        code, value = self.run_cli("capabilities", "--model-path", str(self.root / "missing"))
        self.assertEqual(code, 2)
        self.assertEqual(value["error"]["code"], "model_unreadable")
        self.assertFalse(self.state.exists())

    def test_segmentation_start_rejects_non_object_model_config_and_discards_staged_input(self):
        model = self.root / "local model"
        model.mkdir()
        image = self.root / "input.png"
        image.write_bytes(b"image data")
        request = self.root / "request.json"
        request.write_text(json.dumps({
            "schema": "task-request/2", "kind": "image_segmentation", "model_path": str(model),
            "parameters": {"image_path": str(image), "box": [0, 0, 1, 1], "mask_threshold": 0.0},
        }))
        for config in ("null", "[]"):
            with self.subTest(config=config):
                (model / "config.json").write_text(config)
                code, value = self.run_cli("start", "--request", str(request))
                self.assertEqual((code, value["error"]["code"]), (2, "model_unreadable"))
                self.assertEqual(list((self.state / "artifacts").glob(".staging-*")), [])

    def test_status_and_cancel_use_the_same_persisted_id(self):
        record = self.create()
        code, value = self.run_cli("status", "--id", record["id"])
        self.assertEqual((code, value["data"]["task"]["id"]), (0, record["id"]))
        code, value = self.run_cli("cancel", "--id", record["id"])
        self.assertEqual(code, 0)
        self.assertTrue(value["data"]["task"]["cancel_requested"])
        self.assertNotIn("PRIVATE INPUT", json.dumps(value))
        command = [sys.executable, str(ROOT / "scripts/mlx-agent"), "task", "status", "--id", record["id"], "--state-dir", str(self.state), "--json"]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["data"]["task"]["id"], record["id"])

    def test_unknown_id_invalid_limit_and_missing_model_are_actionable(self):
        for args, expected in ((("status", "--id", "bad"), "invalid_task_id"), (("list", "--limit", "0"), "invalid_limit")):
            code, value = self.run_cli(*args)
            self.assertEqual(code, 2)
            self.assertEqual(value["error"]["code"], expected)
            self.assertTrue(value["error"]["remediation"])
        request_path = self.root / "request.json"
        request_path.write_text(json.dumps(self.request))
        code, value = self.run_cli("start", "--request", str(request_path))
        self.assertEqual(code, 2)
        self.assertEqual(value["error"]["code"], "model_unreadable")

    def test_oversized_result_returns_valid_artifact_reference(self):
        record = self.create({"answers": {"large": "x" * 20000}})
        code, value = self.run_cli("result", "--id", record["id"])
        self.assertEqual(code, 0)
        self.assertFalse(value["data"]["inline"])
        self.assertIsNone(value["data"]["result"])
        self.assertEqual(value["data"]["artifact"]["bytes"], 20024)
        self.assertTrue(Path(value["data"]["artifact"]["path"]).is_file())
        self.assertLessEqual(len(json.dumps(value).encode()), 12288)

    def test_history_response_is_bounded_without_slicing_json(self):
        for _ in range(30):
            self.create()
        for flags in ((), ("--active",)):
            with self.subTest(flags=flags):
                code, value = self.run_cli("list", "--limit", "100", *flags)
                self.assertEqual(code, 0)
                self.assertTrue(value["data"]["has_more"])
                self.assertLess(len(value["data"]["tasks"]), 30)
                self.assertLessEqual(len(json.dumps(value, separators=(",", ":")).encode()), 12288)
                self.assertEqual(value["data"]["tasks"][0]["id"], self.store.list(1)[0]["id"])

    def test_active_history_filters_before_applying_the_limit(self):
        starting = self.create()
        self.create({"answers": {}})
        running = self.create()
        self.store.transition(running["id"], ("starting",), {"state": "running",
            "supervisor": {"pid": 42, "identity": "owner"}, "execution": {"pid": 43, "identity": "worker"}})
        finished = self.create({"answers": {}})

        code, page = self.run_cli("list", "--active", "--limit", "1")
        self.assertEqual(code, 0)
        self.assertEqual([task["id"] for task in page["data"]["tasks"]], [running["id"]])
        self.assertTrue(page["data"]["has_more"])
        code, page = self.run_cli("list", "--active", "--limit", "2")
        self.assertEqual(code, 0)
        self.assertEqual([task["id"] for task in page["data"]["tasks"]], [running["id"], starting["id"]])
        self.assertFalse(page["data"]["has_more"])
        code, page = self.run_cli("list", "--limit", "1")
        self.assertEqual(code, 0)
        self.assertEqual([task["id"] for task in page["data"]["tasks"]], [finished["id"]])

    def test_inference_lists_leave_coding_capture_to_its_own_history(self):
        inference = self.create()
        capture = self.store.create_capture(str(uuid4()), capture_reference(), capture_context(), "a" * 64)
        self.assertEqual(capture["state"], "starting")
        for flags in ((), ("--active",)):
            with self.subTest(flags=flags):
                code, page = self.run_cli("list", "--limit", "1", *flags)
                self.assertEqual(code, 0)
                self.assertEqual([task["id"] for task in page["data"]["tasks"]], [inference["id"]])
                self.assertFalse(page["data"]["has_more"])

    def test_active_list_classifies_unreadable_records(self):
        record = self.create()
        with closing(sqlite3.connect(self.store.database)) as connection, connection:
            connection.execute("UPDATE tasks SET record = ? WHERE id = ?", ("{", record["id"]))
        code, result = self.run_cli("list", "--active")
        self.assertEqual((code, result["error"]["code"]), (2, "invalid_task_record"))

    def test_status_exposes_only_valid_progress_for_running_image_tasks(self):
        request = {"schema": "task-request/2", "kind": "image_generation", "model_path": "/image-model",
                   "parameters": {"prompt": "Clouds at sunset."}}
        record = self.store.create(request, identity_evidence(request["model_path"], "mflux"))
        identifier = record["id"]
        self.store.transition(identifier, ("starting",), {"state": "running",
            "supervisor": {"pid": 42, "identity": "owner"}, "execution": {"pid": 43, "identity": "worker"}})
        progress = {"schema": "task-progress/1", "phase": "generating", "completed_steps": 2, "total_steps": 4,
                    "elapsed_seconds": 1.25}
        path = self.store.artifact_path(identifier, "progress.json")
        path.touch(mode=0o600)
        with patch("mlx_agent.task_runtime.process_identity", return_value="owner"), patch(
                "mlx_agent.task_runtime.process_alive", return_value=True):
            path.write_text(json.dumps(progress))
            code, status = self.run_cli("status", "--id", identifier)
            self.assertEqual(code, 0)
            self.assertEqual(status["data"].get("progress"), progress)
            for invalid in (b"{}", b" " * 1024, json.dumps(dict(progress, completed_steps=True)).encode(),
                            json.dumps(dict(progress, phase="finalizing")).encode(),
                            json.dumps(dict(progress, elapsed_seconds=float("inf"))).encode()):
                with self.subTest(invalid=invalid[:40]):
                    path.write_bytes(invalid)
                    code, status = self.run_cli("status", "--id", identifier)
                    self.assertEqual(code, 0)
                    self.assertNotIn("progress", status["data"])
                    self.assertEqual(status["data"]["task"]["state"], "running")
            path.write_text(json.dumps(dict(progress, phase="finalizing", completed_steps=4)))
            code, status = self.run_cli("status", "--id", identifier)
            self.assertEqual(code, 0)
            self.assertEqual(status["data"]["progress"]["phase"], "finalizing")
            self.store.request_cancel(identifier)
            self.store.transition(identifier, ("running",), {"state": "cancelled"})
            code, status = self.run_cli("status", "--id", identifier)
            self.assertEqual(code, 0)
            self.assertNotIn("progress", status["data"])

    def test_corrupt_nested_record_returns_bounded_cli_errors_without_writing_store(self):
        record = self.create()
        with closing(sqlite3.connect(self.store.database)) as connection, connection:
            raw = connection.execute("SELECT record FROM tasks WHERE id = ?", (record["id"],)).fetchone()[0]
            value = json.loads(raw)
            value["supervisor"] = {"pid": "bad"}
            connection.execute("UPDATE tasks SET record = ? WHERE id = ?", (json.dumps(value), record["id"]))
        before = self.store.database.read_bytes()
        command = [sys.executable, str(ROOT / "scripts/mlx-agent"), "task"]
        cases = [("status", "--id", record["id"]), ("list",), ("result", "--id", record["id"]), ("cancel", "--id", record["id"])]
        for arguments in cases:
            with self.subTest(arguments=arguments):
                completed = subprocess.run(command + list(arguments) + ["--state-dir", str(self.state), "--json"],
                                           capture_output=True, text=True, timeout=10, cwd=ROOT)
                self.assertTrue(completed.stdout, completed.stderr)
                payload = json.loads(completed.stdout)
                self.assertEqual(completed.returncode, 2, completed.stderr)
                self.assertEqual(payload["status"], "error")
                self.assertEqual(payload["error"]["code"], "invalid_task_record")
                self.assertTrue(payload["error"]["message"])
                self.assertTrue(payload["error"]["remediation"])
                self.assertLessEqual(len(completed.stdout.encode()), 12288)
                self.assertEqual(self.store.database.read_bytes(), before)

    def test_platform_default_follows_engine_policy(self):
        with patch("mlx_agent.task_store.sys.platform", "darwin"), patch("mlx_agent.task_store.Path.home", return_value=Path("/home/person")):
            self.assertEqual(default_root(), Path("/home/person/Library/Application Support/mlx-agent/tasks"))
        with patch("mlx_agent.task_store.sys.platform", "linux"), patch.dict("os.environ", {"XDG_STATE_HOME": "/state"}):
            self.assertEqual(default_root(), Path("/state/mlx-agent/tasks"))

    def test_verify_model_checks_saved_identity_without_mutating_history(self):
        model = self.root / "model"
        model.mkdir()
        config = model / "config.json"
        config.write_text('{"model_type":"laya"}')
        executable = self.root / "python"
        executable.write_bytes(b"runtime")
        self.request["model_path"] = str(model)
        identity = capture_identity(model, load_manifests()["mlx-embeddings"], executable)
        record = self.create({"answers": {"route": {"choice": "billing"}}}, identity)
        before = self.store.database.read_bytes()
        code, value = self.run_cli("verify-model", "--id", record["id"])
        self.assertEqual(code, 0)
        self.assertEqual(value["data"], {"id": record["id"], "model_path": str(model),
                                         "model_fingerprint": identity["model_fingerprint"], "matches": True})
        response = handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": TOOL_NAME, "arguments": {"capability": "task", "arguments":
                'verify-model --id {0} --state-dir "{1}"'.format(record["id"], self.state)}}})
        mcp = json.loads(response["result"]["content"][0]["text"])
        self.assertEqual(mcp["exit_code"], 0)
        self.assertEqual(json.loads(mcp["stdout"])["data"], value["data"])
        self.assertEqual(self.store.database.read_bytes(), before)
        for mutation in (lambda: config.write_text('{"model_type":"changed"}'),
                         lambda: (config.unlink(), model.rmdir())):
            mutation()
            code, value = self.run_cli("verify-model", "--id", record["id"])
            self.assertEqual(code, 2)
            self.assertIn(value["error"]["code"], ("identity_changed", "identity_unavailable"))
            self.assertEqual(self.store.database.read_bytes(), before)
            code, result = self.run_cli("result", "--id", record["id"])
            self.assertEqual(code, 0)
            self.assertEqual(result["data"]["result"]["answers"]["route"]["choice"], "billing")

    def test_verify_model_missing_record_does_not_create_storage(self):
        code, value = self.run_cli("verify-model", "--id", "11111111-1111-4111-8111-111111111111")
        self.assertEqual(code, 2)
        self.assertEqual(value["error"]["code"], "task_not_found")
        self.assertFalse(self.state.exists())

    def test_verify_model_manifest_failures_preserve_structured_errors_and_store(self):
        record = self.create()
        before = self.store.database.read_bytes()
        errors = (OSError("unreadable manifest"), ValueError("invalid JSON"),
                  BackendError("manifest_invalid", "Invalid backend", "Repair the manifest."))
        for error in errors:
            with self.subTest(error=type(error).__name__), patch("mlx_agent.backends.load_manifests", side_effect=error):
                code, value = self.run_cli("verify-model", "--id", record["id"])
                self.assertEqual(code, 2)
                self.assertEqual(value["error"]["code"], "identity_unavailable")
                self.assertLessEqual(len(json.dumps(value).encode()), 12288)
                self.assertEqual(self.store.database.read_bytes(), before)
