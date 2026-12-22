import json
import hashlib
import os
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent.task_contracts import TaskError
from mlx_agent.task_runtime import task_result
from mlx_agent.task_store import TaskStore, ensure_private
from tests.task_fixtures import identity_evidence


class TaskStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "tasks"
        self.store = TaskStore(self.root)
        self.request = {"schema": "task-request/1", "kind": "classification", "model_path": "/models/local", "parameters": {"state": "refund", "questions": {"route": {"type": "choice", "instructions": "Which team should handle this request?", "criteria": ["billing", "other"]}}}}

    def create(self):
        return self.store.create(self.request, identity_evidence(self.request["model_path"]))

    def start_execution(self, task):
        self.store.transition(task["id"], ("starting",), {"supervisor": {"pid": 42, "identity": "supervisor"}})
        return self.store.transition(task["id"], ("starting",), {
            "state": "running", "execution": {"pid": 43, "identity": "worker"}})

    def test_failed_staging_check_preserves_unexpected_contents(self):
        def fail_staging_check(path, *args, **kwargs):
            if path.name.startswith(".staging-"):
                (path / "unexpected").write_bytes(b"preserve")
                raise OSError("cannot read staging metadata")
            return ensure_private(path, *args, **kwargs)

        with patch("mlx_agent.task_store.ensure_private", side_effect=fail_staging_check):
            with self.assertRaisesRegex(OSError, "cannot read staging metadata"):
                self.store.stage_inputs({"kind": "video_generation", "parameters": {}})
        entries = list((self.store.root / "artifacts").glob(".staging-*/unexpected"))
        self.assertEqual([path.read_bytes() for path in entries], [b"preserve"])

    def test_empty_staging_is_removed_if_private_metadata_check_fails(self):
        def fail_staging_check(path, *args, **kwargs):
            if path.name.startswith(".staging-"):
                raise OSError("cannot read staging metadata")
            return ensure_private(path, *args, **kwargs)

        with patch("mlx_agent.task_store.ensure_private", side_effect=fail_staging_check):
            with self.assertRaisesRegex(OSError, "cannot read staging metadata"):
                self.store.stage_inputs({"kind": "video_generation", "parameters": {}})
        self.assertEqual(list((self.store.root / "artifacts").glob(".staging-*")), [])

    def test_read_does_not_create_store(self):
        self.assertEqual(self.store.list(20), [])
        with self.assertRaises(TaskError):
            self.store.get("11111111-1111-4111-8111-111111111111")
        self.assertFalse(self.root.exists())

    def test_restart_preserves_terminal_record(self):
        task = self.create()
        task = self.start_execution(task)
        result = self.store.write_result(task["id"], {"schema": "decide/1", "answers": {"route": "billing"}})
        completed = self.store.transition(task["id"], ("running",), {"state": "succeeded", "result": result})
        self.assertEqual(TaskStore(self.root).get(task["id"]), completed)
        self.assertEqual(completed["state"], "succeeded")
        self.assertIsNotNone(completed["completed_at"])
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
        self.assertEqual((self.root / "tasks.sqlite3").stat().st_mode & 0o777, 0o600)

    def test_terminal_transition_cannot_be_overwritten(self):
        task = self.create()
        failed = self.store.transition(task["id"], ("starting",), {"state": "failed", "error": {"code": "launch_failed", "message": "launch failed", "remediation": "Retry."}})
        with self.assertRaises(TaskError):
            self.store.transition(task["id"], ("failed",), {"state": "running"})
        self.assertEqual(self.store.request_cancel(task["id"]), failed)
        with self.assertRaises(TaskError):
            self.store.transition(task["id"], ("failed",), {"model_path": "/changed"})

    def test_supervisor_cannot_be_replaced(self):
        task = self.create()
        self.store.transition(task["id"], ("starting",), {"supervisor": {"pid": 42, "identity": "original"}})
        with self.assertRaises(TaskError):
            self.store.transition(task["id"], ("starting",), {"supervisor": {"pid": 43, "identity": "replacement"}})
        self.assertEqual(self.store.get(task["id"])["supervisor"]["pid"], 42)

    def test_concurrent_cancel_preserves_result(self):
        task = self.create()
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: TaskStore(self.root).request_cancel(task["id"]), range(12)))
        self.assertTrue(self.store.get(task["id"])["cancel_requested"])
        result = self.store.write_result(task["id"], {"answers": {"route": "billing"}})
        self.store.transition(task["id"], ("starting",), {"state": "cancelled"})
        self.assertEqual(json.loads(Path(result["path"]).read_text())["answers"]["route"], "billing")

    def test_cancellation_wins_before_success_publication(self):
        task = self.create()
        result = self.store.write_result(task["id"], {"answers": {"route": "billing"}})
        self.store.request_cancel(task["id"])
        with self.assertRaises(TaskError) as caught:
            self.store.transition(task["id"], ("starting",), {"state": "succeeded", "result": result})
        self.assertEqual(caught.exception.code, "task_cancel_requested")
        self.assertEqual(self.store.get(task["id"])["state"], "starting")

    def test_unknown_schema_and_corrupt_database_are_not_reset(self):
        self.create()
        database = self.root / "tasks.sqlite3"
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute("PRAGMA user_version = 99")
        before = database.read_bytes()
        with self.assertRaises(TaskError):
            self.store.list(20)
        self.assertEqual(database.read_bytes(), before)
        database.write_bytes(b"corrupt")
        with self.assertRaises(TaskError):
            self.store.list(20)
        self.assertEqual(database.read_bytes(), b"corrupt")

    def test_store_symlinks_and_foreign_permissions_are_rejected(self):
        external = self.root.parent / "external"
        external.mkdir(mode=0o700)
        self.root.symlink_to(external, target_is_directory=True)
        with self.assertRaises(TaskError):
            self.create()
        self.assertEqual(list(external.iterdir()), [])
        self.root.unlink()
        self.root.mkdir()
        self.root.chmod(0o755)  # Exercise the rejection even with a private umask.
        with self.assertRaises(TaskError):
            self.create()

    def test_request_snapshot_survives_source_changes(self):
        task = self.create()
        self.request["parameters"]["state"] = "changed"
        self.assertEqual(self.store.read_request(task["id"])["parameters"]["state"], "refund")
        request_path = self.store.artifact_path(task["id"], "request.json")
        request_path.write_text("{}")
        with self.assertRaises(TaskError):
            self.store.read_request(task["id"])

    def test_disk_failure_does_not_publish_record(self):
        with patch("mlx_agent.task_store.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(TaskError):
                self.create()
        self.assertEqual(self.store.list(20), [])

    def test_artifact_paths_cannot_escape_and_results_are_immutable(self):
        task = self.create()
        for name in ("../outside", "/outside", ".hidden", "a/b"):
            with self.subTest(name=name), self.assertRaises(TaskError):
                self.store.artifact_path(task["id"], name)
        first = self.store.write_result(task["id"], {"answers": {"x": 1}})
        with self.assertRaises(TaskError):
            self.store.write_result(task["id"], {"answers": {"x": 2}})
        self.assertEqual(json.loads(Path(first["path"]).read_text())["answers"], {"x": 1})

    def test_artifact_access_uses_canonical_task_ids_and_plain_names(self):
        identifier = self.create()["id"]
        for invalid in ("../" + identifier, "{" + identifier + "}", identifier.replace("-", ""), identifier + "\0"):
            with self.subTest(identifier=invalid), self.assertRaises(TaskError) as failure:
                self.store.artifact_path(invalid, "request.json")
            self.assertEqual(failure.exception.code, "invalid_task_id")
        with self.assertRaises(TaskError) as failure:
            self.store.artifact_path(identifier, "request.json\0")
        self.assertEqual(failure.exception.code, "invalid_artifact")

    def test_results_preserve_inline_limit_and_check_private_artifacts(self):
        for size in (8192, 8193):
            task = self.start_execution(self.create())
            value = {"payload": "a" * (size - len('{"payload":""}'))}
            reference = self.store.write_result(task["id"], value)
            self.assertEqual(reference["bytes"], size)
            self.store.transition(task["id"], ("running",), {"state": "succeeded", "result": reference})
            outcome = task_result(task["id"], self.root)
            self.assertEqual(outcome["inline"], size == 8192)
            self.assertEqual(outcome["result"], value if size == 8192 else None)
            self.assertEqual(task_result(task["id"], self.root, include_large=True)["result"], value)
            path = Path(reference["path"])
            path.write_bytes(path.read_bytes().replace(b"a", b"b"))
            with self.assertRaises(TaskError) as failure:
                task_result(task["id"], self.root, include_large=True)
            self.assertEqual(failure.exception.code, "result_changed")
            saved = path.rename(path.with_suffix(".saved"))
            path.symlink_to(saved)
            with self.assertRaises(TaskError) as failure:
                task_result(task["id"], self.root)
            self.assertEqual(failure.exception.code, "unsafe_task_storage")

    def test_staged_input_is_private_hashed_and_referenced_by_media_record(self):
        source = self.root.parent / "input.FLAC"
        source.write_bytes(b"immutable audio bytes")
        staged = self.store.stage_input(source)
        request = {"schema": "task-request/2", "kind": "transcribe", "model_path": "/models/whisper",
                   "parameters": {"audio_path": str(source)}}
        record = self.store.create(request, identity_evidence(request["model_path"]),
                                   input_artifact=staged["reference"], staged_input=staged)
        owned = Path(record["input_artifact"]["path"])
        self.assertEqual(record["schema"], "task-run/2")
        self.assertEqual(owned.read_bytes(), b"immutable audio bytes")
        self.assertEqual(record["input_artifact"], {"path": str(owned), "sha256": hashlib.sha256(b"immutable audio bytes").hexdigest(), "bytes": 21})
        self.assertEqual(self.store.read_request(record["id"])["parameters"]["audio_path"], str(source))
        self.assertEqual(self.store.verify_input_artifact(record["id"], record["input_artifact"]), owned)
        self.assertEqual(owned.stat().st_mode & 0o777, 0o600)

    def test_image_input_is_snapshotted_with_its_original_extension(self):
        source = self.root.parent / "input.JPEG"
        source.write_bytes(b"immutable image bytes")
        staged = self.store.stage_input(source, media_kind="image")
        request = {"schema": "task-request/2", "kind": "image_understanding", "model_path": "/models/vision",
                   "parameters": {"image_path": str(source), "prompt": "Describe."}}
        record = self.store.create(request, identity_evidence(request["model_path"]),
                                   input_artifact=staged["reference"], staged_input=staged)
        owned = Path(record["input_artifact"]["path"])
        self.assertEqual(record["schema"], "task-run/2")
        self.assertEqual(owned.name, "input.jpeg")
        self.assertEqual(owned.read_bytes(), b"immutable image bytes")
        self.assertEqual(self.store.verify_input_artifact(record["id"], record["input_artifact"], media_kind="image"), owned)

    def test_video_input_is_snapshotted_with_its_original_extension(self):
        source = self.root.parent / "input.M4V"
        source.write_bytes(b"immutable video bytes")
        staged = self.store.stage_input(source, media_kind="video")
        request = {"schema": "task-request/2", "kind": "video_understanding", "model_path": "/models/vision",
                   "parameters": {"video_path": str(source), "prompt": "What changes?"}}
        record = self.store.create(request, identity_evidence(request["model_path"]),
                                   input_artifact=staged["reference"], staged_input=staged)
        owned = Path(record["input_artifact"]["path"])
        self.assertEqual(record["schema"], "task-run/2")
        self.assertEqual(owned.name, "input.m4v")
        self.assertEqual(owned.read_bytes(), b"immutable video bytes")
        self.assertEqual(self.store.verify_input_artifact(record["id"], record["input_artifact"], media_kind="video"), owned)

    def test_video_task_input_rejects_unsupported_extensions(self):
        source = self.root.parent / "input.avi"
        source.write_bytes(b"video")
        with self.assertRaises(TaskError):
            self.store.stage_input(source, media_kind="video")

    def test_image_task_records_require_a_snapshot_and_only_image_extensions(self):
        for filename in ("input.gif", "input.txt"):
            with self.subTest(filename=filename):
                source = self.root.parent / filename
                source.write_bytes(b"image")
                with self.assertRaises(TaskError):
                    self.store.stage_input(source, media_kind="image")

    def test_input_artifact_verification_rejects_changed_bytes_and_wrong_task_path(self):
        source = self.root.parent / "input.wav"
        source.write_bytes(b"audio")
        staged = self.store.stage_input(source)
        request = {"schema": "task-request/2", "kind": "transcribe", "model_path": "/models/whisper",
                   "parameters": {"audio_path": str(source)}}
        record = self.store.create(request, identity_evidence(request["model_path"]),
                                   input_artifact=staged["reference"], staged_input=staged)
        owned = Path(record["input_artifact"]["path"])
        owned.write_bytes(b"changed")
        with self.assertRaises(TaskError):
            self.store.verify_input_artifact(record["id"], record["input_artifact"])
        wrong = dict(record["input_artifact"], path=str(self.root.parent / "other" / owned.name))
        with self.assertRaises(TaskError):
            self.store.verify_input_artifact(record["id"], wrong)

    def test_changed_staging_copy_is_rejected_before_task_acceptance(self):
        source = self.root.parent / "input.wav"
        source.write_bytes(b"original audio")
        staged = self.store.stage_input(source)
        Path(staged["staging_path"]).write_bytes(b"changed audio")
        request = {"schema": "task-request/2", "kind": "transcribe", "model_path": "/models/local",
                   "parameters": {"audio_path": str(source)}}
        with self.assertRaises(TaskError) as caught:
            self.store.create(request, identity_evidence("/models/local"), staged["reference"], staged)
        self.assertEqual(caught.exception.code, "input_changed")
        self.assertEqual(self.store.list(), [])
        self.assertFalse(Path(staged["staging_directory"]).exists())

    def test_failed_input_copy_leaves_no_task_record_or_owned_directory(self):
        with self.assertRaises(TaskError):
            self.store.stage_input(self.root / "missing.wav")
        self.assertEqual(self.store.list(), [])
        artifact_root = self.root / "artifacts"
        self.assertFalse(artifact_root.exists() and list(artifact_root.iterdir()))

    def test_empty_stage_inputs_enforces_private_staging_directory(self):
        request = {"kind": "video_generation", "parameters": {}}
        real_mkdir = Path.mkdir

        def world_readable_staging_mkdir(path, *args, **kwargs):
            real_mkdir(path, *args, **kwargs)
            if path.name.startswith(".staging-"):
                os.chmod(path, 0o755)

        with patch.object(Path, "mkdir", autospec=True, side_effect=world_readable_staging_mkdir):
            with self.assertRaises(TaskError) as caught:
                self.store.stage_inputs(request)
        self.assertEqual(caught.exception.code, "unsafe_task_storage")

        checked = []

        def record_ensure_private(path, directory=True):
            checked.append((path, directory))
            return ensure_private(path, directory=directory)

        with patch("mlx_agent.task_store.ensure_private", side_effect=record_ensure_private):
            staged = self.store.stage_inputs(request)
        staging_dir = Path(staged["staging_directory"])
        self.assertIn((staging_dir, True), checked)
        self.assertEqual(staged["references"], {})
        self.assertEqual(staged["paths"], {})
        self.assertEqual(staging_dir.stat().st_mode & 0o777, 0o700)
        self.store.discard_staged_input(staged)
        self.assertFalse(staging_dir.exists())

    def test_empty_stage_inputs_cleans_up_staging_directory_on_fsync_failure(self):
        request = {"kind": "video_generation", "parameters": {}}
        for error in (OSError("fsync failed"), KeyboardInterrupt("cancelled")):
            with self.subTest(error=type(error).__name__):
                with patch.object(self.store, "fsync_directory", side_effect=error):
                    with self.assertRaises(type(error)):
                        self.store.stage_inputs(request)
                artifact_root = self.root / "artifacts"
                self.assertEqual(list(artifact_root.iterdir()), [])

    def test_nonempty_stage_inputs_discards_each_staged_directory_once_on_fsync_failure(self):
        source = self.root.parent / "frame.png"
        source.write_bytes(b"png bytes")
        request = {"kind": "video_generation", "parameters": {"image": str(source)}}
        with patch.object(self.store, "fsync_directory", side_effect=[None, OSError("fsync failed")]),                 patch.object(self.store, "discard_staged_input", wraps=self.store.discard_staged_input) as discard:
            with self.assertRaises(OSError):
                self.store.stage_inputs(request)
        self.assertEqual(discard.call_count, 1)
        artifact_root = self.root / "artifacts"
        self.assertEqual(list(artifact_root.iterdir()), [])
