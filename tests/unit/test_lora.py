import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.lora import (
    LoraError,
    plan_lora,
    start_lora,
    status_lora,
    validate_dataset,
)


def _dataset(root, lines=None, name="train.jsonl"):
    path = Path(root) / name
    path.write_text("\n".join(lines if lines is not None else ['{"text": "hello world"}']) + "\n")
    return path


def _training_dataset(root):
    _dataset(root, ['{"text":"training example"}'] * 4)
    _dataset(root, ['{"text":"validation example"}'] * 4, name="valid.jsonl")


class DatasetValidationTests(unittest.TestCase):
    def test_inspection_reports_independent_blockers_without_creating_files(self):
        from mlx_agent.lora import inspect_lora
        with TemporaryDirectory() as directory:
            _dataset(directory, ['{"text":"valid"}', 'broken'])
            before = sorted(Path(directory).iterdir())
            with patch("mlx_agent.serve._default_which", return_value=None):
                report = inspect_lora("org/missing", directory, hf_cache=directory)
            checks = {item["id"]: item for item in report["checks"]}
            self.assertFalse(report["ready"])
            self.assertEqual(set(checks), {"runtime", "base", "train", "valid"})
            self.assertEqual(checks["runtime"]["code"], "runtime_not_installed")
            self.assertEqual(checks["base"]["code"], "model_not_local")
            self.assertIn("train.jsonl line 2", checks["train"]["message"])
            self.assertEqual(checks["valid"]["code"], "validation_required")
            self.assertEqual(sorted(Path(directory).iterdir()), before)
            self.assertNotIn("preview_hash", report)

    def test_inspection_reuses_dataset_rules_and_keeps_valid_split_counts(self):
        from mlx_agent.lora import inspect_lora
        with TemporaryDirectory() as directory:
            _training_dataset(directory)
            _dataset(directory, ['{"text":"one"}'])
            with patch("mlx_agent.serve._default_which", return_value="/runtime/mlx_lm.lora"):
                report = inspect_lora(None, directory, batch_size=4)
            checks = {item["id"]: item for item in report["checks"]}
            self.assertEqual(checks["train"]["code"], "dataset_too_small")
            self.assertEqual(checks["train"]["status"], "blocked")
            self.assertEqual(checks["train"]["examples"], 1)
            self.assertEqual(checks["valid"]["examples"], 4)
            self.assertEqual(checks["valid"]["status"], "ready")
            self.assertEqual(len(checks["valid"]["sha256"]), 64)
            self.assertEqual(checks["base"]["code"], "repo_required")

    def test_inspection_accepts_cached_base_but_refuses_changed_dataset(self):
        from mlx_agent.lora import inspect_lora
        with TemporaryDirectory() as directory:
            _training_dataset(directory)
            with patch("mlx_agent.serve._default_which", return_value="/runtime/mlx_lm.lora"), \
                    patch("mlx_agent.convert.cached_snapshot", return_value=Path(directory)), \
                    patch("mlx_agent.lora._training_base_identity", return_value={"path": directory}):
                first = inspect_lora("org/base", directory)
                self.assertTrue(first["ready"])
                self.assertFalse(inspect_lora("org/base", directory, batch_size=5)["ready"])
                (Path(directory) / "valid.jsonl").unlink()
                second = inspect_lora("org/base", directory)
                self.assertFalse(second["ready"])

    def test_inspection_rejects_links_and_malformed_encoding_per_split(self):
        from mlx_agent.lora import inspect_lora
        with TemporaryDirectory() as directory:
            _training_dataset(directory)
            train = Path(directory) / "train.jsonl"
            train.unlink()
            train.symlink_to(Path(directory) / "valid.jsonl")
            (Path(directory) / "valid.jsonl").write_bytes(b"\xff\n")
            report = inspect_lora(None, directory)
            checks = {item["id"]: item for item in report["checks"]}
            self.assertEqual(checks["train"]["status"], "blocked")
            self.assertEqual(checks["valid"]["status"], "blocked")

    def test_text_dataset(self):
        with TemporaryDirectory() as directory:
            _dataset(directory)
            summary = validate_dataset(directory)
            self.assertEqual(summary["train_lines"], 1)
            self.assertEqual(summary["valid_lines"], 0)

    def test_invalid_record_after_first_fifty_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            _dataset(directory, ['{"text":"valid"}'] * 50 + ["broken"])
            with self.assertRaises(LoraError):
                validate_dataset(directory)

    def test_dataset_content_changes_preview_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            _dataset(directory, ['{"text":"before"}'])
            _dataset(directory, name="valid.jsonl")
            first = plan_lora("pub/model", directory, batch_size=1)
            _dataset(directory, ['{"text":"after"}'])
            self.assertNotEqual(first["preview_hash"], plan_lora("pub/model", directory, batch_size=1)["preview_hash"])

    def test_messages_dataset(self):
        with TemporaryDirectory() as directory:
            _dataset(directory, [
                json.dumps({"messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]})
            ])
            summary = validate_dataset(directory)
            self.assertEqual(summary["train_lines"], 1)

    def test_mixed_row_formats_in_one_split_are_rejected(self):
        with TemporaryDirectory() as directory:
            _dataset(directory, ['{"text":"first"}', '{"prompt":"Choose a label","completion":"billing"}'])
            with self.assertRaisesRegex(LoraError, r"train\.jsonl line 2"):
                validate_dataset(directory)

    def test_prompt_masking_rejects_text_and_chat_without_a_final_answer(self):
        for row in ({"text": "raw text"}, {"messages": [
            {"role": "assistant", "content": "label"},
            {"role": "user", "content": "a new question"},
        ]}):
            with self.subTest(row=row), TemporaryDirectory() as directory:
                _dataset(directory, [json.dumps(row)])
                with self.assertRaisesRegex(LoraError, r"train\.jsonl line 1"):
                    validate_dataset(directory, mask_prompt=True)

    def test_valid_jsonl_counted(self):
        with TemporaryDirectory() as directory:
            _dataset(directory)
            _dataset(directory, name="valid.jsonl")
            summary = validate_dataset(directory)
            self.assertEqual(summary["valid_lines"], 1)

    def test_missing_train(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(LoraError) as caught:
                validate_dataset(directory)
            self.assertEqual(caught.exception.code, "dataset_invalid")

    def test_bad_json_reports_line(self):
        with TemporaryDirectory() as directory:
            _dataset(directory, ['{"text": "ok"}', "not json"])
            with self.assertRaises(LoraError) as caught:
                validate_dataset(directory)
            self.assertIn("line 2", str(caught.exception))

    def test_malformed_message(self):
        with TemporaryDirectory() as directory:
            _dataset(directory, [json.dumps({"messages": [{"role": "user"}]})])
            with self.assertRaises(LoraError) as caught:
                validate_dataset(directory)
            self.assertEqual(caught.exception.code, "dataset_invalid")

    def test_empty_file(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "train.jsonl").write_text("")
            with self.assertRaises(LoraError):
                validate_dataset(directory)


class PlanLoraTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        _training_dataset(self.directory.name)

    def test_default_plan(self):
        plan = plan_lora("pub/model", self.directory.name)
        self.assertEqual(plan["out"], str(Path.cwd() / "model-lora"))
        self.assertEqual(plan["argv"][0], "mlx_lm.lora")
        self.assertIn("--adapter-path", plan["argv"])
        self.assertEqual(plan["dataset"]["train_lines"], 4)
        self.assertEqual(len(plan["preview_hash"]), 64)

    def test_invalid_repo(self):
        with self.assertRaises(LoraError) as caught:
            plan_lora("bad", self.directory.name)
        self.assertEqual(caught.exception.code, "invalid_repo")

    def test_missing_validation_is_rejected_before_a_plan(self):
        _dataset(self.directory.name, ['{"text":"train"}'] * 4)
        (Path(self.directory.name) / "valid.jsonl").unlink()
        with self.assertRaises(LoraError) as caught:
            plan_lora("pub/model", self.directory.name)
        self.assertEqual(caught.exception.code, "validation_required")
        self.assertIn("valid.jsonl", str(caught.exception))

    def test_each_split_must_support_the_reviewed_batch_size(self):
        for training, validation in [(1, 4), (4, 1)]:
            with self.subTest(training=training, validation=validation):
                _dataset(self.directory.name, ['{"text":"train"}'] * training)
                _dataset(self.directory.name, ['{"text":"validate"}'] * validation, name="valid.jsonl")
                with self.assertRaises(LoraError) as caught:
                    plan_lora("pub/model", self.directory.name)
                self.assertEqual(caught.exception.code, "dataset_too_small")

    def test_explicit_single_example_batches_keep_the_requested_setting(self):
        _dataset(self.directory.name)
        _dataset(self.directory.name, name="valid.jsonl")
        plan = plan_lora("pub/model", self.directory.name, batch_size=1)
        self.assertEqual(plan["batch_size"], 1)
        self.assertEqual(plan["argv"][plan["argv"].index("--batch-size") + 1], "1")

    def test_hyperparameter_bounds(self):
        with self.assertRaises(LoraError):
            plan_lora("pub/model", self.directory.name, iters=0)
        with self.assertRaises(LoraError):
            plan_lora("pub/model", self.directory.name, batch_size=0)
        with self.assertRaises(LoraError):
            plan_lora("pub/model", self.directory.name, learning_rate=1.0)
        with self.assertRaises(LoraError):
            plan_lora("pub/model", self.directory.name, num_layers=1000)


class TrainingBaseArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / "data"
        self.data.mkdir()
        _training_dataset(self.data)
        self.model = self.root / "snapshot"
        self.model.mkdir()

    def plan(self, config):
        (self.model / "config.json").write_text(json.dumps(config))
        with patch("mlx_agent.convert.cached_snapshot", return_value=self.model):
            return plan_lora("pub/model", str(self.data))

    def test_recognized_type_and_alias_bind_the_declared_loader(self):
        for model_type, module in [("qwen2", "mlx_lm.models.qwen2"), ("mistral", "mlx_lm.models.llama"),
                                   ("qwen2_vl", "mlx_lm.models.qwen2_vl")]:
            with self.subTest(model_type=model_type):
                plan = self.plan({"model_type": model_type})
                self.assertEqual(plan["base_identity"]["model_type"], model_type)
                self.assertEqual(plan["base_identity"]["loader"], module)
                self.assertIn(plan["base_identity"]["registry_source"], ("installed", "snapshot"))

    def test_other_backend_and_unknown_architectures_are_rejected(self):
        for model_type in ["whisper", "workbench_unknown_architecture"]:
            with self.subTest(model_type=model_type):
                with self.assertRaises(LoraError) as caught:
                    self.plan({"model_type": model_type})
                self.assertEqual(caught.exception.code, "unsupported_training_model")

    def test_missing_or_malformed_config_is_rejected(self):
        for config in [{}, [], {"model_type": 4}]:
            with self.subTest(config=config):
                with self.assertRaises(LoraError) as caught:
                    self.plan(config)
                self.assertEqual(caught.exception.code, "model_config_unavailable")

    def test_a_drafter_does_not_become_a_training_base(self):
        with self.assertRaises(LoraError) as caught:
            self.plan({"model_type": "qwen2", "dspark_target_layer_ids": [0, 1]})
        self.assertEqual(caught.exception.code, "unsupported_training_model")


class StartLoraTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "data").mkdir()
        _training_dataset(self.root / "data")
        self.plan = plan_lora(
            "pub/model", str(self.root / "data"), out=str(self.root / "adapter")
        )
        self.spawned = []

    def _spawn(self, argv, log_path):
        self.spawned.append(argv)
        return 8888

    def _start(self, **overrides):
        kwargs = {
            "receipts_dir": str(self.root),
            "confirm": True,
            "preview_hash": self.plan["preview_hash"],
            "which": lambda executable: "/usr/local/bin/" + executable,
            "model_present": lambda repo: True,
            "spawn": self._spawn,
            "now": lambda: "2026-07-26T00:00:00+00:00",
        }
        kwargs.update(overrides)
        return start_lora(self.plan, **kwargs)

    def test_preview_without_confirm(self):
        outcome = start_lora(self.plan, receipts_dir=str(self.root))
        self.assertEqual(outcome["status"], "preview")
        self.assertEqual(self.spawned, [])

    def test_confirm_requires_preview_hash(self):
        with self.assertRaises(LoraError) as caught:
            self._start(preview_hash=None)
        self.assertEqual(caught.exception.code, "preview_hash_required")

    def test_stale_preview_hash(self):
        with self.assertRaises(LoraError) as caught:
            self._start(preview_hash="0" * 64)
        self.assertEqual(caught.exception.code, "preview_stale")

    def test_missing_executable(self):
        with self.assertRaises(LoraError) as caught:
            self._start(which=lambda executable: None)
        self.assertEqual(caught.exception.code, "runtime_not_installed")

    def test_model_gate(self):
        with self.assertRaises(LoraError) as caught:
            self._start(model_present=lambda repo: False)
        self.assertEqual(caught.exception.code, "model_not_local")

    def test_output_exists_gate(self):
        (self.root / "adapter").mkdir()
        with self.assertRaises(LoraError) as caught:
            self._start()
        self.assertEqual(caught.exception.code, "output_exists")

    def test_success_writes_receipt(self):
        outcome = self._start()
        self.assertEqual(outcome["status"], "started")
        self.assertEqual(outcome["receipt"]["kind"], "lora")
        receipts = list((self.root / ".mlx-agent-receipts" / "lora").glob("*.json"))
        self.assertEqual(len(receipts), 1)

    def test_running_job_blocks_second_start(self):
        self._start(pid_alive=lambda pid: True)
        with self.assertRaises(LoraError) as caught:
            self._start(pid_alive=lambda pid: True)
        self.assertEqual(caught.exception.code, "job_in_progress")

    def test_recycled_pid_does_not_block_new_lora_start(self):
        import os
        self._start(spawn=lambda argv, log_path: os.getpid())
        outcome = self._start(spawn=lambda argv, log_path: os.getpid())
        self.assertEqual(outcome["status"], "started")
        with self.assertRaises(LoraError) as caught:
            self._start(
                pid_alive=lambda pid: True,
                pid_command=lambda pid: "mlx_lm.lora --model pub/model --train --data data --adapter-path adapter",
            )
        self.assertEqual(caught.exception.code, "job_in_progress")

    def test_native_lora_guard_requires_the_recorded_result_path(self):
        outcome = self._start()
        receipt = dict(outcome["receipt"], runner="training_runner")
        Path(outcome["receipt_path"]).write_text(json.dumps(receipt))
        command = "python training_runner.py --result {0} --start-fd 3 -- {1}".format(
            receipt["result_path"], " ".join(receipt["argv"]),
        )
        with self.assertRaises(LoraError) as caught:
            self._start(pid_alive=lambda pid: True, pid_command=lambda pid: command)
        self.assertEqual(caught.exception.code, "job_in_progress")
        other = command.replace(receipt["result_path"], receipt["result_path"] + ".other")
        self.assertEqual(self._start(pid_alive=lambda pid: True, pid_command=lambda pid: other)["status"], "started")


class StatusLoraTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "data").mkdir()
        _training_dataset(self.root / "data")

    def _start_one(self, out):
        plan = plan_lora("pub/model", str(self.root / "data"), out=str(out))
        return start_lora(
            plan,
            receipts_dir=str(self.root),
            confirm=True,
            preview_hash=plan["preview_hash"],
            which=lambda executable: "/bin/x",
            spawn=lambda argv, log_path: 8888,
            now=lambda: "2026-07-26T00:00:00+00:00",
        )

    _COMMAND = "mlx_lm.lora --model pub/model --train --data data --adapter-path adapter"

    def test_running_job(self):
        self._start_one(self.root / "adapter")
        entries = status_lora(
            str(self.root),
            pid_alive=lambda pid: True,
            pid_command=lambda pid: self._COMMAND,
        )
        self.assertEqual(entries[0]["state"], "running")

    def test_completed_marks_done(self):
        out = self.root / "adapter"
        self._start_one(out)
        out.mkdir()
        (out / "adapter_config.json").write_text("{}")
        header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        (out / "adapters.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + b"1234")
        receipt = next((self.root / ".mlx-agent-receipts/lora").glob("*.json"))
        Path(json.loads(receipt.read_text())["result_path"]).write_text('{"exit_code":0}')
        entries = status_lora(str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(entries[0]["state"], "done")

    def test_missing_output_marks_failed(self):
        self._start_one(self.root / "adapter")
        receipt = next((self.root / ".mlx-agent-receipts/lora").glob("*.json"))
        Path(json.loads(receipt.read_text())["result_path"]).write_text('{"exit_code":1}')
        entries = status_lora(str(self.root), pid_alive=lambda pid: False)
        self.assertEqual(entries[0]["state"], "failed")

    def test_stop_refuses_a_changed_process(self):
        from mlx_agent.lora import stop_lora
        self._start_one(self.root / "adapter")
        terminated = []
        with self.assertRaises(LoraError):
            stop_lora(8888, str(self.root), pid_alive=lambda pid: True,
                      pid_command=lambda pid: "unrelated process", terminate=lambda *args: terminated.append(args))
        self.assertEqual(terminated, [])

    def test_stop_cancels_only_the_receipt_owned_process_group(self):
        from mlx_agent.lora import stop_lora
        from unittest.mock import patch
        self._start_one(self.root / "adapter")
        terminated = []
        with patch("mlx_agent.lora.os.getpgid", return_value=8888):
            result = stop_lora(8888, str(self.root), pid_alive=lambda pid: True,
                pid_command=lambda pid: self._COMMAND, terminate=lambda *args: terminated.append(args))
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(terminated[0][0], 8888)
        receipt = json.loads(Path(result["receipt"]).read_text())
        self.assertEqual(receipt["exit_status"], "cancelled")

    def test_folder_without_exit_evidence_remains_unknown(self):
        out = self.root / "adapter"
        self._start_one(out)
        out.mkdir()
        self.assertEqual(status_lora(str(self.root), pid_alive=lambda pid: False)[0]["state"], "unknown")


if __name__ == "__main__":
    unittest.main()
