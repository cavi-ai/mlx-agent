import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from mlx_agent.cli import main


class LoraCliTests(unittest.TestCase):
    def test_inspection_returns_blockers_as_data_without_training_confirmation(self):
        with TemporaryDirectory() as directory:
            self._dataset(directory)
            code, output = self._run(["lora", "inspect", "--data", directory, "--hf-cache", directory, "--json"])
            self.assertEqual(code, 0)
            report = json.loads(output)["data"]
            self.assertFalse(report["ready"])
            self.assertEqual(len(report["checks"]), 4)
            self.assertNotIn("preview_hash", report)
            self.assertFalse((Path(directory) / ".mlx-agent-receipts").exists())

    def _run(self, argv):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(argv)
        return code, buffer.getvalue()

    def _dataset(self, root):
        for name in ("train.jsonl", "valid.jsonl"):
            (Path(root) / name).write_text('{"text": "hello"}\n' * 4)

    def test_start_preview_requires_confirmation(self):
        with TemporaryDirectory() as directory:
            self._dataset(directory)
            code, output = self._run([
                "lora", "start", "--repo", "pub/model", "--data", directory,
            ])
            self.assertEqual(code, 2)
            self.assertIn("preview_hash", output)
            self.assertIn("Confirmation required", output)

    def test_start_preview_json(self):
        with TemporaryDirectory() as directory:
            self._dataset(directory)
            code, output = self._run([
                "lora", "start", "--repo", "pub/model", "--data", directory, "--json",
            ])
            self.assertEqual(code, 2)
            payload = json.loads(output)
            self.assertTrue(payload["data"]["requires_confirmation"])
            self.assertEqual(payload["data"]["plan"]["dataset"]["train_lines"], 4)

    def test_classifier_completion_preview_can_mask_the_prompt(self):
        with TemporaryDirectory() as directory:
            for name, text in (("train.jsonl", "An invoice arrived"), ("valid.jsonl", "Pay this bill")):
                row = {"prompt": "Classify as billing or support. " + text, "completion": "billing"}
                (Path(directory) / name).write_text(json.dumps(row) + "\n")
            options = ["--repo", "pub/model", "--data", directory, "--batch-size", "1", "--json"]
            inspect_code, inspection = self._run(["lora", "inspect", *options, "--mask-prompt"])
            self.assertEqual(inspect_code, 0)
            splits = {check["id"]: check for check in json.loads(inspection)["data"]["checks"]}
            self.assertEqual(splits["train"]["format"], "completion")
            self.assertEqual(splits["valid"]["status"], "ready")

            code, output = self._run(["lora", "start", *options, "--mask-prompt"])
            self.assertEqual(code, 2)
            plan = json.loads(output)["data"]["plan"]
            self.assertIn("--mask-prompt", plan["argv"])
            _, unmasked = self._run(["lora", "start", *options])
            self.assertNotEqual(plan["preview_hash"], json.loads(unmasked)["data"]["plan"]["preview_hash"])

    def test_missing_validation_cannot_preview_or_start(self):
        with TemporaryDirectory() as directory:
            self._dataset(directory)
            (Path(directory) / "valid.jsonl").unlink()
            for extra in ([], ["--confirm", "--preview-hash", "stale"]):
                code, output = self._run(["lora", "start", "--repo", "pub/model", "--data", directory,
                    "--receipts-dir", directory, "--json", *extra])
                self.assertEqual(code, 2)
                self.assertEqual(json.loads(output)["error"]["code"], "validation_required")
                self.assertFalse((Path(directory) / ".mlx-agent-receipts").exists())

    def test_invalid_dataset_fails_before_preview(self):
        with TemporaryDirectory() as directory:
            code, output = self._run([
                "lora", "start", "--repo", "pub/model", "--data", directory, "--json",
            ])
            self.assertEqual(code, 2)
            payload = json.loads(output)
            self.assertEqual(payload["error"]["code"], "dataset_invalid")

    def test_confirm_without_hash_is_rejected(self):
        with TemporaryDirectory() as directory:
            self._dataset(directory)
            code, output = self._run([
                "lora", "start", "--repo", "pub/model", "--data", directory,
                "--out", str(Path(directory) / "adapter"),
                "--confirm", "--receipts-dir", directory, "--json",
            ])
            self.assertEqual(code, 2)
            payload = json.loads(output)
            self.assertEqual(payload["error"]["code"], "preview_hash_required")

    def test_status_empty(self):
        with TemporaryDirectory() as directory:
            code, output = self._run([
                "lora", "status", "--receipts-dir", directory, "--json",
            ])
            self.assertEqual(code, 0)
            payload = json.loads(output)
            self.assertEqual(payload["data"]["jobs"], [])

    def test_custom_cache_uses_its_base_identity_and_architecture(self):
        with TemporaryDirectory() as directory:
            self._dataset(directory)
            cache = Path(directory) / "cache"
            entry = cache / "models--pub--model"
            (entry / "refs").mkdir(parents=True)
            (entry / "refs/main").write_text("revision")
            model = entry / "snapshots/revision"
            model.mkdir(parents=True)
            config = model / "config.json"
            for model_type in ["whisper", "qwen2"]:
                config.write_text(json.dumps({"model_type": model_type}))
                code, output = self._run(["lora", "start", "--repo", "pub/model", "--data", directory,
                    "--hf-cache", str(cache), "--receipts-dir", directory, "--json"])
                self.assertEqual(code, 2)
                result = json.loads(output)
                if model_type == "whisper":
                    self.assertEqual(result["error"]["code"], "unsupported_training_model")
                else:
                    self.assertEqual(result["data"]["plan"]["base_identity"]["path"], str(model))
            self.assertFalse((Path(directory) / ".mlx-agent-receipts").exists())


if __name__ == "__main__":
    unittest.main()
