"""Fixed task kinds only inspect installations that can run their requests."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mlx_agent import backends
from mlx_agent.decide import plan_decide
from mlx_agent.embed import EmbedError, plan_embed
from mlx_agent.speak import plan_speak
from mlx_agent.transcribe import plan_transcribe


class TaskBackendTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifests = backends.load_manifests()
        for name in ("mlx-embeddings", "mlx-audio"):
            self.install(self.manifests[name])

    def install(self, manifest):
        target = self.root / manifest["id"]
        (target / "bin").mkdir(parents=True)
        (target / "bin/python").touch()
        (target / backends.INSTALL_MARKER).write_text(json.dumps({
            "id": manifest["id"], "version": manifest["version"],
        }))
        return target

    def model(self, model_type):
        model = self.root / model_type
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": model_type}))
        return model

    def test_each_task_probes_only_eligible_installations(self):
        decision = self.root / "decision.json"
        decision.write_text(json.dumps({"state": "hello", "questions": {
            "greeting": {"type": "choice", "instructions": "Greeting?", "criteria": ["yes", "no"]},
        }}))
        batch = self.root / "batch.json"
        batch.write_text('{"input":["hello"]}')
        audio = self.root / "input.wav"
        audio.touch()
        for planner, args, expected in (
            (plan_decide, (self.model("laya"), decision), "mlx-embeddings"),
            (plan_embed, (self.model("bert"), batch), "mlx-embeddings"),
            (plan_transcribe, (self.model("whisper"), audio), "mlx-audio"),
            (plan_speak, (self.model("kokoro"), "Hello", self.root / "out.wav"), "mlx-audio"),
        ):
            with self.subTest(planner=planner.__name__), patch.object(
                backends, "is_installed", wraps=backends.is_installed
            ) as probe:
                plan = planner(*args, root=self.root)
                self.assertEqual(plan["backend"], expected)
                self.assertEqual([call.args[0]["id"] for call in probe.call_args_list], [expected])

    def test_embedding_runner_cannot_use_another_providers_match(self):
        model = self.model("bert")
        batch = self.root / "batch.json"
        batch.write_text('{"input":["hello"]}')
        other = dict(self.manifests["mlx-embeddings"], id="other")
        manifests = {"other": other, "mlx-embeddings": self.manifests["mlx-embeddings"]}
        registries = {"mlx-embeddings": {"registry": {"embedding": {"model_types": []}}}}
        with self.assertRaises(EmbedError) as caught:
            plan_embed(model, batch, manifests=manifests, registries=registries, root=self.root)
        self.assertEqual(caught.exception.code, "not_embedding_model")

    def test_transcription_rechecks_multiple_providers_and_live_types(self):
        model = self.model("whisper")
        audio = self.root / "input.wav"
        audio.touch()
        source = self.manifests["mlx-audio"]
        alternate = dict(source, id="alternate", package="alternate")
        manifests = {"mlx-audio": source, "alternate": alternate}
        package = self.install(alternate) / "lib/python3.12/site-packages/alternate/stt/models"
        package.mkdir(parents=True)
        (package / "different.py").write_text("class Model: pass")
        self.assertEqual(plan_transcribe(model, audio, manifests=manifests, root=self.root)["backend"], "mlx-audio")
        (package / "whisper.py").write_text("class Model: pass")
        self.assertEqual(plan_transcribe(model, audio, manifests=manifests, root=self.root)["backend"], "alternate")
