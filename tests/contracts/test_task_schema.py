import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import Draft202012Validator, FormatChecker

from mlx_agent.task_contracts import TaskError, validate_record, validate_request
from mlx_agent.task_store import TaskStore
from mlx_agent.task_cli import summary
from tests.task_fixtures import identity_evidence

ROOT = Path(__file__).resolve().parents[2]


class TaskSchemaTests(unittest.TestCase):
    def assert_parity(self, schema_name, validator, values):
        schema = json.loads((ROOT / "schemas" / schema_name).read_text())
        schema_validator = Draft202012Validator(schema, format_checker=FormatChecker())
        for value in values:
            with self.subTest(value=value):
                try:
                    validator(value)
                    accepted = True
                except TaskError:
                    accepted = False
                self.assertEqual(schema_validator.is_valid(value), accepted)

    def test_task_request_schema_matches_runtime(self):
        classification = {"schema": "task-request/1", "kind": "classification", "model_path": "/models/local", "parameters": {"state": "refund", "questions": {"route": {"type": "choice", "instructions": "Which team should handle this request?", "criteria": ["billing", "other"]}}}}
        music = dict(classification, kind="music_generation", parameters={"caption": "Quiet piano"})
        values = [classification, music, {}, [], dict(music, schema="task-request/2"), dict(music, kind="other"), dict(music, extra=1), dict(music, model_path="relative")]
        for params in ({"caption": ""}, {"caption": "x", "duration": 0}, {"caption": "x", "duration": 360}, {"caption": "x", "steps": True}, {"caption": "x", "seed": 4294967296}, {"caption": "x", "out": "/unowned"}):
            values.append(dict(music, parameters=params))
        values.append(dict(classification, parameters={"state": False, "questions": {"x": {"type": "choice", "instructions": "x"}}}))
        transcribe = {"schema": "task-request/2", "kind": "transcribe", "model_path": "/models/whisper",
                      "parameters": {"audio_path": "/audio/input.wav"}}
        speak = {"schema": "task-request/2", "kind": "speak", "model_path": "/models/tts",
                 "parameters": {"text": "Hello."}}
        values.extend((transcribe, speak, dict(transcribe, schema="task-request/1"),
                       dict(speak, parameters={"text": "Hello.", "speed": True}),
                       dict(transcribe, parameters={"audio_path": "relative.wav"})))
        values.append(dict(speak, parameters={"text": " " + ("x" * 2000), "voice": "invalid voice",
                                              "speed": 3.0, "lang_code": "not_a_language_tag?"}))
        video_generation = {"schema": "task-request/2", "kind": "video_generation", "model_path": "/models/video",
                            "parameters": {"prompt": "A slow camera pan."}}
        video_understanding = {"schema": "task-request/2", "kind": "video_understanding", "model_path": "/models/vision",
                               "parameters": {"video_path": "/clips/source.mp4", "prompt": "What changes?"}}
        values.extend((video_generation, video_understanding,
                       dict(video_generation, parameters={"prompt": "x", "frames": True}),
                       dict(video_understanding, parameters={"video_path": "relative.mp4", "prompt": "x"})))
        image_generation = {"schema": "task-request/2", "kind": "image_generation", "model_path": "/models/image",
                            "parameters": {"prompt": "A quiet forest"}}
        image_understanding = {"schema": "task-request/2", "kind": "image_understanding", "model_path": "/models/vision",
                               "parameters": {"image_path": "/images/source.jpeg", "prompt": "Describe the scene.",
                                              "temperature": 0.25, "max_tokens": 80}}
        values.extend((image_generation, image_understanding,
                       dict(image_generation, parameters={"prompt": "x", "width": True}),
                       dict(image_understanding, parameters={"image_path": "/images/a.gif", "prompt": "x", "fps": 1.0})))
        self.assert_parity("task-request.schema.json", validate_request, values)

    def test_source_separation_request_schema_matches_runtime_for_time_anchors(self):
        schema = json.loads((ROOT / "schemas" / "task-request.schema.json").read_text())
        validator = Draft202012Validator(schema)
        audio = {"audio_path": "/audio/input.wav"}
        prompt = dict(audio, prompt="drums")
        spans = [["+", 0, 0.5], ["-", 0.5, 10]]
        max_spans = [["+", i / 8, (i + 1) / 8] for i in range(64)]
        request = {"schema": "task-request/2", "kind": "source_separation", "model_path": "/models/local"}

        valid = {
            "vocal separation": audio,
            "text-only separation": prompt,
            "timed separation": dict(prompt, anchors=spans),
            "timed remainder": dict(prompt, part="rest", anchors=max_spans),
        }
        for case, parameters in valid.items():
            with self.subTest(case=case):
                candidate = dict(request, parameters=parameters)
                validator.validate(candidate)
                self.assertEqual(validate_request(candidate), candidate)

        invalid = {
            "missing prompt": dict(audio, anchors=spans),
            "blank prompt": dict(prompt, prompt=" \t", anchors=spans),
            "null anchors": dict(prompt, anchors=None),
            "empty anchors": dict(prompt, anchors=[]),
            "too many spans": dict(prompt, anchors=max_spans + [["-", 8, 9]]),
            "anchor object": dict(prompt, anchors=[{"sign": "+", "start": 0, "end": 1}]),
            "short span": dict(prompt, anchors=[["+", 0]]),
            "long span": dict(prompt, anchors=[["+", 0, 1, 2]]),
            "unknown sign": dict(prompt, anchors=[["?", 0, 1]]),
            "boolean endpoint": dict(prompt, anchors=[["+", False, 1]]),
            "string endpoint": dict(prompt, anchors=[["+", 0, "1"]]),
            "start before zero": dict(prompt, anchors=[["+", -0.5, 1]]),
            "end after ten": dict(prompt, anchors=[["-", 0, 10.5]]),
            "duplicate span": dict(prompt, anchors=[spans[0], spans[0]]),
        }
        for case, parameters in invalid.items():
            with self.subTest(case=case):
                candidate = dict(request, parameters=parameters)
                self.assertFalse(validator.is_valid(candidate))
                with self.assertRaises(TaskError):
                    validate_request(candidate)

        legacy = dict(request, schema="task-request/1", parameters=dict(prompt, anchors=spans))
        self.assertFalse(validator.is_valid(legacy))
        with self.assertRaises(TaskError):
            validate_request(legacy)

    def test_task_run_schema_matches_runtime(self):
        with TemporaryDirectory() as directory:
            store = TaskStore(Path(directory).resolve() / "tasks")
            request = {"schema": "task-request/1", "kind": "music_generation", "model_path": "/models/local", "parameters": {"caption": "Quiet piano"}}
            value = store.create(request, identity_evidence(request["model_path"]))
            store.transition(value["id"], ("starting",), {"supervisor": {"pid": 42, "identity": "supervisor"}})
            value = store.transition(value["id"], ("starting",), {
                "state": "running", "execution": {"pid": 43, "identity": "worker"}})
            values = [value, {}, dict(value, schema="task-run/2"), dict(value, id="bad"), dict(value, cancel_requested=1), dict(value, state="unknown"), dict(value, created_at="yesterday"), dict(value, state="succeeded"), dict(value, identity=[])]
            audio = Path(directory).resolve() / "source.wav"
            audio.write_bytes(b"source audio")
            staged = store.stage_input(audio)
            media_request = {"schema": "task-request/2", "kind": "transcribe", "model_path": "/models/whisper",
                             "parameters": {"audio_path": str(audio)}}
            media_record = store.create(media_request, identity_evidence(media_request["model_path"]),
                                        input_artifact=staged["reference"], staged_input=staged)
            speak_request = {"schema": "task-request/2", "kind": "speak", "model_path": "/models/tts",
                             "parameters": {"text": "Hello."}}
            speak_record = store.create(speak_request, identity_evidence(speak_request["model_path"]))
            values.extend((media_record, speak_record, dict(media_record, input_artifact=None),
                           dict(speak_record, input_artifact=media_record["input_artifact"])))
            image = Path(directory).resolve() / "source.png"
            image.write_bytes(b"source image")
            staged_image = store.stage_input(image, media_kind="image")
            image_request = {"schema": "task-request/2", "kind": "image_understanding", "model_path": "/models/vision",
                             "parameters": {"image_path": str(image), "prompt": "Describe."}}
            image_record = store.create(image_request, identity_evidence(image_request["model_path"]),
                                        input_artifact=staged_image["reference"], staged_input=staged_image)
            image_generation_request = {"schema": "task-request/2", "kind": "image_generation", "model_path": "/models/image",
                                        "parameters": {"prompt": "A quiet forest"}}
            image_generation_record = store.create(image_generation_request,
                                                   identity_evidence(image_generation_request["model_path"]))
            values.extend((image_record, image_generation_record,
                           dict(image_record, input_artifact=None),
                           dict(image_generation_record, input_artifact=image_record["input_artifact"])))
            video = Path(directory).resolve() / "source.mov"
            video.write_bytes(b"source video")
            staged_video = store.stage_input(video, media_kind="video")
            video_request = {"schema": "task-request/2", "kind": "video_understanding", "model_path": "/models/vision",
                             "parameters": {"video_path": str(video), "prompt": "What changes?"}}
            video_record = store.create(video_request, identity_evidence(video_request["model_path"]),
                                        input_artifact=staged_video["reference"], staged_input=staged_video)
            video_generation_request = {"schema": "task-request/2", "kind": "video_generation", "model_path": "/models/video",
                                        "parameters": {"prompt": "A slow camera pan."}}
            video_generation_record = store.create(video_generation_request,
                                                   identity_evidence(video_generation_request["model_path"]))
            values.extend((video_record, video_generation_record, dict(video_record, input_artifact=None),
                           dict(video_generation_record, input_artifact=video_record["input_artifact"])))
            malformed = []
            for key, replacement in (("pid", True), ("pid", 0), ("identity", " ")):
                candidate = copy.deepcopy(value)
                candidate["supervisor"][key] = replacement
                malformed.append(candidate)
            for key, replacement in (("path", "relative"), ("sha256", "bad"), ("bytes", -1), ("bytes", True)):
                candidate = copy.deepcopy(value)
                candidate["request"][key] = replacement
                malformed.append(candidate)
            for key, replacement in (("model_fingerprint", "bad"), ("backend_manifest_hash", "bad"),
                                     ("requested_executable", "relative"), ("executable_identity", [1, 2, True, 4])):
                candidate = copy.deepcopy(value)
                candidate["identity"][key] = replacement
                malformed.append(candidate)
            values.extend(malformed)
            result = store.write_result(value["id"], {"sample": "done"})
            completed = store.transition(value["id"], ("running",), {"state": "succeeded", "result": result})
            values.append(completed)
            values.append(dict(completed, result=None))
            values.append(dict(completed, state="failed", error=None))
            failed = copy.deepcopy(completed)
            failed.update(state="failed", result=None, error={"code": "failure", "message": "Failure.", "remediation": "Retry."})
            for key, replacement in (("code", " "), ("message", ""), ("remediation", 1)):
                candidate = copy.deepcopy(failed)
                candidate["error"][key] = replacement
                values.append(candidate)
            self.assert_parity("task-run.schema.json", validate_record, values)
            inconsistent_hash = copy.deepcopy(value)
            inconsistent_hash["identity"]["backend_manifest_hash"] = "0" * 64
            with self.assertRaises(TaskError):
                validate_record(inconsistent_hash)
            mismatched_model = copy.deepcopy(value)
            mismatched_model["identity"]["requested_model_path"] = "/another/model"
            with self.assertRaises(TaskError):
                validate_record(mismatched_model)

    def test_task_run_schema_documents_public_summary_without_private_evidence(self):
        with TemporaryDirectory() as directory:
            store = TaskStore(Path(directory).resolve() / "tasks")
            request = {"schema": "task-request/1", "kind": "classification", "model_path": "/models/local", "parameters": {"state": "refund", "questions": {"route": {"type": "choice", "instructions": "Route this request.", "criteria": ["billing", "other"]}}}}
            stored = store.create(request, identity_evidence(request["model_path"]))
            public = summary(stored)
            schema = json.loads((ROOT / "schemas" / "task-run.schema.json").read_text())
            self.assertTrue(Draft202012Validator(schema, format_checker=FormatChecker()).is_valid(stored))
            self.assertTrue(Draft202012Validator(schema, format_checker=FormatChecker()).is_valid(public))
            self.assertNotIn("backend_manifest", public["identity"])
            self.assertEqual(public["supervisor"], None)
            with self.assertRaises(TaskError):
                validate_record(public)

    def test_public_summaries_validate_for_running_succeeded_and_failed_records(self):
        with TemporaryDirectory() as directory:
            store = TaskStore(Path(directory).resolve() / "tasks")
            request = {"schema": "task-request/1", "kind": "classification", "model_path": "/models/local", "parameters": {"state": "refund", "questions": {"route": {"type": "choice", "instructions": "Route this request.", "criteria": ["billing", "other"]}}}}
            running = store.create(request, identity_evidence(request["model_path"]))
            store.transition(running["id"], ("starting",), {"supervisor": {"pid": 42, "identity": "supervisor"}})
            running = store.transition(running["id"], ("starting",), {
                "state": "running", "execution": {"pid": 43, "identity": "worker"}})
            successful = store.write_result(running["id"], {"answers": {"route": "billing"}})
            successful = store.transition(running["id"], ("running",), {"state": "succeeded", "result": successful})
            failed = store.create(request, identity_evidence(request["model_path"]))
            failed = store.transition(failed["id"], ("starting",), {
                "state": "failed", "error": {"code": "failed", "message": "Failed.", "remediation": "Retry."}})
            schema = json.loads((ROOT / "schemas" / "task-run.schema.json").read_text())
            validator = Draft202012Validator(schema, format_checker=FormatChecker())
            for record in (running, successful, failed):
                with self.subTest(state=record["state"]):
                    self.assertTrue(validator.is_valid(record))
                    self.assertTrue(validator.is_valid(summary(record)))
