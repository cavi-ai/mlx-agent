"""Durable task kinds: each entry owns its parameters, plan, run, media input and output artifact."""

from __future__ import annotations

import math
import os
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

from .backends import backend_environment
from .decide import plan_decide, run_decide, validate_request as validate_decision
from .embed import plan_embed, run_embed, validate_parameters as validate_embedding
from .describe import plan_describe, run_describe
from .generate import plan_generate, run_generate
from .inference_runner import InferenceError
from .music import plan_music, run_music, validate_parameters as validate_music
from .mesh import MeshError, plan_mesh, run_mesh, validate_bbox, validate_glb
from .segment import plan_segment, run_segment
from .separate import plan_separate, run_separate, validate_anchors
from .speak import _safe_ref_audio, plan_speak, run_speak
from .task_contracts import (MEDIA_REQUEST_SCHEMA, MEDIA_RUN_SCHEMA, REQUEST_SCHEMA, RUN_SCHEMA, TaskError,
                             absolute_path, encoded, finite_number)
from .transcribe import plan_transcribe, run_transcribe
from .video import plan_video, run_video


@dataclass(frozen=True)
class TaskKind:
    """One task kind. `plan` takes (model_path, parameters, output, media, directory)."""

    name: str
    result_schema: str
    legacy: bool
    validate: Callable[[dict], dict]
    planner: Callable[..., dict]
    runner: Callable[[dict], dict]
    input_field: Optional[str] = None
    input_media: Optional[str] = None
    output: Optional[str] = None
    output_check: Optional[Callable[[Path, dict], None]] = None

    @property
    def request_schema(self):
        return REQUEST_SCHEMA if self.legacy else MEDIA_REQUEST_SCHEMA

    @property
    def run_schema(self):
        return RUN_SCHEMA if self.legacy else MEDIA_RUN_SCHEMA

    def plan(self, request, directory, input_path=None):
        """Plan one run; output lands in `directory`, media comes from `input_path` or the request."""
        parameters = dict(request["parameters"])
        if isinstance(input_path, dict):
            parameters.update(input_path)
            input_path = None
        media = input_path or (parameters[self.input_field] if self.input_field else None)
        output = str(Path(directory) / self.output) if self.output else None
        return self.planner(request["model_path"], parameters, output, media, Path(directory))

    def run(self, plan, runner=None):
        return self.runner(plan, **({"runner": runner} if runner is not None else {}))

    def check_output(self, path, plan):
        """Fail closed unless the run left a usable output artifact at `path`."""
        if self.output_check is not None:
            self.output_check(path, plan)

    def capability(self):
        entry = {"kind": self.name, "result_schema": self.result_schema}
        if not self.legacy:
            entry.update(request_schema=MEDIA_REQUEST_SCHEMA, run_schema=self.run_schema)
        if self.name in ("video_generation", "mesh_generation"):
            entry["conditioned_run_schema"] = "task-run/3"
        entry.update(cancellation=True, requires_local_model=True, model_verification=True)
        return entry


def write_json(path, value):
    """Write one private JSON file that must not already exist."""
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fsync(stream.fileno())


def _options(parameters, keys):
    return {key: parameters[key] for key in keys if key in parameters}


def _invalid(message):
    return TaskError("invalid_request", message)


def _require_keys(parameters, required, optional, message):
    if set(parameters) - set(required) - set(optional) or not set(required) <= set(parameters):
        raise _invalid(message)


def _require_string(parameters, *keys):
    for key in keys:
        if key in parameters and not isinstance(parameters[key], str):
            raise _invalid(key + " must be a string.")


def _require_integer(parameters, *keys):
    for key in keys:
        if key in parameters and type(parameters[key]) is not int:
            raise _invalid(key + " must be an integer.")


def _require_finite(parameters, *keys):
    for key in keys:
        if key in parameters and not finite_number(parameters[key]):
            raise _invalid(key + " must be a finite number.")


def _require_absolute(parameters, key):
    if not absolute_path(parameters[key]):
        raise _invalid(key + " must be an absolute local path.")


def _validate_classification(parameters):
    if set(parameters) != {"state", "questions"}:
        raise _invalid("Classification parameters need state and questions.")
    validate_decision(parameters)
    return parameters


def _validate_music(parameters):
    allowed = {"caption", "lyrics", "duration", "steps", "seed", "bpm", "time_signature", "reference", "key",
               "keep_caption", "guidance", "shift", "planner_mode", "planner_temp", "language", "lora",
               "task", "source", "cover_strength", "repaint_start", "repaint_end", "tracks"}
    if "caption" not in parameters or set(parameters) - allowed or any(value is None for value in parameters.values()):
        raise _invalid("Music parameters need a caption and supported generation settings.")
    return validate_music(
        parameters["caption"], parameters.get("lyrics", "[instrumental]"),
        parameters.get("duration", 15.0), parameters.get("steps", 30), parameters.get("seed", 42),
        parameters.get("bpm"), parameters.get("time_signature"), parameters.get("reference"),
        parameters.get("key"), parameters.get("keep_caption", False),
        task=parameters.get("task", "text2music"), source=parameters.get("source"),
        cover_strength=parameters.get("cover_strength"), repaint_start=parameters.get("repaint_start"),
        repaint_end=parameters.get("repaint_end"), tracks=parameters.get("tracks"),
        guidance=parameters.get("guidance"), shift=parameters.get("shift"),
        planner_mode=parameters.get("planner_mode"), planner_temp=parameters.get("planner_temp"),
        language=parameters.get("language"), lora=parameters.get("lora"),
    )


def _validate_transcribe(parameters):
    _require_keys(parameters, ("audio_path",), ("language", "words", "prompt", "temperature", "delay_ms", "frame_len"),
                  "Transcription parameters need audio_path and optional language, words, prompt, temperature, delay_ms and frame_len.")
    _require_absolute(parameters, "audio_path")
    _require_string(parameters, "language", "prompt")
    if "prompt" in parameters and (not parameters["prompt"].strip() or len(parameters["prompt"]) > 2000
                                   or any(ord(c) < 32 and c not in "\n\t" for c in parameters["prompt"])):
        raise _invalid("prompt must be 1..2000 non-blank characters.")
    if "words" in parameters and not isinstance(parameters["words"], bool):
        raise _invalid("words must be true or false.")
    _require_finite(parameters, "temperature", "frame_len")
    if "temperature" in parameters and not 0.0 <= parameters["temperature"] <= 2.0:
        raise _invalid("temperature must be 0..2.")
    _require_integer(parameters, "delay_ms")
    if "delay_ms" in parameters and not 0 <= parameters["delay_ms"] <= 10000:
        raise _invalid("delay_ms must be 0..10000.")
    if "frame_len" in parameters and not 0.01 <= parameters["frame_len"] <= 60.0:
        raise _invalid("frame_len must be 0.01..60.0.")
    return parameters


def _validate_separation(parameters):
    _require_keys(parameters, ("audio_path",), ("part", "prompt", "anchors"),
                  "Separation parameters need audio_path and optional part, prompt and anchors.")
    _require_absolute(parameters, "audio_path")
    _require_string(parameters, "prompt")
    if "anchors" in parameters:
        if not parameters.get("prompt", "").strip():
            raise _invalid("Time anchors require a sound prompt.")
        try:
            validate_anchors(parameters["anchors"])
        except ValueError as error:
            raise _invalid(str(error)) from error
    if parameters.get("part", "stem") not in ("stem", "rest"):
        raise _invalid("part must be stem or rest.")
    return parameters


def _validate_speak(parameters):
    _require_keys(parameters, ("text",),
                  ("voice", "speed", "lang_code", "ref_audio", "ref_text", "instruct", "temperature", "top_p", "seed"),
                  "Speech parameters need text and supported synthesis settings.")
    _require_string(parameters, "text", "voice", "lang_code", "ref_text", "instruct")
    if "speed" in parameters and (isinstance(parameters["speed"], bool) or not isinstance(parameters["speed"], (int, float))
                                   or not math.isfinite(parameters["speed"])):
        raise _invalid("speed must be a finite number.")
    if "ref_audio" in parameters:
        _safe_ref_audio(parameters["ref_audio"])
    if "ref_text" in parameters:
        if "ref_audio" not in parameters:
            raise _invalid("ref_text requires ref_audio.")
        ref_text = parameters["ref_text"]
        if not ref_text.strip() or len(ref_text) > 2000 or any(ord(c) < 32 and c not in "\n\t" for c in ref_text):
            raise _invalid("ref_text must be 1..2000 non-blank characters.")
    if "instruct" in parameters:
        instruct = parameters["instruct"]
        if not instruct.strip() or len(instruct) > 1000 or any(ord(c) < 32 and c not in "\n\t" for c in instruct):
            raise _invalid("instruct must be 1..1000 non-blank characters.")
    _require_finite(parameters, "temperature", "top_p")
    if "temperature" in parameters and not 0.0 <= parameters["temperature"] <= 2.0:
        raise _invalid("temperature must be 0..2.")
    if "top_p" in parameters and not 0.0 < parameters["top_p"] <= 1.0:
        raise _invalid("top_p must be greater than 0 and at most 1.")
    _require_integer(parameters, "seed")
    if "seed" in parameters and not 0 <= parameters["seed"] <= 2**32 - 1:
        raise _invalid("seed must be a 32-bit unsigned integer.")
    return parameters


def _validate_image_generation(parameters):
    _require_keys(parameters, ("prompt",), ("width", "height", "steps", "seed"),
                  "Image-generation parameters need prompt and optional size, steps and seed.")
    _require_string(parameters, "prompt")
    _require_integer(parameters, "width", "height", "steps", "seed")
    return parameters


def _validate_segmentation(parameters):
    _require_keys(parameters, ('image_path', 'box', 'mask_threshold'), ('points', 'labels'),
                  'Segmentation requires image_path, box and mask_threshold.')
    _require_absolute(parameters, 'image_path')
    box = parameters['box']
    if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
        raise _invalid('box must contain four integer pixel coordinates.')
    if box[0] < 0 or box[1] < 0 or box[0] >= box[2] or box[1] >= box[3]:
        raise _invalid('box must be a nonempty positive pixel rectangle.')
    points, labels = parameters.get('points', []), parameters.get('labels', [])
    if (not isinstance(points, list) or not isinstance(labels, list) or len(points) != len(labels)
            or any(not isinstance(p, list) or len(p) != 2 or any(type(n) is not int or n < 0 for n in p) for p in points)
            or any(type(label) is not int or label not in (0, 1) for label in labels)):
        raise _invalid('points and binary labels must be paired.')
    _require_finite(parameters, 'mask_threshold')
    return parameters


def _validate_image_understanding(parameters):
    _require_keys(parameters, ("image_path", "prompt"), ("max_tokens", "temperature", "max_pixels"),
                  "Image-understanding parameters need image_path, prompt and supported options.")
    _require_absolute(parameters, "image_path")
    _require_string(parameters, "prompt")
    _require_integer(parameters, "max_tokens", "max_pixels")
    _require_finite(parameters, "temperature")
    return parameters


def _validate_video_generation(parameters):
    _require_keys(parameters, ("prompt",), ("width", "height", "frames", "steps", "seed", "fps", "denoiser_cache", "cache_memory_mib",
                                            "image", "audio", "audio_start"),
                  "Video-generation parameters need prompt and supported options.")
    _require_string(parameters, "prompt")
    for key in ("image", "audio"):
        if key in parameters:
            _require_absolute(parameters, key)
    _require_finite(parameters, "audio_start")
    _require_integer(parameters, "width", "height", "frames", "steps", "seed", "cache_memory_mib")
    if "cache_memory_mib" in parameters and not 8 <= parameters["cache_memory_mib"] <= 4096:
        raise TaskError("invalid_parameters", "cache_memory_mib must be 8..4096.")
    if "denoiser_cache" in parameters:
        _require_string(parameters, "denoiser_cache")
        if parameters["denoiser_cache"] not in ("off", "adaptive"):
            raise TaskError("invalid_parameters", "denoiser_cache must be off or adaptive.")
    _require_finite(parameters, "fps")
    return parameters


def _validate_video_understanding(parameters):
    _require_keys(parameters, ("video_path", "prompt"), ("fps", "temperature", "max_tokens", "max_pixels"),
                  "Video-understanding parameters need video_path, prompt and supported options.")
    _require_absolute(parameters, "video_path")
    _require_string(parameters, "prompt")
    _require_integer(parameters, "max_tokens", "max_pixels")
    _require_finite(parameters, "fps", "temperature")
    return parameters


def _validate_mesh(parameters):
    _require_keys(parameters, ("image_path",),
                  ("steps", "seed", "resolution", "guidance", "max_faces", "denoiser_cache", "cache_memory_mib",
                   "views", "guide", "bbox", "ss_steps", "slat_steps", "tex_steps",
                   "ss_guidance", "slat_guidance", "tex_guidance", "no_texture", "decimate_aggression"),
                  "Mesh-generation parameters need image_path and supported generation settings.")
    _require_absolute(parameters, "image_path")
    _require_integer(parameters, "steps", "seed", "resolution", "max_faces", "cache_memory_mib",
                     "ss_steps", "slat_steps", "tex_steps", "decimate_aggression")
    if 'cache_memory_mib' in parameters and not 8 <= parameters['cache_memory_mib'] <= 4096:
        raise TaskError('invalid_parameters', 'cache_memory_mib must be 8..4096.')
    if 'denoiser_cache' in parameters:
        _require_string(parameters, 'denoiser_cache')
        if parameters['denoiser_cache'] not in ('off','adaptive'):
            raise TaskError('invalid_parameters', 'denoiser_cache must be off or adaptive.')
    for key in ("ss_steps", "slat_steps", "tex_steps"):
        if key in parameters and not 1 <= parameters[key] <= 100:
            raise _invalid(key + " must be an integer 1..100.")
    _require_finite(parameters, "guidance", "ss_guidance", "slat_guidance", "tex_guidance")
    for key in ("ss_guidance", "slat_guidance", "tex_guidance"):
        if key in parameters and not 1.0 <= parameters[key] <= 20.0:
            raise _invalid(key + " must be finite and between 1 and 20.")
    if "no_texture" in parameters and type(parameters["no_texture"]) is not bool:
        raise _invalid("no_texture must be true or false.")
    if "decimate_aggression" in parameters and not 1 <= parameters["decimate_aggression"] <= 10:
        raise _invalid("decimate_aggression must be an integer 1..10.")
    if "guide" in parameters:
        _require_absolute(parameters, "guide")
    if "bbox" in parameters:
        if not isinstance(parameters["bbox"], list):
            raise _invalid("bbox must be a list of three sizes.")
        try:
            validate_bbox(parameters["bbox"], parameters.get("guide"))
        except ValueError as error:
            raise _invalid(str(error)) from error
    if "views" in parameters and (not isinstance(parameters["views"], list)
                                  or any(not absolute_path(path) for path in parameters["views"])):
        raise _invalid("views must be an ordered list of absolute local paths.")
    if 1 + len(parameters.get("views", [])) + ("guide" in parameters) > 16:
        raise _invalid("Conditioning inputs are limited to 16 files per job.")
    return parameters


def _plan_embedding(model, parameters, output, media, directory):
    path = directory / "embedding.json"
    write_json(path, parameters)
    return plan_embed(model, str(path))


def _plan_classification(model, parameters, output, media, directory):
    path = directory / "decision.json"
    write_json(path, parameters)
    return plan_decide(model, str(path))


def _plan_music(model, parameters, output, media, directory):
    return plan_music(
        model, parameters["caption"], parameters["lyrics"], output,
        duration=parameters["duration"], steps=parameters["steps"], seed=parameters["seed"],
        bpm=parameters.get("bpm"), time_signature=parameters.get("time_signature"),
        reference=parameters.get("reference"), key=parameters.get("key"),
        keep_caption=parameters.get("keep_caption", False),
        task=parameters.get("task", "text2music"), source=parameters.get("source"),
        cover_strength=parameters.get("cover_strength"), repaint_start=parameters.get("repaint_start"),
        repaint_end=parameters.get("repaint_end"), tracks=parameters.get("tracks"),
        guidance=parameters.get("guidance"), shift=parameters.get("shift"),
        planner_mode=parameters.get("planner_mode"), planner_temp=parameters.get("planner_temp"),
        language=parameters.get("language"), lora=parameters.get("lora"),
    )


def _plan_transcribe(model, parameters, output, media, directory):
    return plan_transcribe(model, media, **_options(parameters, ("language", "words", "prompt", "temperature", "delay_ms", "frame_len")))


def _plan_separation(model, parameters, output, media, directory):
    part = parameters.get("part", "stem")
    options = _options(parameters, ("prompt", "anchors"))
    if part == "stem":
        plan = plan_separate(model, media, output, **options)
    else:
        # Skip writing stem.wav to disk when only the remainder is requested.
        plan = plan_separate(model, media, str(Path(directory) / "stem.wav"), rest=output, **options)
        plan["argv"] = [*plan["argv"], "--skip-stem"]
    return {**plan, "part": part}


def _run_separation(plan, **options):
    if plan["part"] == "rest":
        try:
            result = run_separate(plan, **options)
        finally:
            Path(plan["out"]).unlink(missing_ok=True)
        return {**result, "part": "rest", "path": plan["rest"], "rest": None}
    return {**run_separate(plan, **options), "part": plan["part"]}


def _plan_speak(model, parameters, output, media, directory):
    return plan_speak(
        model, parameters["text"], output,
        **_options(parameters, ("voice", "speed", "lang_code", "ref_audio", "ref_text",
                                "instruct", "temperature", "top_p", "seed")),
    )


def _plan_image_generation(model, parameters, output, media, directory):
    return plan_generate(model, parameters["prompt"], output, **_options(parameters, ("width", "height", "steps", "seed")))


def _plan_image_understanding(model, parameters, output, media, directory):
    return plan_describe(model, parameters["prompt"], image=media,
                         **_options(parameters, ("max_tokens", "temperature", "max_pixels")))


def _plan_video_generation(model, parameters, output, media, directory):
    return plan_video(model, parameters["prompt"], output,
                      **_options(parameters, ("width", "height", "frames", "fps", "steps", "seed", "denoiser_cache", "cache_memory_mib",
                                              "image", "audio", "audio_start")))


def _plan_video_understanding(model, parameters, output, media, directory):
    return plan_describe(model, parameters["prompt"], video=media,
                         **_options(parameters, ("fps", "max_tokens", "temperature", "max_pixels")))


def _plan_mesh(model, parameters, output, media, directory):
    return plan_mesh(
        model, media, output,
        **_options(parameters, (
            "steps", "seed", "resolution", "guidance", "max_faces", "denoiser_cache", "cache_memory_mib",
            "views", "guide", "bbox", "ss_steps", "slat_steps", "tex_steps",
            "ss_guidance", "slat_guidance", "tex_guidance", "no_texture", "decimate_aggression",
        )),
    )


def _check_mesh_output(path, plan):
    try:
        validate_glb(path)
    except MeshError as error:
        raise TaskError("invalid_mesh_output", str(error), error.remediation) from error


def _wav_check(activity):
    def check(path, plan):
        try:
            with wave.open(str(path), "rb") as audio:
                frames = audio.getnframes()
                channels = audio.getnchannels()
                sample_width = audio.getsampwidth()
                if frames <= 0 or channels <= 0 or sample_width <= 0 or audio.getframerate() <= 0:
                    raise TaskError("invalid_audio_output", "{0} did not produce usable WAV audio.".format(activity))
                frame_bytes = channels * sample_width
                chunk_frames = max(1, 65536 // frame_bytes)
                received = 0
                remaining = frames
                while remaining:
                    count = min(remaining, chunk_frames)
                    received += len(audio.readframes(count))
                    remaining -= count
                if received != frames * frame_bytes:
                    raise TaskError("invalid_audio_output", "{0} produced a truncated WAV payload.".format(activity))
        except (OSError, EOFError, wave.Error) as error:
            raise TaskError("invalid_audio_output", "{0} did not produce a readable WAV file.".format(activity)) from error
    return check


def _backend_validator(script, code, unchecked, undecodable, remediation):
    def check(path, plan, runner=subprocess.run):
        validator = Path(__file__).with_name(script)
        try:
            completed = runner([plan["argv"][0], str(validator), str(path)], stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                               env=backend_environment(), check=False)
        except (OSError, subprocess.SubprocessError) as error:
            raise TaskError(code, unchecked, "Check the installed {0} and retry the task.".format(remediation)) from error
        if completed.returncode != 0:
            raise TaskError(code, undecodable, "Check the {0} output and retry the task.".format(remediation))
    return check


check_png = _backend_validator("task_png_validator.py", "invalid_image_output",
                               "Image generation could not validate its PNG output.",
                               "Image generation did not produce a fully decodable PNG.", "image backend")
check_mp4 = _backend_validator("task_mp4_validator.py", "invalid_video_output",
                               "Video generation could not validate its MP4 output.",
                               "Video generation did not produce a decodable MP4 video stream.", "video backend")


KINDS: Dict[str, TaskKind] = {kind.name: kind for kind in (
    TaskKind('image_segmentation', 'segment/1', False, _validate_segmentation, plan_segment,
             lambda plan, **options: run_segment(plan, **options), input_field='image_path', input_media='image',
             output='output.png', output_check=lambda path, plan: check_png(path, plan)),
    TaskKind("embedding", "embed/1", False, validate_embedding, _plan_embedding, lambda plan, **options: run_embed(plan, **options)),
    TaskKind("classification", "decide/1", True, _validate_classification, _plan_classification,
             lambda plan, **options: run_decide(plan, **options)),
    TaskKind("music_generation", "music/1", True, _validate_music, _plan_music, lambda plan, **options: run_music(plan, **options),
             output="output.wav", output_check=_wav_check("Music generation")),
    TaskKind("transcribe", "transcribe/1", False, _validate_transcribe, _plan_transcribe,
             lambda plan, **options: run_transcribe(plan, **options), input_field="audio_path", input_media="audio"),
    TaskKind("source_separation", "separate/1", False, _validate_separation, _plan_separation, _run_separation,
             input_field="audio_path", input_media="audio", output="output.wav",
             output_check=_wav_check("Source separation")),
    TaskKind("speak", "speak/1", False, _validate_speak, _plan_speak, lambda plan, **options: run_speak(plan, **options),
             output="output.wav", output_check=_wav_check("Speech synthesis")),
    TaskKind("image_generation", "generate/1", False, _validate_image_generation, _plan_image_generation,
             lambda plan, **options: run_generate(plan, **options), output="output.png", output_check=lambda path, plan: check_png(path, plan)),
    TaskKind("image_understanding", "describe/1", False, _validate_image_understanding, _plan_image_understanding,
             lambda plan, **options: run_describe(plan, **options), input_field="image_path", input_media="image"),
    TaskKind("video_generation", "video/1", False, _validate_video_generation, _plan_video_generation,
             lambda plan, **options: run_video(plan, **options), output="output.mp4", output_check=lambda path, plan: check_mp4(path, plan)),
    TaskKind("video_understanding", "describe/1", False, _validate_video_understanding, _plan_video_understanding,
             lambda plan, **options: run_describe(plan, **options), input_field="video_path", input_media="video"),
    TaskKind("mesh_generation", "mesh/1", False, _validate_mesh, _plan_mesh, lambda plan, **options: run_mesh(plan, **options),
             input_field="image_path", input_media="image", output="output.glb", output_check=_check_mesh_output),
)}


def find(name):
    """The kind named `name`, or None for anything that is not a known kind name."""
    return KINDS.get(name) if isinstance(name, str) else None


def get(name):
    kind = find(name)
    if kind is None:
        raise TaskError("unsupported_task", "Unsupported task schema or kind.", "Run mlx-agent task capabilities --json.")
    return kind


def validate_parameters(kind, parameters):
    """Normalized parameters for `kind`; classified inference failures become task errors."""
    try:
        return kind.validate(parameters)
    except InferenceError as error:
        raise TaskError(error.code, str(error), error.remediation) from error
