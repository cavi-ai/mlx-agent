"""Transcribe one audio file with a converted speech model through its backend (read-only)."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from .backends import (
    backend_python,
    is_installed,
    load_manifests,
    load_registries,
    lookup,
    task_manifests,
)
from .inference_runner import InferenceError, RunnerContract, invoke

TRANSCRIBE_SCHEMA = "transcribe/1"
TRANSCRIBE_RUNNER = Path(__file__).resolve().with_name("transcribe_runner.py")
DEFAULT_TIMEOUT_SECONDS = 300
MAX_PROMPT_CHARS = 2000
MIN_TEMPERATURE, MAX_TEMPERATURE = 0.0, 2.0
MIN_DELAY_MS, MAX_DELAY_MS = 0, 10000
MIN_FRAME_LEN, MAX_FRAME_LEN = 0.01, 60.0
_LANGUAGE = re.compile(r"[a-z]{2,8}")


class TranscribeError(InferenceError):
    """Classified transcription failure safe to surface in a result envelope."""


def plan_transcribe(model_path, audio_path, language=None, manifests=None, registries=None, root=None, words=False,
                    prompt=None, temperature=None, delay_ms=None, frame_len=None):
    """Pick the speech backend for a converted model directory; pure apart from reading config.json."""
    model = Path(model_path).expanduser().resolve()
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise TranscribeError(
            "model_unreadable", "No readable config.json in {0}: {1}".format(model, error),
            "Pass the converted model directory.",
        ) from error
    model_type = config.get("model_type") if isinstance(config, dict) else None
    audio = Path(audio_path).expanduser().resolve()
    if not audio.is_file():
        raise TranscribeError("audio_not_found", "No audio file at {0}.".format(audio), "Pass a WAV, FLAC, or MP3 file.")
    if language is not None and (not isinstance(language, str) or not _LANGUAGE.fullmatch(language)):
        raise TranscribeError("invalid_arguments", "language must be a short lowercase code.", "Pass --language en, for example.")
    if prompt is not None:
        if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS
                or any(ord(c) < 32 and c not in "\n\t" for c in prompt)):
            raise TranscribeError("invalid_arguments", "prompt must be 1..{0} characters of plain text.".format(MAX_PROMPT_CHARS),
                                  "Pass --prompt with domain terminology or context.")
    if temperature is not None:
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or not MIN_TEMPERATURE <= temperature <= MAX_TEMPERATURE):
            raise TranscribeError("invalid_arguments", "temperature must be {0}..{1}.".format(MIN_TEMPERATURE, MAX_TEMPERATURE),
                                  "Pass --temperature 0.0 for greedy decoding.")
        temperature = float(temperature)
    if delay_ms is not None:
        if type(delay_ms) is not int or not MIN_DELAY_MS <= delay_ms <= MAX_DELAY_MS:
            raise TranscribeError("invalid_arguments", "delay_ms must be {0}..{1}.".format(MIN_DELAY_MS, MAX_DELAY_MS),
                                  "Pass --delay-ms 480, for example.")
    if frame_len is not None:
        if (isinstance(frame_len, bool) or not isinstance(frame_len, (int, float))
                or not math.isfinite(frame_len) or not MIN_FRAME_LEN <= frame_len <= MAX_FRAME_LEN):
            raise TranscribeError("invalid_arguments", "frame_len must be {0}..{1} seconds.".format(MIN_FRAME_LEN, MAX_FRAME_LEN),
                                  "Pass --frame-len 0.5, for example.")
        frame_len = float(frame_len)
    manifests = load_manifests() if manifests is None else manifests
    manifests = task_manifests(manifests, "speech_to_text")
    registries = load_registries(manifests, root) if registries is None else registries
    backends = sorted({hit["backend"] for hit in lookup(model_type, manifests, registries) if hit["category"] == "speech_to_text"})
    if not backends:
        raise TranscribeError(
            "not_speech_model", "No speech-to-text backend implements model_type {0!r}.".format(model_type),
            "Transcription applies to converted speech-to-text models.",
        )
    manifest = manifests[backends[0]]
    if not is_installed(manifest, root):
        raise TranscribeError(
            "backend_not_installed", "The {0} backend is not installed.".format(manifest["id"]),
            "Install it first: mlx-agent backend install {0}.".format(manifest["id"]),
        )
    argv = [str(backend_python(manifest, root)), str(TRANSCRIBE_RUNNER), "--model", str(model), "--audio", str(audio)]
    if language:
        argv += ["--language", language]
    if prompt is not None:
        argv.append("--prompt=" + prompt)
    if temperature is not None:
        argv += ["--temperature", repr(temperature)]
    if delay_ms is not None:
        argv += ["--delay-ms", str(delay_ms)]
    if frame_len is not None:
        argv += ["--frame-len", repr(frame_len)]
    if words:
        argv.append("--words")
    plan = {"backend": manifest["id"], "model": str(model), "audio": str(audio), "language": language,
            "words": bool(words), "argv": argv}
    for name, value in (("prompt", prompt), ("temperature", temperature), ("delay_ms", delay_ms), ("frame_len", frame_len)):
        if value is not None:
            plan[name] = value
    return plan


CONTRACT = RunnerContract(
    verb="transcribe", error=TranscribeError,
    accept=lambda value, plan: isinstance(value.get("text"), str) and (
        not plan.get("words") or isinstance(value.get("words"), list)),
    action="transcribe the clip", remediation="Check that the directory is a complete converted speech model.",
    activity="Transcription", timeout_remediation="Use a shorter clip or a larger --timeout.",
    refusals={"words_unsupported": lambda plan, detail: (
        "{0} gives no word times.".format(detail), "Use a Whisper model for --words.")},
)


def run_transcribe(plan, manifests=None, root=None, timeout=DEFAULT_TIMEOUT_SECONDS, runner=subprocess.run):
    result = invoke(plan, CONTRACT, manifests, root, timeout, runner)
    transcript = {
        "schema": TRANSCRIBE_SCHEMA, "backend": plan["backend"], "model": plan["model"], "audio": plan["audio"],
        "language": plan["language"], "text": result["text"],
        "seconds": result.get("seconds"), "audio_seconds": result.get("audio_seconds"),
    }
    if plan.get("words"):
        transcript["words"] = result["words"]
    return transcript
