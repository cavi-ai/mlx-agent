"""Synthesize one text with a converted text-to-speech model through its backend (writes only the WAV)."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import subprocess
import sys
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

from .speak_runner import DEFAULT_MAX_CHUNK_CHARS, chunk_sentences

SPEAK_SCHEMA = "speak/1"
SPEAK_RUNNER = Path(__file__).resolve().with_name("speak_runner.py")
DEFAULT_TIMEOUT_SECONDS = 600
MAX_TEXT_CHARS = 16000
MAX_CHUNK_CHARS = DEFAULT_MAX_CHUNK_CHARS
MAX_REF_TEXT_CHARS = 2000
MAX_INSTRUCT_CHARS = 1000
MIN_SPEED, MAX_SPEED = 0.5, 2.0
MIN_TEMPERATURE, MAX_TEMPERATURE = 0.0, 2.0
MAX_SEED = 2**32 - 1
REF_AUDIO_FORMATS = (".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff", ".ogg")
_VOICE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_LANG_CODE = re.compile(r"[A-Za-z]{1,8}(?:[-_][A-Za-z0-9]{1,8})?")


class SpeakError(InferenceError):
    """Classified speech-synthesis failure safe to surface in a result envelope."""


def _invalid(message, remediation):
    return SpeakError("invalid_arguments", message, remediation)


_DARWIN_SYSTEM_SYMLINKS = {
    "/var": ("private/var", "/private/var"),
    "/tmp": ("private/tmp", "/private/tmp"),
}


def _is_darwin_system_link(path):
    if sys.platform != "darwin":
        return False
    expected = _DARWIN_SYSTEM_SYMLINKS.get(str(path))
    if expected is None:
        return False
    try:
        return os.readlink(path) in expected
    except OSError:
        return False


def _safe_ref_audio(value):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise _invalid("--ref-audio must be an existing absolute audio file.",
                       "Pass --ref-audio as a {0} file.".format(", ".join(REF_AUDIO_FORMATS)))
    if not value.startswith("/") or value == "/" or value.endswith("/") or "//" in value:
        raise _invalid("--ref-audio must be a normalized absolute audio file path.",
                       "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS)))
    if any(part in (".", "..") for part in value.split("/")[1:]):
        raise _invalid("--ref-audio must not contain '.' or '..' path segments.",
                       "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS)))
    path = Path(value)
    for ancestor in reversed(path.parents):
        try:
            st = os.lstat(ancestor)
        except OSError as error:
            raise _invalid("--ref-audio must be an existing absolute audio file without traversal or symlinks.",
                           "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS))) from error
        if stat.S_ISLNK(st.st_mode):
            if not _is_darwin_system_link(ancestor):
                raise _invalid("--ref-audio cannot traverse symbolic links.",
                               "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS)))
        elif not stat.S_ISDIR(st.st_mode):
            raise _invalid("--ref-audio parent path must be a directory.",
                           "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS)))
    try:
        leaf_st = os.lstat(path)
    except OSError as error:
        raise _invalid("--ref-audio must be an existing absolute audio file.",
                       "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS))) from error
    if stat.S_ISLNK(leaf_st.st_mode) or not stat.S_ISREG(leaf_st.st_mode) or path.suffix.lower() not in REF_AUDIO_FORMATS:
        raise _invalid("--ref-audio must be an existing regular audio file without symlinks.",
                       "Pass --ref-audio as a direct {0} file.".format(", ".join(REF_AUDIO_FORMATS)))
    return str(path)


def _type_candidates(config, model):
    """Model types to try: the config's own, or (when it names none) the first token of the directory name."""
    declared = [value for value in (config.get("model_type"), config.get("architecture")) if isinstance(value, str) and value]
    if declared:
        return declared
    name = model.name
    if model.parent.name == "snapshots":
        name = model.parent.parent.name.split("--")[-1]
    token = next((part for part in re.split(r"[^a-z0-9]+", name.lower()) if part), None)
    return [token] if token else []


def plan_speak(model_path, text, out, voice=None, speed=1.0, lang_code=None,
               ref_audio=None, ref_text=None, instruct=None, temperature=None, top_p=None, seed=None,
               manifests=None, registries=None, root=None):
    """Pick the speech backend, reading the local config and voice availability."""
    model = Path(model_path).expanduser()
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SpeakError(
            "model_unreadable", "No readable config.json in {0}: {1}".format(model, error),
            "Pass the converted model directory.",
        ) from error
    if not isinstance(config, dict):
        raise SpeakError("model_unreadable", "config.json in {0} is not an object.".format(model), "Pass the converted model directory.")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS or any(
        ord(character) < 32 and character not in "\n\t" for character in text
    ):
        raise _invalid("The text must be 1..{0} characters of plain text.".format(MAX_TEXT_CHARS), "Pass --text with a sentence to speak.")
    try:
        chunk_sentences(text, max_chars=MAX_CHUNK_CHARS)
    except ValueError as error:
        raise _invalid(str(error), "Separate long text into sentences of at most {0} characters.".format(MAX_CHUNK_CHARS)) from error
    target = Path(out).expanduser()
    if not target.is_absolute() or target.suffix.lower() != ".wav" or target.exists():
        raise _invalid("--out must be a new absolute .wav path.", "Pass a path such as /Users/me/Music/speech.wav.")
    if not target.parent.is_dir():
        raise _invalid("The directory of --out does not exist.", "Create the directory or pass a path inside an existing one.")
    if voice is not None and (not isinstance(voice, str) or not _VOICE.fullmatch(voice)):
        raise _invalid("--voice must be a short voice name such as af_heart.", "Pass --voice with a name the model lists.")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or not MIN_SPEED <= speed <= MAX_SPEED:
        raise _invalid("--speed must be {0}..{1}.".format(MIN_SPEED, MAX_SPEED), "Pass --speed 1.0, for example.")
    if lang_code is not None and (not isinstance(lang_code, str) or not _LANG_CODE.fullmatch(lang_code)):
        raise _invalid("--lang-code must be a short language code such as a or en.", "Pass --lang-code en, for example.")
    if ref_audio is not None:
        ref_audio = _safe_ref_audio(ref_audio)
    if ref_text is not None:
        if ref_audio is None:
            raise _invalid("--ref-text requires --ref-audio.", "Pass --ref-audio alongside --ref-text.")
        if (not isinstance(ref_text, str) or not ref_text.strip() or len(ref_text) > MAX_REF_TEXT_CHARS
                or any(ord(c) < 32 and c not in "\n\t" for c in ref_text)):
            raise _invalid("--ref-text must be 1..{0} characters of plain text.".format(MAX_REF_TEXT_CHARS),
                           "Pass the transcript of --ref-audio.")
    if instruct is not None:
        if (not isinstance(instruct, str) or not instruct.strip() or len(instruct) > MAX_INSTRUCT_CHARS
                or any(ord(c) < 32 and c not in "\n\t" for c in instruct)):
            raise _invalid("--instruct must be 1..{0} characters of plain text.".format(MAX_INSTRUCT_CHARS),
                           "Pass a short prosody or style instruction.")
    if temperature is not None:
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or not MIN_TEMPERATURE <= temperature <= MAX_TEMPERATURE):
            raise _invalid("--temperature must be {0}..{1}.".format(MIN_TEMPERATURE, MAX_TEMPERATURE),
                           "Pass --temperature 0.7, for example.")
        temperature = float(temperature)
    if top_p is not None:
        if (isinstance(top_p, bool) or not isinstance(top_p, (int, float))
                or not math.isfinite(top_p) or not 0.0 < top_p <= 1.0):
            raise _invalid("--top-p must be greater than 0 and at most 1.0.", "Pass --top-p 0.9, for example.")
        top_p = float(top_p)
    if seed is not None:
        if type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise _invalid("--seed must be a 32-bit unsigned integer.", "Pass --seed 42, for example.")
    manifests = load_manifests() if manifests is None else manifests
    manifests = task_manifests(manifests, "text_to_speech")
    registries = load_registries(manifests, root) if registries is None else registries
    candidates = _type_candidates(config, model)
    hits = []
    for candidate in candidates:
        hits = sorted(
            (hit for hit in lookup(candidate, manifests, registries) if hit["category"] == "text_to_speech"),
            key=lambda hit: hit["backend"],
        )
        if hits:
            break
    if not hits:
        raise SpeakError(
            "not_tts_model", "No text-to-speech backend implements model_type {0!r}.".format(candidates[0] if candidates else None),
            "Speech synthesis applies to converted text-to-speech models such as Kokoro.",
        )
    manifest = manifests[hits[0]["backend"]]
    if not is_installed(manifest, root):
        raise SpeakError(
            "backend_not_installed", "The {0} backend is not installed.".format(manifest["id"]),
            "Install it first: mlx-agent backend install {0}.".format(manifest["id"]),
        )
    model_type = hits[0]["module"].rsplit(".", 1)[-1]
    argv = [
        str(backend_python(manifest, root)), str(SPEAK_RUNNER), "--model", str(model), "--model-type", model_type,
        "--text=" + text, "--out", str(target), "--speed", repr(float(speed)),
    ]
    selected_voice = voice
    if model_type == "kokoro":
        name = (voice or "af_heart").removesuffix(".safetensors")
        local_voice = model / "voices" / (name + ".safetensors")
        if local_voice.is_file():
            selected_voice = str(local_voice.absolute())
    if selected_voice is not None:
        argv += ["--voice", selected_voice]
    if lang_code is not None:
        argv += ["--lang-code", lang_code]
    if ref_audio is not None:
        argv += ["--ref-audio", ref_audio]
    if ref_text is not None:
        argv.append("--ref-text=" + ref_text)
    if instruct is not None:
        argv.append("--instruct=" + instruct)
    if temperature is not None:
        argv += ["--temperature", repr(temperature)]
    if top_p is not None:
        argv += ["--top-p", repr(top_p)]
    if seed is not None:
        argv += ["--seed", str(seed)]
    plan = {
        "backend": manifest["id"], "model": str(model), "out": str(target), "voice": voice,
        "speed": float(speed), "lang_code": lang_code, "argv": argv,
    }
    for name, value in (("ref_audio", ref_audio), ("ref_text", ref_text), ("instruct", instruct),
                        ("temperature", temperature), ("top_p", top_p), ("seed", seed)):
        if value is not None:
            plan[name] = value
    return plan


CONTRACT = RunnerContract(
    verb="speak", error=SpeakError, accept=lambda value, plan: isinstance(value.get("path"), str),
    action="synthesize the text",
    remediation="Check that the directory is a complete converted text-to-speech model and that --voice and --lang-code suit it.",
    activity="Speech synthesis", timeout_remediation="Use shorter text or a larger --timeout.",
)


def run_speak(plan, manifests=None, root=None, timeout=DEFAULT_TIMEOUT_SECONDS, runner=subprocess.run):
    result = invoke(plan, CONTRACT, manifests, root, timeout, runner)
    keys = ("path", "sample_rate", "audio_seconds", "seconds", "load_seconds", "real_time_factor", "peak_memory_gb")
    extra = {name: plan[name] for name in ("ref_audio", "ref_text", "instruct", "temperature", "top_p", "seed")
             if name in plan}
    return dict({"schema": SPEAK_SCHEMA, "backend": plan["backend"], "model": plan["model"],
                 "voice": plan["voice"], "speed": plan["speed"], "lang_code": plan["lang_code"]},
                **extra, **{key: result.get(key) for key in keys})
