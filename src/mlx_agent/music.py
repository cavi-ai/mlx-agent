"""Generate music from existing local weights in the isolated audio backend."""

import json
import math
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

from .backends import backend_python, is_installed, load_manifests, load_registries, lookup
from .inference_runner import InferenceError, RunnerContract, invoke
from .music_runner import tokenizer_directory

MUSIC_RUNNER = Path(__file__).with_name("music_runner.py")
ACESTEP_RUNNER = Path(__file__).with_name("acestep_runner.py")
MAX_STEPS = 64
STEP_LIMITS = {"mlx-audio": 30}
DEFAULT_TIMEOUT_SECONDS = 3600
# ACE-Step 1.5 loads its VAE and text encoder from folders beside the DiT checkpoint.
ACESTEP_SIBLINGS = ("vae", "Qwen3-Embedding-0.6B")
ACESTEP_PLANNERS = ("acestep-5Hz-lm-4B", "acestep-5Hz-lm-1.7B")
ACESTEP_TURBO_STEPS = 20
TIME_SIGNATURES = (2, 3, 4, 6)
REFERENCE_FORMATS = (".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff", ".ogg")
# ACE-Step tasks on a source: cover keeps its melody, rhythm, chords and structure under a new caption or lyrics;
# repaint regenerates a window of it and keeps the rest; complete adds an accompaniment to a single track, such as
# a vocal stem, on base checkpoints only.
TASKS = ("text2music", "cover", "repaint", "complete")
# The tracks ACE-Step's complete task can add.
TRACKS = ("woodwinds", "brass", "fx", "synth", "strings", "percussion", "keyboard", "guitar", "bass", "drums",
          "backing_vocals", "vocals")
MAX_SOURCE_SECONDS = 600
MIN_GUIDANCE, MAX_GUIDANCE = 0.0, 20.0
MIN_SHIFT, MAX_SHIFT = 0.1, 10.0
PLANNER_MODES = ("auto", "off")
MAX_PLANNER_TEMP = 2.0
# ACE-Step's planner decodes a key as a note, an optional accidental and a mode, such as "F# minor".
KEY_NOTES = "ABCDEFG"
KEY_ACCIDENTALS = ("", "#", "b", "♯", "♭")
KEY_MODES = ("major", "minor")


class MusicError(InferenceError):
    """Classified music-generation failure safe to surface in a result envelope."""


def normalize_key(key):
    """The ACE-Step spelling of a musical key, such as "F# minor"; MusicError for anything else."""
    parts = key.split() if isinstance(key, str) else []
    if (len(parts) != 2 or parts[0][0].upper() not in KEY_NOTES or parts[0][1:] not in KEY_ACCIDENTALS
            or parts[1].lower() not in KEY_MODES):
        raise MusicError("invalid_arguments", "The key must be a note A-G, an optional #, b, ♯ or ♭, and major or minor.",
                         'Use --key "F# minor" or --key "C major".')
    return "{0}{1} {2}".format(parts[0][0].upper(), parts[0][1:], parts[1].lower())


def _seconds(value):
    return not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)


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


def _check_normalized_no_symlinks(value):
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError("path must be a non-empty string without control characters")
    if not value.startswith("/") or value == "/" or value.endswith("/") or "//" in value:
        raise ValueError("path must be a normalized absolute path")
    if any(part in (".", "..") for part in value.split("/")[1:]):
        raise ValueError("path must not contain '.' or '..' segments")
    path = Path(value)
    for ancestor in reversed(path.parents):
        try:
            st = os.lstat(ancestor)
        except OSError as error:
            raise ValueError("ancestor does not exist") from error
        if stat.S_ISLNK(st.st_mode):
            if not _is_darwin_system_link(ancestor):
                raise ValueError("ancestor cannot be a symbolic link")
        elif not stat.S_ISDIR(st.st_mode):
            raise ValueError("ancestor must be a directory")
    try:
        leaf_st = os.lstat(path)
    except OSError as error:
        raise ValueError("path does not exist") from error
    if stat.S_ISLNK(leaf_st.st_mode):
        raise ValueError("path cannot be a symbolic link")
    return path, leaf_st


def _safe_audio_file(value, label, flag):
    try:
        path, leaf_st = _check_normalized_no_symlinks(value)
    except ValueError as error:
        raise MusicError("invalid_arguments", "The {0} must be an existing absolute audio file without traversal or symlinks.".format(label),
                         "Pass {0} as a direct {1} file.".format(flag, ", ".join(REFERENCE_FORMATS))) from error
    if not stat.S_ISREG(leaf_st.st_mode) or path.suffix.lower() not in REFERENCE_FORMATS:
        raise MusicError("invalid_arguments", "The {0} must be an existing regular audio file.".format(label),
                         "Pass {0} as a {1} file.".format(flag, ", ".join(REFERENCE_FORMATS)))
    return str(path)


def _safe_lora_path(value):
    try:
        path, leaf_st = _check_normalized_no_symlinks(value)
    except ValueError as error:
        raise MusicError("invalid_arguments", "The LoRA adapter must be an existing absolute path without traversal or symlinks.",
                         "Pass --lora as an existing local adapter directory or .safetensors file.") from error
    if stat.S_ISREG(leaf_st.st_mode):
        if path.suffix.lower() != ".safetensors":
            raise MusicError("invalid_arguments", "A LoRA file must have a .safetensors extension.",
                             "Pass --lora as a directory or .safetensors file.")
        return str(path)
    if stat.S_ISDIR(leaf_st.st_mode):
        def _raise_walk_error(error):
            raise error
        try:
            for dirpath, dirnames, filenames in os.walk(path, followlinks=False, onerror=_raise_walk_error):
                for name in (*dirnames, *filenames):
                    entry_st = os.lstat(Path(dirpath) / name)
                    if stat.S_ISLNK(entry_st.st_mode):
                        raise MusicError("invalid_arguments", "The LoRA directory cannot contain symbolic links.",
                                         "Keep only direct files inside the adapter directory.")
                    if not (stat.S_ISREG(entry_st.st_mode) or stat.S_ISDIR(entry_st.st_mode)):
                        raise MusicError("invalid_arguments", "The LoRA directory contains a non-regular file.",
                                         "Keep only regular files and subdirectories inside the adapter directory.")
        except OSError as error:
            raise MusicError("invalid_arguments", "The LoRA directory contains an unreadable or invalid entry.",
                             "Keep all LoRA files readable inside the adapter directory.") from error
        return str(path)
    raise MusicError("invalid_arguments", "The LoRA adapter must be an existing directory or .safetensors file.",
                     "Pass --lora as an absolute local adapter path.")


def validate_task(task="text2music", source=None, cover_strength=None, repaint_start=None, repaint_end=None,
                  tracks=None):
    """The cover, repaint or complete settings that apply to task; MusicError for a setting the task does not take."""
    if task not in TASKS:
        raise MusicError("invalid_arguments", "The task must be text2music, cover, repaint or complete.",
                         "Use --task cover, --task repaint or --task complete with --source.")
    if task == "text2music":
        if (source, cover_strength, repaint_start, repaint_end, tracks) != (None, None, None, None, None):
            raise MusicError("invalid_arguments",
                             "--source, --cover-strength, the repaint window and --track apply to cover, repaint and complete.",
                             "Pass --task cover, --task repaint or --task complete, or drop them.")
        return {}
    path = Path(_safe_audio_file(source, "source", "--source"))
    settings = {"task": task, "source": str(path)}
    if tracks is not None and task != "complete":
        raise MusicError("invalid_arguments", "--track applies to --task complete.", "Drop --track, or use --task complete.")
    if task == "complete":
        if (cover_strength, repaint_start, repaint_end) != (None, None, None):
            raise MusicError("invalid_arguments", "--cover-strength and the repaint window do not apply to --task complete.",
                             "Drop them, or use --task cover or --task repaint.")
        if tracks is not None:
            if (not isinstance(tracks, (list, tuple)) or not tracks
                    or not all(isinstance(track, str) and track in TRACKS for track in tracks)
                    or len(set(tracks)) != len(tracks)):
                raise MusicError("invalid_arguments", "Each --track must be one of {0}, named once.".format(", ".join(TRACKS)),
                                 "Use --track drums --track bass, or leave --track out for a full accompaniment.")
            settings["tracks"] = list(tracks)
        return settings
    if task == "cover":
        if (repaint_start, repaint_end) != (None, None):
            raise MusicError("invalid_arguments", "--repaint-start and --repaint-end apply to --task repaint.",
                             "Drop them, or use --task repaint.")
        if cover_strength is not None:
            if not _seconds(cover_strength) or not 0 <= cover_strength <= 1:
                raise MusicError("invalid_arguments", "Cover strength must be from 0 to 1.",
                                 "Use --cover-strength 0.5; lower values keep less of the source.")
            settings["cover_strength"] = float(cover_strength)
        return settings
    if cover_strength is not None:
        raise MusicError("invalid_arguments", "--cover-strength applies to --task cover.", "Drop --cover-strength.")
    if not (_seconds(repaint_start) and _seconds(repaint_end) and 0 <= repaint_start < repaint_end <= MAX_SOURCE_SECONDS):
        raise MusicError("invalid_arguments",
                         "Repaint needs a window from 0 to {0} seconds that ends after it starts.".format(MAX_SOURCE_SECONDS),
                         "Use --repaint-start 8 --repaint-end 16.")
    return dict(settings, repaint_start=float(repaint_start), repaint_end=float(repaint_end))


def validate_parameters(caption, lyrics, duration=15.0, steps=30, seed=42, bpm=None, time_signature=None, reference=None,
                        key=None, keep_caption=False, task="text2music", source=None, cover_strength=None,
                        repaint_start=None, repaint_end=None, tracks=None, guidance=None, shift=None,
                        planner_mode=None, planner_temp=None, language=None, lora=None):
    """Validate generation settings without accessing weights or a backend."""
    for name, text, limit in (("caption", caption, 2000), ("lyrics", lyrics, 10000)):
        if not isinstance(text, str) or not text.strip() or len(text) > limit or any(ord(c) < 32 and c not in "\n\t" for c in text):
            raise MusicError("invalid_arguments", "Invalid {0}.".format(name), "Provide a caption and lyrics; use [instrumental] for instrumental music.")
    if isinstance(duration, bool) or not isinstance(duration, (float, int)) or not math.isfinite(duration) or not 0 < duration <= 360:
        raise MusicError("invalid_arguments", "Duration must be greater than 0 and at most 360 seconds.", "Use --duration 15.")
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS or type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise MusicError("invalid_arguments", "Steps or seed is out of range.", "Use 1..{0} steps and a 32-bit unsigned seed.".format(MAX_STEPS))
    if bpm is not None and (type(bpm) is not int or not 30 <= bpm <= 300):
        raise MusicError("invalid_arguments", "BPM must be a whole number from 30 to 300.", "Use --bpm 120.")
    if time_signature is not None and (type(time_signature) is not int or time_signature not in TIME_SIGNATURES):
        raise MusicError("invalid_arguments", "Time signature must be 2, 3, 4 or 6 beats per bar.", "Use --time-signature 4.")
    if reference is not None:
        reference = _safe_audio_file(reference, "reference", "--reference")
    if key is not None:
        key = normalize_key(key)
    if type(keep_caption) is not bool:
        raise MusicError("invalid_arguments", "keep_caption must be true or false.", "Pass --keep-caption or leave it out.")
    if guidance is not None:
        if not _seconds(guidance) or not MIN_GUIDANCE <= guidance <= MAX_GUIDANCE:
            raise MusicError("invalid_arguments", "Guidance must be {0}..{1}.".format(MIN_GUIDANCE, MAX_GUIDANCE),
                             "Use --guidance 7.0.")
        guidance = float(guidance)
    if shift is not None:
        if not _seconds(shift) or not MIN_SHIFT <= shift <= MAX_SHIFT:
            raise MusicError("invalid_arguments", "Shift must be {0}..{1}.".format(MIN_SHIFT, MAX_SHIFT),
                             "Use --shift 3.0 for turbo or --shift 1.0 for base checkpoints.")
        shift = float(shift)
    if planner_mode is not None:
        if not isinstance(planner_mode, str) or planner_mode not in PLANNER_MODES:
            raise MusicError("invalid_arguments", "planner_mode must be auto or off.",
                             "Pass --planner-mode auto or --planner-mode off.")
    if planner_temp is not None:
        if not _seconds(planner_temp) or not 0.0 <= planner_temp <= MAX_PLANNER_TEMP:
            raise MusicError("invalid_arguments", "planner_temp must be 0..{0}.".format(MAX_PLANNER_TEMP),
                             "Use --planner-temp 0.85.")
        if planner_mode == "off":
            raise MusicError("invalid_arguments", "planner_temp cannot be set when planner_mode is off.",
                             "Drop --planner-temp or use --planner-mode auto.")
        planner_temp = float(planner_temp)
    if language is not None:
        if not isinstance(language, str) or not language.isascii() or not language.isalpha() or not 2 <= len(language) <= 8:
            raise MusicError("invalid_arguments", "The language must be a language code such as en.",
                             "Use --language en.")
    if lora is not None:
        lora = _safe_lora_path(lora)
    settings = {"bpm": bpm, "time_signature": time_signature, "reference": reference, "key": key,
                "keep_caption": keep_caption or None, "guidance": guidance, "shift": shift,
                "planner_mode": planner_mode, "planner_temp": planner_temp, "language": language, "lora": lora}
    return dict({"caption": caption, "lyrics": lyrics, "duration": duration, "steps": steps, "seed": seed},
                **{k: value for k, value in settings.items() if value is not None},
                **validate_task(task, source, cover_strength, repaint_start, repaint_end, tracks))


def _base_checkpoint(model):
    """ACE-Step's own test for a base checkpoint: a folder name with the word base and without sft or turbo."""
    words = set(re.split(r"[._-]", model.name.lower()))
    return "base" in words and not words & {"sft", "turbo"}


def _planner_present(folder):
    """A config can arrive long before the weight files in a local snapshot."""
    def has_file(name):
        path = folder / name
        return path.is_file() and path.stat().st_size > 0

    try:
        if not has_file("config.json"):
            return False
        if has_file("model.safetensors"):
            return True
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(shards, dict) or not shards or not all(isinstance(v, str) for v in shards.values()):
            return False
        return all(Path(name).name == name and name.endswith(".safetensors") and has_file(name)
                   for name in set(shards.values()))
    except (OSError, ValueError):
        return False


def _acestep_planner(model):
    """The planner beside an ACE-Step checkpoint, after refusing a checkpoint missing what it loads."""
    missing = [name for name in ACESTEP_SIBLINGS if not (model.parent / name / "config.json").is_file()]
    if not ((model / "model.safetensors").is_file() or (model / "model.safetensors.index.json").is_file()):
        missing.append(model.name + "/model.safetensors")
    if not (model / "silence_latent.pt").is_file():
        missing.append(model.name + "/silence_latent.pt")
    if missing:
        raise MusicError("model_unreadable", "The ACE-Step checkpoint is missing {0}.".format(", ".join(missing)),
                         "Keep the DiT folder beside vae and Qwen3-Embedding-0.6B in the ACE-Step checkpoints folder.")
    planners = sorted(path.name for path in model.parent.glob("acestep-5Hz-lm-*") if _planner_present(path))
    return next((name for name in ACESTEP_PLANNERS if name in planners), planners[0] if planners else None)


def plan_music(model_path, caption, lyrics, out, duration=15.0, steps=30, seed=42, bpm=None, time_signature=None,
               reference=None, key=None, keep_caption=False, task="text2music", source=None, cover_strength=None,
               repaint_start=None, repaint_end=None, tracks=None, guidance=None, shift=None, planner_mode=None,
               planner_temp=None, language=None, lora=None, manifests=None, registries=None, root=None):
    model = Path(model_path).expanduser()
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        if not model.is_absolute() or not isinstance(config, dict):
            raise ValueError("An absolute local model directory is required")
    except (OSError, ValueError) as error:
        raise MusicError("model_unreadable", str(error), "Pass an existing converted music model directory.") from error
    valid = validate_parameters(caption, lyrics, duration, steps, seed, bpm, time_signature, reference, key,
                                keep_caption, task, source, cover_strength, repaint_start, repaint_end, tracks,
                                guidance=guidance, shift=shift, planner_mode=planner_mode, planner_temp=planner_temp,
                                language=language, lora=lora)
    key = valid.get("key")
    guidance = valid.get("guidance")
    shift = valid.get("shift")
    planner_mode = valid.get("planner_mode")
    planner_temp = valid.get("planner_temp")
    language = valid.get("language")
    lora = valid.get("lora")
    edit = {name: valid[name] for name in ("task", "source", "cover_strength", "repaint_start", "repaint_end", "tracks")
            if name in valid}
    target = Path(out).expanduser()
    if not target.is_absolute() or target.suffix.lower() != ".wav" or target.exists() or target.is_symlink() or not target.parent.is_dir():
        raise MusicError("invalid_arguments", "Output must be a new absolute WAV path.", "Choose a new .wav file in an existing directory.")
    manifests = load_manifests() if manifests is None else manifests
    registries = load_registries(manifests, root) if registries is None else registries
    hits = [hit for hit in lookup(config.get("model_type", ""), manifests, registries) if hit["category"] == "music_generation"]
    if not hits:
        raise MusicError("not_music_model", "No music backend implements this model type.", "Use a supported converted music generation model.")
    if config.get("model_type") == "minimax_music3":
        try:
            tokenizer_directory(model)
        except ValueError as error:
            raise MusicError("model_unreadable", str(error), "Restore the checkpoint's tokenizer files before generating music.") from error
    manifest = manifests[sorted(hits, key=lambda hit: hit["backend"])[0]["backend"]]
    acestep = manifest["id"] == "ace-step"
    acestep_only = (bpm, time_signature, reference, key, guidance, shift, planner_mode, planner_temp, language, lora)
    if not acestep and (any(value is not None for value in acestep_only) or keep_caption or edit):
        raise MusicError("invalid_arguments",
                         "BPM, time signature, reference, key, keep-caption, nuance/LoRA controls and --task apply to ACE-Step models only.",
                         "Drop ACE-Step-only options for this model.")
    if edit.get("task") == "complete" and not _base_checkpoint(model):
        raise MusicError("invalid_arguments", "Complete runs on ACE-Step base checkpoints only.",
                         "Use acestep-v15-base or acestep-v15-xl-base.")
    turbo = acestep and config.get("is_turbo") is True
    limit = ACESTEP_TURBO_STEPS if turbo else STEP_LIMITS.get(manifest["id"], MAX_STEPS)
    if steps > limit:
        raise MusicError("invalid_arguments", "This model takes 1..{0} steps.".format(limit),
                         "Use --steps 8." if turbo else "Use --steps {0} or fewer.".format(limit))
    planner = _acestep_planner(model) if acestep else None
    if planner_mode == "off":
        planner = None
    if edit:
        # ACE-Step conditions cover, repaint and complete on the source directly, skips its planner and keeps the
        # source length.
        planner, duration = None, None
    if not is_installed(manifest, root):
        raise MusicError("backend_not_installed", "The {0} backend is not installed.".format(manifest["id"]),
                         "Install it first: mlx-agent backend install {0}.".format(manifest["id"]))
    plan = {"backend": manifest["id"], "model": str(model), "out": str(target),
            "duration": duration, "steps": steps, "seed": seed,
            "argv": [str(backend_python(manifest, root)), str(ACESTEP_RUNNER if acestep else MUSIC_RUNNER),
                     "--model", str(model), "--caption=" + caption, "--lyrics=" + lyrics, "--out", str(target),
                     *(["--duration", str(duration)] if duration is not None else []),
                     "--steps", str(steps), "--seed", str(seed)]}
    if acestep:
        # Turbo checkpoints are distilled for shift 3 and ignore guidance; the others use ACE-Step's defaults.
        effective_shift = shift if shift is not None else (3.0 if turbo else 1.0)
        effective_guidance = guidance if guidance is not None else 7.0
        plan.update(bpm=bpm, time_signature=time_signature, reference=reference, key=key, keep_caption=keep_caption,
                    planner=planner, shift=effective_shift, guidance=effective_guidance, **edit)
        for name, value in (("planner_mode", planner_mode), ("planner_temp", planner_temp),
                            ("language", language), ("lora", lora)):
            if value is not None:
                plan[name] = value
        plan["argv"] += ["--shift", str(plan["shift"]), "--guidance", str(plan["guidance"])]
        for flag, value in (("--bpm", bpm), ("--time-signature", time_signature), ("--reference", reference),
                            ("--key", key), ("--planner", planner)):
            if value is not None:
                plan["argv"] += [flag, str(value)]
        if keep_caption:
            plan["argv"].append("--keep-caption")
        for flag, value in (("--planner-mode", planner_mode), ("--planner-temp", planner_temp),
                            ("--language", language), ("--lora", lora)):
            if value is not None:
                plan["argv"] += [flag, str(value)]
        for name, value in edit.items():
            if name == "tracks":
                plan["argv"] += [arg for track in value for arg in ("--track", track)]
            else:
                plan["argv"] += ["--" + name.replace("_", "-"), str(value)]
    return plan


def _wrote_output(value, plan):
    target = Path(plan["out"])
    return value.get("path") == plan["out"] and target.is_file() and not target.is_symlink()


def _unknown_checkpoint(plan, detail):
    return ("ACE-Step does not know the checkpoint folder {0}.".format(detail),
            "Keep the checkpoint under its published name, such as acestep-v15-turbo or acestep-v15-xl-sft.")


CONTRACT = RunnerContract(
    verb="music", error=MusicError, accept=_wrote_output, action="generate the music",
    remediation="Check local model completeness and the audio backend.",
    activity="Music generation", timeout_remediation="Use a shorter duration or a larger timeout.",
    refusals={
        "unknown_checkpoint": _unknown_checkpoint,
        "invalid_arguments": lambda plan, detail: (detail, "Pass a readable --source and a repaint window within its duration."),
    },
    # Generation never resolves or downloads missing weights or tokenizer files.
    environment={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
)


def run_music(plan, manifests=None, root=None, timeout=DEFAULT_TIMEOUT_SECONDS, runner=subprocess.run):
    result = invoke(plan, CONTRACT, manifests, root, timeout, runner)
    keys = ("path", "sample_rate", "audio_seconds", "seconds", "load_seconds", "real_time_factor", "peak_memory_gb")
    settings = {key: plan[key] for key in ("bpm", "time_signature", "reference", "key", "keep_caption", "planner",
                                           "planner_mode", "planner_temp", "language", "lora", "shift",
                                           "guidance", "task", "source", "cover_strength", "repaint_start",
                                           "repaint_end", "tracks") if key in plan}
    # What the ACE-Step planner conditioned the take on: its caption, tempo, key, length, meter and language.
    planned = {k: result[k] for k in ("planned", "fidelity") if isinstance(result.get(k), dict)}
    return dict({"schema": "music/1", "backend": plan["backend"], "model": plan["model"],
                 "duration": plan["duration"], "steps": plan["steps"], "seed": plan["seed"]},
                **settings, **{key: result.get(key) for key in keys}, **planned)
