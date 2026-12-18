"""Deterministic task type and use-case labels for models (no model calls)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .backends import (
    TYPE_PREFERENCE, BackendError, choose_backend, is_vision_type, load_manifests, load_registries, lookup,
    lookup_squashed, squash_type,
)
from .gguf import DRAFT_ARCHITECTURES, MAX_CONFIG_BYTES
from .modality import detect_facets, detect_modalities

TASK_TYPES = (
    "text_llm", "vision_language", "speech_to_text", "text_to_speech",
    "embedding", "classification", "image_generation", "image_segmentation", "source_separation", "video_generation", "mesh_generation", "music_generation", "speculative_draft", "vision_projector", "other",
)
# Ordered specific-first; the last entry is the type's default use case.
USE_CASES = {
    "text_llm": ("coding", "reasoning", "general_chat"),
    "vision_language": ("ocr_documents", "video", "vision"),
    "speech_to_text": ("realtime_transcription", "diarization", "speech_translation", "transcription"),
    "text_to_speech": ("voice_cloning", "narration"),
    "embedding": ("reranking", "retrieval"),
    "classification": ("moderation", "routing", "classification"),
    "image_generation": ("image_generation",),
    "image_segmentation": ("image_segmentation",),
    "source_separation": ("source_separation",),
    "video_generation": ("video_generation",),
    "mesh_generation": ("mesh_generation",),
    "music_generation": ("music_generation",),
    "speculative_draft": ("speculative_decoding",),
    "vision_projector": (),
    "other": (),
}
PIPELINE_TYPES = {
    "text-generation": "text_llm",
    "text2text-generation": "text_llm",
    "conversational": "text_llm",
    "image-text-to-text": "vision_language",
    "visual-question-answering": "vision_language",
    "image-to-text": "vision_language",
    "video-text-to-text": "vision_language",
    "document-question-answering": "vision_language",
    "any-to-any": "vision_language",
    "automatic-speech-recognition": "speech_to_text",
    "text-to-speech": "text_to_speech",
    "text-to-audio": "text_to_speech",
    "feature-extraction": "embedding",
    "sentence-similarity": "embedding",
    "text-ranking": "embedding",
    "text-classification": "classification",
    "zero-shot-classification": "classification",
    "token-classification": "classification",
    "text-to-image": "image_generation",
    "image-to-image": "image_generation",
    "text-to-video": "video_generation",
    "image-to-3d": "mesh_generation",
    "text-to-3d": "mesh_generation",
}
_SPECIFIC_TOKENS = (
    ("coding", ("code", "coder", "coding", "starcoder", "codestral", "devstral")),
    ("reasoning", ("reasoning", "reasoner", "thinking", "r1", "qwq")),
    ("ocr_documents", ("ocr", "document", "docvqa")),
    ("video", ("video",)),
    ("realtime_transcription", ("realtime", "real-time", "streaming")),
    ("diarization", ("diariz",)),
    ("speech_translation", ("translat",)),
    ("voice_cloning", ("clone", "cloning", "zero-shot")),
    ("reranking", ("rerank",)),
    ("moderation", ("moderation", "guardrail", "toxic")),
    ("routing", ("routing", "router")),
)
# llama.cpp multimodal projectors (mmproj files) are model parts, not models.
_GGUF_PROJECTOR_ARCHITECTURES = ("clip", "mmproj")
# A converted DSpark drafter's config.json (mlx-agent's port, mlx-community's sidecars).
_DRAFT_CONFIG_KEYS = ("dspark_target_layer_ids",)
_VISION_KEYS = ("vision_config", "vision_tower", "mm_vision_tower", "visual", "vision_encoder")
_EMBEDDING_NAME = re.compile(r"(?<![a-z0-9])(embed|embedding|embeddings|bge|e5|gte)(?![a-z])")
_VISION_NAME = re.compile(r"(?<![a-z0-9])(vl|vlm|vision|llava)(?![a-z])")
_IMAGE_NAME = re.compile(r"(?<![a-z0-9])(sdxl|flux|stable-diffusion)(?![a-z])")
_AUDIO_CODEC_NAME = re.compile(r"(?<![a-z0-9])(audio[-_]?codec|codec|encodec|dac|snac|mimi|vocoder)(?![a-z0-9])")


def _has_token(haystack, token):
    if len(token) <= 3 or token in ("code", "coder", "coding"):
        pattern = r"(?<![a-z0-9]){0}(?![a-z0-9])".format(re.escape(token))
    else:
        pattern = r"(?<![a-z0-9]){0}".format(re.escape(token))
    return re.search(pattern, haystack) is not None


def use_cases_for(task_type, haystack):
    ordered = USE_CASES.get(task_type, ())
    if not ordered:
        return []
    haystack = haystack.lower()
    specific = {
        use_case for use_case, tokens in _SPECIFIC_TOKENS
        if use_case in ordered[:-1] and any(_has_token(haystack, token) for token in tokens)
    }
    return [use_case for use_case in ordered[:-1] if use_case in specific] + [ordered[-1]]


def _type_from_hits(hits, config_keys, haystack, vision_module=False, allow_vision=True):
    preferred = [hit for hit in hits if hit["match"] != "remap"] or hits
    categories = {hit["category"] for hit in preferred}
    if "embedding" in categories and (not categories & {"text_llm", "vision_language"} or _EMBEDDING_NAME.search(haystack)):
        return "embedding"
    if "music_generation" in categories:
        return "music_generation"
    if "text_llm" in categories and categories & {"speech_to_text", "text_to_speech"}:
        named = _type_from_name(haystack)
        return named if named in ("speech_to_text", "text_to_speech") else "text_llm"
    if "speech_to_text" in categories:
        return "speech_to_text"
    if "text_to_speech" in categories:
        return "text_to_speech"
    if "classification" in categories:
        return "classification"
    if "image_generation" in categories:
        return "image_generation"
    if "image_segmentation" in categories:
        return "image_segmentation"
    if "source_separation" in categories:
        return "source_separation"
    if "mesh_generation" in categories:
        return "mesh_generation"
    if "video_generation" in categories:
        return "video_generation"
    if allow_vision and "vision_language" in categories and (
        any(key in config_keys for key in _VISION_KEYS)
        or (vision_module and "text_llm" not in categories)
    ):
        return "vision_language"
    if categories & {"text_llm", "vision_language"}:
        return "text_llm"
    return None


def _type_from_name(haystack):
    if _EMBEDDING_NAME.search(haystack):
        return "embedding"
    modalities = detect_modalities(haystack)
    if "audio" in modalities:
        facets = detect_facets("audio", haystack)
        if "tts" in facets:
            return "text_to_speech"
        if "asr" in facets:
            return "speech_to_text"
    if "video" in modalities or "document-vision" in modalities or _VISION_NAME.search(haystack):
        return "vision_language"
    if _IMAGE_NAME.search(haystack):
        return "image_generation"
    return None


def _task_type(haystack, pipeline_tag, model_type, config_keys, gguf_architecture, manifests, registries, local,
               draft=False):
    if gguf_architecture and squash_type(gguf_architecture) in _GGUF_PROJECTOR_ARCHITECTURES:
        return "vision_projector", "gguf_metadata", "confirmed"
    # A drafter is tagged like its target (text-generation) but cannot run alone.
    if draft or gguf_architecture and squash_type(gguf_architecture) in DRAFT_ARCHITECTURES:
        return "speculative_draft", "gguf_architecture", "confirmed"
    if any(key in config_keys for key in _DRAFT_CONFIG_KEYS):
        return "speculative_draft", "config", "confirmed"
    # The text-to-audio tag also labels speech; a known music architecture
    # is the stronger discriminator.
    if model_type and manifests and any(hit["category"] == "music_generation" for hit in lookup(model_type, manifests, registries)):
        return "music_generation", "registry", "confirmed"
    if pipeline_tag in PIPELINE_TYPES:
        return PIPELINE_TYPES[pipeline_tag], "pipeline_tag", "confirmed"
    if model_type and manifests:
        found = _type_from_hits(
            lookup(model_type, manifests, registries), config_keys, haystack,
            vision_module=is_vision_type(model_type, manifests, registries),
        )
        if found:
            return found, "registry", "confirmed"
    if gguf_architecture and squash_type(gguf_architecture) in _GGUF_PROJECTOR_ARCHITECTURES:
        return "other", "gguf_architecture", "likely"
    if gguf_architecture and manifests:
        # GGUF main weights never carry a vision tower (projectors ship separately).
        found = _type_from_hits(
            lookup_squashed(gguf_architecture, manifests, registries), config_keys, haystack,
            allow_vision=False,
        )
        if found:
            return found, "gguf_architecture", "likely"
    found = _type_from_name(haystack)
    if found:
        return found, "name", "likely"
    if _AUDIO_CODEC_NAME.search(haystack):
        return "other", "name", "likely"
    return ("text_llm" if local else "other"), "default", "likely"


def classify(name, tags=(), pipeline_tag=None, model_type=None, config_keys=(),
             gguf_architecture=None, manifests=None, registries=None, local=False, draft=False):
    haystack = " ".join([str(name or "")] + [str(tag) for tag in tags or ()]).lower()
    manifests = manifests or {}
    registries = registries or {}
    task_type, source, confidence = _task_type(
        haystack, pipeline_tag, model_type, tuple(config_keys), gguf_architecture,
        manifests, registries, local, draft,
    )
    return {
        "type": task_type,
        "use_cases": use_cases_for(task_type, haystack),
        "source": source,
        "confidence": confidence,
    }


def read_config_type(directory):
    location = Path(str(directory)) / "config.json"
    try:
        if location.stat().st_size > MAX_CONFIG_BYTES:
            return None, ()
        value = json.loads(location.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None, ()
    if not isinstance(value, dict):
        return None, ()
    model_type = value.get("model_type") if isinstance(value.get("model_type"), str) else None
    return model_type, tuple(sorted(key for key in value if isinstance(key, str)))


def annotate_inventory(report, manifests=None, registries=None):
    """Add a "task" object to every scanned GGUF model, MLX output and Ollama model."""
    if manifests is None:
        try:
            manifests = load_manifests()
        except (BackendError, OSError, ValueError):
            manifests = {}
    if registries is None:
        registries = load_registries(manifests)
    for item in report.get("models", []):
        if (item.get("identity") or {}).get("artifact_kind") == "mmproj":
            item["task"] = {"type": "vision_projector", "use_cases": [], "source": "gguf_metadata", "confidence": "confirmed"}
            continue
        item["task"] = ({"type": "vision_projector", "use_cases": [], "source": "name", "confidence": "likely"}
                        if item.get("companion") and str(item.get("architecture") or "").lower() not in _GGUF_PROJECTOR_ARCHITECTURES
                        and (item.get("identity") or {}).get("artifact_kind") != "mmproj" else classify(
            item.get("name"), gguf_architecture=item.get("architecture"),
            manifests=manifests, registries=registries, local=True, draft=item.get("draft") is not None,
        ))
    for output in report.get("outputs", []):
        model_type, keys = read_config_type(output.get("path", ""))
        name = _output_name(output)
        if model_type is None:
            model_type = name_model_type(name, manifests, registries)
        output["task"] = classify(
            name, model_type=model_type, config_keys=keys,
            manifests=manifests, registries=registries, local=True,
        )
        if output.get("runtime") is None:
            backend = output_backend(model_type, keys, output["task"]["type"], manifests, registries)
            if backend is not None:
                output["backend"] = backend
    for model in report.get("ollama", []):
        # An Ollama GGUF names a llama.cpp architecture; a safetensors import names its config model_type.
        gguf_format = model.get("format") == "gguf"
        model["task"] = classify(
            model.get("name"), model_type=None if gguf_format else model.get("architecture"),
            gguf_architecture=model.get("architecture") if gguf_format else None,
            manifests=manifests, registries=registries, local=True, draft=model.get("draft") is not None,
        )
    return report


def _output_name(output):
    """The repository name for a Hugging Face cache snapshot (its folder is a revision hash), else the folder name."""
    parts = Path(str(output.get("path", ""))).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3].split("--")[-1]
    return output.get("name")


def name_model_type(name, manifests, registries):
    """A backend model module named by the folder's leading word, for configs without a model_type."""
    match = re.match(r"[a-z]+", str(name or "").lower())
    if match and lookup(match.group(0), manifests, registries):
        return match.group(0)
    return None


def output_backend(model_type, config_keys, task_type, manifests, registries):
    """The backend that runs a local MLX output for its task, and whether it is installed."""
    hits = lookup(model_type, manifests, registries) if model_type else []
    backend = choose_backend(hits, task_type, "vision_config" in config_keys)
    if backend is None and not hits:
        # Configs without a model_type (Kokoro) fall back to the task's only backend.
        preference = TYPE_PREFERENCE.get(task_type, ())
        backend = preference[0] if len(preference) == 1 else None
    if backend is None or backend not in manifests:
        return None
    return {"id": backend, "installed": bool(registries.get(backend, {}).get("installed"))}
