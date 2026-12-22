"""Pure model classification, sizing, wiring, and rendering helpers."""

from __future__ import annotations

import json
import re

from .runtime_preference import prefer_runtime_for_role, wiring_for_preference


ROLES = [
    ("vision", ["-vl", "vision", "vlm", "ocr", "-omni"], "Vision / OCR (needs mlx-vlm)"),
    ("embedding", ["embed", "embedding", "bge", "nomic", "gte"], "Embeddings"),
    ("coding", ["coder", "-code", "devstral", "codestral", "starcoder"], "Coding"),
    ("reasoning", ["gpt-oss", "-a3b", "thinking", "reason", "qwq", "-r1", "deepseek-r"], "Reasoning"),
    ("general", ["instruct", "-it", "chat", "mistral", "gemma", "qwen", "llama", "phi"], "General"),
]
REASONER_HINTS = re.compile(r"(thinking|reason|-a3b\b|qwq|-r1\b|deepseek-r|gpt-oss)", re.I)
TEMPLATE_REASON = re.compile(r"(reasoning_effort|<think>|<\|think|channel\|>analysis)", re.I)
TOOL_USE_HINTS = re.compile(
    r"\b(?:tool[-_]?use|(?:function|tool)(?:[-_]call|[ -]calling))\b",
    re.I,
)
TEMPLATE_TOOL_USE = re.compile(
    r"(?:<tool_call>|\btool_calls\b|\bfunction_call\b|\bavailable_tools\b|"
    r"(?:\{\{|\{%)[^}]*\btools\b[^}]*(?:\}\}|%\}))",
    re.I,
)
TOOL_USE_TAGS = {
    "tool-use",
    "tool_use",
    "function-calling",
    "function_calling",
    "tools",
}
# Discovery roles for taxonomy task types beyond text chat: (role, task type, label).
TASK_ROLES = (
    ("speech-to-text", "speech_to_text", "Speech to text"),
    ("text-to-speech", "text_to_speech", "Text to speech"),
    ("image-generation", "image_generation", "Image generation"),
    ("video-generation", "video_generation", "Video generation"),
    ("mesh-generation", "mesh_generation", "3D mesh generation"),
    ("music-generation", "music_generation", "Music generation"),
)
TASK_ROLE_TYPES = {role: task_type for role, task_type, _label in TASK_ROLES}
DISCOVERY_ROLES = tuple(role for role, _keywords, _label in ROLES) + ("tool-use",) + tuple(TASK_ROLE_TYPES)
REPUTABLE = {"mlx-community", "lmstudio-community", "unsloth", "mlx-omni", "mlxvlm", "qwen", "google", "mistralai", "meta-llama", "nvidia"}
QUANT_TOK = re.compile(r"[-_.]?(mlx|mxfp4|nvfp4|dwq|optiq|turboquant|rotorquant|oq4e?|mtp|q\d(_k(_[ms])?)?|int[48]|fp16|fp8|bf16|\d+\.?\d*bpw|\d+bit|e[24]b|4bit|8bit)$", re.I)
PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b(?![a-z])", re.I)
QUANT_GB_PER_B = [
    (re.compile(r"(fp16|bf16|-16bit|f16)", re.I), 2.0),
    (re.compile(r"(8bit|-q8|int8|fp8|mxfp8)", re.I), 1.0),
    (re.compile(r"(6bit|-q6)", re.I), 0.75),
    (re.compile(r"(4bit|-q4|mxfp4|nvfp4|int4)", re.I), 0.55),
    (re.compile(r"(3bit|-q3)", re.I), 0.45),
    (re.compile(r"(2bit|-q2)", re.I), 0.35),
]
QUANT_RANK = [("bf16", 6), ("fp16", 6), ("8bit", 5), ("q8", 5), ("6bit", 4), ("q6", 4), ("4bit", 3), ("q4", 3), ("mxfp4", 3), ("3bit", 2), ("2bit", 1)]


def infer_quantization(value):
    """Return a normalized name-derived quantization, never a measured property."""
    low = value.lower()
    for name, patterns in [
        ("fp16", ("fp16", "bf16", "f16")),
        ("8bit", ("8bit", "q8", "int8", "fp8")),
        ("6bit", ("6bit", "q6")),
        ("4bit", ("4bit", "q4", "int4", "mxfp4", "nvfp4")),
        ("3bit", ("3bit", "q3")),
        ("2bit", ("2bit", "q2")),
    ]:
        if any(pattern in low for pattern in patterns):
            return name
    return None


def name_ram_gb(repo):
    match = PARAM_RE.search(repo)
    if not match:
        return None
    for pattern, value in QUANT_GB_PER_B:
        if pattern.search(repo):
            return round(float(match.group(1)) * value, 1)
    return round(float(match.group(1)) * 0.55, 1)


def pipeline_task_type(repo, pipeline_tag, tags=()):
    """The taxonomy task type a Hugging Face pipeline tag names, or None for an unknown tag."""
    from .modality import detect_facets
    from .taxonomy import PIPELINE_TYPES

    task_type = PIPELINE_TYPES.get(pipeline_tag) if pipeline_tag else None
    # text-to-audio labels speech and music alike; the name or tags tell music apart.
    if pipeline_tag == "text-to-audio" and "music" in detect_facets("audio", " ".join([repo, *map(str, tags or ())])):
        return "music_generation"
    return task_type


def classify(repo, pipeline_tag=None, tags=()):
    """The primary discovery role; None for a task type no discovery role covers."""
    task_type = pipeline_task_type(repo, pipeline_tag, tags)
    for role, role_type in TASK_ROLE_TYPES.items():
        if task_type == role_type:
            return role
    if task_type == "embedding":
        return "embedding"
    if task_type not in (None, "text_llm", "vision_language"):
        return None
    low = repo.lower()
    for role, keywords, _label in ROLES:
        if any(keyword in low for keyword in keywords):
            return role
    return "general"


def classify_roles(repo, enrichment, pipeline_tag=None, tags=()):
    """Return ordered role memberships and the canonical tool-use signal."""
    primary = classify(repo, pipeline_tag, tags)
    explicit = enrichment.get("tool_use")
    if explicit is not None:
        source = enrichment.get("tool_use_src") or "checked"
        signal = {
            "supported": bool(explicit),
            "source": source,
            "confidence": "weak" if source == "name" else "explicit",
        }
    elif TOOL_USE_HINTS.search(repo):
        signal = {
            "supported": True,
            "source": "name",
            "confidence": "weak",
        }
    else:
        signal = {
            "supported": False,
            "source": "none",
            "confidence": "none",
        }
    roles = (primary, "tool-use") if signal["supported"] else (primary,)
    return roles, signal


def base_name(repo):
    name = repo.split("/")[-1]
    previous = None
    while name != previous:
        previous = name
        name = QUANT_TOK.sub("", name).rstrip("-_.")
    return name.lower()


def quant_rank(repo):
    low = repo.lower()
    for token, rank in QUANT_RANK:
        if token in low:
            return rank
    return 0


def resolve_weight_bytes(repo, enrichment):
    if enrichment.get("weight_bytes"):
        return enrichment["weight_bytes"], "estimated_from_weight_bytes"
    if enrichment.get("params_total"):
        for pattern, value in QUANT_GB_PER_B:
            if pattern.search(repo):
                return enrichment["params_total"] * value, "estimated_from_parameter_count"
        return enrichment["params_total"] * 0.55, "estimated_from_parameter_count"
    estimate = name_ram_gb(repo)
    return (estimate * 1e9, "estimated_from_name") if estimate is not None else (None, None)


def resolve_ram(repo, enrichment):
    size, source = resolve_weight_bytes(repo, enrichment)
    return (round(size / 1e9, 1) if size is not None else None), source


def resolve_reasoning(repo, enrichment):
    if enrichment.get("reasoning") is not None:
        return enrichment["reasoning"], enrichment.get("reason_src")
    return bool(REASONER_HINTS.search(repo)), "name"


def wiring(repo, role, host):
    if role in TASK_ROLE_TYPES:
        return "`mlx-agent task capabilities` → `{0}` backends".format(TASK_ROLE_TYPES[role])
    preference = prefer_runtime_for_role(role, host or {})
    return wiring_for_preference(repo, role, preference)


def render_md(report):
    host = report["host"]
    out = ["# mlx-scout report", ""]
    out.append("**Host:** {0} · {1}GB · Ollama {2} · LM Studio {3}".format(
        host.get("chip") or "?", host.get("ram_gb") or "?", "✓" if host["ollama"] else "✗", "✓" if host["lmstudio"] else "✗") + ("  _(fast mode: name heuristics)_" if report.get("fast") else ""))
    if report.get("error"):
        return "\n".join(out + ["\n> ⚠ {0}".format(report["error"])])
    labels = {role: label for role, _keywords, label in ROLES + list(TASK_ROLES)}
    show_local = "local" in report
    columns = ["model", "RAM", "reasoning", "fits", "license", "wiring"]
    if show_local:
        columns.append("local")
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "---|" * len(columns)
    for role, items in report["roles"].items():
        out.extend(["\n## {0}".format(labels.get(role, role)), header, separator])
        for item in items:
            ram = "{0}GB".format(item["est_ram_gb"]) if item.get("est_ram_gb") is not None else "?"
            reason = "⚠ {0}".format(item.get("reason_src") or "") if item.get("reasoning") else "no"
            license_name = (item.get("license") or "?") + (" 🔒" if item.get("gated") else "")
            fit = "?" if item["fits"] is None else "✓" if item["fits"] else "✗"
            row = "| `{0}`{1} | {2} | {3} | {4} | {5} | {6} |".format(item["repo"], " ⭐" if item.get("trusted") else "", ram, reason, fit, license_name, item["wiring"])
            if show_local:
                row += " {0} |".format(item["local"]["status"])
            out.append(row)
    out.append("\n_RAM is always an estimate; measured model-file bytes, when available, are retained separately as evidence. Add KV-cache headroom (~1–4GB) beyond weights._")
    out.append("_`reasoning ⚠` sources: chat_template > tags > name (weakest). Verify with a test-generate._")
    return "\n".join(out)


def wire(repo, target, port=None):
    if port is None:
        port = 8090 if target == "openclaw" else 8083 if target == "mlx-vlm" else 8080
    short = repo.split("/")[-1]
    if target == "ollama":
        return "\n".join(["# Ollama runs curated tags / HF GGUF repos (not arbitrary mlx-community weights).", "ollama pull hf.co/{0}    # GGUF repos; else use the matching library tag".format(repo), "# agent ref: ollama/<tag>"])
    if target == "lmstudio":
        return "\n".join(["lms get {0}      # download into LM Studio".format(repo), "lms server start    # OpenAI-compatible API on http://localhost:1234/v1", "# agent ref: lmstudio/{0}".format(short.lower())])
    if target == "mlx_lm":
        return "\n".join(["pip install mlx-lm", "mlx_lm.server --model {0} --port {1} --max-tokens 8192".format(repo, port), "# openai-compatible provider:", json.dumps({"id": "mlxlm", "type": "openai", "baseURL": "http://127.0.0.1:{0}/v1".format(port), "apiKey": "local"}, indent=2), "# agent ref: mlxlm/{0}".format(short)])
    if target == "mlx-vlm":
        return "\n".join(["pip install mlx-vlm", "mlx_vlm.server --model {0} --port {1}".format(repo, port), json.dumps({"id": "mlxvlm", "type": "openai", "baseURL": "http://127.0.0.1:{0}/v1".format(port), "apiKey": "local"}, indent=2), "# agent ref: mlxvlm/{0}".format(short)])
    if target == "litellm":
        return "\n".join(["# litellm config.yaml (run a native server first, e.g. mlx_lm.server):", "model_list:", "  - model_name: {0}".format(short.lower()), "    litellm_params:", "      model: openai/{0}".format(repo), "      api_base: http://127.0.0.1:{0}/v1".format(port), "      api_key: local"])
    if target == "openclaw":
        return "\n".join([
            "# openclaw.json models.providers entry:",
            json.dumps({
                "models": {
                    "providers": {
                        "mlx-agent": {
                            "baseUrl": "http://127.0.0.1:{0}/v1".format(port),
                            "api": "openai-completions",
                            "apiKey": "${MLX_AGENT_API_KEY}",
                            "models": [{"id": repo, "name": repo}],
                        }
                    }
                }
            }, indent=2),
            "# agent ref: mlx-agent/{0}".format(repo),
        ])
    return "unknown target: {0}".format(target)
