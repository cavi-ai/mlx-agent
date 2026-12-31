"""Confirmation-gated launcher for local MLX serving runtimes.

Receipt-owned launches use the wire-style preview -> confirm -> receipt
flow. The protected-service foreground entry point delegates lifecycle to
its existing service manager. Serve never
installs runtimes, never downloads models, binds only to 127.0.0.1, and stops
only processes that it started itself, verified against their receipts.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import secrets
import time
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .identity_pass import recheck_bound_identity
from .model_doctor import scan_wired_configs
from .process_table import group as live_group
from .serving_plan import bind_start_policy, preview_hash, receipt_fields
from .transactions import _atomic_in_directory, _target_locks
from .wiring import require_secret_free_config, validate_health_endpoint


SERVE_RECEIPT_SCHEMA_VERSION = "1.0"
SERVE_RECEIPT_KIND = "serve"
MAX_TOKENS_MIN, MAX_TOKENS_MAX, MAX_TOKENS_DEFAULT = 256, 1_048_576, 8192
SSD_MOE_EXPERT_MEMORY_GB_MIN, SSD_MOE_EXPERT_MEMORY_GB_MAX = 0.1, 4096.0
PORT_MIN, PORT_MAX = 1, 65535
READINESS_DEADLINE_DEFAULT = 60.0
STOP_DEADLINE_SECONDS = 10.0
SPLASH_STOP_DEADLINE_SECONDS = 20.0
MAX_RECEIPTS = 50

_RECIPES_PATH = Path(__file__).resolve().parent / "resources" / "serve-recipes.json"
_CHAT_BACKENDS = {"mlx_lm": "mlx-lm", "mlx-vlm": "mlx-vlm"}


class ServeError(RuntimeError):
    """Classified serve failure safe to surface in a result envelope."""

    def __init__(self, code, message, remediation, data=None):
        super().__init__(message)
        self.code = code
        self.remediation = remediation
        self.data = data or {}


def load_recipes(path=None):
    location = Path(path) if path is not None else _RECIPES_PATH
    value = json.loads(location.read_text(encoding="utf-8"))
    recipes = value.get("recipes")
    if not isinstance(recipes, dict) or not recipes:
        raise ValueError("serve recipe table is missing its recipes")
    for name, recipe in recipes.items():
        for key in ("executable", "argv", "default_port", "readiness", "install_hint"):
            if key not in recipe:
                raise ValueError("serve recipe {0} is missing {1}".format(name, key))
    return recipes


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _preview_hash(plan):
    return preview_hash(plan)


def receipts_root(root=None):
    base = Path(root) if root is not None else Path.cwd()
    return base / ".mlx-agent-receipts" / "serve"


def _model_type(location):
    """The model_type a local config.json declares, or None."""
    try:
        path = Path(location) / "config.json"
        if path.stat().st_size > 1024 * 1024:
            return None
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None
    return config.get("model_type") if isinstance(config, dict) else None


def _local_weight_evidence(path):
    """Describe only locally declared weight facts; never resolve or fetch a repo."""
    root = Path(path)
    try:
        location = root / "config.json"
        if location.stat().st_size > 1024 * 1024:
            return {}
        raw = location.read_bytes()
        config = json.loads(raw)
        if not isinstance(config, dict):
            return {}
        evidence = {"model_config_fingerprint": hashlib.sha256(raw).hexdigest()}
        if any(root.glob("*.safetensors")):
            evidence["weight_format"] = "safetensors"
        quantization = config.get("quantization")
        if isinstance(quantization, dict):
            mode = quantization.get("mode", "affine")
            if mode not in ("affine", "mxfp4", "mxfp8", "nvfp4"):
                mode = "quantized"
            if config.get("vq_modules") or config.get("vq_ple"):
                description = "VQ + per-tensor " + mode
            elif any(isinstance(value, dict) for value in quantization.values()):
                description = "per-tensor " + mode
            else:
                bits = quantization.get("bits")
                description = mode + (" {}-bit".format(bits) if type(bits) is int and 1 <= bits <= 16 else "")
            evidence["weight_quantization"] = description
        return evidence
    except (OSError, ValueError):
        return {}


class ServeBackends:
    """Share installed capabilities across roles in one planning operation."""

    def __init__(self, manifests=None, root=None):
        self._manifests = manifests
        self._root = root
        self._registries = {}

    def for_runtime(self, runtime):
        from .backends import load_manifests, load_registries

        if self._manifests is None:
            self._manifests = load_manifests()
        manifests = self._manifests
        # Task classification needs every category, including competing chat types.
        if runtime not in ("auto", "tasks"):
            backend = _CHAT_BACKENDS.get(runtime)
            manifests = {backend: manifests[backend]} if backend in manifests else {}

        # Keep successful probes if an unrelated backend fails for another role.
        for name, manifest in manifests.items():
            if name not in self._registries:
                self._registries.update(load_registries({name: manifest}, root=self._root))
        return manifests, {name: self._registries[name] for name in manifests}


def load_serve_backends(runtime="auto"):
    """Inspect the backends needed for one standalone plan."""
    return ServeBackends().for_runtime(runtime)


def resolve_serve_runtime(repo, path, runtime, recipes, hf_cache=None,
                          manifests=None, registries=None, backend_root=None):
    """Select a declared local loader and its isolated executable; never fetch or import model code."""
    from .backends import backend_target, choose_backend, load_manifests, lookup
    from .convert import cached_snapshot

    if registries is None:
        manifests, registries = ServeBackends(manifests, backend_root).for_runtime(runtime)
    elif manifests is None:
        manifests = load_manifests()
    local = Path(path).expanduser() if path else cached_snapshot(repo, hf_cache) if repo else None
    config = {}
    try:
        location = local / "config.json"
        if location.stat().st_size > 1024 * 1024:
            raise ValueError("config too large")
        config = json.loads(location.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("config must be an object")
    except (AttributeError, OSError, ValueError, TypeError):
        config = {}
        if runtime == "auto":
            raise ServeError("model_config_unavailable", "Automatic runtime selection needs a readable local config.json.",
                             "Select a downloaded local model or explicitly review its serving runtime.") from None
    if runtime == "splash":
        from .splash_runtime import SplashError, installed_runtime, read_target
        try:
            if local is None:
                raise SplashError("model_not_local", "Splash serves local files or a cached repository only.",
                                  "Pass --path to local weights, or --repo for a model in the Hugging Face cache.")
            read_target(local)
            return "splash", installed_runtime()["launcher"]
        except SplashError as error:
            raise ServeError(error.code, str(error), error.remediation) from error
    if runtime == "strata" or (runtime == "auto" and config.get("serving_runtime") == "strata"):
        from .strata_runtime import StrataError, installed_runtime, read_model
        try:
            if path is None:
                raise StrataError("strata_model_required", "Strata serves prepared local GGUF profiles only.")
            read_model(path)
            return "strata", installed_runtime()["python"]
        except StrataError as error:
            raise ServeError(error.code, str(error), error.remediation) from error
    if runtime in ("auto", "tasks"):
        from .task_serving import resolve_model
        try:
            _, executable, _ = resolve_model(local, manifests, registries, backend_root, capture=False)
            return "tasks", executable
        except ServeError as error:
            if runtime == "tasks" or error.code != "unsupported_runtime":
                raise
    hits = lookup(config.get("model_type"), manifests, registries) if config.get("model_type") else []
    if runtime == "auto":
        backend = choose_backend(hits, "text_llm", "vision_config" in config)
        if backend not in ("mlx-lm", "mlx-vlm"):
            raise ServeError("unsupported_runtime", "No declared serving backend implements this model architecture.",
                             "Install a backend with a vetted model adapter; remote runtime code is never executed.")
        runtime = "mlx_lm" if backend == "mlx-lm" else backend
    else:
        backend = _CHAT_BACKENDS.get(runtime, runtime)
        if runtime in _CHAT_BACKENDS and backend not in manifests:
            raise ServeError("manifest_invalid", "Missing backend manifest for {0}.".format(backend),
                             "Restore the backend manifest under resources/backends and preview again.")
        if config.get("model_type") and not any(hit["backend"] == backend for hit in hits):
            raise ServeError("unsupported_runtime", "The selected runtime does not implement this model architecture.",
                             "Review a fresh serve plan with --runtime auto.")
    recipe = recipes.get(runtime)
    if recipe is None:
        raise ServeError("unsupported_runtime", "No serving recipe exists for this runtime.", "Choose a declared serving runtime.")
    manifest = manifests[backend]
    if not manifest["builtin"] and not registries.get(backend, {}).get("installed"):
        raise ServeError("runtime_not_installed", "The declared {0} backend is not installed.".format(backend),
                         "Preview and confirm backend install {0}, then review serving again.".format(backend))
    # Optional backends are deliberately outside PATH. Bind the exact reviewed
    # executable into both eager and JIT plans instead of changing global PATH.
    executable = recipe["executable"] if manifest["builtin"] else str(
        backend_target(manifest, backend_root) / "bin" / recipe["executable"])
    return runtime, executable


def _adapter_evidence(path):
    from .lora import adapter_identity
    try:
        local = Path(path).expanduser().absolute()
        identity = adapter_identity(local)
    except (TypeError, ValueError, OSError):
        identity = None
    if identity is None:
        raise ServeError("invalid_adapter", "Adapter files are missing, invalid or linked.",
                         "Select a completed adapter with adapter_config.json and adapters.safetensors.")
    return str(local), identity


def valid_ssd_moe_expert_memory_gb(value):
    return (not isinstance(value, bool)
            and isinstance(value, (int, float))
            and SSD_MOE_EXPERT_MEMORY_GB_MIN <= value <= SSD_MOE_EXPERT_MEMORY_GB_MAX)


def _validate_runtime_options(runtime, *, thinking, jit, splash_tuning, splash_draft_model,
                              splash_max_memory_gb, splash_max_context_tokens, splash_chat_template,
                              ssd_moe_expert_memory_gb, shared_prefix_cache_mib, api_key_file,
                              adapter_path, training_receipt, m5_prefill, prompt_lookup,
                              vision_cache, system_prompt):
    """Check runtime-incompatible launch options before resolving files or credentials."""
    splash_tuning = {key: value for key, value in (splash_tuning or {}).items() if value is not None}
    if runtime != "splash" and (splash_draft_model is not None or splash_max_memory_gb is not None
                                or splash_max_context_tokens is not None or splash_tuning
                                or splash_chat_template is not None):
        raise ServeError("invalid_arguments", "Splash options require the Splash runtime.", "Use --runtime splash.")
    if thinking == "off" and "splash_reasoning_effort" in splash_tuning:
        raise ServeError("invalid_arguments", "Splash refuses a reasoning effort together with --thinking off.",
                         "Use --splash-reasoning-effort none instead of --thinking off.")
    if ssd_moe_expert_memory_gb is not None:
        if not valid_ssd_moe_expert_memory_gb(ssd_moe_expert_memory_gb):
            raise ServeError(
                "invalid_arguments",
                "SSD-MoE expert memory budget must be a finite number between 0.1 and 4096 GB.",
                "Pass --ssd-moe-expert-memory-gb between 0.1 and 4096.",
            )
        if runtime != "mlx_lm":
            raise ServeError(
                "invalid_arguments",
                "SSD-MoE expert tiering requires the MLX-LM runtime.",
                "Use --runtime mlx_lm (or auto for an MLX-LM model), or omit --ssd-moe-expert-memory-gb.",
            )
        if type(jit) is not bool or not jit:
            raise ServeError(
                "jit_required",
                "SSD-MoE expert tiering requires a JIT endpoint.",
                "Pass --jit with --ssd-moe-expert-memory-gb.",
            )
        if (adapter_path is not None or training_receipt is not None or m5_prefill or prompt_lookup
                or vision_cache or shared_prefix_cache_mib is not None):
            raise ServeError(
                "invalid_arguments",
                "SSD-MoE expert tiering cannot be combined with adapters, training receipts, M5 prefill, prompt lookup, vision cache, or shared prefix cache.",
                "Remove conflicting runtime options or omit --ssd-moe-expert-memory-gb.",
            )
    if shared_prefix_cache_mib is not None:
        if (type(shared_prefix_cache_mib) is not int or not 16 <= shared_prefix_cache_mib <= 2048
                or runtime != "mlx_lm" or not jit or api_key_file is None or m5_prefill or prompt_lookup
                or vision_cache or system_prompt is not None or adapter_path is not None or training_receipt is not None):
            raise ServeError("invalid_arguments", "Shared prefixes require a keyed MLX-LM JIT endpoint and a 16–2048 MiB budget.",
                             "Use an API key file and remove incompatible runtime options.")
    return splash_tuning


def plan_start(repo=None, runtime=None, recipes=None, port=None, max_tokens=MAX_TOKENS_DEFAULT,
               adapter_path=None, path=None, jit=False, receipts_dir=None, hf_cache=None, memory_policy=None,
               runtime_executable=None, strata_speculation=False, strata_decoding=None,
               strata_expert_memory_gb=None, strata_context_tokens=None, training_receipt=None, thinking="default",
               m5_prefill=False, prompt_lookup=False, vision_cache=False, api_key_file=None, api_key_sha256=None,
               system_prompt=None, default_temperature=None, default_top_p=None, shared_prefix_cache_mib=None,
               splash_draft_model=None, splash_max_memory_gb=None, splash_max_context_tokens=None,
               splash_tuning=None, splash_chat_template=None, ssd_moe_expert_memory_gb=None,
               reuse_existing=False, *, prefix_cache_gib=None, serial_prefix_scheduling=False,
               adaptive_prefix_scheduling=False, auto_prefix_scheduling=False, capacity_prefix_scheduling=False,
               default_top_k=None, default_min_p=None, default_repetition_penalty=None,
               default_presence_penalty=None, default_frequency_penalty=None, default_seed=None,
               manifests=None, registries=None, policy=None):
    """Render the start plan and local file identities without side effects."""
    fields = bind_start_policy(
        policy,
        repo=repo, runtime=runtime, recipes=recipes, port=port, max_tokens=max_tokens,
        adapter_path=adapter_path, path=path, jit=jit, receipts_dir=receipts_dir, hf_cache=hf_cache,
        memory_policy=memory_policy, runtime_executable=runtime_executable,
        strata_speculation=strata_speculation, strata_decoding=strata_decoding,
        strata_expert_memory_gb=strata_expert_memory_gb, strata_context_tokens=strata_context_tokens,
        training_receipt=training_receipt, thinking=thinking, m5_prefill=m5_prefill,
        prompt_lookup=prompt_lookup, vision_cache=vision_cache, api_key_file=api_key_file,
        api_key_sha256=api_key_sha256, system_prompt=system_prompt,
        default_temperature=default_temperature, default_top_p=default_top_p,
        shared_prefix_cache_mib=shared_prefix_cache_mib, splash_draft_model=splash_draft_model,
        splash_max_memory_gb=splash_max_memory_gb, splash_max_context_tokens=splash_max_context_tokens,
        splash_tuning=splash_tuning, splash_chat_template=splash_chat_template,
        ssd_moe_expert_memory_gb=ssd_moe_expert_memory_gb, reuse_existing=reuse_existing,
        prefix_cache_gib=prefix_cache_gib, serial_prefix_scheduling=serial_prefix_scheduling,
        adaptive_prefix_scheduling=adaptive_prefix_scheduling,
        auto_prefix_scheduling=auto_prefix_scheduling,
        capacity_prefix_scheduling=capacity_prefix_scheduling, default_top_k=default_top_k,
        default_min_p=default_min_p, default_repetition_penalty=default_repetition_penalty,
        default_presence_penalty=default_presence_penalty,
        default_frequency_penalty=default_frequency_penalty, default_seed=default_seed,
        manifests=manifests, registries=registries,
    )
    repo = fields["repo"]
    runtime = fields["runtime"]
    recipes = fields["recipes"]
    port = fields["port"]
    max_tokens = fields["max_tokens"]
    adapter_path = fields["adapter_path"]
    path = fields["path"]
    jit = fields["jit"]
    receipts_dir = fields["receipts_dir"]
    hf_cache = fields["hf_cache"]
    memory_policy = fields["memory_policy"]
    runtime_executable = fields["runtime_executable"]
    strata_speculation = fields["strata_speculation"]
    strata_decoding = fields["strata_decoding"]
    strata_expert_memory_gb = fields["strata_expert_memory_gb"]
    strata_context_tokens = fields["strata_context_tokens"]
    training_receipt = fields["training_receipt"]
    thinking = fields["thinking"]
    m5_prefill = fields["m5_prefill"]
    prompt_lookup = fields["prompt_lookup"]
    vision_cache = fields["vision_cache"]
    api_key_file = fields["api_key_file"]
    api_key_sha256 = fields["api_key_sha256"]
    system_prompt = fields["system_prompt"]
    default_temperature = fields["default_temperature"]
    default_top_p = fields["default_top_p"]
    shared_prefix_cache_mib = fields["shared_prefix_cache_mib"]
    splash_draft_model = fields["splash_draft_model"]
    splash_max_memory_gb = fields["splash_max_memory_gb"]
    splash_max_context_tokens = fields["splash_max_context_tokens"]
    splash_tuning = fields["splash_tuning"]
    splash_chat_template = fields["splash_chat_template"]
    ssd_moe_expert_memory_gb = fields["ssd_moe_expert_memory_gb"]
    reuse_existing = fields["reuse_existing"]
    prefix_cache_gib = fields["prefix_cache_gib"]
    serial_prefix_scheduling = fields["serial_prefix_scheduling"]
    adaptive_prefix_scheduling = fields["adaptive_prefix_scheduling"]
    auto_prefix_scheduling = fields["auto_prefix_scheduling"]
    capacity_prefix_scheduling = fields["capacity_prefix_scheduling"]
    default_top_k = fields["default_top_k"]
    default_min_p = fields["default_min_p"]
    default_repetition_penalty = fields["default_repetition_penalty"]
    default_presence_penalty = fields["default_presence_penalty"]
    default_frequency_penalty = fields["default_frequency_penalty"]
    default_seed = fields["default_seed"]
    manifests = fields["manifests"]
    registries = fields["registries"]
    prefix_mode = None
    for mode, enabled in (("serial", serial_prefix_scheduling), ("adaptive", adaptive_prefix_scheduling),
                          ("auto", auto_prefix_scheduling), ("capacity", capacity_prefix_scheduling)):
        if type(enabled) is not bool or (enabled and (prefix_mode or shared_prefix_cache_mib is None)):
            raise ServeError("invalid_arguments",
                             f"{mode.capitalize()} prefix scheduling requires a shared cache and a single scheduling mode.",
                             f"Use --{mode}-prefix-scheduling with --shared-prefix-cache-mib and omit other scheduling flags.")
        if enabled:
            prefix_mode = mode
    splash_tuning = _validate_runtime_options(
        runtime, thinking=thinking, jit=jit, splash_tuning=splash_tuning, splash_draft_model=splash_draft_model,
        splash_max_memory_gb=splash_max_memory_gb, splash_max_context_tokens=splash_max_context_tokens,
        splash_chat_template=splash_chat_template, ssd_moe_expert_memory_gb=ssd_moe_expert_memory_gb,
        shared_prefix_cache_mib=shared_prefix_cache_mib, api_key_file=api_key_file, adapter_path=adapter_path,
        training_receipt=training_receipt, m5_prefill=m5_prefill, prompt_lookup=prompt_lookup,
        vision_cache=vision_cache, system_prompt=system_prompt,
    )
    access = None
    if api_key_file is not None:
        if api_key_sha256 is not None:
            raise ServeError("invalid_arguments", "Select one API key source.", "Use a private key file or a verification digest.")
        try:
            from .inference_auth import configuration_digest
            digest = configuration_digest(key_file=api_key_file)
            api_key_sha256 = digest
            access = {"access_key_file": str(Path(api_key_file).absolute()), "access_key_sha256": digest}
        except (OSError, ValueError, TypeError):
            raise ServeError("invalid_access_key", "The serving key file is unavailable or not private.",
                             "Use an owned mode-0600 regular file containing a 32–256 character API key.") from None
    if api_key_sha256 is not None:
        from .inference_auth import validate_digest
        try:
            validate_digest(api_key_sha256)
        except ValueError as error:
            raise ServeError("invalid_arguments", str(error), "Use a valid SHA-256 verification digest.") from error
        if not jit and runtime != "tasks":
            raise ServeError("jit_required", "Authenticated serving requires a supervised endpoint.", "Use --jit.")
    if splash_tuning.get("splash_project_cache") is not None and (not jit or api_key_sha256 is None):
        raise ServeError("invalid_arguments", "A Splash project cache requires a keyed JIT endpoint.",
                         "Use --jit and an API key file or digest.")
    if prefix_cache_gib is not None and (type(prefix_cache_gib) is not int or not 1 <= prefix_cache_gib <= 64
                                        or runtime != "mlx-vlm" or not jit):
        raise ServeError("invalid_arguments", "Prefix caching requires a JIT MLX-VLM endpoint and a 1–64 GiB budget.",
                         "Use --runtime auto or mlx-vlm with --jit, or omit --prefix-cache-gib.")
    if port is None and reuse_existing:
        port = _pick_ephemeral_port()
    from .serving_plan import request_defaults_from_plan
    defaults = {
        "system_prompt": system_prompt,
        "default_temperature": default_temperature,
        "default_top_p": default_top_p,
        "default_top_k": default_top_k,
        "default_min_p": default_min_p,
        "default_repetition_penalty": default_repetition_penalty,
        "default_presence_penalty": default_presence_penalty,
        "default_frequency_penalty": default_frequency_penalty,
        "default_seed": default_seed,
    }
    if runtime == "tasks":
        if (adapter_path is not None or training_receipt is not None or m5_prefill or prompt_lookup or vision_cache
                or strata_decoding is not None or strata_speculation or strata_expert_memory_gb is not None
                or strata_context_tokens is not None or thinking != "default"
                or any(value is not None for value in defaults.values())):
            raise ServeError("invalid_arguments", "Task endpoints accept local models and their memory policy.", "Remove chat, adapter and Strata options.")
        from .task_serving import plan_start as plan_task_endpoint
        plan = plan_task_endpoint(repo, path, port, receipts_dir, hf_cache, memory_policy,
                                  manifests=manifests, registries=registries)
        return _authenticated_plan(plan, api_key_sha256, access)
    try:
        request_defaults = request_defaults_from_plan(defaults)
    except ValueError as error:
        raise ServeError('invalid_arguments', str(error), 'Review the request defaults.') from None
    if request_defaults and not jit:
        raise ServeError('invalid_arguments', 'Request defaults require a managed chat gateway.',
                         'Use --jit with a text or vision runtime.')
    if thinking not in ("default", "off"):
        raise ServeError("invalid_arguments", "thinking must be default or off.", "Pass --thinking off or omit it.")
    if type(m5_prefill) is not bool or (m5_prefill and runtime != "mlx_lm"):
        raise ServeError("invalid_arguments", "M5 prompt acceleration requires MLX-LM.",
                         "Use --runtime auto or mlx_lm, or omit --m5-prefill.")
    if type(prompt_lookup) is not bool or (prompt_lookup and runtime != "mlx_lm"):
        raise ServeError("invalid_arguments", "Code-edit acceleration requires MLX-LM.",
                         "Use --runtime auto or mlx_lm, or omit --prompt-lookup.")
    if type(vision_cache) is not bool or (vision_cache and runtime != "mlx-vlm"):
        raise ServeError("invalid_arguments", "Vision feature reuse requires MLX-VLM.",
                         "Use --runtime auto or mlx-vlm, or omit --vision-cache.")
    binding = None
    if training_receipt is not None:
        if repo is not None or path is not None or adapter_path is not None:
            raise ServeError("invalid_arguments", "A training receipt selects its own base model and adapter.",
                             "Use --training-receipt without --repo, --path or --adapter-path.")
        if runtime != "mlx_lm":
            raise ServeError("unsupported_runtime", "Text training receipts require the MLX-LM serving runtime.",
                             "Use --runtime auto or mlx_lm.")
        try:
            from .training_artifacts import read_trained_adapter
            _, binding = read_trained_adapter(training_receipt)
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ServeError("invalid_training_receipt", str(error), "Select a completed receipt whose base and adapter files are unchanged.") from error
        path, adapter_path = binding["base_path"], binding["adapter_path"]
    if memory_policy is not None:
        from .memory_policy import PolicyRejected, enforce_launch, validate
        try:
            memory_policy = validate(memory_policy)
            enforce_launch(memory_policy, runtime, jit)
        except PolicyRejected as error:
            raise ServeError(error.code, str(error), error.remediation) from error
        except ValueError as error:
            raise ServeError("invalid_arguments", str(error), "Correct the memory policy.") from error
    has_repo = isinstance(repo, str) and bool(repo.strip())
    has_path = isinstance(path, str) and bool(path.strip())
    if has_repo == has_path:
        raise ServeError(
            "invalid_arguments",
            "serve requires exactly one of a repository identifier or a local path.",
            "Pass --repo as publisher/model from the Hugging Face cache, or --path to a local model directory.",
        )
    if has_repo and "/" not in repo:
        raise ServeError(
            "invalid_repo",
            "serve requires a publisher/model repository identifier.",
            "Pass --repo as publisher/model exactly as it appears in the Hugging Face cache.",
        )
    local_path = None
    if has_path:
        local_path = os.path.abspath(os.path.expanduser(path.strip()))
    recipe = recipes.get(runtime)
    if recipe is None:
        raise ServeError(
            "unsupported_runtime",
            "serve does not launch the {0} runtime.".format(runtime),
            "Ollama and LM Studio manage their own servers; serve supports: {0}.".format(
                ", ".join(sorted(recipes))
            ),
        )
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        raise ServeError(
            "invalid_arguments", "max_tokens must be an integer.",
            "Pass --max-tokens between {0} and {1}.".format(MAX_TOKENS_MIN, MAX_TOKENS_MAX),
        )
    if not MAX_TOKENS_MIN <= max_tokens <= MAX_TOKENS_MAX:
        raise ServeError(
            "invalid_arguments",
            "max_tokens is outside {0}-{1}.".format(MAX_TOKENS_MIN, MAX_TOKENS_MAX),
            "Pass a bounded --max-tokens value.",
        )
    selected_port = recipe["default_port"] if port is None else port
    if not isinstance(selected_port, int) or isinstance(selected_port, bool):
        raise ServeError(
            "invalid_arguments", "port must be an integer.",
            "Pass --port between {0} and {1}.".format(PORT_MIN, PORT_MAX),
        )
    if not PORT_MIN <= selected_port <= PORT_MAX:
        raise ServeError(
            "invalid_arguments",
            "port is outside {0}-{1}.".format(PORT_MIN, PORT_MAX),
            "Pass a valid loopback port.",
        )
    if adapter_path is not None and not recipe.get("adapter_argv"):
        raise ServeError(
            "unsupported_runtime",
            "The {0} recipe does not support adapter serving.".format(runtime),
            "Serve adapters with a runtime whose recipe declares adapter support.",
        )
    adapter_identity = None
    if adapter_path is not None:
        adapter_path, adapter_identity = _adapter_evidence(adapter_path)
    model_value = repo.strip() if has_repo else local_path
    if runtime == "mlx-vlm" and has_repo and not jit:
        from .convert import cached_snapshot
        snapshot = cached_snapshot(model_value, hf_cache)
        if snapshot is not None:
            model_value = str(snapshot.absolute())
    values = {
        "executable": runtime_executable or recipe["executable"],
        "repo": model_value,
        "port": str(selected_port),
        "max_tokens": str(max_tokens),
        "runtime_adapter": str(Path(__file__).with_name("strata_runtime.py").resolve()),
    }
    if shared_prefix_cache_mib is not None:
        resolved = shutil.which(values['executable'])
        if resolved is None:
            raise ServeError('runtime_not_installed', 'The MLX-LM runtime is unavailable.', 'Install a supported runtime.')
        values['executable'] = str(Path(resolved).resolve())
    contribution = None
    if runtime != "strata" and (strata_expert_memory_gb is not None or strata_context_tokens is not None or strata_decoding is not None):
        raise ServeError("invalid_arguments", "Strata memory controls require the Strata runtime.",
                         "Select a prepared local Strata profile.")
    if runtime == "strata":
        from .strata_runtime import StrataError, plan_contribution
        try:
            contribution = plan_contribution(local_path, has_path, adapter_path, strata_speculation, strata_decoding,
                                             strata_context_tokens, strata_expert_memory_gb, memory_policy, runtime_executable)
        except StrataError as error:
            raise ServeError(error.code, str(error), error.remediation) from error
    if runtime == "splash":
        from .splash_runtime import SplashError, plan_contribution
        try:
            contribution = plan_contribution(local_path, has_repo, repo, hf_cache, adapter_path, jit, runtime_executable,
                                             splash_draft_model, splash_max_memory_gb, splash_max_context_tokens,
                                             splash_tuning, splash_chat_template)
        except SplashError as error:
            raise ServeError(error.code, str(error), error.remediation) from error
    if contribution is not None:
        contribution.apply_values(values)
    argv = [part.format(**values) for part in recipe["argv"]]
    if contribution is not None:
        contribution.extend_argv(argv)
    if adapter_path is not None:
        argv.extend(
            part.format(adapter_path=str(adapter_path)) for part in recipe["adapter_argv"]
        )
    if thinking == "off" and recipe.get("thinking_off_argv"):
        # Literal arguments: the chat-template JSON is not a format template.
        argv.extend(recipe["thinking_off_argv"])
    native_argv = argv[:]
    prefill_kernel = None
    if m5_prefill:
        from .prefill_runtime import can_wrap_runtime, identity
        prefill_kernel = identity()
        prefill_kernel.update(adapter_enabled=can_wrap_runtime(values["executable"]),
                              runtime_executable=values["executable"])
        if prefill_kernel["adapter_enabled"]:
            argv = [sys.executable, str(Path(__file__).with_name("prefill_runtime.py").resolve()),
                    "--expected-kernel-fingerprint", prefill_kernel["fingerprint"]] + argv[1:]
    decode_profile = None
    if prompt_lookup:
        from .prompt_lookup_runtime import can_wrap_runtime, identity
        decode_profile = identity()
        decode_profile.update(adapter_enabled=can_wrap_runtime(values["executable"]),
                              runtime_executable=values["executable"])
        if decode_profile["adapter_enabled"]:
            argv = [sys.executable, str(Path(__file__).with_name("prompt_lookup_runtime.py").resolve()),
                    "--expected-decode-fingerprint", decode_profile["fingerprint"]]
            if prefill_kernel is not None and prefill_kernel["adapter_enabled"]:
                argv += ["--m5-prefill-fingerprint", prefill_kernel["fingerprint"]]
            argv += native_argv[1:]
    vision_profile = None
    prompt_format = None
    eager_vision = runtime == "mlx-vlm" and not jit
    if runtime == "mlx-vlm":
        from .backends import normalize_type
        from .convert import cached_snapshot
        location = local_path or (cached_snapshot(repo.strip(), hf_cache) if has_repo else None)
        if normalize_type(_model_type(location)) == "moondream3":
            prompt_format = "moondream3"
    if eager_vision or vision_cache or prompt_format:
        from .vision_runtime import MOONDREAM3_PROCESSOR_SOURCE, available, identity
        profile = identity(values["executable"])
        feature_cache = vision_cache and available(profile)
        if vision_cache:
            profile["adapter_enabled"] = feature_cache
            vision_profile = profile
        if prompt_format and profile["runtime_python"] is None:
            raise ServeError("unsupported_runtime", "Moondream3 needs the managed MLX-VLM runtime.",
                             "Install it first: mlx-agent backend install mlx-vlm.")
        if eager_vision and MOONDREAM3_PROCESSOR_SOURCE in profile["runtime_sources"]:
            prompt_format = "moondream3"
        if feature_cache or prompt_format:
            argv = ([profile["runtime_python"], "-I", "-B",
                     str(Path(__file__).with_name("vision_runtime.py").resolve()),
                     "--runtime-executable", values["executable"],
                     "--expected-vision-fingerprint", profile["fingerprint"]]
                    + (["--feature-cache"] if feature_cache else [])
                    + (["--prompt-format", prompt_format] if prompt_format else [])
                    + native_argv[1:])
    readiness = recipe["readiness"]
    if has_path:
        readiness = recipe.get("path_readiness", readiness)
    plan = {
        "repo": repo.strip() if has_repo else None,
        "path": local_path,
        "runtime": runtime,
        "port": selected_port,
        "max_tokens": max_tokens,
        "adapter_path": str(adapter_path) if adapter_path is not None else None,
        "argv": argv,
        "readiness": readiness.format(port=selected_port),
        "bind": "127.0.0.1",
    }
    if shared_prefix_cache_mib is not None:
        from .private_serve import runtime_python
        from .shared_prefix_cache import identity as prefix_identity
        try:
            plan['shared_prefix_cache'] = {'mib': shared_prefix_cache_mib,
                                           'runtime': prefix_identity(runtime_python(values['executable']))}
            if prefix_mode:
                plan['shared_prefix_cache']['scheduling'] = prefix_mode
        except (OSError, ValueError, subprocess.SubprocessError, KeyError) as error:
            raise ServeError('unsupported_runtime', 'Shared prefixes require the supported MLX-LM build.',
                             'Use the reviewed runtime or omit the shared prefix option.') from error
    if prefix_cache_gib is not None:
        plan["prefix_cache"] = {"gib": prefix_cache_gib}
    if contribution is not None:
        contribution.apply_fields(plan)
    elif has_path:
        plan.update(_local_weight_evidence(local_path))
    if prefill_kernel is not None:
        plan["prefill_kernel"] = prefill_kernel
    if decode_profile is not None:
        plan["decode_profile"] = decode_profile
    if vision_profile is not None:
        plan["vision_profile"] = vision_profile
    if adapter_path is not None:
        plan["adapter_identity"] = adapter_identity
    if thinking == "off":
        plan["thinking"] = "off" if recipe.get("thinking_off_argv") else "unsupported"
    if request_defaults:
        plan['request_defaults'] = request_defaults
    if binding is not None:
        plan["training_binding"] = binding
    if jit:
        from .convert import cached_snapshot
        from .jit_serve import model_fingerprint
        local = Path(local_path) if local_path else cached_snapshot(repo.strip(), hf_cache)
        if local is None or not local.is_dir():
            raise ServeError("model_not_local", "JIT requires existing local model files.",
                             "Select an existing local model directory; serving never downloads weights.")
        local = local.resolve()
        if ssd_moe_expert_memory_gb is not None:
            from .ssd_moe_index import (
                BYTES_PER_GIB,
                SafeTensorsExpertIndex,
                SsdMoeIndexError,
                plan_ssd_moe_budget,
            )
            from .ssd_moe_runtime import can_wrap_runtime, identity
            from .ssd_moe_streamer import DEFAULT_IO_WORKERS

            allow_hf_cache_symlinks = bool(has_repo)
            try:
                index = SafeTensorsExpertIndex.from_directory(
                    str(local),
                    allow_symlinks=False,
                    allow_hf_cache_symlinks=allow_hf_cache_symlinks,
                )
            except SsdMoeIndexError as error:
                raise ServeError(
                    "ssd_moe_index_error",
                    str(error),
                    "Point --path or --repo at a valid local SafeTensors MoE checkpoint.",
                ) from error

            if index.layout == "none" or index.expert_pool_bytes <= 0 or index.total_expert_slots <= 0:
                raise ServeError(
                    "ssd_moe_not_moe",
                    "The selected checkpoint contains no routed MoE expert tensors.",
                    "Omit --ssd-moe-expert-memory-gb for dense checkpoints, or select a MoE checkpoint.",
                )
            if index.additive_expert_bias is not None:
                raise ServeError(
                    "ssd_moe_unsupported_checkpoint",
                    f"SSD-MoE does not support additive expert bias {index.additive_expert_bias!r}.",
                    "Start the model without --ssd-moe-expert-memory-gb.",
                )

            expert_memory_gb = float(ssd_moe_expert_memory_gb)
            expert_memory_bytes = int(round(expert_memory_gb * BYTES_PER_GIB))
            tier_plan = plan_ssd_moe_budget(
                index,
                usable_ram_bytes=index.pinned_dense_bytes + expert_memory_bytes,
                kv_reserve_bytes=0,
                safety_headroom_bytes=0,
            )
            if tier_plan.tier == "insufficient_ram":
                raise ServeError(
                    "insufficient_ram",
                    tier_plan.reason,
                    "Increase --ssd-moe-expert-memory-gb so at least one active set of routed experts fits in RAM.",
                    data={"tier_plan": tier_plan.to_dict()},
                )

            expert_cache_bytes = min(expert_memory_bytes, index.expert_pool_bytes)
            # One I/O-sized batch can retain both raw buffers and MLX tensors
            # alongside cached weights until its expert outputs are evaluated.
            experts_per_batch = min(DEFAULT_IO_WORKERS, index.num_experts_per_layer)
            expert_staging_bytes = 2 * experts_per_batch * index.max_expert_bytes
            profile = dict(identity())
            profile.update(
                adapter_enabled=bool(can_wrap_runtime(values["executable"])),
                runtime_executable=values["executable"],
                expert_memory_gb=expert_memory_gb,
                expert_memory_bytes=expert_memory_bytes,
                pinned_dense_bytes=index.pinned_dense_bytes,
                expert_pool_bytes=index.expert_pool_bytes,
                expert_staging_bytes=expert_staging_bytes,
                estimated_resident_bytes=index.pinned_dense_bytes + expert_cache_bytes + expert_staging_bytes,
                coverage_ratio=round(tier_plan.coverage_ratio, 6),
                tier=tier_plan.tier,
                layout=index.layout,
                num_layers=index.num_layers,
                num_experts=index.num_experts_per_layer,
                allow_hf_cache_symlinks=allow_hf_cache_symlinks,
            )
            plan["ssd_moe_profile"] = profile
            if profile["adapter_enabled"]:
                argv = (
                    [
                        sys.executable,
                        str(Path(__file__).with_name("ssd_moe_runtime.py").resolve()),
                        "--expected-ssd-moe-fingerprint", profile["fingerprint"],
                        "--ssd-moe-expert-memory-bytes", str(profile["expert_memory_bytes"]),
                    ]
                    + (["--ssd-moe-allow-hf-cache-symlinks"] if allow_hf_cache_symlinks else [])
                    + argv[1:]
                )
        worker = list(argv)
        if contribution is None or not contribution.retarget_worker(worker):
            worker[worker.index("--model") + 1] = str(local)
        worker[worker.index("--port") + 1] = "{worker_port}"
        # Both supported runtimes expose --host. The VLM default binds all
        # interfaces, so explicitly fence the private worker to loopback.
        if "--host" not in worker:
            worker.extend(["--host", "127.0.0.1"])
        root = receipts_root(receipts_dir).absolute()
        if splash_tuning.get("splash_project_cache") is not None:
            from .splash_runtime import project_cache_directory
            binding_keys = ("splash_runtime_fingerprint", "splash_model_fingerprint", "splash_draft_fingerprint",
                            "splash_chat_template_sha256", "weight_format", "splash_cached_states", "splash_kv_format",
                            "splash_max_context_tokens")
            cache_dir = project_cache_directory(root, splash_tuning["splash_project_cache"], api_key_sha256,
                                                {**{key: plan.get(key) for key in binding_keys}, "port": selected_port})
            worker.extend(["--cache-dir", cache_dir])
            plan["splash_project_cache_dir"] = cache_dir
        plan.update(jit=True, local_path=str(local), fingerprint=model_fingerprint(local),
                    worker_argv=worker, control_config=str(root / "{}.jit-config.json".format(selected_port)))
        plan["argv"] = [sys.executable, str(Path(__file__).with_name("jit_serve.py").resolve()),
                        "--model", model_value, "--port", str(selected_port),
                        "--config", plan["control_config"]]
        if memory_policy is not None:
            plan["memory_policy"] = memory_policy
    return _authenticated_plan(plan, api_key_sha256, access)


def _authenticated_plan(plan, digest, access=None):
    if digest is not None:
        from .inference_auth import runtime_fingerprint
        plan.update(api_key_sha256=digest, auth_runtime_sha256=runtime_fingerprint(), **(access or {}))
        from .worker_transport import choose
        choose(plan).mark(plan)
        plan['readiness'] = 'http://127.0.0.1:{}/_mlx/status'.format(plan['port'])
    plan['preview_hash'] = _preview_hash({key: value for key, value in plan.items() if key != 'preview_hash'})
    return plan


def _default_which(executable):
    return shutil.which(executable)


def _default_port_free(port):
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) != 0
    finally:
        probe.close()


def _pick_ephemeral_port():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _spawn_child(argv, log_path, *, pass_fds=()):
    with open(log_path, "ab", buffering=0) as handle:
        return subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True, pass_fds=pass_fds,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )


def _stop_failed_child(process):
    """Only the launcher still holding the child handle can roll back an unrecorded start."""
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=STOP_DEADLINE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=STOP_DEADLINE_SECONDS)


def _reap_in_background(process):
    threading.Thread(target=process.wait, name="mlx-serve-reaper", daemon=True).start()


def _default_spawn(argv, log_path, *, pass_fds=()):
    process = _spawn_child(argv, log_path, pass_fds=pass_fds)
    try:
        _reap_in_background(process)
    except BaseException:
        _stop_failed_child(process)
        raise
    return process.pid


def _default_readiness(url, deadline_seconds, clock=time.monotonic, sleep=time.sleep, child_pid=None, headers=None,
                       child=None):
    from .inference_auth import loopback_opener

    validate_health_endpoint(url)
    reports_models = urllib.parse.urlsplit(url).path.rstrip("/") == "/v1/models"
    request = urllib.request.Request(url, method="GET", headers=headers or {})
    opener = loopback_opener()
    deadline = clock() + deadline_seconds
    while (remaining := deadline - clock()) > 0:
        if child is not None and child.poll() is not None:
            return False
        if child_pid is not None:
            try:
                if os.waitpid(child_pid, os.WNOHANG)[0] == child_pid:
                    return False
            except ChildProcessError:
                if not _pid_alive(child_pid):
                    return False
        try:
            with opener.open(request, timeout=min(2.0, remaining)) as response:
                if 200 <= response.status < 400:
                    if not reports_models:
                        return True
                    # A runtime can send HTTP 200 before serializing the model list.
                    limit = 1_048_576
                    body = response.read(limit + 1)
                    if len(body) <= limit:
                        payload = json.loads(body)
                        models = payload.get("data") if isinstance(payload, dict) else None
                        if isinstance(models, list) and any(
                            isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"].strip()
                            for model in models
                        ):
                            return True
        except (OSError, ValueError, http.client.HTTPException):
            pass
        if (remaining := deadline - clock()) > 0:
            sleep(min(0.5, remaining))
    return False


def _pid_alive(pid):
    if type(pid) is not int or not 0 < pid < 2**31:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _pid_command(pid, *, timeout=5):
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True, text=True, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _pid_start(pid, *, timeout=2):
    try:
        result = subprocess.run(["/bin/ps", "-p", str(pid), "-o", "lstart="],
                                capture_output=True, text=True, timeout=timeout, env=dict(os.environ, LC_ALL="C"))
        return (result.stdout.strip() or None) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _default_path_present(path):
    return Path(path).is_dir()


def start_serve(plan, receipts_dir=None, confirm=False, preview_hash=None,
                which=None, model_present=None, path_present=None, port_free=None,
                wired_claims=None, spawn=None, readiness=None,
                readiness_deadline=READINESS_DEADLINE_DEFAULT, now=_utc_now,
                pid_alive=None, hf_cache=None, reuse_existing=False,
                wait_timeout=None, claim_root=None):
    """Execute a reviewed start plan; the only mutating serve entry point."""
    which = which or _default_which
    port_free = port_free or _default_port_free
    spawn = spawn or _default_spawn
    readiness_headers = {}
    pid_alive = pid_alive or _pid_alive
    root = receipts_root(receipts_dir)

    if not confirm:
        return {"status": "preview", "plan": plan, "requires_confirmation": True}
    if not preview_hash:
        raise ServeError(
            "preview_hash_required",
            "--confirm requires the hash from a reviewed serve preview.",
            "Run serve start without --confirm, inspect the plan, then pass --preview-hash.",
        )
    if preview_hash != plan["preview_hash"]:
        raise ServeError(
            "preview_stale",
            "The supplied preview hash does not match this start plan.",
            "Re-run serve start without --confirm and review the fresh plan.",
        )
    recheck_bound_identity(plan)

    from .model_serving import acquire, ensure_service, resolve_model, ModelServingError
    try:
        selector = plan.get("local_path") or plan.get("splash_model_dir") or plan.get("path") or plan.get("repo")
        model = resolve_model(selector, hf_cache)
        if reuse_existing:
            timeout = readiness_deadline if wait_timeout is None else wait_timeout
            ensured = ensure_service(plan, root=claim_root, timeout_seconds=timeout, hf_cache=hf_cache)
            if ensured["status"] == "reused":
                return {"status": "reused", "receipt": ensured["receipt"], "endpoint": ensured["endpoint"]}
            claim = ensured["claim"]
        else:
            service = {"port": plan["port"], "runtime": plan["runtime"],
                       "auth_required": bool(plan.get("api_key_sha256") or plan.get("access_key_file"))}
            claim = acquire(model, kind="service", service=service, root=claim_root)
    except ModelServingError as error:
        raise ServeError(error.code, str(error), error.remediation, error.data) from error
    except (OSError, ValueError, TypeError, RuntimeError):
        raise ServeError("model_serving_state_unknown", "The local model identity is unavailable.",
                         "Inspect the model and retry with its existing local path.") from None
    # Keep the process handle until the receipt and ownership record are both published.
    child = None
    receipt = None
    spawning = False
    try:
        if plan["runtime"] == "strata" and not plan.get("jit"):
            from .jit_serve import available_memory_bytes
            available = available_memory_bytes()
            required = plan["strata_memory_estimate_bytes"] + 2_000_000_000
            if type(available) is not int or available < 0:
                raise ServeError("memory_unknown", "Available memory could not be measured.",
                                 "Retry after memory reporting is available.")
            if available < required:
                raise ServeError("insufficient_headroom", "Insufficient memory for the reviewed Strata settings and 2 GB reserve.",
                                 "Reduce the expert budget or context capacity, or free memory.")

        if which(plan["argv"][0]) is None:
            recipe_hint = load_recipes()[plan["runtime"]]["install_hint"]
            raise ServeError(
                "runtime_not_installed",
                "The {0} executable is not installed.".format(plan["argv"][0]),
                "Install it yourself ({0}); serve never installs runtimes.".format(recipe_hint),
            )
        if plan.get("jit"):
            if which(plan["worker_argv"][0]) is None:
                raise ServeError("runtime_not_installed", "The model worker executable is not installed.",
                                 load_recipes()[plan["runtime"]]["install_hint"])
        if plan["repo"] is not None and model_present is not None and not model_present(plan["repo"]):
            raise ServeError(
                "model_not_local",
                "The model is not present in a local inventory.",
                "Download it with the runtime's own pull command first; serve never downloads models.",
            )
        # A Splash target may be a GGUF file; its identity check above proved it present.
        if plan["path"] is not None and plan["runtime"] != "splash":
            present = path_present or _default_path_present
            if not present(plan["path"]):
                raise ServeError(
                    "model_not_local",
                    "The model directory is not present: {0}".format(plan["path"]),
                    "Point --path at an existing local model directory; serve never downloads models.",
                )
        if not port_free(plan["port"]):
            raise ServeError(
                "port_in_use",
                "Port {0} is already bound on 127.0.0.1.".format(plan["port"]),
                "Pick a free --port, or stop the process that owns this one.",
            )
        if wired_claims is not None:
            claimed = wired_claims(plan["port"], plan["runtime"])
            if claimed:
                raise ServeError(
                    "port_in_use",
                    "A wired config already claims port {0}.".format(plan["port"]),
                    "Move this server to its own --port.",
                )
        receipt_path = root / "{0}.json".format(plan["port"])
        if receipt_path.exists():
            existing = _read_receipt(receipt_path)
            if existing is not None and (pid_alive(existing.get("pid", -1)) or _owned_jit_worker(existing, root)):
                raise ServeError(
                    "port_in_use",
                    "A serve receipt for port {0} is still live.".format(plan["port"]),
                    "Run serve stop --port {0} first.".format(plan["port"]),
                )

        if plan.get("splash_project_cache_dir"):
            from .splash_runtime import prepare_project_cache
            try:
                prepare_project_cache(plan["splash_project_cache_dir"])
            except (OSError, ValueError) as error:
                raise ServeError("unsafe_splash_cache", str(error), "Use a private cache directory and review a fresh plan.") from error
        root.mkdir(parents=True, exist_ok=True)
        if spawn is _default_spawn:
            from .service_registry import register_receipts
            register_receipts(root.absolute().parent.parent)
        log_path = root / "{0}.log".format(plan["port"])
        if plan.get("jit"):
            config_path = Path(plan["control_config"])
            if config_path.parent != root.absolute() or config_path.is_symlink():
                raise ServeError("invalid_arguments", "Unsafe JIT configuration path.", "Review a fresh serve plan.")
            from .worker_transport import gateway_config
            config = gateway_config(plan, control_token=secrets.token_hex(32),
                                    state_path=str(root.absolute() / "{}.jit-state.json".format(plan["port"])),
                                    log_path=root.absolute() / "{}.worker.log".format(plan["port"]),
                                    config_path=config_path,
                                    task_state_dir=str(root.absolute().parent / "tasks" / str(plan["port"])))
            config["port"] = plan["port"]
            config["model_serving_claim"] = {"key": claim.key, "generation": claim.generation}
            _atomic_in_directory(root, config_path.name, json.dumps(config).encode(), 0o600)
            if plan.get("api_key_sha256") is not None:
                readiness_headers["Authorization"] = "Bearer " + config["control_token"]
        claim.update(state="launching", state_path=str(root.absolute() / "{}.jit-state.json".format(plan["port"])) if plan.get("jit") else None)
        if spawn is _default_spawn:
            spawning = True
            child = _spawn_child(plan["argv"], str(log_path))
            pid = child.pid
        else:
            pid = spawn(plan["argv"], str(log_path))
        from .compute import process_birth_identity
        birth = process_birth_identity(pid)
        if not birth:
            raise ServeError("model_serving_state_unknown", "The launched process identity is unavailable.",
                             "Inspect the model service and its owned processes before retrying.")
        claim.update(state="active", pid=pid, birth=birth, pgid=pid, jit=bool(plan.get("jit")))
        limit = plan.get("readiness_deadline", readiness_deadline)
        ready = (readiness(plan["readiness"], limit) if readiness is not None else
                 _default_readiness(plan["readiness"], limit, child=child, headers=readiness_headers))
        if not ready:
            if child is None:
                _terminate_pid(pid)
            raise ServeError(
                "readiness_timeout",
                "The server did not answer its readiness endpoint in time.",
                "Inspect the serve log at {0}.".format(log_path),
            )
        try:
            recheck_bound_identity(plan)
        except ServeError:
            if child is None:
                _terminate_pid(pid)
            raise

        receipt = {
            "schema_version": SERVE_RECEIPT_SCHEMA_VERSION,
            "kind": SERVE_RECEIPT_KIND,
            "repo": plan["repo"],
            "path": plan["path"],
            "runtime": plan["runtime"],
            "port": plan["port"],
            "argv": list(plan["argv"]),
            "pid": pid,
            "log_path": str(log_path),
            "readiness": plan["readiness"],
            "started_at": now(),
            "preview_hash": plan["preview_hash"],
            "model_artifact": model,
        }
        process_start = _pid_start(pid)
        if process_start:
            receipt["process_started_at"] = process_start
        receipt.update(receipt_fields(plan))
        content = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        with _target_locks([receipt_path], blocking=True):
            _atomic_in_directory(root, receipt_path.name, content, 0o600)
        claim.update(ready=True, receipt_path=str(receipt_path.absolute()))
        if child is not None:
            _reap_in_background(child)
        return {"status": "started", "receipt": receipt}

    except BaseException as failure:
        try:
            if child is not None:
                _stop_failed_child(child)
                claim.cancel_stopped_launch(child.pid)
                if receipt is not None:
                    with _target_locks([receipt_path], blocking=True):
                        if _read_receipt(receipt_path) == receipt:
                            receipt_path.unlink()
            elif spawning and isinstance(failure, OSError):
                claim.cancel_failed_spawn()
            else:
                claim.cancel_reserved()
        except ModelServingError as error:
            raise ServeError(error.code, str(error), error.remediation, error.data) from error
        if isinstance(failure, ModelServingError):
            raise ServeError(failure.code, str(failure), failure.remediation, failure.data) from failure
        raise


def ensure_serve(plan, receipts_dir=None, confirm=False, preview_hash=None,
                 which=None, model_present=None, path_present=None, port_free=None,
                 wired_claims=None, spawn=None, readiness=None,
                 readiness_deadline=READINESS_DEADLINE_DEFAULT, now=_utc_now,
                 pid_alive=None, hf_cache=None, wait_timeout=None, claim_root=None):
    """Idempotently reuse a compatible live service or start one under single-flight coordination."""
    if not confirm:
        from .model_serving import (
            ModelServingError,
            find_reusable_claim,
            live_claims,
            resolve_model,
            wait_for_claim_ready,
        )
        selector = plan.get("local_path") or plan.get("splash_model_dir") or plan.get("path") or plan.get("repo")
        try:
            model = resolve_model(selector, hf_cache)
        except (OSError, ValueError, TypeError, RuntimeError):
            return {"status": "preview", "plan": plan, "requires_confirmation": True}
        try:
            reusable = find_reusable_claim(claim_root, plan, hf_cache=hf_cache)
            if reusable is not None:
                return {"status": "reused", "receipt": reusable["receipt"], "endpoint": reusable["endpoint"]}
            key = hashlib.sha256(model.encode()).hexdigest()
            if live_claims(claim_root, key):
                timeout = readiness_deadline if wait_timeout is None else wait_timeout
                matched = wait_for_claim_ready(claim_root, key, timeout_seconds=timeout, plan=plan, hf_cache=hf_cache)
                if matched is not None:
                    return {"status": "reused", "receipt": matched["receipt"], "endpoint": matched["endpoint"]}
        except ModelServingError as error:
            raise ServeError(error.code, str(error), error.remediation, error.data) from error
        return {"status": "preview", "plan": plan, "requires_confirmation": True}
    return start_serve(
        plan,
        receipts_dir=receipts_dir,
        confirm=confirm,
        preview_hash=preview_hash,
        which=which,
        model_present=model_present,
        path_present=path_present,
        port_free=port_free,
        wired_claims=wired_claims,
        spawn=spawn,
        readiness=readiness,
        readiness_deadline=readiness_deadline,
        now=now,
        pid_alive=pid_alive,
        hf_cache=hf_cache,
        reuse_existing=True,
        wait_timeout=wait_timeout,
        claim_root=claim_root,
    )


def _status_warning(root, errors, message):
    if errors is not None:
        warning = {"source": str(root.absolute().parent.parent), "message": message}
        if warning not in errors:
            errors.append(warning)


def _read_bounded_json_dict(path):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as source:
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 1024 * 1024:
                return None
            raw = source.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return None
            value = json.loads(raw)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _recovered_jit_receipt(root, port_text, *, pid_alive=None, pid_command=None, pid_start=None):
    """Reconstruct a verified read-only receipt when `<port>.json` is absent but JIT config/state point to a live gateway."""
    pid_alive = _pid_alive if pid_alive is None else pid_alive
    pid_command = _pid_command if pid_command is None else pid_command
    pid_start = _pid_start if pid_start is None else pid_start
    if not re.fullmatch(r"[0-9]{1,5}", port_text):
        return None
    port = int(port_text)
    if not 1 <= port <= 65535:
        return None
    cfg_path = root / f"{port}.jit-config.json"
    state_path = root / f"{port}.jit-state.json"
    jit_cfg = _read_bounded_json_dict(cfg_path)
    jit_state = _read_bounded_json_dict(state_path)
    if jit_cfg is None or jit_state is None or jit_cfg.get("port") != port:
        return None
    pid = jit_state.get("gateway_pid")
    if type(pid) is not int or not 0 < pid < 2**31 or not pid_alive(pid):
        return None
    command = pid_command(pid)
    if not command:
        return None
    model = jit_cfg.get("local_path") or jit_cfg.get("model")
    if not isinstance(model, str) or not model:
        return None
    is_task = "task_serve.py" in command
    script_name = "task_serve.py" if is_task else "jit_serve.py"
    script_path = str(Path(__file__).with_name(script_name))
    runtime = "tasks" if is_task else jit_cfg.get("runtime", "mlx_lm")
    if not isinstance(runtime, str) or not runtime:
        runtime = "mlx_lm"
    receipt = {
        "schema_version": SERVE_RECEIPT_SCHEMA_VERSION,
        "kind": SERVE_RECEIPT_KIND,
        "repo": jit_cfg.get("repo"),
        "path": jit_cfg.get("local_path") or jit_cfg.get("model"),
        "runtime": runtime,
        "api_key_sha256": jit_cfg.get("api_key_sha256") or jit_cfg.get("access_key_sha256"),
        "port": port,
        "pid": pid,
        "argv": [sys.executable, script_path, "--model", model, "--port", str(port), "--config", str(cfg_path)],
        "log_path": jit_cfg.get("log_path"),
        "jit": True,
        "receipt_missing": True,
    }
    if jit_cfg.get("task_kinds"):
        receipt["task_kinds"] = jit_cfg["task_kinds"]
    if not _argv_matches(receipt, command):
        return None
    started = pid_start(pid)
    if started:
        receipt["process_started_at"] = started
    return receipt


def _read_receipt(path, *, errors=None):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as source:
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 1024 * 1024:
                return None
            raw = source.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return None
            value = json.loads(raw)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or value.get("kind") != SERVE_RECEIPT_KIND:
        return None
    if type(value.get("pid")) is not int or not 0 < value["pid"] < 2**31:
        _status_warning(Path(path).parent, errors, "Invalid service PID in receipt")
        return None
    if not isinstance(value.get("argv"), list) or not isinstance(value.get("port"), int):
        return None
    if (not value["argv"] or any(not isinstance(item, str) for item in value["argv"])
            or not isinstance(value.get("runtime"), str) or "repo" not in value
            or not (value.get("repo") or value.get("path"))):
        return None
    return value


def routing_receipts(receipts_dir, deadline):
    """Read enough verified receipt data to route requests without polling model status."""
    return verify_routing_receipts(routing_candidates(receipts_dir, deadline), deadline)


def routing_candidates(receipts_dir, deadline):
    """Collect unverified receipts from one directory, enforcing its own scan limits."""
    root = receipts_root(receipts_dir)
    receipts = []
    seen_ports = set()
    jit_ports = []
    try:
        with os.scandir(root) as directory:
            for index, entry in enumerate(directory):
                if index >= MAX_RECEIPTS * 8:
                    raise ValueError("Service receipt directory exceeds the routing scan limit.")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Service routing discovery timed out.")
                if re.fullmatch(r"([0-9]{1,5})\.jit-config\.json", entry.name):
                    jit_ports.append(entry.name.split(".", 1)[0])
                    continue
                if not re.fullmatch(r"[0-9]{1,5}\.json", entry.name):
                    continue
                receipt = _read_receipt(root / entry.name)
                if (receipt is not None
                        and entry.name == f'{receipt["port"]}.json'
                        and (receipt.get("jit") or receipt.get("runtime") == "tasks")):
                    receipts.append(receipt)
                    seen_ports.add(receipt["port"])
                    if len(receipts) > MAX_RECEIPTS:
                        raise ValueError("Service routing receipt limit reached.")
        for port_text in sorted(jit_ports):
            if time.monotonic() >= deadline:
                raise TimeoutError("Service routing discovery timed out.")
            if int(port_text) in seen_ports:
                continue
            recovered = _recovered_jit_receipt(root, port_text)
            if recovered is not None:
                receipts.append(recovered)
                seen_ports.add(recovered["port"])
                if len(receipts) > MAX_RECEIPTS:
                    raise ValueError("Service routing receipt limit reached.")
    except FileNotFoundError:
        return []
    return receipts


def verify_routing_receipts(receipts, deadline):
    """Verify a bounded batch of candidates against one process snapshot."""
    from .process_table import identities

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Service routing discovery timed out.")
    observed = identities((receipt["pid"] for receipt in receipts if _pid_alive(receipt["pid"])),
                          timeout=min(5, remaining), env=dict(os.environ, LC_ALL="C"))
    routes = []
    for receipt in receipts:
        identity = observed.get(receipt["pid"], "").split(None, 5)
        if len(identity) != 6:
            continue
        birth = " ".join(identity[:5])
        expected = receipt.get("process_started_at")
        if (expected is not None and (not isinstance(expected, str) or birth != " ".join(expected.split()))
                or not _argv_matches(receipt, identity[5])):
            continue
        routes.append(dict(receipt, process_started_at=expected or birth, alive=True, argv_match=True))
    return routes


def status_identities(candidates, deadline):
    return process_identities({row["pid"] for _, row, alive in candidates if alive}, deadline)


def process_identities(pids, deadline):
    """Read start times and commands together, leaving missing or malformed rows for retry."""
    if not pids:
        return {}
    from .process_table import identities
    timeout = 5 if deadline is None else min(5, deadline - time.monotonic())
    if timeout <= 0:
        return {}
    try:
        rows = identities(pids, timeout=timeout, env=dict(os.environ, LC_ALL="C"))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    # Preserve lstart's spaces, including the extra space before a one-digit day.
    # Stop and unload compare this string exactly with a fresh _pid_start result.
    result = {}
    for pid, row in rows.items():
        match = re.fullmatch(r"(\S+\s+\S+\s+\d{1,2}\s+\d\d:\d\d:\d\d\s+\d{4})\s+(.+)", row)
        if match:
            result[pid] = match.groups()
    return result


def retry_identity(pid, deadline):
    """Retry a missing command and start time within the original discovery budget."""
    timeout = 5 if deadline is None else min(5, deadline - time.monotonic())
    if timeout <= 0:
        return None, None
    command = _pid_command(pid, timeout=timeout)
    timeout = 2 if deadline is None else min(2, deadline - time.monotonic())
    return (_pid_start(pid, timeout=timeout) if timeout > 0 else None), command


def status_candidates(receipts_dir, deadline, errors, pid_alive=_pid_alive):
    """Yield one directory's status inputs in stable receipt order."""
    root = receipts_root(receipts_dir)
    if not root.is_dir():
        return
    paths = []
    jit_ports = []
    with os.scandir(root) as directory:
        for index, entry in enumerate(directory):
            if errors is not None and index >= MAX_RECEIPTS * 8:
                _status_warning(root, errors, "Service receipt directory exceeds the discovery scan limit")
                break
            if re.fullmatch(r"([0-9]{1,5})\.jit-config\.json", entry.name):
                jit_ports.append(entry.name.split(".", 1)[0])
            elif entry.name.endswith(".json") and not entry.name.endswith(".jit-state.json"):
                paths.append(root / entry.name)
    count = 0
    seen_ports = set()
    for path in sorted(paths):
        if deadline is not None and time.monotonic() >= deadline:
            _status_warning(root, errors, "Service status deadline reached")
            break
        receipt = _read_receipt(path, errors=errors)
        if receipt is None:
            continue
        if count >= MAX_RECEIPTS:
            _status_warning(root, errors, "Service status receipt limit reached")
            break
        count += 1
        seen_ports.add(receipt["port"])
        yield path, receipt, pid_alive(receipt["pid"])
        if count == MAX_RECEIPTS and errors is None:
            break
    for port_text in sorted(jit_ports):
        if count >= MAX_RECEIPTS:
            break
        if deadline is not None and time.monotonic() >= deadline:
            break
        if int(port_text) in seen_ports:
            continue
        recovered = _recovered_jit_receipt(root, port_text, pid_alive=pid_alive)
        if recovered is not None:
            count += 1
            seen_ports.add(recovered["port"])
            yield root / f"{port_text}.json", recovered, True


def status_serve(receipts_dir=None, pid_alive=_pid_alive, pid_command=_pid_command, deadline=None, errors=None):
    """Cross-check serve receipts against live processes; read-only."""
    pending = status_candidates(receipts_dir, deadline, errors, pid_alive)
    observed = {}
    if pid_command is _pid_command:
        pending = list(pending)
        observed = status_identities(pending, deadline)
    return status_entries(pending, observed, deadline, errors, pid_command)


def status_entries(pending, observed, deadline, errors, pid_command=_pid_command, *, ownership_only=False):
    """Describe one directory's services using the current discovery pass's process snapshot."""
    entries = []
    timed_out = False

    def remaining_timeout(limit):
        return limit if deadline is None else max(0, min(limit, deadline - time.monotonic()))

    def expired():
        nonlocal timed_out
        if not timed_out and deadline is not None and time.monotonic() >= deadline:
            timed_out = True
            _status_warning(root, errors, "Service status deadline reached")
        return timed_out

    for path, receipt, alive in pending:
        root = path.parent
        if pid_command is _pid_command and expired():
            break
        pid = receipt["pid"]
        started, command = observed.get(pid, (None, None)) if alive else (None, None)
        if alive and command is None:
            if pid_command is _pid_command:
                started, command = retry_identity(pid, deadline)
                expired()
            else:
                command = pid_command(pid)
        entries.append({
            "receipt": str(path),
            "repo": receipt["repo"],
            "path": receipt.get("path"),
            "runtime": receipt["runtime"],
            "api_key_sha256": receipt.get("api_key_sha256"),
            "port": receipt["port"],
            "pid": receipt["pid"],
            "alive": alive,
            "argv_match": _argv_matches(receipt, command) if alive else False,
            "log_path": receipt.get("log_path"),
            "started_at": receipt.get("started_at"),
            "process_started_at": started,
        })
        if receipt.get("task_kinds"):
            entries[-1]["task_kinds"] = receipt["task_kinds"]
        if ownership_only:
            # Task routing and duplicate checks use the receipt and process identity.
            continue
        entries[-1].update(_adapter_metadata(receipt, root))
        if receipt.get("training_binding") is not None:
            entries[-1]["training_binding"] = receipt["training_binding"]
        if "prefill_kernel" in receipt:
            entries[-1]["prefill_kernel"] = receipt["prefill_kernel"]
        if "decode_profile" in receipt:
            entries[-1]["decode_profile"] = receipt["decode_profile"]
        if "vision_profile" in receipt:
            entries[-1]["vision_profile"] = receipt["vision_profile"]
        if "ssd_moe_profile" in receipt:
            entries[-1]["ssd_moe_profile"] = receipt["ssd_moe_profile"]
        if "protection" in receipt:
            entries[-1]["protection"] = receipt["protection"]
        if receipt["runtime"] == "splash" and not receipt.get("jit") and entries[-1]["argv_match"]:
            entries[-1].update(_splash_launch_settings(receipt["argv"]))
        if receipt.get("jit"):
            entries[-1]["jit"] = True
            if alive and entries[-1]["argv_match"]:
                timeout = remaining_timeout(2)
                if not timeout:
                    expired()
                    entries[-1]["model_state"] = "unknown"
                    continue
                try:
                    entries[-1].update(_jit_control(receipt, root, "status", timeout=timeout))
                except ServeError:
                    entries[-1]["model_state"] = "unknown"
            else:
                entries[-1]["model_state"] = "unknown"
    return entries


def _splash_launch_settings(argv):
    """Report the reviewed launch settings without returning the command or its other arguments."""
    def value(flag):
        if argv.count(flag) != 1:
            return None
        index = argv.index(flag) + 1
        return argv[index] if index < len(argv) else None

    settings = {}
    context = value("--max-context")
    if context and re.fullmatch(r"[0-9]{1,7}", context) and 512 <= int(context) <= 1_010_000:
        settings["splash_configured_context_tokens"] = int(context)
    memory = value("--max-memory")
    if memory and re.fullmatch(r"[0-9]{1,13}", memory) and 1_000_000_000 <= int(memory) <= 1_024_000_000_000:
        settings["splash_launch_memory_gb"] = int(memory) / 1e9
    draft = value("--draft-model")
    if draft and Path(draft).is_absolute():
        settings["splash_launch_draft_path"] = draft
    return settings


def _adapter_metadata(receipt, root):
    if receipt.get("adapter_path") is not None:
        return {"adapter_path": receipt["adapter_path"], "adapter_identity": receipt.get("adapter_identity")}
    argv = receipt.get("argv", [])
    if receipt.get("jit"):
        try:
            argv = _jit_config(receipt, root)["worker_argv"]
        except (ServeError, KeyError):
            return {"adapter_status": "unknown"}
    if not isinstance(argv, list) or any(not isinstance(value, str) for value in argv):
        return {"adapter_status": "unknown"}
    if "--adapter-path" in argv:
        index = argv.index("--adapter-path") + 1
        if index >= len(argv) or not argv[index]:
            return {"adapter_status": "unknown"}
        return {"adapter_path": argv[index], "adapter_identity": None}
    return {}


def _argv_matches(receipt, command, require_port=True):
    if not command:
        return False
    argv = receipt.get("argv") or []
    if not argv:
        return False
    if receipt.get("runtime") == "splash" and not receipt.get("jit"):
        # The launcher execs Splash's server on its own prepared copy of the target.
        return ("-m server.server" in command and "--model {0} ".format(receipt.get("splash_served_model")) in command + " "
                and (not require_port or "--port {0} ".format(receipt.get("port")) in command + " "))
    executable = Path(str(argv[0])).name
    model = receipt.get("repo") or receipt.get("path")
    # macOS framework Python reports its bundle binary in ps, not the
    # interpreter alias used to launch it. Bind a script recipe to its
    # absolute entry point instead of accepting any Python process.
    if len(argv) > 1 and str(argv[1]).endswith(".py") and Path(str(argv[1])).is_absolute():
        executable = str(argv[1])
    elif len(argv) > 3 and argv[1:3] == ["-I", "-B"] and argv[3] in (
            str(Path(__file__).with_name("owned_worker.py").resolve()),
            str(Path(__file__).with_name("vision_runtime.py").resolve()),
    ):
        executable = str(argv[3])
        if Path(executable).name == "vision_runtime.py":
            if argv.count("--model") != 1:
                return False
            index = argv.index("--model") + 1
            if index >= len(argv) or not argv[index]:
                return False
            model = " --model {} ".format(argv[index])
    if not model or executable not in command or str(model) not in command + " ":
        return False
    if receipt.get("kind") == SERVE_RECEIPT_KIND and not receipt.get("jit") and "--adapter-path" in argv:
        index = argv.index("--adapter-path") + 1
        if index >= len(argv) or "--adapter-path" not in command or str(argv[index]) not in command:
            return False
    if receipt.get("jit"):
        if "--config" not in argv:
            return False
        index = argv.index("--config") + 1
        if index >= len(argv) or not argv[index] or str(argv[index]) not in command:
            return False
    if require_port:
        return "--port {0} ".format(receipt.get("port")) in command + " "
    return True


def _terminate_pid(pid, sig=signal.SIGTERM):
    try:
        os.kill(pid, sig)
    except OSError:
        return False
    return True


def _jit_config(receipt, root):
    path = root / "{}.jit-config.json".format(receipt["port"])
    if path.is_symlink():
        raise ServeError("invalid_receipt", "JIT configuration is a symbolic link.", "Inspect the owned receipt directory.")
    try:
        config = json.loads(path.read_text())
        if not isinstance(config, dict) or not isinstance(config.get("control_token"), str) or len(config["control_token"]) < 16:
            raise ValueError("Invalid control token.")
        return config
    except (OSError, ValueError) as error:
        raise ServeError("invalid_receipt", "JIT control configuration is unavailable.",
                         "Stop and review a fresh endpoint.") from error


def _jit_control(receipt, root, action, policy=None, timeout=None):
    config = _jit_config(receipt, root)
    request = urllib.request.Request("http://127.0.0.1:{}/_mlx/{}".format(receipt["port"], action),
        data=json.dumps(policy or {}).encode() if action in ("unload", "policy", "cache", "idle-stop") else None,
        headers={"Authorization": "Bearer " + config["control_token"], "Content-Type": "application/json"})
    from .inference_auth import loopback_opener
    opener = loopback_opener()
    try:
        with opener.open(request, timeout=timeout if timeout is not None else (15 if action in ("unload", "policy", "cache") else 2)) as response:
            state = json.load(response)
            if not isinstance(state, dict):
                raise ValueError("Invalid control response.")
            if action != "idle-stop" and state.get("model_state") not in ("loaded", "unloaded", "loading", "unloading", "failed"):
                raise ValueError("Invalid model residency status.")
            return state
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error)["error"]
        except (ValueError, KeyError, TypeError):
            detail = {"code": "control_failed", "message": "JIT control request failed."}
        raise ServeError(detail["code"], detail["message"], "Finish active requests, refresh status and retry.") from error
    except (OSError, ValueError) as error:
        raise ServeError("control_unavailable", "JIT control status is unavailable.",
                         "Refresh endpoint status before retrying.") from error


def _owned_jit_worker(receipt, root):
    if not receipt.get("jit"):
        return None
    path = root / "{}.jit-state.json".format(receipt["port"])
    if path.is_symlink():
        return None
    try:
        state = json.loads(path.read_text())
        pid, argv = state["worker_pid"], state["worker_argv"]
        if not isinstance(pid, int) or pid <= 0 or state["gateway_pid"] != receipt["pid"]:
            return None
        config = _jit_config(receipt, root)
        expected = {"repo": None, "path": config["local_path"], "argv": argv,
                    "port": int(argv[argv.index("--port") + 1])}
        if config.get("runtime") == "tasks":
            if _pid_alive(pid) and os.getpgid(pid) == pid and state.get("worker_started_at") == _pid_start(pid) and _argv_matches(expected, _pid_command(pid)):
                return pid
            return None
        isolated = (len(argv) > 7 and argv[1:4] ==
                    ["-I", "-B", str(Path(__file__).with_name("owned_worker.py").resolve())])
        if isolated:
            if (_pid_alive(pid) and os.getpgid(pid) == pid
                    and state.get("worker_started_at") == _pid_start(pid)
                    and _argv_matches(expected, _pid_command(pid))):
                return pid
            return None
        if _pid_alive(pid) and os.getpgid(pid) == receipt["pid"] and _argv_matches(expected, _pid_command(pid)):
            return pid
    except (OSError, ValueError, TypeError, KeyError, ServeError):
        pass
    return None


def unload_serve(port, receipts_dir=None, expected_pid=None, expected_start=None):
    return _configure_owned_jit(port, receipts_dir, expected_pid, "unload", expected_start=expected_start)


def reclaim_serve_cache(port, receipts_dir=None, expected_pid=None, expected_start=None):
    return _configure_owned_jit(port, receipts_dir, expected_pid, 'cache', expected_start=expected_start)


def configure_serve_memory(port, policy, receipts_dir=None, expected_pid=None, expected_start=None):
    from .memory_policy import ADMISSION_FIELDS, validate as validate_memory_policy
    clear_budget = isinstance(policy, dict) and "model_memory_budget_gb" in policy and policy["model_memory_budget_gb"] is None
    try:
        policy = validate_memory_policy(policy)
    except ValueError as error:
        raise ServeError("invalid_arguments", str(error), "Correct the memory policy.") from error
    if clear_budget:
        policy["model_memory_budget_gb"] = None
    # The gateway merges changes; replacements must also clear omitted options.
    return _configure_owned_jit(
        port, receipts_dir, expected_pid, "policy",
        dict(
            {"context_tokens": None, "unload_under_pressure": False,
             "execution_wait_seconds": 0, "release_after_request": False,
             **dict.fromkeys(ADMISSION_FIELDS)},
            **policy,
        ),
        expected_start=expected_start,
    )


def _configure_owned_jit(port, receipts_dir, expected_pid, action, policy=None, expected_start=None):
    root = receipts_root(receipts_dir)
    receipt = _read_receipt(root / "{}.json".format(port))
    if not receipt or not receipt.get("jit"):
        raise ServeError("jit_required", "This endpoint does not support model unload.",
                         "Enable Load on request for this endpoint first.")
    if expected_pid is not None and receipt["pid"] != expected_pid:
        raise ServeError("pid_argv_mismatch", "Endpoint identity changed.", "Refresh serving status before unloading.")
    if expected_start is not None and _pid_start(receipt["pid"]) != expected_start:
        raise ServeError("server_changed", "Endpoint process start changed.", "Refresh serving status before changing this service.")
    if not _pid_alive(receipt["pid"]) or not _argv_matches(receipt, _pid_command(receipt["pid"])):
        raise ServeError("pid_argv_mismatch", "Endpoint process no longer matches its receipt.",
                         "Refresh serving status before unloading.")
    state = _jit_control(receipt, root, action, policy)
    return dict(state, status={"unload": "unloaded", "policy": "configured", "cache": "reclaimed"}[action], port=port, pid=receipt["pid"])


def stop_serve(port, receipts_dir=None, pid_alive=_pid_alive, pid_command=_pid_command,
               terminate=_terminate_pid, clock=time.monotonic, sleep=time.sleep, expected_pid=None, expected_start=None, if_idle=False):
    """Stop exactly the process a serve receipt owns; never kills by port scan."""
    if if_idle and (type(expected_pid) is not int or expected_pid <= 0 or not isinstance(expected_start, str) or not expected_start):
        raise ServeError("invalid_arguments", "Idle stop requires the exact process identity.", "Refresh serving status and retry.")
    root = receipts_root(receipts_dir)
    receipt_path = root / "{0}.json".format(port)
    receipt = _read_receipt(receipt_path) if receipt_path.is_file() else None
    if receipt is None:
        raise ServeError(
            "receipt_not_found",
            "No serve receipt exists for port {0}.".format(port),
            "serve stop only stops processes that serve started; stop foreign processes yourself.",
        )
    pid = receipt["pid"]
    if (expected_pid is not None and pid != expected_pid) or (expected_start is not None and _pid_start(pid) != expected_start):
        raise ServeError("server_changed", "The selected serving process changed; nothing was stopped.",
                         "Refresh serving status and review the current service.")
    if if_idle and receipt.get("process_started_at") != expected_start:
        raise ServeError("server_changed", "The selected serving receipt has a different process identity.", "Refresh serving status.")
    if if_idle and (not receipt.get("jit") or receipt.get("runtime") != "splash"):
        raise ServeError("unsupported_runtime", "Idle stop requires a Splash JIT endpoint.", "Refresh serving status.")
    if if_idle and not pid_alive(pid):
        raise ServeError("server_changed", "The selected gateway is no longer running.", "Refresh serving status.")
    orphan = _owned_jit_worker(receipt, root) if not if_idle and not pid_alive(pid) else None
    if orphan:
        pid = orphan
    if not if_idle and not pid_alive(pid):
        from .model_serving import release_stopped_service
        release_stopped_service(receipt)
        receipt_path.unlink()
        return {"status": "already_stopped", "port": port, "pid": pid}
    command = pid_command(pid)
    if not orphan and not _argv_matches(receipt, command):
        raise ServeError(
            "pid_argv_mismatch",
            "The live pid {0} does not match the serve receipt; refusing to signal it.".format(pid),
            "Inspect the process yourself; the receipt is retained at {0}.".format(receipt_path),
        )
    if if_idle:
        reply = _jit_control(receipt, root, "idle-stop", {"pid": expected_pid, "process_started_at": expected_start})
        if (set(reply) != {"accepted", "pid", "process_started_at"} or reply["accepted"] is not True
                or type(reply["pid"]) is not int or reply["pid"] != expected_pid or reply["process_started_at"] != expected_start):
            raise ServeError("server_changed", "The endpoint did not confirm its identity.", "Refresh serving status and retry.")
        deadline = clock() + SPLASH_STOP_DEADLINE_SECONDS
        while clock() < deadline:
            if not pid_alive(pid):
                from .model_serving import release_stopped_service
                release_stopped_service(receipt)
                with _target_locks([receipt_path], blocking=True):
                    if _read_receipt(receipt_path) != receipt:
                        raise ServeError("server_changed", "The serving receipt changed during shutdown.", "Refresh serving status.")
                    receipt_path.unlink()
                return {"status": "stopped", "port": port, "pid": pid}
            sleep(0.2)
        raise ServeError("stop_failed", "The idle endpoint did not finish stopping.", "Refresh serving status before retrying.")
    process_group = None
    if terminate is _terminate_pid:
        try:
            if os.getpgid(pid) == receipt["pid"]:
                process_group = receipt["pid"]
        except OSError:
            pass

    def stop(sig):
        try:
            if process_group is None:
                terminate(pid, sig)
            else:
                os.killpg(process_group, sig)
        except ProcessLookupError:
            pass

    def running():
        return pid_alive(pid) if process_group is None else bool(live_group(process_group))

    stop(signal.SIGTERM)
    # Splash gives its engine 15 seconds to stop before killing it.
    deadline = clock() + (SPLASH_STOP_DEADLINE_SECONDS if receipt.get("runtime") == "splash" else STOP_DEADLINE_SECONDS)
    while clock() < deadline:
        if not running():
            from .model_serving import release_stopped_service
            release_stopped_service(receipt)
            receipt_path.unlink()
            return {"status": "stopped", "port": port, "pid": pid}
        sleep(0.2)
    stop(signal.SIGKILL)
    if process_group is not None:
        deadline = clock() + STOP_DEADLINE_SECONDS
        while running() and clock() < deadline:
            sleep(0.2)
    if running():
        raise ServeError(
            "stop_failed",
            "The process did not exit after SIGTERM and SIGKILL.",
            "Inspect pid {0} yourself; the receipt is retained at {1}.".format(pid, receipt_path),
        )
    from .model_serving import release_stopped_service
    release_stopped_service(receipt)
    receipt_path.unlink()
    return {"status": "stopped", "port": port, "pid": pid, "forced": True}


def wired_port_claim(roots):
    """Build a wired_claims(port, runtime) gate from Wire-managed configs."""
    wired = scan_wired_configs(roots)
    claims = {}
    for config in wired:
        endpoint = config.get("endpoint")
        if not endpoint:
            continue
        try:
            parsed = validate_health_endpoint(endpoint)
            from urllib.parse import urlsplit

            parts = urlsplit(parsed)
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError:
            continue
        claims.setdefault(port, config["runtime"])

    def check(port, runtime):
        owner = claims.get(port)
        return owner is not None and owner != runtime

    return check


def default_model_present(hf_cache=None):
    from .model_doctor import default_hf_cache, inspect_hf_cache

    cache = Path(hf_cache) if hf_cache is not None else default_hf_cache()
    known = {item["id"].casefold() for item in inspect_hf_cache(cache)}

    def check(repo):
        return repo.casefold() in known

    return check


LAUNCHD_LABEL_PREFIX = "com.mlx-agent.serve."
_LAUNCHD_LABEL = re.compile(r"\A" + LAUNCHD_LABEL_PREFIX.replace(".", r"\.") + r"(\d{1,5})\Z")


def launchd_label(port):
    return "{0}{1}".format(LAUNCHD_LABEL_PREFIX, port)


def render_launchd_plist(plan, log_path=None, hf_cache=None):
    """Render a deterministic launchd plist for a reviewed serve plan."""
    from xml.sax.saxutils import escape

    label = launchd_label(plan["port"])
    log = log_path or str(receipts_root() / "{0}.log".format(plan["port"]))
    from .model_serving import resolve_model
    try:
        artifact = resolve_model(plan.get("local_path") or plan.get("splash_model_dir") or plan.get("path") or plan.get("repo"), hf_cache)
    except (OSError, ValueError, RuntimeError, TypeError):
        raise ServeError("model_serving_state_unknown", "The local model identity is unavailable.",
                         "Select existing local model files and review the launch again.") from None
    wrapper = [sys.executable, str(Path(__file__).with_name("model_serving_entry.py").resolve()),
               "--artifact", artifact, "--runtime", plan["runtime"], "--port", str(plan["port"]),
               "--auth-required", "true" if plan.get("api_key_sha256") else "false"]
    if hf_cache is not None:
        wrapper.extend(["--hf-cache", str(hf_cache)])
    wrapper.extend(["--", *plan["argv"]])
    arguments = "\n".join(
        "        <string>{0}</string>".format(escape(str(part))) for part in wrapper
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0">\n'
        '<dict>\n'
        '    <key>Label</key>\n'
        '    <string>{label}</string>\n'
        '    <key>ProgramArguments</key>\n'
        '    <array>\n'
        '{arguments}\n'
        '    </array>\n'
        '    <key>RunAtLoad</key>\n'
        '    <true/>\n'
        '    <key>KeepAlive</key>\n'
        '    <false/>\n'
        '    <key>StandardOutPath</key>\n'
        '    <string>{log}</string>\n'
        '    <key>StandardErrorPath</key>\n'
        '    <string>{log}</string>\n'
        '</dict>\n'
        '</plist>\n'
    ).format(label=escape(label), arguments=arguments, log=escape(str(log)))


class LaunchdPlistAdapter:
    """Validate the exact launchd plist subset serve renders."""

    version = "1.0"
    runtime = "launchd"

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None

    def validate(self, content):
        if not isinstance(content, str):
            raise TypeError("plist content must be text")
        require_secret_free_config(content)
        lines = content.splitlines()
        if len(lines) < 8 or not lines[0].startswith("<?xml") or lines[2] != '<plist version="1.0">':
            raise ValueError("launchd plist must use the managed XML subset")
        if lines[-1] != "</plist>" or lines[-2] != "</dict>":
            raise ValueError("launchd plist must close its dict and plist elements")
        text = content
        for required in ("<key>Label</key>", "<key>ProgramArguments</key>", "<key>RunAtLoad</key>"):
            if required not in text:
                raise ValueError("launchd plist is missing {0}".format(required))
        label_match = re.search(r"<key>Label</key>\s*\n\s*<string>([^<]+)</string>", text)
        if label_match is None or _LAUNCHD_LABEL.fullmatch(label_match.group(1)) is None:
            raise ValueError("launchd plist label must use the managed serve prefix")
        return True
