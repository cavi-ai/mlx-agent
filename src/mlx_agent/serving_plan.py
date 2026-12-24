"""The reviewed serving plan: one description, one preview hash, and the copies callers used to repeat.

Splash and Strata each return one contribution. Task endpoints return earlier
through task_serving.plan_start. Chat runtimes add nothing here.
"""
import hashlib
import json


class Contribution:
    """What one runtime adds to a serving plan."""

    def __init__(self, argv, values, fields, worker_entry=None):
        self.argv = list(argv)
        self.values = dict(values)
        self.fields = dict(fields)
        self.worker_entry = None if worker_entry is None else list(worker_entry)

    def apply_values(self, values):
        values.update(self.values)

    def extend_argv(self, argv):
        argv.extend(self.argv)

    def apply_fields(self, plan):
        plan.update(self.fields)

    def retarget_worker(self, worker):
        """Replace the worker program when this runtime does not use the recipe executable."""
        if self.worker_entry is None:
            return False
        worker[:1] = self.worker_entry
        return True


class MemoryBasis:
    """Sizes on a reviewed plan that reservation consumes without naming a runtime's fields."""

    def __init__(self, kind, weights=None, cap_gb=None, allocation_bytes=None, estimate_bytes=None, growth_bytes=None):
        self.kind = kind
        self.weights = weights
        self.cap_gb = cap_gb
        self.allocation_bytes = allocation_bytes
        self.estimate_bytes = estimate_bytes
        self.growth_bytes = growth_bytes


def preview_hash(plan):
    canonical = json.dumps(
        {key: plan[key] for key in sorted(plan) if key != "preview_hash"},
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def memory_basis(plan):
    """Runtime sizes stored on the plan. Missing Splash weights still raise KeyError."""
    runtime = plan.get("runtime")
    if runtime == "splash":
        return MemoryBasis("splash", weights=plan["splash_weight_bytes"], cap_gb=plan.get("splash_max_memory_gb"))
    if runtime == "strata":
        allocation = plan.get("strata_memory_allocation") or {}
        return MemoryBasis(
            "strata",
            allocation_bytes=allocation.get("estimated_resident_bytes"),
            estimate_bytes=plan.get("strata_memory_estimate_bytes"),
            growth_bytes=plan.get("strata_memory_growth_bytes"),
        )
    ssd_moe = plan.get("ssd_moe_profile")
    if isinstance(ssd_moe, dict) and ssd_moe.get("adapter_enabled") is True:
        estimated = ssd_moe.get("estimated_resident_bytes")
        if type(estimated) is int and estimated > 0:
            return MemoryBasis(
                "ssd_moe",
                weights=estimated,
                allocation_bytes=estimated,
                estimate_bytes=estimated,
            )
    return MemoryBasis("local")


def worker_config(plan, *, control_token, state_path, log_path=None, config_path=None, task_state_dir=None):
    """Config for the supervised worker. Callers supply paths; the key set lives here."""
    config = {key: plan[key] for key in ("local_path", "fingerprint", "worker_argv", "max_tokens")}
    config["runtime"] = plan["runtime"]
    if "request_defaults" in plan:
        config["request_defaults"] = plan["request_defaults"]
    config.update({key: plan[key] for key in (
        "private_worker", "access_key_file", "access_key_sha256", "api_key_sha256", "auth_runtime_sha256",
    ) if key in plan})
    if plan["runtime"] == "tasks":
        config.update(task_identity=plan["task_identity"], task_kinds=plan["task_kinds"], port=plan["port"],
                      task_runtime_fingerprint=plan["task_runtime_fingerprint"], task_state_dir=task_state_dir)
    if plan.get("adapter_path") is not None:
        config.update(adapter_path=plan["adapter_path"], adapter_identity=plan["adapter_identity"])
    if plan.get("training_binding") is not None:
        config["training_binding"] = plan["training_binding"]
    if "readiness_deadline" in plan:
        config["worker_readiness_seconds"] = plan["readiness_deadline"]
    if plan["runtime"] == "strata":
        config["strata_expert_memory_gb"] = plan.get("strata_expert_memory_gb")
        config["strata_context_tokens"] = plan.get("strata_context_tokens", 131072)
        config["strata_speculation"] = plan.get("strata_speculation", False)
        config["strata_decoding"] = plan["strata_decoding"]
        if "strata_memory_allocation" in plan:
            config["strata_memory_allocation"] = plan["strata_memory_allocation"]
    if plan["runtime"] == "splash":
        config.update({key: plan[key] for key in ("splash_served_model", "splash_weight_bytes", "splash_max_memory_gb")})
        if "splash_version" in plan:
            config["splash_version"] = plan["splash_version"]
        for key in ("splash_chat_template", "splash_chat_template_sha256"):
            if key in plan:
                config[key] = plan[key]
    for key in (
        "jit", "prefill_kernel", "decode_profile", "vision_profile", "ssd_moe_profile", "shared_prefix_cache",
        "prefix_cache",
        "splash_model_dir", "splash_model_fingerprint", "splash_draft_model", "splash_draft_fingerprint",
        "splash_launcher", "splash_runtime_fingerprint", "splash_project_cache_dir",
        "strata_memory_estimate_bytes", "strata_memory_growth_bytes",
    ):
        if key in plan:
            config[key] = plan[key]
    config.update(model=plan["repo"] or plan["path"], control_token=control_token,
                  memory_policy=plan.get("memory_policy"), state_path=state_path)
    if config_path is not None:
        config["config_path"] = str(config_path)
    if log_path is not None:
        config["log_path"] = str(log_path)
    return config


def receipt_fields(plan):
    """Plan fields copied onto a serve receipt. The caller adds pid, log, and time."""
    fields = {}
    if plan.get("jit"):
        fields["jit"] = True
    if plan.get("api_key_sha256") is not None:
        fields["api_key_sha256"] = plan["api_key_sha256"]
    if "private_worker" in plan:
        fields["protection"] = {
            "access": "api_key",
            "worker_transport": plan["private_worker"]["protocol"],
            "worker_source_sha256": plan["private_worker"]["source_sha256"],
        }
    if plan.get("task_kinds"):
        fields["task_kinds"] = plan["task_kinds"]
    if plan.get("adapter_path") is not None:
        fields.update(adapter_path=plan["adapter_path"], adapter_identity=plan["adapter_identity"])
    if plan.get("training_binding") is not None:
        fields["training_binding"] = plan["training_binding"]
    if "prefill_kernel" in plan:
        fields["prefill_kernel"] = plan["prefill_kernel"]
    if "decode_profile" in plan:
        fields["decode_profile"] = plan["decode_profile"]
    if "vision_profile" in plan:
        fields["vision_profile"] = plan["vision_profile"]
    if "ssd_moe_profile" in plan:
        fields["ssd_moe_profile"] = plan["ssd_moe_profile"]
    if "strata_decoding" in plan:
        fields["strata_decoding"] = plan["strata_decoding"]
    if "strata_memory_allocation" in plan:
        fields["strata_memory_allocation"] = plan["strata_memory_allocation"]
    if plan["runtime"] == "splash":
        fields.update(splash_served_model=plan["splash_served_model"], splash_version=plan["splash_version"])
    return fields


def request_defaults(defaults):
    """Validate worker request defaults through the shared inference policy."""
    from . import inference_defaults
    return inference_defaults.from_config(defaults)


_START_DEFAULTS = {
    "port": None,
    "max_tokens": 8192,
    "adapter_path": None,
    "path": None,
    "jit": False,
    "receipts_dir": None,
    "hf_cache": None,
    "memory_policy": None,
    "runtime_executable": None,
    "strata_speculation": False,
    "strata_decoding": None,
    "strata_expert_memory_gb": None,
    "strata_context_tokens": None,
    "training_receipt": None,
    "thinking": "default",
    "m5_prefill": False,
    "prompt_lookup": False,
    "vision_cache": False,
    "api_key_file": None,
    "api_key_sha256": None,
    "system_prompt": None,
    "default_temperature": None,
    "default_top_p": None,
    "shared_prefix_cache_mib": None,
    "splash_draft_model": None,
    "splash_max_memory_gb": None,
    "splash_max_context_tokens": None,
    "splash_tuning": None,
    "splash_chat_template": None,
    "ssd_moe_expert_memory_gb": None,
    "reuse_existing": False,
    "prefix_cache_gib": None,
    "serial_prefix_scheduling": False,
    "adaptive_prefix_scheduling": False,
    "auto_prefix_scheduling": False,
    "capacity_prefix_scheduling": False,
    "default_top_k": None,
    "default_min_p": None,
    "default_repetition_penalty": None,
    "default_presence_penalty": None,
    "default_frequency_penalty": None,
    "default_seed": None,
    "manifests": None,
    "registries": None,
}
START_FIELDS = ("repo", "runtime", "recipes") + tuple(_START_DEFAULTS)


def request_defaults_from_plan(options):
    """Validate plan-shaped request defaults through the shared inference policy."""
    from . import inference_defaults
    return inference_defaults.from_plan(inference_defaults.plan_options(options))


def normalize_start(policy):
    """Fill serve-start defaults for the fields plan_start already accepts."""
    if not isinstance(policy, dict):
        raise ValueError("serve start policy must be an object")
    unknown = set(policy).difference(START_FIELDS)
    if unknown:
        raise ValueError("unknown serve start policy fields: {0}".format(", ".join(sorted(unknown))))
    normalized = dict(_START_DEFAULTS)
    normalized.update(policy)
    for required in ("repo", "runtime", "recipes"):
        if required not in normalized:
            raise ValueError("serve start policy requires {0}".format(required))
    return normalized


def bind_start_policy(policy=None, **kwargs):
    """Normalize a serve-start policy, collecting kwargs when policy is omitted."""
    if policy is None:
        policy = kwargs
    return normalize_start(policy)


def cli_start_kwargs(arguments, runtime, recipes, executable, manifests, registries, reuse_existing):
    """Normalize serve-start CLI flags into the plan_start keyword surface."""
    from . import inference_defaults
    from .memory_policy import for_start
    from .splash_runtime import TUNING
    kwargs = {
        "repo": arguments.repo,
        "runtime": runtime,
        "recipes": recipes,
        "port": arguments.port,
        "max_tokens": arguments.max_tokens,
        "adapter_path": arguments.adapter_path,
        "training_receipt": arguments.training_receipt,
        "path": arguments.path,
        "jit": arguments.jit,
        "api_key_file": arguments.api_key_file,
        "api_key_sha256": arguments.api_key_sha256,
        "receipts_dir": arguments.receipts_dir,
        "hf_cache": arguments.hf_cache,
        "runtime_executable": executable,
        "manifests": manifests,
        "registries": registries,
        "strata_speculation": arguments.strata_speculation == "on",
        "strata_decoding": arguments.strata_decoding,
        "strata_expert_memory_gb": arguments.strata_expert_memory_gb,
        "strata_context_tokens": arguments.strata_context_tokens,
        "memory_policy": for_start(arguments, runtime),
        "thinking": arguments.thinking,
        "m5_prefill": arguments.m5_prefill,
        "prompt_lookup": arguments.prompt_lookup,
        "shared_prefix_cache_mib": arguments.shared_prefix_cache_mib,
        "serial_prefix_scheduling": arguments.serial_prefix_scheduling,
        "adaptive_prefix_scheduling": arguments.adaptive_prefix_scheduling,
        "auto_prefix_scheduling": arguments.auto_prefix_scheduling,
        "capacity_prefix_scheduling": arguments.capacity_prefix_scheduling,
        "prefix_cache_gib": arguments.prefix_cache_gib,
        "vision_cache": arguments.vision_cache,
        "splash_draft_model": arguments.splash_draft_model,
        "splash_max_memory_gb": arguments.splash_max_memory_gb,
        "splash_max_context_tokens": arguments.splash_max_context_tokens,
        "splash_tuning": {key: getattr(arguments, key) for key in TUNING if getattr(arguments, key, None) is not None},
        "splash_chat_template": arguments.splash_chat_template,
        "ssd_moe_expert_memory_gb": arguments.ssd_moe_expert_memory_gb,
        "reuse_existing": reuse_existing,
    }
    kwargs.update(inference_defaults.plan_options(vars(arguments)))
    return kwargs
