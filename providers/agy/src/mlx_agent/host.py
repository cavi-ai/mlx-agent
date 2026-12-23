"""Local host inventory probes used by Scout."""

import subprocess
from dataclasses import asdict, dataclass


def _eligibility(versions, required, available, eligible):
    mismatches = [key for key, expected in required.items() if versions.get(key) != expected]
    reason = ("runtime_unavailable" if not available else "version_mismatch" if mismatches
              else "source_mismatch" if not eligible else "eligible")
    return {"eligible": bool(eligible and available and not mismatches), "reason": reason,
            "versions": versions, "required_versions": required, "version_mismatches": mismatches}


def runtime_eligibility(text="mlx_lm.server", vision="mlx_vlm.server"):
    """Explain the launch gates without exposing entrypoint paths or starting servers."""
    import platform
    import sys
    from . import prefill_runtime, shared_prefix_cache, vision_runtime
    from .private_serve import runtime_python

    try:
        facts = shared_prefix_cache.identity(runtime_python(text), require_supported=False)
        prefix = _eligibility(facts["versions"], shared_prefix_cache.VERSIONS, True,
                              shared_prefix_cache.supported(facts))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        prefix = _eligibility({}, shared_prefix_cache.VERSIONS, False, False)
    facts = vision_runtime.identity(vision)
    features = _eligibility(facts["versions"], vision_runtime.VERSIONS, facts["runtime_python"],
                            vision_runtime.available(facts))
    versions = prefill_runtime.identity()["versions"]
    wrapped = prefill_runtime.can_wrap_runtime(text)
    prefill = {"eligible": False, "versions": versions, "supported_versions": prefill_runtime.SUPPORTED_VERSIONS}
    if not wrapped:
        prefill["reason"] = "interpreter_mismatch"
    elif not prefill_runtime.versions_supported(versions):
        prefill["reason"] = "version_mismatch"
    else:
        try:
            import mlx.core as mx
            architecture = mx.device_info().get("architecture")
            eligible = prefill_runtime.runtime_supported(sys.platform, platform.mac_ver()[0], versions, architecture)
            prefill.update(eligible=eligible, reason="eligible" if eligible else "unsupported_platform",
                           architecture=architecture)
        except (ImportError, OSError, RuntimeError, AttributeError):
            prefill["reason"] = "hardware_unavailable"
    return {"shared_prefix_cache": prefix, "vision_cache": features, "m5_prefill": prefill}


@dataclass(frozen=True)
class HostInventory:
    ram_gb: object = None
    chip: object = None
    ollama: bool = False
    lmstudio: bool = False

    @staticmethod
    def runtime_supports(runtime, role):
        """Whether a runtime can serve the requested model class, independent of install state."""
        from .models import TASK_ROLE_TYPES

        # Speech, image, video, 3D and music models run on task backends, not chat servers.
        if role in TASK_ROLE_TYPES:
            return False
        if runtime == "mlx-vlm":
            return role == "vision"
        if role == "vision":
            return False
        return runtime in ("mlx_lm", "ollama", "lmstudio", "litellm")

    @classmethod
    def detect(cls, http_get, check_output=None):
        return cls.inspect(http_get, check_output=check_output)[0]

    @classmethod
    def inspect(cls, http_get, check_output=None):
        """Return bounded local inventory plus classified unavailable-probe warnings."""
        check_output = check_output or subprocess.check_output
        values = {"ram_gb": None, "chip": None, "ollama": False, "lmstudio": False}
        warnings = []
        try:
            values["ram_gb"] = round(int(check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 1073741824)
        except Exception:
            warnings.append({"code": "host_probe_unavailable", "probe": "memory", "message": "Host memory probe unavailable."})
        try:
            values["chip"] = check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            warnings.append({"code": "host_probe_unavailable", "probe": "chip", "message": "Host chip probe unavailable."})
        try:
            http_get("http://127.0.0.1:11434/api/tags", timeout=3)
            values["ollama"] = True
        except Exception:
            warnings.append({"code": "runtime_probe_unavailable", "probe": "ollama", "message": "Local runtime probe unavailable."})
        try:
            http_get("http://localhost:1234/v1/models", timeout=3)
            values["lmstudio"] = True
        except Exception:
            warnings.append({"code": "runtime_probe_unavailable", "probe": "lmstudio", "message": "Local runtime probe unavailable."})
        return cls(**values), warnings

    def to_dict(self):
        return asdict(self)
