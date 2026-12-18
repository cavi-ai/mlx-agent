"""Optional Splash serving for local GGUF and MLX targets, including prepared Strata profiles."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from .serving_plan import Contribution

MIN_VERSION = (1, 7, 0)
_VERSION = re.compile(r"Splash (\d+)\.(\d+)\.(\d+)")
_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf")
# Splash's --model rule: an OWNER/REPO repository ID without "--" or "..".
_OWNER = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]*[A-Za-z0-9_])?")
_SERVED_NAME = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?")
_LAUNCHER_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "~/.local/bin")
_INSTALL = ("Install Splash 1.7.0 or later on an Apple M3 or newer with macOS 26.4 or later "
            "(brew install incoai/tap/splash); serve never installs runtimes.")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Server tuning a profile or start may set: its Splash flag and its accepted values.
TUNING = {
    "splash_verify_rows": ("--verify-rows", ("auto", "all")),
    "splash_cached_states": ("--cached-states", ("int8", "exact")),
    "splash_kv_format": ("--kv-format", ("int8", "bf16")),
    "splash_reasoning_effort": ("--reasoning-effort", EFFORTS),
    "splash_thinking_token_budget": ("--thinking-token-budget", None),
    "splash_persistent_cache": ("--persistent-cache", None),
    "splash_max_cache_disk_gb": ("--max-cache-disk", None),
    "splash_project_cache": ("--cache-dir", None),
    "splash_max_cache_disk_writes_gb": ("--max-cache-disk-writes", None),
    "splash_expert_memory_gb": ("--expert-memory", None),
    "splash_ple_memory_gb": ("--ple-memory", None),
    "splash_sparse_kv_memory_gb": ("--sparse-kv-memory", None),
    "splash_weights": ("--weights", ("original", "auto")),
}
_OPTIONAL_PLAN_TUNING = (
    "splash_project_cache",
    "splash_max_cache_disk_writes_gb",
    "splash_expert_memory_gb",
    "splash_ple_memory_gb",
    "splash_sparse_kv_memory_gb",
    "splash_weights",
)
_TEMPLATE_BYTES = 1 << 20


class SplashError(RuntimeError):
    def __init__(self, code, message, remediation=_INSTALL):
        super().__init__(message)
        self.code = code
        self.remediation = remediation


def find_launcher():
    """The `splash` launcher: MLX_AGENT_SPLASH, PATH, then the Homebrew and ~/.local/bin locations."""
    override = os.environ.get("MLX_AGENT_SPLASH")
    candidates = [override] if override else [shutil.which("splash")] + [
        str(Path(directory).expanduser() / "splash") for directory in _LAUNCHER_DIRS]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return Path(candidate).absolute()
    raise SplashError("splash_not_installed", "No executable Splash launcher was found.")


def supports_system_messages(version):
    """Enable ordered system messages only for verified Splash releases."""
    if not isinstance(version, str) or len(version) > 32 or not re.fullmatch(r'\d+\.\d+\.\d+', version):
        return False
    return tuple(int(part) for part in version.split('.')) >= (1, 6, 1)


def supports_reasoning_effort(version):
    """Enable Responses reasoning effort only for verified Splash releases."""
    if not isinstance(version, str) or len(version) > 32 or not re.fullmatch(r'\d+\.\d+\.\d+', version):
        return False
    return tuple(int(part) for part in version.split('.')) >= (1, 6, 1)


def installed_runtime(launcher=None, run=subprocess.run):
    """Version and identity of a released Splash launcher; a source checkout reports no version."""
    path = Path(launcher) if launcher is not None else find_launcher()
    try:
        result = run([str(path), "--version"], capture_output=True, text=True, timeout=30,
                     stdin=subprocess.DEVNULL, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        resolved = path.resolve()
        content = resolved.read_bytes()
    except (OSError, subprocess.SubprocessError) as error:
        raise SplashError("splash_not_installed", "The Splash launcher could not run: " + str(error)) from error
    match = _VERSION.fullmatch((result.stdout or "").strip())
    if result.returncode != 0 or match is None:
        raise SplashError("splash_not_installed", "The Splash launcher did not report a release version.")
    version = tuple(int(part) for part in match.groups())
    text = ".".join(str(part) for part in version)
    if version < MIN_VERSION:
        raise SplashError("splash_version_unsupported",
                          "Splash {0} predates 1.7.0, the oldest release mlx-agent serves.".format(text),
                          "Upgrade Splash (brew upgrade incoai/tap/splash).")
    digest = hashlib.sha256()
    for part in (str(path), str(resolved), text):
        digest.update(part.encode() + b"\0")
    digest.update(content)
    return {"launcher": str(path), "resolved": str(resolved), "version": text, "fingerprint": digest.hexdigest()}


def _engine(runtime):
    """The engine binary of a released Splash installation, beside its launcher's bin folder."""
    engine = Path(runtime["resolved"]).parents[1] / "libexec" / "engine" / "splash"
    return engine if engine.is_file() and os.access(engine, os.X_OK) else None


def worker_entry(runtime):
    """The Python program the shell launcher runs, which a supervised worker starts directly."""
    libexec = Path(runtime["resolved"]).parents[1] / "libexec"
    python, launcher = libexec / "python" / "bin" / "python3", libexec / "install" / "launcher.py"
    if not (python.is_file() and os.access(python, os.X_OK) and launcher.is_file()):
        raise SplashError("splash_not_installed", "The Splash installation has no launcher program for --jit.")
    return [str(python), str(launcher)]


def _config_digest(path):
    """Only small regular files are eligible for sharing a model-check verdict."""
    from .gguf import MAX_CONFIG_BYTES

    try:
        with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_CONFIG_BYTES:
                return None
            data = stream.read(MAX_CONFIG_BYTES + 1)
            if data and len(data) == info.st_size:
                return hashlib.sha256(data).digest()
    except OSError:
        pass
    return None


def annotate_support(outputs, run=subprocess.run):
    """Add ``splash`` to each quantized MLX output: the family Splash's engine finds its config to describe, else its refusal.

    The engine's ``model-check`` is the rule Splash holds every start to. Nothing is added without an installed
    release whose engine knows the check; Strata profiles keep their own runtime.
    """
    if not any(output.get("runtime") is None and isinstance(output.get("quantization"), dict) for output in outputs):
        return outputs
    try:
        engine = _engine(installed_runtime(run=run))
    except SplashError:
        return outputs
    if engine is None:
        return outputs
    # This invocation checks config bytes with fixed flags, never model weights.
    # A later scan may see a different runtime or config, so keep verdicts local.
    verdicts = {}
    for output in outputs:
        if output.get("runtime") is not None or not isinstance(output.get("quantization"), dict):
            continue
        config = Path(output["path"]) / "config.json"
        digest = _config_digest(config)
        if digest in verdicts:
            output["splash"] = verdicts[digest].copy()
            continue
        try:
            result = run([str(engine), "model-check", "mlx-affine", "none", str(config)],
                         capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return outputs
        if result.returncode == os.EX_USAGE:
            return outputs
        if result.returncode == 0:
            try:
                family = json.loads(result.stdout)["family"]
            except (ValueError, TypeError, KeyError):
                continue
            if not isinstance(family, str):
                continue
            output["splash"] = {"family": family}
        else:
            refusals = [line[len("error: "):] for line in (result.stderr or "").splitlines() if line.startswith("error: ")]
            reason = refusals[-1] if refusals else None
            output["splash"] = {"family": None, "reason": reason}
            # I/O errors and diagnostics naming one folder belong to that folder only.
            if not reason or not reason.startswith("no supported model has this architecture") or str(config) in reason:
                continue
        if digest is not None and _config_digest(config) == digest:
            verdicts[digest] = output["splash"]
    return outputs


def _identity(paths):
    from .strata_runtime import file_identity
    return {str(path): file_identity(path) for path in paths}


def _fingerprint(identities):
    return hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()


def _gguf_parts(path):
    if path.suffix != ".gguf" or not path.is_file():
        raise ValueError("A Splash GGUF target is a file ending in .gguf: " + str(path))
    match = _SPLIT.fullmatch(path.name)
    if match is None:
        return [path]
    stem, _, count = match.groups()
    parts = [path.with_name("{0}-{1:05d}-of-{2}.gguf".format(stem, index, count)) for index in range(1, int(count) + 1)]
    missing = [part.name for part in parts if not part.is_file()]
    if not parts or missing:
        raise FileNotFoundError("Missing split GGUF part: " + (missing[0] if missing else path.name))
    return parts


def _repository_id(value):
    owner, _, name = value.partition("/")
    return (_OWNER.fullmatch(owner) is not None and _SERVED_NAME.fullmatch(name) is not None
            and "--" not in value and ".." not in value and not value.endswith(".git"))


def _served_model(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name)
    cleaned = re.sub(r"-{2,}", "-", re.sub(r"\.{2,}", ".", cleaned))[:96].strip("-.") or "model"
    if cleaned.endswith(".git") or not _SERVED_NAME.fullmatch(cleaned):
        cleaned = "model"
    return "local/" + cleaned


def read_target(path, served_model=None):
    """Resolve a local target without loading weights: a GGUF file or part, a GGUF or MLX directory, or a Strata profile.

    ``served_model`` is a cached repository's ID, which the API then reports; otherwise the name is ``local/<name>``.
    """
    root = Path(path).expanduser().absolute()
    if served_model is not None and not _repository_id(served_model):
        raise SplashError("invalid_repo", "Splash cannot report {0} as an OWNER/REPO model ID.".format(served_model),
                          "Serve the snapshot with --path instead.")
    try:
        source = None
        if root.is_dir() and (root / "strata-model.json").is_file():
            from .gguf import GGUFError
            from .strata_runtime import StrataError, read_model
            try:
                target = Path(read_model(root)["gguf"])
            except (StrataError, GGUFError) as error:
                code = error.code if isinstance(error, StrataError) else "splash_model_invalid"
                raise SplashError(code, str(error), "Select a valid prepared Strata profile or its GGUF file.") from error
            files, weight_format, source, name = _gguf_parts(target), "gguf", "strata_profile", root.name
        elif root.is_file():
            target, files, weight_format = root, _gguf_parts(root), "gguf"
            match = _SPLIT.fullmatch(root.name)
            name = match.group(1) if match else root.stem
        elif root.is_dir() and (root / "config.json").is_file():
            config = json.loads((root / "config.json").read_text(encoding="utf-8"))
            if not isinstance(config, dict) or not isinstance(config.get("quantization"), dict):
                raise ValueError("Splash serves quantized MLX checkpoints; config.json declares no quantization.")
            weights = sorted(root.glob("*.safetensors"))
            if not weights:
                raise FileNotFoundError("The MLX directory holds no .safetensors weights.")
            target, files, weight_format, name = root, [root / "config.json", *weights], "mlx", root.name
        elif root.is_dir():
            ggufs = sorted(item for item in root.glob("*.gguf") if "mmproj" not in item.name.lower())
            groups = {(_SPLIT.fullmatch(item.name).group(1) if _SPLIT.fullmatch(item.name) else item.stem) for item in ggufs}
            if len(groups) != 1:
                raise ValueError("A Splash GGUF directory must hold the GGUF targets of exactly one name; select the file instead.")
            target, files, weight_format, name = root, _gguf_parts(ggufs[0]), "gguf", groups.pop()
        else:
            raise FileNotFoundError("The Splash target is not present: " + str(root))
        if weight_format == "gguf":
            from .gguf import GGUFError, read_gguf_header
            try:
                architecture = read_gguf_header(files[0])["metadata"].get("general.architecture")
            except GGUFError as error:
                raise ValueError("Not a readable GGUF file: " + str(error)) from error
        else:
            architecture = config.get("model_type")
        identities = _identity(files)
        return {"path": str(root), "target": str(target), "source": source, "format": weight_format,
                "architecture": architecture if isinstance(architecture, str) else None,
                "files": [str(item) for item in files], "weight_bytes": sum(item.stat().st_size for item in files),
                "served_model": served_model or _served_model(name), "fingerprint": _fingerprint(identities)}
    except SplashError:
        raise
    except FileNotFoundError as error:
        raise SplashError("model_not_local", str(error), "Point --path at local model files; serve never downloads models.") from error
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SplashError("splash_model_invalid", str(error), "Select a quantized GGUF or MLX target that Splash supports.") from error


def read_draft(path):
    """A local DFlash2 draft directory: config.json with dflash_config, and safetensors weights."""
    root = Path(path).expanduser().absolute()
    remediation = "Pass a local DFlash2 draft directory, such as a download of incoai/Qwen3.8-Flash-Next-DFlash2."
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        weights = sorted(root.glob("*.safetensors"))
        if not isinstance(config, dict) or not isinstance(config.get("dflash_config"), dict) or not weights:
            raise ValueError("The directory is not a DFlash2 draft (config.json dflash_config and safetensors weights).")
        identities = _identity([root / "config.json", *weights])
        size = sum(item.stat().st_size for item in weights)
    except (OSError, ValueError, TypeError) as error:
        raise SplashError("splash_draft_invalid", str(error), remediation) from error
    return {"path": str(root), "fingerprint": _fingerprint(identities), "weight_bytes": size}


def read_chat_template(path):
    """A local Jinja chat template file, bound to the preview by its SHA-256."""
    root = Path(path).expanduser().absolute()
    remediation = "Pass a UTF-8 Jinja chat template file of at most 1 MiB."
    try:
        content = root.read_bytes()
        if not root.is_file() or len(content) > _TEMPLATE_BYTES or not content.strip():
            raise ValueError("The chat template is not a non-empty file of at most 1 MiB: " + str(root))
        content.decode("utf-8")
    except (OSError, ValueError) as error:
        raise SplashError("splash_chat_template_invalid", str(error), remediation) from error
    return {"path": str(root), "sha256": hashlib.sha256(content).hexdigest()}


def _invalid(message, flag):
    return SplashError("invalid_arguments", message, "Pass {0} with a supported value.".format(flag))


def tuning_arguments(tuning):
    """Splash server tuning: TUNING keys to flags, sizes as whole bytes; unknown keys and values are refused."""
    tuning = dict(tuning or {})
    unknown = sorted(set(tuning) - set(TUNING))
    if unknown:
        raise SplashError("invalid_arguments", "Unknown Splash settings: " + ", ".join(unknown), "Remove them.")
    name = tuning.get("splash_project_cache")
    writes = tuning.get("splash_max_cache_disk_writes_gb")
    if name is not None:
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
            raise _invalid("Splash project cache name must be a lowercase slug of at most 64 characters.", "--splash-project-cache")
        if tuning.get("splash_persistent_cache") is False:
            raise _invalid("A Splash project cache requires persistent caching.", "--splash-persistent-cache")
        for key in ("splash_max_cache_disk_gb", "splash_max_cache_disk_writes_gb"):
            value = tuning.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value * 1e9 <= 4096e9:
                raise _invalid("A Splash project cache requires positive disk and write caps of at least one byte.", "--" + key.replace("_", "-"))
    elif writes is not None:
        raise _invalid("A Splash write cap requires a named project cache.", "--splash-project-cache")
    args = []
    for key, (flag, choices) in TUNING.items():
        value = tuning.get(key)
        if value is None or key == "splash_project_cache":
            continue
        cli = "--splash-" + flag[2:]
        if choices is not None:
            if not isinstance(value, str) or value not in choices:
                raise _invalid("Splash {0} must be one of {1}.".format(flag[2:], ", ".join(choices)), cli)
            args += [flag, value]
        elif key == "splash_thinking_token_budget":
            if type(value) is not int or not 0 <= value <= 1_010_000:
                raise _invalid("Splash thinking budget must be an integer from 0 to 1010000 tokens.",
                               "--splash-thinking-budget")
            args += [flag, str(value)]
        elif key == "splash_persistent_cache":
            if type(value) is not bool:
                raise _invalid("Splash persistent cache must be on or off.", cli)
            args += [flag] if value else []
        elif key in ("splash_expert_memory_gb", "splash_ple_memory_gb"):
            if value == "off":
                args += [flag, "off"]
            elif type(value) not in (int, float) or not math.isfinite(value) or not (1 <= value * 1e9 and value <= 4096):
                raise _invalid(
                    "Splash {0} must be 'off' or a positive finite value up to 4096 GB (at least one byte).".format(flag[2:]),
                    cli + "-gb",
                )
            else:
                args += [flag, str(math.floor(value * 1e9))]
        elif key == "splash_sparse_kv_memory_gb":
            if type(value) not in (int, float) or not math.isfinite(value) or not (1 <= value * 1e9 and value <= 4096):
                raise _invalid(
                    "Splash sparse KV memory must be a positive finite value up to 4096 GB (at least one byte).",
                    cli + "-gb",
                )
            args += [flag, str(math.floor(value * 1e9))]
        elif type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 4096:
            raise _invalid("Splash SSD cache size must be a finite value from 0 to 4096 GB; 0 turns it off.", cli + "-gb")
        else:
            args += [flag, str(math.floor(value * 1e9))]
    if name is not None and not tuning.get("splash_persistent_cache"):
        args.append("--persistent-cache")
    return args


def project_cache_directory(root, name, digest, fields):
    """Derive a project cache namespace without creating it."""
    binding = {"project": name, "auth": digest, **fields}
    namespace = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return str(Path(root).absolute() / "splash-cache" / namespace)


def _macos_acl_allows_access(fd):
    """Check extended ACLs on the opened directory, independent of mode bits."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_get_fd.argtypes = [ctypes.c_int]
    libc.acl_get_fd.restype = ctypes.c_void_p
    libc.acl_get_entry.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    libc.acl_get_tag_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    libc.acl_free.argtypes = [ctypes.c_void_p]

    acl = libc.acl_get_fd(fd)
    if acl is None:
        error = ctypes.get_errno()
        if error == errno.ENOENT:  # The opened directory has no ACL.
            return False
        raise OSError(error, os.strerror(error))
    try:
        entry = ctypes.c_void_p()
        tag = ctypes.c_int()
        entry_id = 0  # ACL_FIRST_ENTRY
        while libc.acl_get_entry(acl, entry_id, ctypes.byref(entry)) == 0:
            if libc.acl_get_tag_type(entry, ctypes.byref(tag)) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            if tag.value != 2:  # ACL_EXTENDED_DENY
                return True
            entry_id = -1  # ACL_NEXT_ENTRY
        error = ctypes.get_errno()
        if error != errno.EINVAL:  # Darwin signals the end of the ACL with EINVAL.
            raise OSError(error, os.strerror(error))
        return False
    finally:
        libc.acl_free(acl)


def prepare_project_cache(path):
    """Create a private cache whose path other users cannot replace."""
    from .transactions import _walk_directory

    cache = Path(path)
    uid = os.geteuid()

    def check_acl(fd):
        if sys.platform == "darwin" and _macos_acl_allows_access(fd):
            raise ValueError("Splash cache path must have no allow ACL entries: " + str(cache))

    def check_ancestor(fd, child):
        info = os.fstat(fd)
        writable_by_others = info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        # A trusted sticky directory protects each child owned by root or uid.
        # The traversal checks that child's ownership before descending again.
        if info.st_uid not in (0, uid) or (writable_by_others and not info.st_mode & stat.S_ISVTX):
            raise ValueError(f"Splash cache ancestor before {child!r} must be protected from other users' writes: {cache}")
        check_acl(fd)

    for directory in (cache.parent, cache):
        _, fd = _walk_directory(directory, create=True, component_hook=check_ancestor)
        try:
            info = os.fstat(fd)
            if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
                raise ValueError("Splash cache directory must be owned by the current user and mode 0700: " + str(directory))
            check_acl(fd)
        finally:
            os.close(fd)


def reported_context_tokens(payload):
    if not isinstance(payload, dict):
        return None
    entries = payload.get("data")
    if not isinstance(entries, list) or not entries:
        return None
    values = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        value = entry.get("context_length")
        if type(value) is not int or not 512 <= value <= 1010000:
            return None
        values.append(value)
    return values[0] if all(value == values[0] for value in values) else None


def serve_arguments(draft=None, max_memory_gb=None, max_context_tokens=None, tuning=None, chat_template=None):
    """Bounded Splash options appended after the recipe; sizes go as whole bytes, never binary-unit text."""
    args = []
    if draft is not None:
        args += ["--draft-model", draft["path"]]
    if max_memory_gb is not None:
        if type(max_memory_gb) not in (int, float) or not math.isfinite(max_memory_gb) or not 1 <= max_memory_gb <= 1024:
            raise SplashError("invalid_arguments", "Splash memory must be a finite value from 1 to 1024 GB.",
                              "Pass --splash-max-memory-gb in decimal GB.")
        args += ["--max-memory", str(math.floor(max_memory_gb * 1e9))]
    if max_context_tokens is not None:
        if type(max_context_tokens) is not int or not 512 <= max_context_tokens <= 1_010_000:
            raise SplashError("invalid_arguments", "Splash context must be an integer from 512 to 1010000 tokens.",
                              "Pass --splash-max-context in tokens.")
        args += ["--max-context", str(max_context_tokens)]
    args += tuning_arguments(tuning)
    if chat_template is not None:
        args += ["--chat-template-file", chat_template["path"]]
    return args


def plan_contribution(local_path, has_repo, repo, hf_cache, adapter_path, jit, runtime_executable,
                      draft_model, max_memory_gb, max_context_tokens, tuning=None, chat_template=None):
    """Splash's part of a serving plan. Raises SplashError; the caller maps it."""
    if adapter_path is not None:
        raise SplashError("invalid_arguments", "Splash serves local weights without a LoRA adapter.",
                          "Remove the adapter path.")
    tuning_arguments(tuning)
    template = read_chat_template(chat_template) if chat_template is not None else None
    model_dir = local_path
    if has_repo:
        from .convert import cached_snapshot
        snapshot = cached_snapshot(repo.strip(), hf_cache)
        if snapshot is None:
            raise SplashError("model_not_local", "The repository is not in the Hugging Face cache: " + repo.strip(),
                              "Download it first; serve never downloads models.")
        model_dir = str(snapshot)
    if jit and not Path(model_dir).is_dir():
        raise SplashError("invalid_arguments", "--jit serves a model directory.",
                          "Select the directory that holds the GGUF, or the Strata profile.")
    target = read_target(model_dir, served_model=repo.strip() if has_repo else None)
    draft = read_draft(draft_model) if draft_model is not None else None
    runtime = installed_runtime()
    if runtime_executable is not None and runtime_executable != runtime["launcher"]:
        raise SplashError("splash_not_installed", "The reviewed Splash launcher changed.")
    fields = {"splash_launcher": runtime["launcher"],
              "splash_version": runtime["version"], "splash_runtime_fingerprint": runtime["fingerprint"],
              "splash_model_fingerprint": target["fingerprint"], "splash_target": target["target"],
              "splash_model_dir": model_dir, "splash_served_model": target["served_model"],
              "splash_source": target["source"], "splash_draft_model": draft["path"] if draft else None,
              "splash_draft_fingerprint": draft["fingerprint"] if draft else None,
              "splash_max_memory_gb": max_memory_gb, "splash_max_context_tokens": max_context_tokens,
              **{key: (tuning or {}).get(key) for key in TUNING
                 if key not in _OPTIONAL_PLAN_TUNING or (tuning or {}).get(key) is not None},
              "splash_chat_template": template["path"] if template else None,
              "splash_chat_template_sha256": template["sha256"] if template else None,
              "weight_format": target["format"], "weight_bytes": target["weight_bytes"],
              "weights_preserved": True, "readiness_deadline": 900}
    entry = worker_entry(runtime) if jit else None
    if jit:
        fields.update(splash_worker_entry=entry,
                      splash_weight_bytes=target["weight_bytes"] + (draft["weight_bytes"] if draft else 0))
    values = {"executable": runtime["launcher"], "served_model": target["served_model"], "splash_target": target["target"]}
    return Contribution(serve_arguments(draft, max_memory_gb, max_context_tokens, tuning, template),
                        values, fields, worker_entry=entry)
