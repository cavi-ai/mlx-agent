"""Declared MLX converter backends: manifests, model-type registries, isolated envs."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import zipfile
import sys
from pathlib import Path

BACKENDS_DIR = Path(__file__).resolve().parent / "resources" / "backends"
PORTS_DIR = Path(__file__).resolve().parent / "resources" / "ports"
MANIFEST_SCHEMA = "backend/1"
INSTALL_MARKER = ".mlx-agent-backend.json"
PORT_MARKER = ".mlx-agent-port.json"
CATEGORIES = ("text_llm", "vision_language", "speech_to_text", "text_to_speech", "classification", "image_generation",
              "video_generation", "music_generation", "mesh_generation", "image_segmentation", "source_separation",
              "embedding")
MAX_PROBE_FILES = 4000
MAX_PROBE_FILE_BYTES = 1024 * 1024
QUANTIZED_BITS = (2, 3, 4, 5, 6, 8)
FLOAT_BITS = (16, 32)
CONVERSION_BITS = QUANTIZED_BITS + FLOAT_BITS
OPTIONAL_DEFAULT_BITS = (4, 5, 6, 8)
UNQUANTIZED_BITS = 32  # full-precision weights; only ports that declare it in port_bits accept it
TYPE_PREFERENCE = {
    "embedding": ("mlx-embeddings",),
    "speech_to_text": ("mlx-audio",),
    "text_to_speech": ("mlx-audio",),
    "music_generation": ("mlx-audio",),
    "vision_language": ("mlx-vlm", "mlx-lm"),
    "text_llm": ("mlx-lm", "mlx-vlm"),
    "classification": ("mlx-embeddings",),
    "image_generation": ("mflux",),
    "video_generation": ("mlx-video",),
    "mesh_generation": ("mlx-3d",),
    "image_segmentation": ("sam2",),
    "source_separation": ("mlx-audio",),
}
DEFAULT_PREFERENCE = ("mlx-lm", "mlx-vlm", "mlx-audio")
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_PORT = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PORT_FILE = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_PIPELINE = re.compile(r"[A-Z][A-Za-z0-9]{0,95}")
_REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_DOWNLOAD_URL = re.compile(r"https://[a-z0-9.-]+\.[a-z]{2,}(/[A-Za-z0-9_.-]+)*/[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_STRIP_SUFFIXES = ("_encoder", "_decoder", "_text", "_vision", "_audio", "_model")
_VISION_FILE = re.compile(r"(vision|visual|image|siglip|clip)", re.IGNORECASE)
_ENV_ALLOWLIST = (
    "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "HF_HOME", "HF_HUB_CACHE",
    "HF_HUB_OFFLINE", "XDG_CACHE_HOME", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
)


class BackendError(RuntimeError):
    """Classified backend failure safe to surface in a result envelope."""

    def __init__(self, code, message, remediation):
        super().__init__(message)
        self.code = code
        self.remediation = remediation


def normalize_type(value):
    return str(value).strip().lower().replace("-", "_")


def squash_type(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def load_manifests(directory=BACKENDS_DIR):
    manifests = {}
    for path in sorted(Path(directory).glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        _validate_manifest(value, path)
        manifests[value["id"]] = value
    return manifests


def _invalid(path, detail):
    return BackendError(
        "manifest_invalid",
        "{0}: {1}".format(Path(path).name, detail),
        "Fix the backend manifest under resources/backends.",
    )


def _validate_manifest(value, path):
    if not isinstance(value, dict):
        raise _invalid(path, "manifest must be an object")
    required = {
        "schema": str, "id": str, "version": str, "builtin": bool, "package": str,
        "convert": str, "categories": dict, "remap_files": dict, "registry": dict,
    }
    for key, kind in required.items():
        if not isinstance(value.get(key), kind):
            raise _invalid(path, "field {0} must be {1}".format(key, kind.__name__))
    if value["schema"] != MANIFEST_SCHEMA or not _ID.fullmatch(value["id"]) or Path(path).stem != value["id"]:
        raise _invalid(path, "schema or id mismatch")
    if not set(value["categories"]) <= set(CATEGORIES) or not value["categories"]:
        raise _invalid(path, "categories must be a non-empty subset of {0}".format(list(CATEGORIES)))
    if not set(value["remap_files"]) <= set(value["categories"]):
        raise _invalid(path, "remap_files keys must be declared categories")
    if not value["builtin"] and not isinstance(value.get("lock"), str):
        raise _invalid(path, "an optional backend needs a lock file")
    ports = value.get("ports", {})
    if not isinstance(ports, dict) or not set(ports) <= set(value["categories"]):
        raise _invalid(path, "ports keys must be declared categories")
    for names in ports.values():
        if not isinstance(names, list) or not all(isinstance(name, str) and _PORT.fullmatch(name) for name in names):
            raise _invalid(path, "ports must list module names")
    ported = {name for names in ports.values() for name in names}
    rules = value.get("port_quantize", {})
    if not isinstance(rules, dict) or not set(rules) <= ported:
        raise _invalid(path, "port_quantize keys must be declared ports")
    for rule in rules.values():
        if not isinstance(rule, dict) or not set(rule) <= {"include", "exclude", "group_size"} or not all(
            isinstance(rule.get(key, []), list) and all(isinstance(item, str) for item in rule.get(key, []))
            for key in ("include", "exclude")
        ):
            raise _invalid(path, "port_quantize rules list include and exclude name parts")
        group = rule.get("group_size", 64)
        if not isinstance(group, int) or isinstance(group, bool) or group not in (32, 64, 128):
            raise _invalid(path, "port_quantize group_size must be 32, 64, or 128")
    bits = value.get("port_bits", {})
    if not isinstance(bits, dict) or not set(bits) <= ported or not all(
        _valid_widths(widths, CONVERSION_BITS) for widths in bits.values()
    ):
        raise _invalid(path, "port_bits map declared ports to supported conversion widths")
    if "q_bits" in value and not _valid_widths(value["q_bits"], QUANTIZED_BITS):
        raise _invalid(path, "q_bits lists the supported quantized widths the backend's converter accepts")
    converters = value.get("port_convert", {})
    if not isinstance(converters, dict) or not set(converters) <= ported or not all(
        isinstance(module, str) and _PORT.fullmatch(module) for module in converters.values()
    ):
        raise _invalid(path, "port_convert maps declared ports to a module inside the port")
    inference_only = value.get("port_inference_only", [])
    if not isinstance(inference_only, list) or not all(
        isinstance(name, str) and name in ported and name not in converters for name in inference_only
    ):
        raise _invalid(path, "port_inference_only lists declared ports that cannot convert checkpoints")
    prompted = value.get("port_prompted", [])
    if not isinstance(prompted, list) or not all(
        isinstance(name, str) and name in ports.get("source_separation", ()) for name in prompted
    ):
        raise _invalid(path, "port_prompted lists declared source-separation ports that separate a text prompt")
    pipelines = value.get("port_pipelines", {})
    if not isinstance(pipelines, dict) or not all(
        isinstance(name, str) and _PIPELINE.fullmatch(name) and port in ported for name, port in pipelines.items()
    ):
        raise _invalid(path, "port_pipelines map diffusers pipeline classes to declared ports")
    recipes = value.get("port_recipes", {})
    if not isinstance(recipes, dict) or not all(_valid_recipe(repo, recipe, ported) for repo, recipe in recipes.items()):
        raise _invalid(path, "port_recipes map repositories to a declared port, a pinned base repository, and a LoRA file")
    signatures = value.get("port_signatures", {})
    if not isinstance(signatures, dict) or not set(signatures) <= ported or not all(
        isinstance(files, list) and files and all(
            isinstance(name, str) and _PORT_FILE.fullmatch(name) and ".." not in name.split("/") for name in files
        )
        for files in signatures.values()
    ):
        raise _invalid(path, "port_signatures map declared ports to the relative files that identify them")
    requires = value.get("port_requires", {})
    if not isinstance(requires, dict) or not set(requires) <= ported or not all(
        isinstance(sources, dict) and sources and all(_valid_requirement(repo, files) for repo, files in sources.items())
        for sources in requires.values()
    ):
        raise _invalid(path, "port_requires map declared ports to other repositories and the files their converter reads there")
    downloads = value.get("port_downloads", {})
    if not isinstance(downloads, dict) or not set(downloads) <= ported or not all(
        isinstance(entries, list) and entries and all(_valid_download(entry) for entry in entries)
        and len({download_name(entry) for entry in entries}) == len(entries)
        for entries in downloads.values()
    ):
        raise _invalid(path, "port_downloads map declared ports to the https files (url, sha256, size) their converter reads")


def _valid_download(entry):
    return isinstance(entry, dict) and set(entry) == {"url", "sha256", "size"} and isinstance(entry["url"], str) \
        and bool(_DOWNLOAD_URL.fullmatch(entry["url"])) and isinstance(entry["sha256"], str) \
        and bool(_SHA256.fullmatch(entry["sha256"])) and type(entry["size"]) is int and entry["size"] > 0


def download_name(entry):
    """The file name a port download is stored and passed to its converter under: the URL's last segment."""
    return entry["url"].rsplit("/", 1)[-1]


def _valid_requirement(repo, files):
    return isinstance(repo, str) and bool(_REPO_ID.fullmatch(repo)) and isinstance(files, list) and bool(files) and all(
        isinstance(name, str) and _PORT_FILE.fullmatch(name) and ".." not in name.split("/") for name in files
    )


def _valid_widths(widths, allowed):
    return isinstance(widths, list) and bool(widths) and all(
        isinstance(width, int) and not isinstance(width, bool) and width in allowed for width in widths
    ) and len(set(widths)) == len(widths)


def _valid_recipe(repo, recipe, ported):
    if not isinstance(repo, str) or not _REPO_ID.fullmatch(repo) or not isinstance(recipe, dict):
        return False
    if set(recipe) != {"port", "base", "base_revision", "lora", "lora_scale"} or recipe["port"] not in ported:
        return False
    scale = recipe["lora_scale"]
    return (
        isinstance(recipe["base"], str) and bool(_REPO_ID.fullmatch(recipe["base"]))
        and isinstance(recipe["base_revision"], str) and bool(_COMMIT.fullmatch(recipe["base_revision"]))
        and isinstance(recipe["lora"], str) and bool(_PORT_FILE.fullmatch(recipe["lora"])) and ".." not in recipe["lora"].split("/")
        and recipe["lora"].endswith(".safetensors")
        and isinstance(scale, (int, float)) and not isinstance(scale, bool) and 0 < scale <= 4
    )


def port_for_pipeline(class_name, manifests):
    """The port that converts a diffusers pipeline class (``model_index.json`` ``_class_name``), or None."""
    for backend_id in sorted(manifests):
        port = (manifests[backend_id].get("port_pipelines") or {}).get(class_name)
        if port:
            return port
    return None


def recipe_for(repo, manifests):
    """A curated recipe for a repository whose model is a base checkpoint plus its own LoRA, or None.

    Each recipe was checked against the repository's merged weights; the result
    carries the backend and port with the recipe fields.
    """
    wanted = (repo or "").casefold()
    for backend_id in sorted(manifests):
        for name, recipe in (manifests[backend_id].get("port_recipes") or {}).items():
            if name.casefold() == wanted:
                return dict(recipe, backend=backend_id, repo=name)
    return None


def quantize_rule(model_type, backend_id, manifests):
    """The tensor-name rule a port declares for what its converter quantizes, or None."""
    manifest = manifests.get(backend_id) or {}
    return (manifest.get("port_quantize") or {}).get(normalize_type(model_type or ""))


def _port_category(manifest, name):
    for category, names in sorted((manifest.get("ports") or {}).items()):
        if name in names:
            return category
    return None


def port_converter(model_type, backend_id, manifests):
    """The module a port ships for converting its own checkpoints, or None for the backend's converter."""
    manifest = manifests.get(backend_id) or {}
    name = normalize_type(model_type or "")
    module = (manifest.get("port_convert") or {}).get(name)
    category = _port_category(manifest, name)
    if module is None or category is None:
        return None
    return "{0}.{1}".format(_module_path(manifest, category, name), module)


def port_is_inference_only(model_type, backend_id, manifests):
    manifest = manifests.get(backend_id) or {}
    return normalize_type(model_type or "") in manifest.get("port_inference_only", ())


def port_is_prompted(model_type, backend_id, manifests):
    """Whether a separation port separates the sound a text prompt names instead of a fixed stem."""
    manifest = manifests.get(backend_id) or {}
    return normalize_type(model_type or "") in manifest.get("port_prompted", ())


def port_bits(model_type, backend_id, manifests):
    """The bit widths a port converts to, or None for every supported width."""
    manifest = manifests.get(backend_id) or {}
    widths = (manifest.get("port_bits") or {}).get(normalize_type(model_type or ""))
    return sorted(widths) if widths else None


def conversion_bits(model_type, backend_id, manifests):
    """The bit widths a conversion offers: the port's, else the backend converter's, else every quantized width."""
    widths = port_bits(model_type, backend_id, manifests)
    if widths:
        return widths
    declared = (manifests.get(backend_id) or {}).get("q_bits")
    return sorted(declared) if declared else list(CONVERSION_BITS if backend_id in (None, "mlx-lm") else OPTIONAL_DEFAULT_BITS)


def port_files(model_type, backend_id, manifests):
    """The files that identify a port's checkpoints (its signature), or None."""
    manifest = manifests.get(backend_id) or {}
    return (manifest.get("port_signatures") or {}).get(normalize_type(model_type or ""))


def snapshot_files(model_type, manifests):
    """A ported type's files, the whole of what its converter reads, in whichever backend declares it; or None."""
    for backend_id in sorted(manifests):
        files = port_files(model_type, backend_id, manifests)
        if files:
            return files
    return None


def port_requirements(model_type, manifests):
    """The files a ported type's converter reads from other repositories, by repository; empty when none."""
    for backend_id in sorted(manifests):
        found = (manifests[backend_id].get("port_requires") or {}).get(normalize_type(model_type or ""))
        if found:
            return found
    return {}


def port_downloads(model_type, manifests):
    """The files a ported type's converter reads from outside Hugging Face (url, sha256, size); empty when none."""
    for backend_id in sorted(manifests):
        found = (manifests[backend_id].get("port_downloads") or {}).get(normalize_type(model_type or ""))
        if found:
            return found
    return []


def downloads_root(env=None):
    """Where ``intake fetch`` keeps port downloads, each under its sha256."""
    return backends_root(env).parent / "downloads"


def download_path(entry, root=None):
    return Path(root if root is not None else downloads_root()) / entry["sha256"] / download_name(entry)


def port_for_files(names, manifests):
    """The ported model type whose identifying files a repository carries (repos without a root config)."""
    present = set(names)
    for backend_id in sorted(manifests):
        for port, files in sorted((manifests[backend_id].get("port_signatures") or {}).items()):
            if set(files) <= present:
                return port
    return None


def backends_root(env=None):
    env = os.environ if env is None else env
    base = env.get("XDG_DATA_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".local" / "share"
    return root / "mlx-workbench" / "backends"


def backend_target(manifest, root=None):
    return Path(root if root is not None else backends_root()) / manifest["id"]


def backend_python(manifest, root=None):
    if manifest["builtin"]:
        return Path(sys.executable)
    return backend_target(manifest, root) / "bin" / "python"


def read_install_marker(manifest, root=None):
    location = backend_target(manifest, root) / INSTALL_MARKER
    try:
        value = json.loads(location.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    if value.get("id") != manifest["id"] or value.get("version") != manifest["version"]:
        return None
    return value


def is_installed(manifest, root=None, find_spec=importlib.util.find_spec):
    if manifest["builtin"]:
        try:
            return find_spec(manifest["package"]) is not None
        except (ImportError, ValueError):
            return False
    return read_install_marker(manifest, root) is not None and backend_python(manifest, root).exists()


def package_dir(manifest, root=None, find_spec=importlib.util.find_spec):
    if manifest["builtin"]:
        try:
            spec = find_spec(manifest["package"])
        except (ImportError, ValueError):
            return None
        if spec is None or not spec.submodule_search_locations:
            return None
        return Path(list(spec.submodule_search_locations)[0])
    lib = backend_target(manifest, root) / "lib"
    for candidate in sorted(lib.glob("python3.*/site-packages/{0}".format(manifest["package"]))):
        if candidate.is_dir():
            return candidate
    return None


def _module_name(relative, prefix):
    if not relative.startswith(prefix):
        return None
    parts = relative[len(prefix):].split("/")
    if len(parts) == 2 and parts[1] == "__init__.py":
        name = parts[0]
    elif len(parts) == 1 and parts[0].endswith(".py"):
        name = parts[0][:-3]
    else:
        return None
    if not name or name.startswith("_"):
        return None
    return name


def _vision_marker(relative, prefix):
    """The module a `<prefix><module>/<file>.py` vision/image file belongs to."""
    if not relative.startswith(prefix):
        return None
    parts = relative[len(prefix):].split("/")
    if len(parts) != 2 or not parts[0] or parts[0].startswith("_"):
        return None
    if not parts[1].endswith(".py") or parts[1] == "__init__.py":
        return None
    return parts[0] if _VISION_FILE.search(parts[1][:-3]) else None


def _category_prefixes(manifest):
    return [directory.strip("/") + "/" for directory in manifest["categories"].values()]


def _vision_prefix(manifest):
    directory = manifest["categories"].get("vision_language")
    return directory.strip("/") + "/" if directory is not None else None


def _remap_files(manifest):
    return {relative for files in manifest["remap_files"].values() for relative in files}


def probe_sources_from_wheel(wheel_path, manifest):
    """Read only the files the registry probe needs from a wheel."""
    package_prefix = manifest["package"] + "/"
    prefixes = _category_prefixes(manifest)
    vision = _vision_prefix(manifest)
    remap = _remap_files(manifest)
    sources = {}
    with zipfile.ZipFile(wheel_path) as archive:
        for info in archive.infolist():
            if not info.filename.startswith(package_prefix) or info.file_size > MAX_PROBE_FILE_BYTES:
                continue
            relative = info.filename[len(package_prefix):]
            if relative in remap or any(_module_name(relative, prefix) for prefix in prefixes):
                sources[relative] = archive.read(info).decode("utf-8", errors="replace")
            elif vision and _vision_marker(relative, vision):
                sources[relative] = ""
            if len(sources) >= MAX_PROBE_FILES:
                break
    return sources


def _probe_entries(directory):
    try:
        with os.scandir(directory) as entries:
            return sorted(entries, key=lambda entry: entry.name)
    except (FileNotFoundError, NotADirectoryError):
        return []


def _probe_candidates(directory, manifest):
    """Yield package-relative paths and whether only the filename matters."""
    for relative in sorted(_remap_files(manifest)):
        yield relative, False
    vision = _vision_prefix(manifest)
    for prefix in _category_prefixes(manifest):
        for entry in _probe_entries(os.path.join(directory, prefix)):
            if entry.name.startswith("_"):
                continue
            relative = prefix + entry.name
            if entry.is_dir():
                yield relative + "/__init__.py", False
                if prefix == vision:
                    for child in _probe_entries(entry.path):
                        marker = relative + "/" + child.name
                        if _vision_marker(marker, prefix):
                            yield marker, True
            elif _module_name(relative, prefix):
                yield relative, False


def probe_sources_from_directory(directory, manifest):
    """Apply the same file and size limits to modules, remappings and markers."""
    sources = {}
    for relative, marker in _probe_candidates(directory, manifest):
        if relative in sources:
            continue
        path = os.path.join(directory, relative)
        try:
            info = os.stat(path)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_PROBE_FILE_BYTES:
                continue
            if marker:
                sources[relative] = ""
            else:
                with open(path, "rb") as stream:
                    data = stream.read(info.st_size + 1)
                if len(data) != info.st_size:
                    continue
                sources[relative] = data.decode("utf-8", errors="replace")
        except OSError:
            continue
        if len(sources) >= MAX_PROBE_FILES:
            break
    return dict(sorted(sources.items()))


def _binds_model(text):
    # Non-ASCII identifiers can normalize to Model during parsing.
    if text.isascii() and "Model" not in text:
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Model":
            return True
        if isinstance(node, ast.ImportFrom) and any(
            (alias.asname or alias.name) == "Model" for alias in node.names
        ):
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "Model" for target in node.targets
        ):
            return True
    return False


def _remapping(text):
    if text.isascii() and "MODEL_REMAPPING" not in text:
        return {}
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not any(isinstance(target, ast.Name) and target.id == "MODEL_REMAPPING" for target in targets):
            continue
        try:
            literal = ast.literal_eval(value)
        except ValueError:
            return {}
        if isinstance(literal, dict):
            return {
                normalize_type(key): normalize_type(item)
                for key, item in literal.items()
                if isinstance(key, str) and isinstance(item, str)
            }
    return {}


def registry_from_sources(sources, manifest):
    """Model types and MODEL_REMAPPING per category from probe sources."""
    registry = {}
    for category, directory in sorted(manifest["categories"].items()):
        prefix = directory.strip("/") + "/"
        names = set()
        for relative, text in sources.items():
            module = _module_name(relative, prefix)
            if module and _binds_model(text):
                names.add(normalize_type(module))
        remapping = {}
        for relative in manifest["remap_files"].get(category, ()):
            remapping.update(_remapping(sources.get(relative, "")))
        registry[category] = {"model_types": sorted(names), "remapping": dict(sorted(remapping.items()))}
        if category == "vision_language":
            vision = {normalize_type(marker) for relative in sources
                      if (marker := _vision_marker(relative, prefix))}
            registry[category]["vision_types"] = sorted(vision & names)
    return registry


def task_manifests(manifests, category, *, backend=None):
    """Restrict both live discovery and snapshot fallback to eligible task providers."""
    return {
        name: manifest for name, manifest in manifests.items()
        if category in manifest["categories"] and (backend is None or name == backend)
    }


def load_registries(manifests, root=None, find_spec=importlib.util.find_spec):
    """Installed registries win over bundled snapshots when they are non-empty."""
    registries = {}
    for backend_id, manifest in manifests.items():
        installed = is_installed(manifest, root, find_spec)
        registry, source = manifest["registry"], "snapshot"
        if installed:
            directory = package_dir(manifest, root, find_spec)
            if directory is not None:
                live = registry_from_sources(probe_sources_from_directory(directory, manifest), manifest)
                if any(entry["model_types"] for entry in live.values()):
                    registry, source = live, "installed"
        registries[backend_id] = {"registry": with_ports(registry, manifest), "source": source, "installed": installed}
    return registries


def with_ports(registry, manifest):
    """The registry plus the model modules mlx-agent ports into this backend."""
    ports = manifest.get("ports") or {}
    if not ports:
        return registry
    merged = {category: dict(entry) for category, entry in registry.items()}
    for category, names in ports.items():
        entry = merged.setdefault(category, {"model_types": [], "remapping": {}})
        entry["model_types"] = sorted(set(entry.get("model_types", ())) | {normalize_type(name) for name in names})
    return merged


def _port_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob("*")):
        if path.suffix not in {".py", ".json"} or "__pycache__" in path.parts or not path.is_file():
            continue
        digest.update(path.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _read_port_marker(target):
    try:
        value = json.loads((target / PORT_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def sync_ports(manifest, root=None, find_spec=importlib.util.find_spec, ports_dir=PORTS_DIR):
    """Copy the backend's bundled model ports into its installed package; returns the names written.

    A port directory carries a marker naming the source digest, so an
    up-to-date port is left alone and a same-named module the backend
    itself ships is never overwritten.
    """
    ports = manifest.get("ports") or {}
    if not ports:
        return []
    directory = package_dir(manifest, root, find_spec)
    if directory is None:
        raise BackendError(
            "backend_not_installed", "The {0} backend is not installed.".format(manifest["id"]),
            "Install it first: mlx-agent backend install {0}.".format(manifest["id"]),
        )
    written = []
    for category, names in sorted(ports.items()):
        base = directory / manifest["categories"][category].strip("/")
        for name in names:
            source = Path(ports_dir) / manifest["id"] / name
            if not (source / "__init__.py").is_file():
                raise BackendError(
                    "port_missing", "mlx-agent ships no {0} port for {1}.".format(name, manifest["id"]),
                    "Reinstall mlx-agent; ports ship under resources/ports.",
                )
            digest = _port_digest(source)
            target = base / name
            if target.is_symlink():
                raise BackendError(
                    "port_target_symlink", "{0} is a symbolic link.".format(target),
                    "Remove the link; ports are only written to real directories.",
                )
            marker = _read_port_marker(target) if target.exists() else None
            if target.exists() and (marker is None or marker.get("port") != name):
                raise BackendError(
                    "port_conflict", "{0} already ships {1}; mlx-agent will not replace it.".format(manifest["id"], name),
                    "Use the backend's own module, or remove the mlx-agent port from the manifest.",
                )
            if marker is not None and marker.get("sha256") == digest:
                continue
            staging = base / ".{0}.mlx-agent-staging".format(name)
            if staging.exists():
                shutil.rmtree(staging)
            shutil.copytree(source, staging, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            (staging / PORT_MARKER).write_text(
                json.dumps({"backend": manifest["id"], "port": name, "sha256": digest}, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if target.exists():
                retired = base / ".{0}.mlx-agent-retired".format(name)
                if retired.exists():
                    shutil.rmtree(retired)
                target.rename(retired)
                staging.rename(target)
                shutil.rmtree(retired)
            else:
                staging.rename(target)
            written.append(name)
    return written


def _module_path(manifest, category, module):
    return "{0}.{1}.{2}".format(
        manifest["package"], manifest["categories"][category].strip("/").replace("/", "."), module
    )


def _hit(backend_id, manifest, category, module, match):
    return {
        "backend": backend_id,
        "category": category,
        "match": match,
        "module": _module_path(manifest, category, module),
    }


def _registry(backend_id, manifest, registries):
    entry = registries.get(backend_id, {})
    return entry["registry"] if "registry" in entry else with_ports(manifest["registry"], manifest)


def lookup(model_type, manifests, registries):
    if not model_type:
        return []
    wanted = normalize_type(model_type)
    hits = []
    for backend_id in sorted(manifests):
        manifest = manifests[backend_id]
        registry = _registry(backend_id, manifest, registries)
        for category in sorted(registry):
            entry = registry[category]
            types = set(entry.get("model_types", ()))
            remapping = entry.get("remapping", {})
            if wanted in types:
                hits.append(_hit(backend_id, manifest, category, wanted, "exact"))
            elif remapping.get(wanted) in types:
                hits.append(_hit(backend_id, manifest, category, remapping[wanted], "remap"))
    return hits


def lookup_squashed(architecture, manifests, registries):
    wanted = squash_type(architecture or "")
    if not wanted:
        return []
    hits = []
    for backend_id in sorted(manifests):
        manifest = manifests[backend_id]
        registry = _registry(backend_id, manifest, registries)
        for category in sorted(registry):
            for module in registry[category].get("model_types", ()):
                if squash_type(module) == wanted:
                    hits.append(_hit(backend_id, manifest, category, module, "squashed"))
                    break
    return hits


def is_vision_type(model_type, manifests, registries):
    """True when a vision-language backend's module for this type ships vision files."""
    if not model_type:
        return False
    wanted = normalize_type(model_type)
    for backend_id in sorted(manifests):
        entry = _registry(backend_id, manifests[backend_id], registries).get("vision_language")
        if not entry:
            continue
        module = entry.get("remapping", {}).get(wanted, wanted)
        if module in entry.get("vision_types", ()):
            return True
    return False


def component_matches(model_type, manifests, registries):
    hits = lookup(model_type, manifests, registries)
    if hits or not model_type:
        return hits
    normalized = normalize_type(model_type)
    for suffix in _STRIP_SUFFIXES:
        if normalized.endswith(suffix) and len(normalized) > len(suffix):
            stripped = lookup(normalized[: -len(suffix)], manifests, registries)
            return [dict(hit, match="stripped") for hit in stripped]
    return []


def choose_backend(hits, task_type, has_vision_config=False):
    preference = TYPE_PREFERENCE.get(task_type, DEFAULT_PREFERENCE)
    if has_vision_config and task_type == "text_llm":
        preference = ("mlx-vlm", "mlx-lm")
    ranked = sorted(
        (hit for hit in hits if hit["backend"] in preference),
        key=lambda hit: (hit["match"] == "remap", preference.index(hit["backend"])),
    )
    return ranked[0]["backend"] if ranked else None


def backend_environment(env=None):
    env = os.environ if env is None else env
    return {key: env[key] for key in _ENV_ALLOWLIST if key in env}


class LaunchError(OSError):
    """The log or executable could not be opened before worker execution."""


def spawn_with_env(argv, log_path, env):
    handle = None
    try:
        handle = open(log_path, "ab", buffering=0)
        process = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    except OSError as error:
        raise LaunchError(str(error)) from error
    finally:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                # The unbuffered parent handle owns no pending writes. Preserve
                # the launch outcome, including the PID of an already running child.
                pass
    return process.pid
