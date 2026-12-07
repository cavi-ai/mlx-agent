"""Manifest-backed provider definitions and non-mutating provider detection."""

from __future__ import annotations

import json
import os
import re
import selectors
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


_AGY_USER_PLUGIN_SUFFIX = Path(".gemini") / "config" / "plugins" / "mlx-agent"
_AGY_PROJECT_PLUGIN_SUFFIX = Path(".agents") / "plugins" / "mlx-agent"
_GEMINI_EXTENSION_SUFFIX = Path(".gemini") / "extensions" / "mlx-agent"
_PI_PACKAGE_SUFFIX = Path("extensions") / "mlx-agent"


def _clean_root(value):
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _tree_files(location, exclude_names=()):
    """Regular files under a resolved directory, relative and in path order; any symbolic link is refused."""
    found, pending = [], [()]
    while pending:
        parts = pending.pop()
        with os.scandir(location.joinpath(*parts)) as entries:
            for entry in entries:
                child = parts + (entry.name,)
                if entry.is_symlink():
                    raise ValueError(
                        "provider artifact source must not contain symlinks: {0}".format(location.joinpath(*child))
                    )
                if entry.is_dir(follow_symlinks=False):
                    if parts == () and entry.name in exclude_names:
                        continue
                    pending.append(child)
                elif ("__pycache__" not in child and os.path.splitext(entry.name)[1] != ".pyc"
                      and entry.is_file(follow_symlinks=False)):
                    found.append(child)
    return [Path(*parts) for parts in sorted(found)]


@dataclass(frozen=True)
class ProviderArtifact:
    source: Path
    destination: Path
    project_destination: Path = None
    scopes: tuple = ("user", "project")


@dataclass(frozen=True)
class ProviderDefinition:
    id: str
    detect_commands: tuple
    user_root: Path
    project_root: Path
    invocation_kind: str
    invocation_prefix: str
    minimum_version: str
    last_tested_version: str
    version_probe_args: tuple
    version_probe_timeout: float
    install_mode: str
    artifacts: tuple
    config_paths: tuple

    def destination(self, scope, project_root=None):
        if scope == "user":
            return self.user_root
        if scope != "project":
            raise ValueError("scope must be 'user' or 'project'")
        if project_root is None:
            raise ValueError("project scope requires a project root")
        return Path(project_root).resolve() / self.project_root

    def artifact_destination(self, scope, project_root, artifact):
        """Return the receipt-owned target for one declared artifact."""
        if scope == "project" and artifact.project_destination is not None:
            return Path(project_root).resolve() / artifact.project_destination
        return self.destination(scope, project_root) / artifact.destination

    @staticmethod
    def applies_to(scope, artifact):
        return scope in artifact.scopes


@dataclass(frozen=True)
class ProviderDetection:
    id: str
    available: bool
    command: str = ""
    command_path: str = None
    state: str = "absent"
    version: str = None
    minimum_version: str = None
    last_tested_version: str = None
    error: str = None
    install_mode: str = "direct"
    warning: str = None

    def to_dict(self):
        return {
            "id": self.id,
            "available": self.available,
            "command": self.command or None,
            "command_path": self.command_path,
            "state": self.state,
            "version": self.version,
            "minimum_version": self.minimum_version,
            "last_tested_version": self.last_tested_version,
            "error": self.error,
            "install_mode": self.install_mode,
            "warning": self.warning,
        }


def _logical(path):
    """Absolute, `..`-free spelling of a path without resolving symlinks.

    Containment is judged on the spelling a user configured, not on where the
    filesystem happens to point. A provider directory that is a symlink to
    another volume — a dotfile checkout, config on external storage — is still
    that provider's directory, and resolving it would misread it as an escape.
    Traversal is rejected outright, so a rendered template can never climb out
    of an approved root.
    """
    value = Path(path).expanduser()
    if ".." in value.parts:
        raise ValueError("path traversal is not allowed: {0}".format(path))
    return Path(os.path.normpath(os.path.abspath(str(value))))


def _physical(path):
    """Resolve a validated root to the spelling the filesystem will accept.

    Artifacts are written through a descriptor walk that opens every component
    with ``O_NOFOLLOW``, so a symlinked directory anywhere above them cannot be
    traversed — and a provider config directory that is a symlink is a normal
    arrangement (dotfiles checkout, storage on another volume). Resolving the
    existing prefix once, here, means the walk only ever sees real directories
    while receipts, previews, and ownership checks all use one stable spelling.

    Containment is checked on the logical path before this runs. Where a user's
    own symlink points is that user's arrangement, not something a manifest can
    influence.
    """
    value = Path(path)
    missing = []
    cursor = value
    while cursor != cursor.parent and not cursor.exists():
        missing.append(cursor.name)
        cursor = cursor.parent
    resolved = Path(os.path.realpath(str(cursor)))
    for name in reversed(missing):
        resolved = resolved / name
    return resolved


def _safe_relative(value, field, allow_current=False):
    path = Path(value)
    if allow_current and str(value) == ".":
        return path
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("{0} must be a safe relative path".format(field))
    return path


class ProviderRegistry:
    """Load immutable installation data from the canonical plugin manifest."""

    def __init__(
        self, manifest_path, home=None, config_root=None, xdg_config_home=None,
        openclaw_state_dir=None, hermes_home=None, pi_agent_dir=None,
    ):
        home = _clean_root(home)
        config_root = _clean_root(config_root)
        xdg_config_home = _clean_root(xdg_config_home)
        openclaw_state_dir = _clean_root(openclaw_state_dir)
        hermes_home = _clean_root(hermes_home)
        pi_agent_dir = _clean_root(pi_agent_dir)
        self.manifest_path = Path(manifest_path).resolve()
        self.home = Path(home).expanduser().resolve() if home else Path.home().resolve()
        # Receipts are state, not configuration, and belong in the XDG state
        # directory. The previous default put them in a dotless ``~/mlx-agent``.
        self.config_root = (
            Path(config_root).expanduser().resolve() if config_root
            else (self.home / ".local" / "state").resolve()
        )
        self.xdg_config_home = (
            Path(xdg_config_home).expanduser().resolve()
            if xdg_config_home else (self.home / ".config").resolve()
        )
        self.openclaw_state_dir = (
            Path(openclaw_state_dir).expanduser().resolve()
            if openclaw_state_dir else (self.home / ".openclaw").resolve()
        )
        self.hermes_home = (
            Path(hermes_home).expanduser().resolve()
            if hermes_home else (self.home / ".hermes").resolve()
        )
        self.pi_agent_dir = (
            Path(pi_agent_dir).expanduser().resolve()
            if pi_agent_dir else (self.home / ".pi" / "agent").resolve()
        )

    def _template_roots(self):
        return {
            "home": str(self.home), "config_root": str(self.config_root),
            "xdg_config_home": str(self.xdg_config_home),
            "openclaw_state_dir": str(self.openclaw_state_dir),
            "hermes_home": str(self.hermes_home),
            "pi_agent_dir": str(self.pi_agent_dir),
        }

    def definitions(self):
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("provider manifest could not be read: {0}".format(error))
        providers = manifest.get("providers")
        if not isinstance(providers, dict):
            raise ValueError("provider manifest has no providers object")
        definitions = {}
        for provider_id, value in providers.items():
            definitions[provider_id] = self._definition(provider_id, value)
        return definitions

    def _definition(self, provider_id, value):
        if not isinstance(value, dict):
            raise ValueError("provider {0} must be an object".format(provider_id))
        required = (
            "detect_commands", "user_root", "project_root", "artifacts", "config_paths",
            "invocation", "minimum_version", "last_tested_version", "version_probe",
            "install_mode",
        )
        if any(key not in value for key in required):
            raise ValueError("provider {0} has no installer definition".format(provider_id))
        commands = value["detect_commands"]
        if not isinstance(commands, list) or not all(isinstance(item, str) and item for item in commands):
            raise ValueError("provider {0}.detect_commands is invalid".format(provider_id))
        user_root = self._user_root(value["user_root"], provider_id)
        project_root = self._project_root(value["project_root"], provider_id)
        invocation = value["invocation"]
        if not isinstance(invocation, dict) or set(invocation) != {"kind", "prefix"}:
            raise ValueError("provider {0}.invocation is invalid".format(provider_id))
        invocation_kind, invocation_prefix = invocation["kind"], invocation["prefix"]
        prefixes = {"command": ("/",), "skill": ("", "$"), "provider": ("",)}
        if not isinstance(invocation_kind, str) or invocation_prefix not in prefixes.get(invocation_kind, ()):
            raise ValueError("provider {0}.invocation is invalid".format(provider_id))
        minimum_version = value["minimum_version"]
        last_tested_version = value["last_tested_version"]
        for label, version in (
            ("minimum_version", minimum_version),
            ("last_tested_version", last_tested_version),
        ):
            if version is not None and not _SEMVER.fullmatch(version):
                raise ValueError("provider {0}.{1} is invalid".format(provider_id, label))
        probe = value["version_probe"]
        if probe is None:
            version_probe_args, version_probe_timeout = (), 0.0
        elif (
            not isinstance(probe, dict)
            or set(probe) != {"args", "timeout_seconds"}
            or not isinstance(probe["args"], list)
            or not 1 <= len(probe["args"]) <= 4
            or not all(isinstance(item, str) and item and len(item) <= 64 for item in probe["args"])
            or not isinstance(probe["timeout_seconds"], (int, float))
            or isinstance(probe["timeout_seconds"], bool)
            or not 0 < probe["timeout_seconds"] <= 5
        ):
            raise ValueError("provider {0}.version_probe is invalid".format(provider_id))
        else:
            version_probe_args = tuple(probe["args"])
            version_probe_timeout = float(probe["timeout_seconds"])
        install_mode = value["install_mode"]
        if install_mode not in {"direct", "staged", "portable"}:
            raise ValueError("provider {0}.install_mode is invalid".format(provider_id))
        if install_mode == "portable" and (commands or probe is not None or minimum_version is not None or last_tested_version is not None):
            raise ValueError("portable providers must not declare CLI compatibility probes")
        if install_mode != "portable" and (not commands or probe is None or minimum_version is None):
            raise ValueError("native providers require a minimum version and bounded probe")
        artifacts = []
        if not isinstance(value["artifacts"], list) or not value["artifacts"]:
            raise ValueError("provider {0}.artifacts is invalid".format(provider_id))
        for index, artifact in enumerate(value["artifacts"]):
            if not isinstance(artifact, dict) or set(artifact) not in ({"source", "destination"}, {"source", "destination", "scope"}, {"source", "destination", "project_destination"}, {"source", "destination", "project_destination", "scope"}):
                raise ValueError("provider {0}.artifacts[{1}] is invalid".format(provider_id, index))
            source = _safe_relative(artifact["source"], "artifact source")
            unresolved = self.manifest_path.parent / source
            cursor = self.manifest_path.parent
            for component in source.parts:
                cursor = cursor / component
                if cursor.is_symlink():
                    raise ValueError(
                        "provider artifact source must not contain symlinks: {0}".format(source)
                    )
            location = unresolved.resolve()
            if self.manifest_path.parent not in location.parents or not (location.is_file() or location.is_dir()):
                raise ValueError("provider artifact source is outside the plugin or missing: {0}".format(source))
            destination = _safe_relative(
                artifact["destination"], "artifact destination", allow_current=True
            )
            project_destination = (
                _safe_relative(artifact["project_destination"], "artifact project_destination")
                if "project_destination" in artifact else None
            )
            scopes = (artifact.get("scope", "user"),) if "scope" in artifact else ("user", "project")
            if scopes not in (("user",), ("project",)) and scopes != ("user", "project"):
                raise ValueError("provider {0}.artifacts[{1}].scope is invalid".format(provider_id, index))
            if location.is_file():
                artifacts.append(ProviderArtifact(location, destination, project_destination, scopes))
            else:
                exclude_names = (
                    ("_lab",) if destination.parts[:1] == ("skills",) and source == Path("src/mlx_agent") else ()
                )
                for relative in _tree_files(location, exclude_names=exclude_names):
                    project_child = project_destination / relative if project_destination else None
                    artifacts.append(ProviderArtifact(location / relative, destination / relative, project_child, scopes))
        config_paths = value["config_paths"]
        if not isinstance(config_paths, list) or not all(isinstance(item, str) for item in config_paths):
            raise ValueError("provider {0}.config_paths is invalid".format(provider_id))
        if provider_id == "agy":
            self._validate_agy_plugin_layout(user_root, project_root, artifacts)
        if provider_id == "opencode":
            self._validate_opencode_layout(user_root, project_root, artifacts)
        if provider_id == "openclaw":
            self._validate_openclaw_layout(user_root, project_root, artifacts)
        if provider_id == "hermes":
            self._validate_hermes_layout(user_root, project_root, artifacts)
        if provider_id == "gemini":
            self._validate_gemini_layout(user_root, project_root, artifacts)
        if provider_id == "pi":
            self._validate_pi_layout(user_root, project_root, artifacts)
        return ProviderDefinition(
            id=provider_id,
            detect_commands=tuple(commands),
            user_root=user_root,
            project_root=project_root,
            invocation_kind=invocation_kind,
            invocation_prefix=invocation_prefix,
            minimum_version=minimum_version,
            last_tested_version=last_tested_version,
            version_probe_args=version_probe_args,
            version_probe_timeout=version_probe_timeout,
            install_mode=install_mode,
            artifacts=tuple(artifacts),
            config_paths=tuple(config_paths),
        )

    def _validate_agy_plugin_layout(self, user_root, project_root, artifacts):
        """Keep Agy's convention-discovered plugin roots exact."""
        if user_root != _physical(_logical(self.home / _AGY_USER_PLUGIN_SUFFIX)):
            raise ValueError("provider agy.user_root must target home/.gemini/config/plugins/mlx-agent")
        if project_root != _AGY_PROJECT_PLUGIN_SUFFIX:
            raise ValueError("provider agy.project_root must target .agents/plugins/mlx-agent")
        if not any(item.destination == Path("plugin.json") for item in artifacts):
            raise ValueError("provider agy must install its plugin.json marker")
        if not any(item.destination == Path("skills/mlx-scout/SKILL.md") for item in artifacts):
            raise ValueError("provider agy must install native skills")

    def _validate_opencode_layout(self, user_root, project_root, artifacts):
        """Keep OpenCode's documented global and project discovery locations exact."""
        if user_root != _physical(_logical(self.xdg_config_home / "opencode")):
            raise ValueError("provider opencode.user_root must target the OpenCode XDG config directory")
        if project_root != Path(".opencode"):
            raise ValueError("provider opencode.project_root must target .opencode")
        if not any(item.destination == Path("commands/mlx-scout.md") for item in artifacts):
            raise ValueError("provider opencode must install native command files")
        if not any(item.destination == Path("agents/mlx-advisor.md") for item in artifacts):
            raise ValueError("provider opencode must install its advisor agent")
        if not any(item.destination == Path("skills/mlx-scout/SKILL.md") for item in artifacts):
            raise ValueError("provider opencode must install native skills")
        if any(item.destination == Path("opencode.json") for item in artifacts):
            raise ValueError("provider opencode must not mutate global or project config")
        if not any(item.destination == Path("plugins/mlx-agent-command.ts") for item in artifacts):
            raise ValueError("provider opencode must install its native custom tool")
        if not any(item.destination == Path("plugins/mlx-agent-provider.ts") for item in artifacts):
            raise ValueError("provider opencode must install its model provider plugin")
        if not any(item.destination == Path("src/mlx_agent/opencode_provider.py") for item in artifacts):
            raise ValueError("provider opencode must install its model provider runtime")
        if not any(item.destination == Path("src/mlx_agent/command_executor.py") for item in artifacts):
            raise ValueError("provider opencode must install its custom-tool runtime")

    def _validate_openclaw_layout(self, user_root, project_root, artifacts):
        """Keep OpenClaw's managed and workspace skill roots exact."""
        if user_root != _physical(_logical(self.openclaw_state_dir)):
            raise ValueError("provider openclaw.user_root must target the OpenClaw state directory")
        if project_root != Path("."):
            raise ValueError("provider openclaw.project_root must target the workspace root")
        if not any(item.destination == Path("skills/mlx-scout/SKILL.md") for item in artifacts):
            raise ValueError("provider openclaw must install native skills")
        if not any(item.destination == Path("skills/mlx-scout/scripts/mlx-agent") for item in artifacts):
            raise ValueError("provider openclaw must install each skill's bundled launcher")

    def _validate_hermes_layout(self, user_root, project_root, artifacts):
        """Keep Hermes's profile and project skill roots exact."""
        if user_root != _physical(_logical(self.hermes_home)):
            raise ValueError("provider hermes.user_root must target the Hermes home directory")
        if project_root != Path(".hermes"):
            raise ValueError("provider hermes.project_root must target .hermes")
        if not any(item.destination == Path("skills/mlx-scout/SKILL.md") for item in artifacts):
            raise ValueError("provider hermes must install native skills")
        if not any(item.destination == Path("skills/mlx-scout/scripts/mlx-agent") for item in artifacts):
            raise ValueError("provider hermes must install each skill's bundled launcher")

    def _validate_gemini_layout(self, user_root, project_root, artifacts):
        """Keep Gemini CLI's extension roots and canonical runtime artifacts exact."""
        if user_root != _physical(_logical(self.home / _GEMINI_EXTENSION_SUFFIX)):
            raise ValueError("provider gemini.user_root must target home/.gemini/extensions/mlx-agent")
        if project_root != _GEMINI_EXTENSION_SUFFIX:
            raise ValueError("provider gemini.project_root must target .gemini/extensions/mlx-agent")
        if not any(item.destination == Path("gemini-extension.json") for item in artifacts):
            raise ValueError("provider gemini must install its gemini-extension.json manifest")
        if not any(item.destination == Path("skills/mlx-scout/SKILL.md") for item in artifacts):
            raise ValueError("provider gemini must install native skills")
        if not any(item.destination == Path("scripts/mlx-agent") for item in artifacts):
            raise ValueError("provider gemini must install its bundled launcher")
        if not any(item.destination == Path("src/mlx_agent/cli.py") for item in artifacts):
            raise ValueError("provider gemini must install its runtime package")

    def _validate_pi_layout(self, user_root, project_root, artifacts):
        if user_root != _physical(_logical(self.pi_agent_dir / _PI_PACKAGE_SUFFIX)):
            raise ValueError("provider pi.user_root must target extensions/mlx-agent in the Pi agent directory")
        if project_root != Path(".pi") / _PI_PACKAGE_SUFFIX:
            raise ValueError("provider pi.project_root must target .pi/extensions/mlx-agent")
        required = {Path("index.ts"), Path("src/mlx_agent/pi_provider.ts"), Path("src/mlx_agent/opencode_provider.py")}
        if not required.issubset(item.destination for item in artifacts):
            raise ValueError("provider pi must install its extension and model discovery runtime")

    def _user_root(self, template, provider_id):
        if not isinstance(template, str) or "{project}" in template:
            raise ValueError("provider {0}.user_root is invalid".format(provider_id))
        try:
            path = _logical(template.format(**self._template_roots()))
        except (KeyError, ValueError) as error:
            raise ValueError("provider {0}.user_root is invalid: {1}".format(provider_id, error))
        allowed_roots = (
            self.home, self.config_root, self.xdg_config_home,
            self.openclaw_state_dir, self.hermes_home,
        )
        if provider_id == "pi":
            allowed_roots += (self.pi_agent_dir,)
        if not any(root == path or root in path.parents for root in allowed_roots):
            raise ValueError("provider {0}.user_root must be under an approved user configuration root".format(provider_id))
        return _physical(path)

    def _project_root(self, template, provider_id):
        if not isinstance(template, str) or "{project}" not in template:
            raise ValueError("provider {0}.project_root is invalid".format(provider_id))
        marker = Path("/__mlx_agent_project_marker__")
        try:
            rendered = Path(template.format(project=str(marker), **self._template_roots())).resolve()
            return rendered.relative_to(marker)
        except (KeyError, ValueError):
            raise ValueError("provider {0}.project_root is invalid".format(provider_id))


_SEMVER = re.compile(r"(?<![0-9])((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))(?![0-9])")
_MAX_VERSION_OUTPUT = 8192


def _version_tuple(value):
    return tuple(int(part) for part in value.split("."))


def _run_bounded_probe(argv, *, timeout, env):
    """Run one no-shell probe while bounding time and captured output bytes."""
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
        env=env,
    )
    selector = selectors.DefaultSelector()
    output = bytearray()
    deadline = time.monotonic() + timeout
    try:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(argv, timeout)
            ready = selector.select(remaining)
            if not ready:
                if process.poll() is not None:
                    break
                raise subprocess.TimeoutExpired(argv, timeout)
            chunk = os.read(
                process.stdout.fileno(),
                min(4096, _MAX_VERSION_OUTPUT + 1 - len(output)),
            )
            if not chunk:
                break
            output.extend(chunk)
            if len(output) > _MAX_VERSION_OUTPUT:
                raise ValueError("version probe output exceeded the bounded limit")
        returncode = process.wait(timeout=max(0.01, deadline - time.monotonic()))
        return subprocess.CompletedProcess(argv, returncode, bytes(output))
    finally:
        selector.close()
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()


def detect_providers(definitions, env=None, path=None, executable_lookup=None, probe_runner=None):
    """Report installed provider CLIs only; this function never installs anything."""
    environment = dict(os.environ if env is None else env)
    search_path = path if path is not None else environment.get("PATH", "")
    lookup = executable_lookup or shutil.which
    detections, probes = [], []
    for definition in definitions:
        if definition.install_mode == "portable":
            detections.append(ProviderDetection(
                definition.id, True, state="portable", install_mode="portable"
            ))
            continue
        command_path = None
        command = ""
        for candidate in definition.detect_commands:
            found = lookup(candidate, path=search_path)
            if found:
                command, command_path = candidate, str(found)
                break
        if not command_path:
            detections.append(ProviderDetection(
                definition.id, False, command, command_path, state="absent",
                minimum_version=definition.minimum_version,
                last_tested_version=definition.last_tested_version,
                error="provider executable was not found",
                install_mode=definition.install_mode,
            ))
            continue
        detections.append(None)
        probes.append((len(detections) - 1, definition, command, command_path))
    if probes:
        # Version probes are independent processes; run them together so detection waits for the slowest one only.
        with ThreadPoolExecutor(max_workers=len(probes)) as pool:
            pending = [(index, pool.submit(_probe_detection, definition, command, command_path, environment, probe_runner))
                       for index, definition, command, command_path in probes]
            for index, future in pending:
                detections[index] = future.result()
    return detections


def _probe_detection(definition, command, command_path, environment, probe_runner):
    try:
        argv = [command_path] + list(definition.version_probe_args)
        if probe_runner is None:
            completed = _run_bounded_probe(
                argv,
                timeout=definition.version_probe_timeout,
                env=environment,
            )
        else:
            completed = probe_runner(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=definition.version_probe_timeout,
                check=False,
                shell=False,
                env=environment,
            )
        raw = completed.stdout or b""
        if isinstance(raw, bytes):
            output = raw[:_MAX_VERSION_OUTPUT].decode("utf-8", errors="replace")
        else:
            output = str(raw)[:_MAX_VERSION_OUTPUT]
        match = _SEMVER.search(output)
        if completed.returncode != 0 or match is None:
            raise ValueError("version probe did not return a SemVer core")
        version = match.group(1)
        # A release newer than the last tested one is used with a warning; one below the minimum is refused.
        supported = definition.last_tested_version is not None and (
            _version_tuple(definition.minimum_version) <= _version_tuple(version)
        )
        untested = supported and _version_tuple(version) > _version_tuple(definition.last_tested_version)
        state = "native-visible" if supported else "unsupported"
        return ProviderDetection(
            definition.id, supported, command, command_path, state=state,
            version=version, minimum_version=definition.minimum_version,
            last_tested_version=definition.last_tested_version,
            error=None if supported else "provider version is outside the validated range",
            install_mode=definition.install_mode,
            warning="provider version {0} is newer than the last tested {1}".format(
                version, definition.last_tested_version) if untested else None,
        )
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return ProviderDetection(
            definition.id, False, command, command_path, state="unsupported",
            minimum_version=definition.minimum_version,
            last_tested_version=definition.last_tested_version,
            error=str(error), install_mode=definition.install_mode,
        )
