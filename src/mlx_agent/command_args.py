"""Strict argument grammar for provider custom-command input.

Provider commands pass user text to the model, not directly to a process.
This module converts that opaque text into an allowlisted MLX-agent argv list
before a bundled skill may execute the structured CLI.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import urllib.parse
from pathlib import Path

from .models import ROLES


class CommandArgumentError(ValueError):
    """Command input is outside the documented capability grammar."""


_RUNTIMES = {"ollama", "lmstudio", "mlx_lm", "mlx-vlm", "litellm"}
_WIRE_TARGETS = _RUNTIMES | {"openclaw"}
_BENCH_RUNTIMES = _RUNTIMES | {"strata", "splash"}
_ROLES = {role for role, _keywords, _label in ROLES}
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,191}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+:-]{0,127}$")
_SAFE_QUANTIZATION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_METACHARACTERS = set(";|&`$<>")


def _tokens(raw):
    if not isinstance(raw, str):
        raise CommandArgumentError("arguments must be text")
    if len(raw) > 4096 or any(ord(character) < 32 or ord(character) == 127 for character in raw):
        raise CommandArgumentError("arguments must not contain control characters")
    if any(character in _METACHARACTERS for character in raw):
        raise CommandArgumentError("shell metacharacters are not allowed")
    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError as error:
        raise CommandArgumentError("arguments must use balanced shell-style quotes: {0}".format(error))
    if len(tokens) > 32 or any(not token or len(token) > 512 for token in tokens):
        raise CommandArgumentError("arguments exceed the supported command grammar")
    return tokens


def _value(tokens, index, flag):
    if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
        raise CommandArgumentError("{0} requires a value".format(flag))
    return tokens[index + 1]


def _path(value, label):
    if not isinstance(value, str) or not value or value.startswith("~") or "\\" in value:
        raise CommandArgumentError("{0} must be a portable non-empty path".format(label))
    path = Path(value)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise CommandArgumentError("{0} must not traverse parent directories".format(label))
    return value


def _model(value):
    if not _MODEL.fullmatch(value):
        raise CommandArgumentError("model must be a publisher/model identifier")
    return value


def _integer(value, label, minimum, maximum):
    if not re.fullmatch(r"[0-9]+", value):
        raise CommandArgumentError("{0} must be an integer".format(label))
    number = int(value)
    if number < minimum or number > maximum:
        raise CommandArgumentError("{0} must be between {1} and {2}".format(label, minimum, maximum))
    return str(number)


def _decimal(value, label, minimum, maximum):
    if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", value):
        raise CommandArgumentError("{0} must be a decimal number".format(label))
    number = float(value)
    if number < minimum or number > maximum:
        raise CommandArgumentError("{0} must be between {1} and {2}".format(label, minimum, maximum))
    return value


def _endpoint(value):
    try:
        parsed = urllib.parse.urlsplit(value)
        hostname = parsed.hostname
        username = parsed.username
        password = parsed.password
        port = parsed.port
    except (UnicodeError, ValueError) as error:
        raise CommandArgumentError("endpoint is not a valid local HTTP URL") from error
    if (
        parsed.scheme not in {"http", "https"}
        or hostname not in {"127.0.0.1", "localhost", "::1"}
        or username is not None
        or password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise CommandArgumentError("endpoint must be a credential-free local HTTP URL")
    if port is not None and not 1 <= port <= 65535:
        raise CommandArgumentError("endpoint port must be between 1 and 65535")
    return value


def _parse_scout(tokens):
    argv, index = ["discover"], 0
    seen, cache = set(), None
    values = {
        "--role": (lambda value: value if value in _ROLES else None, "role"),
        "--limit": (lambda value: _integer(value, "limit", 1, 50), "limit"),
        "--memory-gb": (lambda value: _decimal(value, "memory-gb", 0.25, 1024), "memory-gb"),
        "--quantization": (lambda value: value if _SAFE_QUANTIZATION.fullmatch(value) else None, "quantization"),
        "--runtime": (lambda value: value if value in _RUNTIMES else None, "runtime"),
        "--context": (lambda value: _integer(value, "context", 1024, 1048576), "context"),
        "--state-dir": (lambda value: _path(value, "state-dir"), "state-dir"),
        "--wire": (lambda value: _model(value), "wire"),
        "--target": (lambda value: value if value in _WIRE_TARGETS else None, "target"),
        "--port": (lambda value: _integer(value, "port", 1, 65535), "port"),
    }
    repeatable = {"--license", "--publisher"}
    booleans = {"--exclude-gated", "--include-gated", "--new", "--fast", "--json"}
    while index < len(tokens):
        flag = tokens[index]
        if flag in booleans:
            if flag in seen:
                raise CommandArgumentError("duplicate flag: {0}".format(flag))
            if flag in {"--exclude-gated", "--include-gated"} and {"--exclude-gated", "--include-gated"} & seen:
                raise CommandArgumentError("gated-repository flags are mutually exclusive")
            seen.add(flag)
            argv.append(flag)
            index += 1
        elif flag in {"--refresh", "--offline"}:
            if cache is not None:
                raise CommandArgumentError("--refresh and --offline are mutually exclusive")
            cache = flag
            argv.append(flag)
            index += 1
        elif flag in repeatable:
            value = _value(tokens, index, flag)
            if not _SAFE_NAME.fullmatch(value):
                raise CommandArgumentError("{0} must be a safe identifier".format(flag))
            argv.extend([flag, value])
            index += 2
        elif flag in values:
            if flag in seen:
                raise CommandArgumentError("duplicate flag: {0}".format(flag))
            value = values[flag][0](_value(tokens, index, flag))
            if value is None:
                raise CommandArgumentError("invalid {0} value".format(values[flag][1]))
            seen.add(flag)
            argv.extend([flag, value])
            index += 2
        else:
            raise CommandArgumentError("unsupported Scout argument: {0}".format(flag))
    return argv


def _parse_adopt(tokens):
    if not tokens or tokens[0] not in {"start", "resume", "status"}:
        raise CommandArgumentError("Adopt requires start, resume, or status")
    action, argv, index = tokens[0], ["adopt", tokens[0]], 1
    state = None
    allowed_booleans = {"--json"} if action != "start" else {"--offline", "--refresh", "--fast", "--no-network", "--measure", "--json"}
    while index < len(tokens):
        flag = tokens[index]
        if flag == "--state":
            if state is not None:
                raise CommandArgumentError("duplicate flag: --state")
            state = _path(_value(tokens, index, flag), "state")
            argv.extend([flag, state])
            index += 2
        elif action == "start" and flag == "--role":
            role = _value(tokens, index, flag)
            if role not in _ROLES:
                raise CommandArgumentError("unknown adoption role")
            argv.extend([flag, role])
            index += 2
        elif action == "start" and flag == "--shortlist-limit":
            argv.extend([flag, _integer(_value(tokens, index, flag), "shortlist-limit", 1, 20)])
            index += 2
        elif flag in allowed_booleans and flag not in argv:
            argv.append(flag)
            index += 1
        else:
            raise CommandArgumentError("unsupported Adopt argument: {0}".format(flag))
    if state is None:
        raise CommandArgumentError("Adopt requires an explicit --state path")
    return argv


def _parse_wire(tokens):
    if not tokens or tokens[0] not in {"render", "apply", "status", "rollback"}:
        raise CommandArgumentError("Wire requires render, apply, status, or rollback")
    action, argv, index = tokens[0], ["wire", tokens[0]], 1
    if action in {"status", "rollback"}:
        if index >= len(tokens):
            raise CommandArgumentError("Wire {0} requires a receipt path".format(action))
        argv.append(_path(tokens[index], "receipt"))
        index += 1
        allowed = (
            {"--json"}
            if action == "status"
            else {"--confirm", "--preview-hash", "--json"}
        )
    else:
        if index >= len(tokens):
            raise CommandArgumentError("Wire {0} requires a model".format(action))
        argv.append(_model(tokens[index]))
        index += 1
        allowed = {"--target", "--path", "--json"}
        if action == "apply":
            allowed.update({"--confirm", "--preview-hash", "--receipts-dir", "--endpoint"})
    path_seen = False
    while index < len(tokens):
        flag = tokens[index]
        if flag not in allowed:
            raise CommandArgumentError("unsupported Wire argument: {0}".format(flag))
        if flag in argv:
            raise CommandArgumentError("duplicate flag: {0}".format(flag))
        if flag in {"--json", "--confirm"}:
            argv.append(flag)
            index += 1
        else:
            value = _value(tokens, index, flag)
            if flag == "--target":
                if value not in _WIRE_TARGETS:
                    raise CommandArgumentError("unsupported Wire target")
            elif flag in {"--path", "--receipts-dir"}:
                value = _path(value, flag[2:])
                path_seen = path_seen or flag == "--path"
            elif flag == "--preview-hash":
                if not re.fullmatch(r"[0-9a-f]{64}", value):
                    raise CommandArgumentError("preview-hash must be a SHA-256 digest")
            elif flag == "--endpoint":
                value = _endpoint(value)
            argv.extend([flag, value])
            index += 2
    if action in {"render", "apply"} and not path_seen:
        raise CommandArgumentError("Wire {0} requires --path".format(action))
    return argv


def _parse_bench(tokens):
    from .bench import WORKLOADS
    if not tokens or tokens[0] not in {"run", "aggregate", "coding"}:
        raise CommandArgumentError("Bench requires the run, aggregate or coding action")
    if tokens[0] == "aggregate":
        return _parse_bench_aggregate(tokens)
    if tokens[0] == "coding":
        return _parse_bench_coding(tokens)
    argv, index = ["bench", "run"], 1
    replay = any(flag == "--workload" and value in ("replay", "mixed") for flag, value in zip(tokens, tokens[1:]))
    seen = {}
    values = {
        "--repo": (lambda value: _model(value), "repo"),
        "--runtime": (lambda value: value if value in _BENCH_RUNTIMES else None, "runtime"),
        "--role": (lambda value: value if value in _ROLES else None, "role"),
        "--runs": (lambda value: _integer(value, "runs", 1, 10), "runs"),
        "--gen-tokens": (lambda value: _integer(value, "gen-tokens", 16, 2048), "gen-tokens"),
        "--timeout": (lambda value: _decimal(value, "timeout", 1, 600), "timeout"),
        "--export": (lambda value: _path(value, "export"), "export"),
        "--base-url": (_endpoint, "base-url"),
        "--api-key-file": (lambda value: _path(value, "api-key-file"), "api-key-file"),
        "--workload": (lambda value: value if value in WORKLOADS else None, "workload"),
        "--concurrency": (lambda value: _integer(value, "concurrency", 1 if replay else 2, 8), "concurrency"),
        "--turns": (lambda value: _integer(value, "turns", 1, 8), "turns"),
        "--seed": (lambda value: _integer(value, "seed", 0, 2147483647), "seed"),
        "--ttft-budget-ms": (lambda value: _decimal(value, "ttft-budget-ms", 1, 600000), "ttft-budget-ms"),
        "--latency-budget-ms": (lambda value: _decimal(value, "latency-budget-ms", 1, 600000), "latency-budget-ms"),
        "--receipts-dir": (lambda value: _path(value, "receipts-dir"), "receipts-dir"),
    }
    while index < len(tokens):
        flag = tokens[index]
        if flag == "--json":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --json")
            seen[flag] = True
            argv.append(flag)
            index += 1
        elif flag in values:
            if flag in seen:
                raise CommandArgumentError("duplicate flag: {0}".format(flag))
            value = values[flag][0](_value(tokens, index, flag))
            if value is None:
                raise CommandArgumentError("invalid {0} value".format(values[flag][1]))
            seen[flag] = value
            argv.extend([flag, value])
            index += 2
        else:
            raise CommandArgumentError("unsupported Bench argument: {0}".format(flag))
    if "--runtime" not in seen:
        raise CommandArgumentError("Bench run requires --runtime")
    if "--api-key-file" in seen and ("--base-url" not in seen or seen["--runtime"] == "ollama"):
        raise CommandArgumentError("Bench key requires an explicit OpenAI-compatible loopback --base-url")
    if "--repo" not in seen and seen["--runtime"] != "mlx_lm":
        raise CommandArgumentError("Bench run requires --repo")
    return argv


def _parse_bench_coding(tokens):
    argv, index, seen = ["bench", "coding"], 1, set()
    values = {
        "--repo": _model,
        "--runtime": lambda value: value if value in _BENCH_RUNTIMES - {"ollama"} else None,
        "--base-url": _endpoint,
        "--gen-tokens": lambda value: _integer(value, "gen-tokens", 256, 1024),
        "--timeout": lambda value: _decimal(value, "timeout", 1, 600),
        "--out": lambda value: _path(value, "out"),
    }
    while index < len(tokens):
        flag = tokens[index]
        if flag in seen:
            raise CommandArgumentError("duplicate flag: {0}".format(flag))
        seen.add(flag)
        if flag == "--json":
            argv.append(flag)
            index += 1
        elif flag in values:
            value = values[flag](_value(tokens, index, flag))
            if value is None:
                raise CommandArgumentError("invalid {0} value".format(flag))
            argv.extend([flag, value])
            index += 2
        else:
            raise CommandArgumentError("unsupported Bench coding argument: {0}".format(flag))
    if "--repo" not in seen:
        raise CommandArgumentError("Bench coding requires --repo")
    return argv


def _parse_bench_aggregate(tokens):
    argv, index = ["bench", "aggregate"], 1
    seen = set()
    while index < len(tokens):
        flag = tokens[index]
        if flag == "--json":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --json")
            seen.add(flag)
            argv.append(flag)
            index += 1
        elif flag in {"--exports", "--out"}:
            if flag in seen:
                raise CommandArgumentError("duplicate flag: {0}".format(flag))
            seen.add(flag)
            argv.extend([flag, _path(_value(tokens, index, flag), flag[2:])])
            index += 2
        else:
            raise CommandArgumentError("unsupported Bench argument: {0}".format(flag))
    if "--exports" not in seen:
        raise CommandArgumentError("Bench aggregate requires --exports")
    return argv


def _parse_doctor(tokens):
    if not tokens or tokens[0] != "models":
        raise CommandArgumentError("Doctor requires the models action")
    argv, index = ["doctor", "models"], 1
    seen = set()
    while index < len(tokens):
        flag = tokens[index]
        if flag == "--json":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --json")
            seen.add(flag)
            argv.append(flag)
            index += 1
        elif flag == "--wired-root":
            argv.extend([flag, _path(_value(tokens, index, flag), "wired-root")])
            index += 2
        elif flag == "--hf-cache":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --hf-cache")
            seen.add(flag)
            argv.extend([flag, _path(_value(tokens, index, flag), "hf-cache")])
            index += 2
        else:
            raise CommandArgumentError("unsupported Doctor argument: {0}".format(flag))
    return argv


def _parse_watch(tokens):
    if not tokens or tokens[0] not in {"snapshot", "diff"}:
        raise CommandArgumentError("Watch requires the snapshot or diff action")
    argv, index = ["watch", tokens[0]], 1
    seen = set()
    while index < len(tokens):
        flag = tokens[index]
        if flag == "--json":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --json")
            seen.add(flag)
            argv.append(flag)
            index += 1
        elif flag == "--state-dir":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --state-dir")
            seen.add(flag)
            argv.extend([flag, _path(_value(tokens, index, flag), "state-dir")])
            index += 2
        elif flag == "--limit":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --limit")
            seen.add(flag)
            argv.extend([flag, _integer(_value(tokens, index, flag), "limit", 1, 50)])
            index += 2
        else:
            raise CommandArgumentError("unsupported Watch argument: {0}".format(flag))
    return argv


def _fleet_assignment(value, label):
    if "=" not in value:
        raise CommandArgumentError("{0} must use role=value form".format(label))
    role, target = value.split("=", 1)
    if role not in _ROLES:
        raise CommandArgumentError("{0} must name a canonical role".format(label))
    return value


def _parse_fleet(tokens):
    if not tokens or tokens[0] not in {"render", "apply"}:
        raise CommandArgumentError("Fleet requires the render or apply action")
    action, argv, index = tokens[0], ["fleet", tokens[0]], 1
    seen = set()
    values = {
        "--from-adoption": (lambda value: _path(value, "from-adoption"), "from-adoption"),
        "--preview-hash": (lambda value: value if re.fullmatch(r"[0-9a-f]{64}", value) else None, "preview-hash"),
        "--receipts-dir": (lambda value: _path(value, "receipts-dir"), "receipts-dir"),
        "--endpoint": (lambda value: _endpoint(value), "endpoint"),
    }
    path_seen = False
    while index < len(tokens):
        flag = tokens[index]
        if flag in {"--json", "--confirm", "--allow-missing"}:
            if flag in seen:
                raise CommandArgumentError("duplicate flag: {0}".format(flag))
            seen.add(flag)
            argv.append(flag)
            index += 1
        elif flag == "--assign":
            value = _value(tokens, index, flag)
            _fleet_assignment(value, "--assign")
            _model(value.split("=", 1)[1])
            argv.extend([flag, value])
            index += 2
        elif flag == "--runtime-map":
            value = _value(tokens, index, flag)
            _fleet_assignment(value, "--runtime-map")
            if value.split("=", 1)[1] not in ("mlx_lm", "mlx-vlm"):
                raise CommandArgumentError("--runtime-map must target mlx_lm or mlx-vlm")
            argv.extend([flag, value])
            index += 2
        elif flag == "--path":
            if flag in seen:
                raise CommandArgumentError("duplicate flag: --path")
            seen.add(flag)
            argv.extend([flag, _path(_value(tokens, index, flag), "path")])
            path_seen = True
            index += 2
        elif flag in values:
            if flag in seen:
                raise CommandArgumentError("duplicate flag: {0}".format(flag))
            value = values[flag][0](_value(tokens, index, flag))
            if value is None:
                raise CommandArgumentError("invalid {0} value".format(values[flag][1]))
            seen.add(flag)
            argv.extend([flag, value])
            index += 2
        else:
            raise CommandArgumentError("unsupported Fleet argument: {0}".format(flag))
    if not path_seen:
        raise CommandArgumentError("Fleet {0} requires --path".format(action))
    return argv


_TASK_ACTIONS = (
    "capabilities", "start", "status", "list", "result", "cancel", "verify-model",
    "storage-status", "storage-budget", "expire-media", "media-provenance",
)
_TASK_REQUIRED = {
    "start": "--request",
    "status": "--id",
    "result": "--id",
    "cancel": "--id",
    "verify-model": "--id",
    "expire-media": "--id",
    "media-provenance": "--id",
    "storage-budget": "--bytes",
}


def _parse_task(tokens):
    if not tokens or tokens[0] not in _TASK_ACTIONS:
        raise CommandArgumentError(
            "Task requires capabilities, start, status, list, result, cancel, verify-model, "
            "storage-status, storage-budget, expire-media or media-provenance"
        )
    action = tokens[0]
    argv, seen, index = ["task", action], set(), 1
    required = _TASK_REQUIRED.get(action)
    allowed = {"--state-dir", "--json"}
    if required:
        allowed.add(required)
    if action == "list":
        allowed.add("--limit")
    if action == "capabilities":
        allowed.add("--model-path")
    if action == "expire-media":
        allowed.add("--confirm")
    while index < len(tokens):
        flag = tokens[index]
        if flag not in allowed or flag in seen:
            raise CommandArgumentError("Unsupported or duplicate Task argument: {0}".format(flag))
        seen.add(flag)
        if flag == "--json":
            index += 1
            continue
        value = _value(tokens, index, flag)
        if flag == "--id":
            if not re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value):
                raise CommandArgumentError("Task ID must be a canonical UUID")
        elif flag == "--limit":
            value = _integer(value, "limit", 1, 100)
        elif flag == "--bytes":
            value = _integer(value, "bytes", 0, 2 ** 63 - 1)
        elif flag == "--confirm":
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise CommandArgumentError("Task confirmation must be a SHA-256 hex digest")
        else:
            value = _path(value, flag)
            if not Path(value).is_absolute():
                raise CommandArgumentError("Task paths must be absolute")
        argv.extend((flag, value))
        index += 2
    if required and required not in seen:
        raise CommandArgumentError("Task {0} requires {1}".format(action, required))
    return argv + ["--json"]


_LAB_OPERATIONS = frozenset({
    "db", "experiment", "worker", "adapter", "feasibility", "review", "study",
    "validation", "character", "character-benchmark", "dataset", "workspace",
    "queue", "training-data",
})
_LAB_VALUE_OPTIONS = frozenset({"--database", "--artifacts", "--reviewer-id"})
_LAB_PATH_FLAGS = frozenset({
    "--database", "--artifacts", "--out", "--file", "--path", "--manifest",
    "--config", "--source", "--dataset", "--dir", "--root", "--input",
    "--output", "--checkpoint", "--weights",
})


def _parse_lab(tokens):
    if not tokens:
        raise CommandArgumentError("Lab requires an operation or --help")
    if tokens == ["--help"]:
        return ["lab", "--help"]
    operation = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if "=" in token and token.startswith("--"):
            flag, value = token.split("=", 1)
            if operation is None and flag not in _LAB_VALUE_OPTIONS:
                raise CommandArgumentError("unsupported Lab option before operation: {0}".format(flag))
            if flag in _LAB_PATH_FLAGS:
                _path(value, flag)
            elif value.startswith("~") or "\\" in value or ".." in Path(value).parts:
                raise CommandArgumentError("Lab argument must not traverse parent directories")
            index += 1
            continue
        if operation is None and token.startswith("-") and token not in _LAB_VALUE_OPTIONS:
            raise CommandArgumentError("unsupported Lab option before operation: {0}".format(token))
        if token in _LAB_PATH_FLAGS:
            value = _value(tokens, index, token)
            _path(value, token)
            index += 2
            continue
        if token in _LAB_VALUE_OPTIONS:
            value = _value(tokens, index, token)
            if value.startswith("~") or "\\" in value or ".." in Path(value).parts:
                raise CommandArgumentError("Lab argument must not traverse parent directories")
            index += 2
            continue
        if token.startswith("~") or "\\" in token or ".." in Path(token).parts:
            raise CommandArgumentError("Lab argument must not traverse parent directories")
        if operation is None and not token.startswith("-"):
            operation = token
        index += 1
    if operation not in _LAB_OPERATIONS:
        raise CommandArgumentError("unsupported Lab operation: {0}".format(operation or ""))
    return ["lab"] + tokens


def parse_command_arguments(capability, raw):
    """Return a validated argv list; this function never runs a process."""
    tokens = _tokens(raw)
    if capability == "task":
        return _parse_task(tokens)
    if capability == "lab":
        return _parse_lab(tokens)
    if capability == "scout":
        return _parse_scout(tokens)
    if capability == "adopt":
        return _parse_adopt(tokens)
    if capability == "wire":
        return _parse_wire(tokens)
    if capability == "bench":
        return _parse_bench(tokens)
    if capability == "doctor":
        return _parse_doctor(tokens)
    if capability == "watch":
        return _parse_watch(tokens)
    if capability == "fleet":
        return _parse_fleet(tokens)
    raise CommandArgumentError("unknown command capability")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capability", choices=("scout", "adopt", "wire", "bench", "doctor", "watch", "fleet", "lab", "task"))
    parser.add_argument("raw", help="one opaque custom-command argument string")
    arguments = parser.parse_args(argv)
    try:
        print(json.dumps({"argv": parse_command_arguments(arguments.capability, arguments.raw)}))
    except CommandArgumentError as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
