"""Durable, reversible configuration transactions for Wire.

The transaction root is opened with ``O_NOFOLLOW`` where macOS/Python exposes
it.  Stage, backup, receipt, and replace operations then use that directory
file descriptor.  A hostile actor can still race an already-open target leaf
between validation and replacement, but ``os.replace`` replaces that leaf and
never follows it; ancestors are verified before opening their directory fd.
"""

from __future__ import annotations

import difflib
import errno
import fcntl
import hashlib
import json
import os
import stat
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager, nullcontext

from .wiring import (
    ConfigAdapter,
    redact_endpoint,
    redact_secrets,
    require_secret_free_config,
    validate_health_endpoint,
)


RECEIPT_SCHEMA_VERSION = "2.1"
# Per-target progress of a pending transaction; receipt.json is rewritten only at its start and end.
STEP_JOURNAL_NAME = "steps.jsonl"
MAX_PREVIEW_CHARS = 12000
_STATUSES = {"pending", "applied", "failed", "rolled_back", "rollback_failed", "recovery_required"}
_HASH = __import__("re").compile(r"^[0-9a-f]{64}$")
_LEGACY_LOCK_NAME = __import__("re").compile(r"^\.mlx-agent-wire-([0-9a-f]{64})\.lock$")
COOPERATIVE_CONCURRENCY_NOTE = "Advisory lock protects accidental/cooperative writers; a malicious process ignoring it can still race the final rename."
LEGACY_LOCK_MIGRATION = "legacy-target-locks-v1"
_LEGACY_LOCK_MARKER = "legacy-lock-migration-v1.json"


class ConcurrentTransactionError(ValueError):
    """A cooperative writer holds the transaction's advisory lock."""


class LegacyLockError(ConcurrentTransactionError):
    """A legacy target-adjacent lock prevents a safe scoped-lock upgrade."""


def _sha256(value):
    return hashlib.sha256(value).hexdigest()


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _absolute(path):
    value = Path(path)
    if _has_parent_reference(value):
        raise ValueError("path traversal is not allowed: {0}".format(path))
    return Path(os.path.abspath(str(value)))


_MACOS_ROOT_ALIASES = (
    ("/var", "private/var"),
    ("/tmp", "private/tmp"),
    ("/etc", "private/etc"),
)


def _physical_absolute(path):
    result = _absolute(path)
    # /var, /tmp, and /etc are fixed macOS compatibility aliases. Normalize
    # before descriptor traversal rather than following a user-controlled
    # symlink component, while letting real non-symlink directories (e.g. on
    # Linux) pass through unchanged.
    text = str(result)
    for alias, target in _MACOS_ROOT_ALIASES:
        if text == alias or text.startswith(alias + "/"):
            if os.path.islink(alias):
                if os.readlink(alias) != target:
                    raise ValueError("untrusted {0} compatibility alias".format(alias))
                return Path("/" + target) / result.relative_to(alias)
            break
    return result


def _has_parent_reference(path):
    return ".." in Path(path).parts


def _walk_directory(path, create=False, component_hook=None):
    """Open each absolute component from `/` using dir-fd + O_NOFOLLOW only."""
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("platform lacks required no-follow directory traversal")
    logical = _absolute(path)
    value = _physical_absolute(logical)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW
    descriptor = os.open("/", flags)
    try:
        for component in value.parts[1:]:
            if component_hook is not None:
                component_hook(descriptor, component)
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise ValueError("path component does not exist: {0}".format(component))
                try:
                    os.mkdir(component, 0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass  # Another writer created it; the no-follow open below still validates it.
                os.fsync(descriptor)
                child = os.open(component, flags, dir_fd=descriptor)
            except OSError as error:
                raise ValueError("refusing unsafe directory component {0}: {1}".format(component, error)) from error
            os.close(descriptor)
            descriptor = child
        return logical, descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _assert_safe_directory(path, create=False):
    value, descriptor = _walk_directory(path, create=create)
    os.close(descriptor)
    return value


def _target_lock_name(target):
    """Return the target-adjacent v1 lock name used by migration checks."""
    return ".mlx-agent-wire-{0}.lock".format(_target_lock_digest(target))


def _target_lock_digest(target):
    """Return the path-spelling v1 identity used only for legacy migration."""
    return _sha256(str(_physical_absolute(target)).encode("utf-8"))


def _filesystem_target_lock_digest(target, parent_fd):
    """Bind a lock to the opened parent filesystem object and canonical leaf."""
    item = os.fstat(parent_fd)
    # The stdlib does not expose a stable descriptor-bound filesystem
    # case-sensitivity capability. Fold conservatively rather than derive an
    # identity from mutable directory contents and risk split alias locks.
    leaf = unicodedata.normalize("NFC", _physical_absolute(target).name).casefold()
    identity = "{0}:{1}:{2}".format(item.st_dev, item.st_ino, leaf)
    return _sha256(identity.encode("utf-8"))


def _filesystem_target_lock_name(target, parent_fd):
    return ".mlx-agent-wire-{0}.lock".format(
        _filesystem_target_lock_digest(target, parent_fd)
    )


def _filesystem_parent_digest(directory_fd):
    item = os.fstat(directory_fd)
    return _sha256("{0}:{1}".format(item.st_dev, item.st_ino).encode("utf-8"))


def _legacy_parent_scopes(targets, create=False):
    """Open and deduplicate physical target parents without following aliases."""
    scopes = {}
    walked = {}
    try:
        for target in sorted({_physical_absolute(item) for item in targets}, key=str):
            if target.parent in walked:
                # The parent was opened for an earlier target; a missing one stays skipped.
                if walked[target.parent] is not None:
                    scopes[walked[target.parent]]["targets"].append(target)
                continue
            try:
                _parent, directory_fd = _walk_directory(target.parent, create=create)
            except ValueError as error:
                if str(error).startswith("path component does not exist:"):
                    walked[target.parent] = None
                    continue
                raise
            try:
                item = os.fstat(directory_fd)
                identity = (item.st_dev, item.st_ino)
                walked[target.parent] = identity
                if identity in scopes:
                    os.close(directory_fd)
                    scopes[identity]["targets"].append(target)
                    continue
                scopes[identity] = {
                    "digest": _filesystem_parent_digest(directory_fd),
                    "directory_fd": directory_fd,
                    "identity": identity,
                    "parent": target.parent,
                    "targets": [target],
                }
            except BaseException:
                os.close(directory_fd)
                raise
        return [scopes[key] for key in sorted(scopes)]
    except BaseException:
        for scope in scopes.values():
            os.close(scope["directory_fd"])
        raise


def _close_legacy_parent_scopes(scopes):
    for scope in reversed(scopes):
        os.close(scope["directory_fd"])


def _merge_legacy_parent_scopes(scopes, additions):
    """Merge newly created/opened parents without retaining duplicate fds."""
    existing = {scope["identity"]: scope for scope in scopes}
    added = []
    for addition in additions:
        current = existing.get(addition["identity"])
        if current is not None:
            current["targets"] = sorted(set(current["targets"] + addition["targets"]), key=str)
            os.close(addition["directory_fd"])
            continue
        existing[addition["identity"]] = addition
        scopes.append(addition)
        added.append(addition)
    scopes.sort(key=lambda scope: scope["identity"])
    return added


def _legacy_candidate_names(directory_fd):
    """List only exact v1 lock names; unrelated directory entries stay opaque."""
    try:
        names = os.listdir(directory_fd)
    except OSError as error:
        raise ValueError("could not safely enumerate legacy target transaction locks: {0}".format(error))
    candidates = []
    for name in names:
        match = _LEGACY_LOCK_NAME.fullmatch(name)
        if match is not None:
            candidates.append((name, match.group(1)))
    return sorted(candidates)


def _validate_legacy_candidate_item(item):
    if not stat.S_ISREG(item.st_mode):
        raise ValueError("legacy target transaction lock is not a regular file")
    if hasattr(os, "geteuid") and item.st_uid != os.geteuid():
        raise ValueError("legacy target transaction lock is not owned by the current user")


def _open_legacy_candidate(scope, name, digest, writable):
    descriptor = None
    flags = (os.O_RDWR if writable else os.O_RDONLY) | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        try:
            descriptor = os.open(name, flags, dir_fd=scope["directory_fd"])
        except FileNotFoundError:
            return None
        except OSError as error:
            raise ValueError("could not safely open legacy target transaction lock: {0}".format(error))
        item = os.fstat(descriptor)
        _validate_legacy_candidate_item(item)
        try:
            current = os.stat(name, dir_fd=scope["directory_fd"], follow_symlinks=False)
        except FileNotFoundError:
            os.close(descriptor)
            return None
        if (current.st_dev, current.st_ino) != (item.st_dev, item.st_ino):
            raise ValueError("legacy target transaction lock changed while it was opened")
        return {
            "descriptor": descriptor,
            "digest": digest,
            "identity": (item.st_dev, item.st_ino),
            "name": name,
            "path": str(scope["parent"] / name),
            "scope": scope,
        }
    except BaseException:
        if descriptor is not None:
            os.close(descriptor)
        raise


def _release_legacy_candidates(candidates):
    for candidate in reversed(candidates):
        try:
            fcntl.flock(candidate["descriptor"], fcntl.LOCK_UN)
        finally:
            os.close(candidate["descriptor"])


def _acquire_legacy_candidates(scopes):
    """Acquire a stable snapshot of every strict candidate before mutation."""
    held = []
    current = {}
    try:
        for _attempt in range(32):
            for scope in scopes:
                for name, digest in _legacy_candidate_names(scope["directory_fd"]):
                    key = (scope["digest"], name)
                    existing = current.get(key)
                    if existing is not None:
                        try:
                            item = os.stat(name, dir_fd=scope["directory_fd"], follow_symlinks=False)
                        except FileNotFoundError:
                            current.pop(key, None)
                        else:
                            if (item.st_dev, item.st_ino) == existing["identity"]:
                                continue
                    candidate = _open_legacy_candidate(scope, name, digest, writable=True)
                    if candidate is None:
                        current.pop(key, None)
                        continue
                    try:
                        fcntl.flock(candidate["descriptor"], fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except OSError as error:
                        os.close(candidate["descriptor"])
                        if error.errno in (errno.EACCES, errno.EAGAIN):
                            raise LegacyLockError("legacy_lock_busy: stop older mlx-agent processes before upgrading scoped locks")
                        raise ValueError("could not safely acquire legacy target transaction lock: {0}".format(error))
                    held.append(candidate)
                    current[key] = candidate

            stable = True
            present = set()
            for scope in scopes:
                for name, _digest in _legacy_candidate_names(scope["directory_fd"]):
                    key = (scope["digest"], name)
                    present.add(key)
                    candidate = current.get(key)
                    try:
                        item = os.stat(name, dir_fd=scope["directory_fd"], follow_symlinks=False)
                    except FileNotFoundError:
                        stable = False
                        continue
                    if candidate is None or (item.st_dev, item.st_ino) != candidate["identity"]:
                        stable = False
            for key in list(current):
                if key not in present:
                    current.pop(key)
                    stable = False
            if stable:
                return held, [current[key] for key in sorted(current)]
        raise ValueError("legacy target transaction lock set changed repeatedly during migration")
    except BaseException:
        _release_legacy_candidates(held)
        raise


def _inspect_legacy_candidates(scopes):
    """Open strict candidates no-follow for a read-only doctor snapshot."""
    candidates = []
    for scope in scopes:
        for name, digest in _legacy_candidate_names(scope["directory_fd"]):
            candidate = _open_legacy_candidate(scope, name, digest, writable=False)
            if candidate is None:
                continue
            os.close(candidate.pop("descriptor"))
            candidates.append(candidate)
    return candidates


def _legacy_scope_was_migrated(scope, candidates, state):
    if state["unscoped"]:
        return True
    if scope["digest"] in state["parents"]:
        return True
    migrated = state["targets"]
    if any(entry.get("parent") == scope["digest"] for entry in migrated.values()):
        return True
    relevant = {_target_lock_digest(target) for target in scope["targets"]}
    relevant.update(candidate["digest"] for candidate in candidates)
    if relevant.intersection(migrated):
        return True
    # Old markers cannot map a one-way spelling digest back to a parent. A
    # strict candidate in that ambiguous upgrade state must fail closed.
    return any("parent" not in entry for entry in migrated.values())


def _read_legacy_migration_state(lock_root):
    """Read validated parent-scoped legacy-lock migration state."""
    try:
        _root, directory_fd = _walk_directory(lock_root)
    except ValueError as error:
        if str(error).startswith("path component does not exist:"):
            return {"version": LEGACY_LOCK_MIGRATION, "targets": {}, "parents": {}, "unscoped": False}
        raise
    descriptor = None
    try:
        try:
            descriptor = os.open(_LEGACY_LOCK_MARKER, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
        except FileNotFoundError:
            return {"version": LEGACY_LOCK_MIGRATION, "targets": {}, "parents": {}, "unscoped": False}
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("legacy lock migration marker is not a regular file")
        with os.fdopen(descriptor, "r", encoding="utf-8", closefd=False) as source:
            value = json.load(source)
        # The prior release-candidate marker had no target map. Treat it as
        # an unscoped barrier: it cannot prove which physical parents migrated.
        if value == {"version": LEGACY_LOCK_MIGRATION}:
            return {"version": LEGACY_LOCK_MIGRATION, "targets": {}, "parents": {}, "unscoped": True}
        allowed_fields = (
            {"version", "targets"},
            {"version", "targets", "parents"},
            {"version", "targets", "parents", "unscoped"},
        )
        if not isinstance(value, dict) or set(value) not in allowed_fields or value["version"] != LEGACY_LOCK_MIGRATION or not isinstance(value["targets"], dict):
            raise ValueError("legacy lock migration marker is malformed")
        for digest, entry in value["targets"].items():
            if not isinstance(digest, str) or not _HASH.fullmatch(digest) or not isinstance(entry, dict) or set(entry) not in ({"migrated_at"}, {"migrated_at", "parent"}) or not isinstance(entry["migrated_at"], str) or ("parent" in entry and (not isinstance(entry["parent"], str) or not _HASH.fullmatch(entry["parent"]))):
                raise ValueError("legacy lock migration marker is malformed")
            try:
                if datetime.fromisoformat(entry["migrated_at"].replace("Z", "+00:00")).tzinfo is None:
                    raise ValueError("missing timezone")
            except ValueError:
                raise ValueError("legacy lock migration marker is malformed")
        parents = value.get("parents", {})
        unscoped = value.get("unscoped", False)
        if not isinstance(parents, dict) or not isinstance(unscoped, bool):
            raise ValueError("legacy lock migration marker is malformed")
        for digest, entry in parents.items():
            if not isinstance(digest, str) or not _HASH.fullmatch(digest) or not isinstance(entry, dict) or set(entry) != {"migrated_at"} or not isinstance(entry["migrated_at"], str):
                raise ValueError("legacy lock migration marker is malformed")
            try:
                if datetime.fromisoformat(entry["migrated_at"].replace("Z", "+00:00")).tzinfo is None:
                    raise ValueError("missing timezone")
            except ValueError:
                raise ValueError("legacy lock migration marker is malformed")
        value["parents"] = parents
        value["unscoped"] = unscoped
        return value
    except OSError as error:
        raise ValueError("could not safely read legacy lock migration marker: {0}".format(error))
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(directory_fd)


def _write_legacy_migration_state(lock_root, state):
    _atomic_in_directory(
        lock_root,
        _LEGACY_LOCK_MARKER,
        (json.dumps(state, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"),
        0o600,
    )


@contextmanager
def _legacy_migration_window(lock_root):
    """Serialize parent-map upgrades so multi-target writes cannot lose entries."""
    _root, directory_fd = _walk_directory(lock_root, create=True)
    descriptor = None
    try:
        descriptor = os.open(".legacy-lock-migration-v1.state.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=directory_fd)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("legacy lock migration state lock is not a regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN):
                raise LegacyLockError("legacy_lock_busy: another scoped legacy-lock migration is active")
            raise ValueError("could not safely acquire legacy lock migration state lock: {0}".format(error))
        yield
    finally:
        if descriptor is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
        os.close(directory_fd)


@contextmanager
def _migrate_legacy_target_locks(targets, lock_root, create_parents=False):
    """Upgrade target-adjacent legacy locks before entering scoped lock storage."""
    canonical = sorted({_physical_absolute(item) for item in targets}, key=str)
    with _legacy_migration_window(lock_root):
        scopes = _legacy_parent_scopes(canonical)
        held = []
        try:
            held, candidates = _acquire_legacy_candidates(scopes)
            state = _read_legacy_migration_state(lock_root)
            migrated = state["targets"]
            initial_by_parent = {scope["digest"]: [] for scope in scopes}
            for candidate in candidates:
                initial_by_parent[candidate["scope"]["digest"]].append(candidate)
            if any(initial_by_parent[scope["digest"]] and _legacy_scope_was_migrated(scope, initial_by_parent[scope["digest"]], state) for scope in scopes):
                raise LegacyLockError("legacy_lock_recreated: stop older mlx-agent processes and remove recreated legacy locks before continuing")

            opened_targets = {target for scope in scopes for target in scope["targets"]}
            missing_targets = [target for target in canonical if target not in opened_targets]
            if create_parents and missing_targets:
                additions = _legacy_parent_scopes(missing_targets, create=True)
                added_scopes = _merge_legacy_parent_scopes(scopes, additions)
                added_held, added_candidates = _acquire_legacy_candidates(added_scopes)
                held.extend(added_held)
                candidates.extend(added_candidates)
                added_by_parent = {scope["digest"]: [] for scope in added_scopes}
                for candidate in added_candidates:
                    added_by_parent[candidate["scope"]["digest"]].append(candidate)
                if any(added_by_parent[scope["digest"]] and _legacy_scope_was_migrated(scope, added_by_parent[scope["digest"]], state) for scope in added_scopes):
                    raise LegacyLockError("legacy_lock_recreated: stop older mlx-agent processes and remove recreated legacy locks before continuing")

            by_parent = {scope["digest"]: [] for scope in scopes}
            for candidate in candidates:
                by_parent[candidate["scope"]["digest"]].append(candidate)

            for candidate in candidates:
                try:
                    item = os.stat(candidate["name"], dir_fd=candidate["scope"]["directory_fd"], follow_symlinks=False)
                except FileNotFoundError:
                    raise ValueError("legacy target transaction lock changed before migration")
                if (item.st_dev, item.st_ino) != candidate["identity"]:
                    raise ValueError("legacy target transaction lock changed before migration")
            touched = set()
            for candidate in candidates:
                os.unlink(candidate["name"], dir_fd=candidate["scope"]["directory_fd"])
                touched.add(candidate["scope"]["digest"])
            for scope in scopes:
                if scope["digest"] in touched:
                    os.fsync(scope["directory_fd"])

            stamp = _timestamp()
            for scope in scopes:
                state["parents"].setdefault(scope["digest"], {"migrated_at": stamp})
                for target in scope["targets"]:
                    digest = _target_lock_digest(target)
                    entry = migrated.setdefault(digest, {"migrated_at": stamp, "parent": scope["digest"]})
                    entry.setdefault("parent", scope["digest"])
                for candidate in by_parent[scope["digest"]]:
                    entry = migrated.setdefault(candidate["digest"], {"migrated_at": stamp, "parent": scope["digest"]})
                    entry.setdefault("parent", scope["digest"])
            _write_legacy_migration_state(lock_root, state)
            yield
        finally:
            _release_legacy_candidates(held)
            _close_legacy_parent_scopes(scopes)


def legacy_lock_problem(targets, lock_root):
    """Describe legacy-lock state for installer doctor without mutating it."""
    state = _read_legacy_migration_state(lock_root)
    paths = {"legacy_lock_recreated": [], "legacy_lock_migration_required": []}
    scopes = _legacy_parent_scopes(targets)
    try:
        candidates = _inspect_legacy_candidates(scopes)
        by_parent = {scope["digest"]: [] for scope in scopes}
        for candidate in candidates:
            by_parent[candidate["scope"]["digest"]].append(candidate)
        for scope in scopes:
            scope_candidates = by_parent[scope["digest"]]
            if not scope_candidates:
                continue
            code = "legacy_lock_recreated" if _legacy_scope_was_migrated(scope, scope_candidates, state) else "legacy_lock_migration_required"
            paths[code].extend(candidate["path"] for candidate in scope_candidates)
    finally:
        _close_legacy_parent_scopes(scopes)
    return [
        {
            "code": code,
            "paths": sorted(set(affected)),
            "remediation": "stop older mlx-agent processes; after parent-scoped legacy-lock migration, do not run an older binary and remove only recreated legacy locks.",
        }
        for code, affected in paths.items() if affected
    ]


@contextmanager
def _target_locks(targets, create_parents=False, lock_root=None, blocking=False):
    """Acquire filesystem-identity locks in canonical order to avoid deadlocks."""
    canonical = sorted({_physical_absolute(target) for target in targets}, key=str)
    identities = {}
    held = []
    try:
        # Targets sharing a parent are bound to one walk of that parent.
        parents = {}
        try:
            for target in canonical:
                if target.parent not in parents:
                    parents[target.parent] = _walk_directory(target.parent, create=create_parents)[1]
                digest = _filesystem_target_lock_digest(target, parents[target.parent])
                if digest not in identities:
                    identities[digest] = {
                        "target": target,
                        "target_parent_fd": os.dup(parents[target.parent]),
                    }
        finally:
            for parent_fd in parents.values():
                os.close(parent_fd)
        for digest in sorted(identities):
            identity = identities[digest]
            target = identity["target"]
            target_parent_fd = identity["target_parent_fd"]
            if lock_root is None:
                directory_fd = target_parent_fd
                identity["target_parent_fd"] = None
            else:
                os.close(target_parent_fd)
                identity["target_parent_fd"] = None
                _parent, directory_fd = _walk_directory(lock_root, create=True)
            lock_fd = None
            try:
                lock_name = ".mlx-agent-wire-{0}.lock".format(digest)
                lock_flags = os.O_RDWR | os.O_NOFOLLOW
                try:
                    lock_fd = os.open(lock_name, lock_flags | os.O_CREAT, 0o600, dir_fd=directory_fd)
                except FileNotFoundError:
                    # macOS can report ENOENT when a peer wins the openat(O_CREAT) race.
                    lock_fd = os.open(lock_name, lock_flags, dir_fd=directory_fd)
                if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
                    raise ValueError("target transaction lock is not a regular file")
                os.fsync(directory_fd)
                fcntl.flock(lock_fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                held.append((lock_fd, directory_fd))
            except OSError as error:
                if lock_fd is not None:
                    os.close(lock_fd)
                os.close(directory_fd)
                if error.errno in (errno.EACCES, errno.EAGAIN):
                    raise ConcurrentTransactionError("another cooperative Wire transaction is active for a target")
                raise ValueError("could not safely acquire target transaction lock: {0}".format(error))
            except BaseException:
                if lock_fd is not None:
                    os.close(lock_fd)
                os.close(directory_fd)
                raise
        yield canonical
    finally:
        for lock_fd, directory_fd in reversed(held):
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)
                os.close(directory_fd)
        for identity in identities.values():
            if identity["target_parent_fd"] is not None:
                os.close(identity["target_parent_fd"])


def _assert_safe_target(path):
    """Require a link-free parent and an absent or regular leaf, without opening or reading the leaf."""
    value = _absolute(path)
    _parent, directory = _walk_directory(value.parent)
    try:
        return _check_safe_leaf(value, directory)
    finally:
        os.close(directory)


def _assert_safe_targets(paths):
    """Check many targets as _assert_safe_target does, walking each distinct parent once."""
    checked, parents = {}, {}
    try:
        for name in paths:
            value = _absolute(name)
            if value.parent not in parents:
                parents[value.parent] = _walk_directory(value.parent)[1]
            checked[name] = _check_safe_leaf(value, parents[value.parent])
    finally:
        for directory in parents.values():
            os.close(directory)
    return checked


def _check_safe_leaf(value, directory):
    try:
        item = os.stat(value.name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return value
    except OSError as error:
        raise ValueError("refusing unsafe target leaf {0}: {1}".format(value, error))
    if stat.S_ISLNK(item.st_mode):
        raise ValueError("refusing unsafe target leaf {0}: symbolic link".format(value))
    if not stat.S_ISREG(item.st_mode):
        raise ValueError("target is not a regular file: {0}".format(value))
    return value


def _open_directory(path):
    _value, descriptor = _walk_directory(path)
    return descriptor


def _fsync_directory(path_or_fd):
    descriptor = path_or_fd if isinstance(path_or_fd, int) else _open_directory(path_or_fd)
    close = not isinstance(path_or_fd, int)
    try:
        os.fsync(descriptor)
    finally:
        if close:
            os.close(descriptor)


def _write_all(descriptor, content):
    offset = 0
    while offset < len(content):
        offset += os.write(descriptor, content[offset:])


def _atomic_in_directory(directory, name, content, mode, validator=None):
    """Write and fsync a stage file before atomically replacing ``name``."""
    _directory, dir_fd = _walk_directory(directory)
    stage_name = ".mlx-agent-stage-{0}".format(uuid.uuid4().hex)
    stage_fd = None
    try:
        stage_fd = os.open(stage_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), mode, dir_fd=dir_fd)
        _write_all(stage_fd, content)
        os.fsync(stage_fd)
        os.close(stage_fd)
        stage_fd = None
        _fsync_directory(dir_fd)
        if validator is not None:
            read_fd = os.open(stage_name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
            try:
                data = b""
                while True:
                    chunk = os.read(read_fd, 65536)
                    if not chunk:
                        break
                    data += chunk
            finally:
                os.close(read_fd)
            validator(data.decode("utf-8"))
        os.chmod(stage_name, mode, dir_fd=dir_fd, follow_symlinks=False)
        os.replace(stage_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        _fsync_directory(dir_fd)
    except BaseException:
        if stage_fd is not None:
            os.close(stage_fd)
        try:
            os.unlink(stage_name, dir_fd=dir_fd)
            _fsync_directory(dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def _read_bounded_target(path, max_bytes=1_048_576, component_hook=None):
    """Read a regular leaf up to max_bytes through its opened parent directory fd."""
    value = _absolute(path)
    _parent, directory = _walk_directory(value.parent, component_hook=component_hook)
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        try:
            descriptor = os.open(value.name, flags, dir_fd=directory)
        except FileNotFoundError:
            return b"", False
        except OSError as error:
            raise ValueError("refusing unsafe target {0}: {1}".format(value, error)) from error
        try:
            item = os.fstat(descriptor)
            if not stat.S_ISREG(item.st_mode):
                raise ValueError("target is not a regular file: {0}".format(value))
            if item.st_size > max_bytes:
                raise ValueError("target exceeds maximum size of {0} bytes: {1}".format(max_bytes, value))
            parts = []
            total = 0
            while True:
                remaining = max_bytes - total + 1
                chunk = os.read(descriptor, min(65536, remaining))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("target exceeds maximum size of {0} bytes: {1}".format(max_bytes, value))
                parts.append(chunk)
            return b"".join(parts), True
        finally:
            os.close(descriptor)
    finally:
        os.close(directory)


def _read_target(path, component_hook=None):
    """Read a regular leaf through its opened parent directory descriptor."""
    value = _absolute(path)
    _parent, directory = _walk_directory(value.parent, component_hook=component_hook)
    try:
        try:
            descriptor = os.open(value.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        except FileNotFoundError:
            return b"", False, None
        try:
            item = os.fstat(descriptor)
            if not stat.S_ISREG(item.st_mode):
                raise ValueError("target is not a regular file: {0}".format(value))
            parts = []
            while True:
                chunk = os.read(descriptor, 65536)
                if not chunk:
                    break
                parts.append(chunk)
            return b"".join(parts), True, item.st_mode & 0o777
        finally:
            os.close(descriptor)
    except OSError as error:
        raise ValueError("refusing unsafe target leaf {0}: {1}".format(value, error))
    finally:
        os.close(directory)


def _read_regular(path):
    return _read_target(path)[0]


@dataclass
class Receipt:
    schema_version: str
    transaction_id: str
    adapter_version: str
    timestamp: str
    transaction_root: str
    targets: list
    target_roots: dict
    target_modes: dict
    after_modes: dict
    before_hashes: dict
    after_hashes: dict
    backup_paths: dict
    validations: dict
    status: str
    preview: str
    preview_hash: str
    lock_root: str = None
    lock_migration: str = None
    receipt_path: str = field(default="", repr=False, compare=False)

    def to_dict(self):
        value = asdict(self)
        value.pop("receipt_path", None)
        if value.get("lock_root") is None:
            value.pop("lock_root")
        if value.get("lock_migration") is None:
            value.pop("lock_migration")
        return value

    @classmethod
    def from_dict(cls, value, receipt_path=""):
        required = {
            "schema_version", "transaction_id", "adapter_version", "timestamp", "transaction_root",
            "targets", "target_roots", "target_modes", "after_modes", "before_hashes", "after_hashes", "backup_paths",
            "validations", "status", "preview", "preview_hash",
        }
        if not isinstance(value, dict) or not required.issubset(value) or set(value) - (required | {"lock_root", "lock_migration"}):
            raise ValueError("receipt fields are malformed or untrusted")
        if value["schema_version"] != RECEIPT_SCHEMA_VERSION or value["status"] not in _STATUSES:
            raise ValueError("receipt version or status is unsupported")
        try:
            uuid.UUID(value["transaction_id"])
            parsed_timestamp = datetime.fromisoformat(value["timestamp"].replace("Z", "+00:00"))
        except (TypeError, ValueError, AttributeError):
            raise ValueError("receipt ID or timestamp is malformed")
        if parsed_timestamp.tzinfo is None:
            raise ValueError("receipt timestamp must include a timezone")
        if not isinstance(value["adapter_version"], str) or not value["adapter_version"]:
            raise ValueError("receipt adapter version is malformed")
        root = _assert_safe_directory(value["transaction_root"])
        if Path(value["transaction_root"]) != root:
            raise ValueError("receipt transaction root must be normalized")
        if receipt_path:
            location = _assert_safe_target(receipt_path)
            if location.parent != root or location.name != "receipt.json":
                raise ValueError("receipt is outside its transaction layout")
        lock_root = value.get("lock_root")
        if lock_root is not None:
            if not isinstance(lock_root, str) or not lock_root:
                raise ValueError("receipt lock root is malformed")
            safe_lock_root = _assert_safe_directory(lock_root)
            if str(safe_lock_root) != lock_root:
                raise ValueError("receipt lock root must be normalized")
        migration = value.get("lock_migration")
        if migration is not None and (lock_root is None or migration != LEGACY_LOCK_MIGRATION):
            raise ValueError("receipt lock migration is malformed")
        targets = value["targets"]
        maps = (
            value["target_roots"], value["target_modes"], value["after_modes"],
            value["before_hashes"], value["after_hashes"], value["backup_paths"],
        )
        if not isinstance(targets, list) or not targets or not all(isinstance(item, str) for item in targets) or len(targets) != len(set(targets)) or not all(isinstance(item, dict) for item in maps):
            raise ValueError("receipt targets are malformed")
        if any(set(targets) != set(item) for item in maps):
            raise ValueError("receipt target maps do not match")
        safe_targets = _assert_safe_targets(targets)
        for index, target_name in enumerate(targets):
            target = safe_targets[target_name]
            if str(target) != target_name or value["target_roots"][target_name] != str(target.parent):
                raise ValueError("receipt target is not rooted safely")
            mode = value["target_modes"][target_name]
            if mode is not None and (not isinstance(mode, int) or mode < 0 or mode > 0o777):
                raise ValueError("receipt mode is malformed")
            after_mode = value["after_modes"][target_name]
            if after_mode is not None and (
                not isinstance(after_mode, int) or after_mode < 0 or after_mode > 0o777
            ):
                raise ValueError("receipt after mode is malformed")
            for hashes in (value["before_hashes"], value["after_hashes"]):
                if not isinstance(hashes[target_name], str) or not _HASH.fullmatch(hashes[target_name]):
                    raise ValueError("receipt hash is malformed")
            backup = value["backup_paths"][target_name]
            expected_backup = root / "backup-{0}.bin".format(index)
            if (backup is None) != (mode is None):
                raise ValueError("receipt backup presence does not match before existence")
            if backup is None:
                if value["before_hashes"][target_name] != _sha256(b""):
                    raise ValueError("missing backup has a non-empty hash")
            elif not isinstance(backup, str) or Path(backup) != expected_backup:
                raise ValueError("receipt backup is outside its transaction layout")
        validations_redacted = False
        if isinstance(value["validations"], dict):
            try:
                # Declared target paths are labels, not credential field names.
                # Check their values and all other validation metadata for secrets.
                probe = {
                    "artifacts": [{"path": name, "result": checks} for name, checks in value["validations"].items() if name in targets],
                    "metadata": {name: checks for name, checks in value["validations"].items() if name not in targets},
                }
                validations_redacted = json.loads(redact_secrets(json.dumps(probe))) == probe
            except (TypeError, ValueError, json.JSONDecodeError):
                validations_redacted = False
        if not isinstance(value["validations"], dict) or not validations_redacted or not isinstance(value["preview"], str) or len(value["preview"]) > MAX_PREVIEW_CHARS + 32 or redact_secrets(value["preview"]) != value["preview"] or not isinstance(value["preview_hash"], str) or not _HASH.fullmatch(value["preview_hash"]):
            raise ValueError("receipt validation or preview is malformed")
        return cls(receipt_path=str(receipt_path), **value)


class Transaction:
    """Create a crash-recoverable journal before any configuration mutation."""

    def __init__(self, receipts_dir=None, health_checker=None, fault_injector=None, receipt_writer=None, path_race_hook=None, create_target_parents=False, transaction_id=None, lock_root=None):
        self.receipts_dir = Path(receipts_dir) if receipts_dir else None
        self.lock_root = Path(lock_root) if lock_root is not None else None
        self.health_checker = health_checker
        self.fault_injector = fault_injector
        self.receipt_writer = receipt_writer
        self.path_race_hook = path_race_hook
        self.create_target_parents = bool(create_target_parents)
        if transaction_id is not None:
            try:
                self.transaction_id = str(uuid.UUID(str(transaction_id)))
            except (TypeError, ValueError, AttributeError):
                raise ValueError("transaction_id must be a UUID")
        else:
            self.transaction_id = None
        self._changes = []
        self._preview = ""
        self._preview_hash = ""
        self._expected_current = None
        self._journal_fd = None

    def preview(self, changes, expected_current=None):
        if not isinstance(changes, (list, tuple)) or not changes:
            raise ValueError("changes must be a non-empty list")
        prepared, diffs, binding = [], [], []
        seen, diff_chars = set(), 0
        for change in changes:
            remove = isinstance(change, dict) and change.get("remove") is True
            if not isinstance(change, dict) or "path" not in change or (remove == ("content" in change)):
                raise ValueError("each change requires path and content, or path and remove")
            path = _absolute(change["path"])
            if str(path) in seen:
                raise ValueError("each target may appear only once")
            seen.add(str(path))
            content = "" if remove else change["content"]
            if not isinstance(content, str):
                raise TypeError("change content must be text")
            adapter = change.get("adapter") or ConfigAdapter.detect(path, runtime=change.get("runtime"))
            try:
                before, existed, mode = _read_target(path, self.path_race_hook)
            except ValueError as error:
                if not self.create_target_parents or not str(error).startswith("path component does not exist:"):
                    raise
                before, existed, mode = b"", False, None
            if remove and not existed:
                raise ValueError("a removal requires an existing target")
            before_text = before.decode("utf-8")
            if not getattr(adapter, "secret_scan_exempt", False):
                require_secret_free_config(before_text)
                require_secret_free_config(content)
            endpoint = change.get("endpoint")
            if endpoint:
                validate_health_endpoint(endpoint)
            if not remove:
                adapter.validate(content)
            after = content.encode("utf-8")
            # Diffs past the preview bound are cut by _bounded; they are not built at all.
            if diff_chars <= MAX_PREVIEW_CHARS:
                diffs.append("".join(difflib.unified_diff(
                    redact_secrets(before_text).splitlines(True), redact_secrets(content).splitlines(True),
                    fromfile=str(path), tofile=str(path), lineterm="",
                )))
                diff_chars += len(diffs[-1]) + (len(diffs) > 1)
            entry = {"path": str(path), "before": _sha256(before), "after": _sha256(after), "exists": existed, "mode": mode, "endpoint": _sha256(str(endpoint or "").encode("utf-8"))}
            if remove:
                entry["remove"] = True
            binding.append(entry)
            prepared.append({"path": path, "content": content, "adapter": adapter, "endpoint": endpoint, "before_hash": _sha256(before), "existed": existed, "mode": mode, "remove": remove})
        self._changes = prepared
        self._expected_current = self._normalize_expected_current(expected_current)
        self._preview = self._bounded("\n".join(diffs))
        self._preview_hash = _sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return {"changes": len(prepared), "diff": self._preview, "preview_hash": self._preview_hash, "requires_confirmation": True}

    def apply(self, confirmation, expected_current=None):
        if confirmation is not True and confirmation != self._preview_hash:
            raise PermissionError("explicit confirmation for this preview is required")
        if not self._changes:
            raise ValueError("preview changes before applying them")
        if expected_current is not None:
            expected_current = self._normalize_expected_current(expected_current)
            if self._expected_current is not None and expected_current != self._expected_current:
                raise ValueError("apply expected_current does not match preview")
            self._expected_current = expected_current
        with self._advisory_lock():
            return self._apply_locked()

    @contextmanager
    def _advisory_lock(self):
        lock_root = self._safe_lock_root() if self.lock_root is not None else None
        if lock_root is None:
            with _target_locks(self._lock_targets(), create_parents=self.create_target_parents):
                yield
            return
        with _migrate_legacy_target_locks(
            self._lock_targets(), lock_root,
            create_parents=self.create_target_parents,
        ):
            with _target_locks(self._lock_targets(), create_parents=self.create_target_parents, lock_root=lock_root):
                yield

    def _safe_lock_root(self):
        root, descriptor = _walk_directory(self.lock_root, create=True)
        os.close(descriptor)
        return root

    def _lock_targets(self):
        return [str(path) for path in sorted({change["path"] for change in self._changes}, key=str)]

    def _apply_locked(self):
        if self._expected_current is not None:
            for change in self._changes:
                current, exists, mode = _read_target(change["path"], self.path_race_hook)
                expected = self._expected_current[str(change["path"])]
                if _sha256(current) != expected["hash"] or exists != expected["exists"] or mode != expected["mode"]:
                    raise ValueError("expected current target state changed before mutation")
        for change in self._changes:
            current, exists, mode = _read_target(change["path"], self.path_race_hook)
            if _sha256(current) != change["before_hash"] or exists != change["existed"] or mode != change["mode"]:
                raise ValueError("preview is stale; target changed after preview")
        receipt = self._prepare_journal()
        journal_written = False
        mutation_started = False
        try:
            self._persist(receipt)
            journal_written = True
            self._fault("after_pending_receipt")
            for index, change in enumerate(self._changes):
                path = change["path"]
                self._fault("before_replace:{0}".format(index))
                current, exists, mode = _read_target(path, self.path_race_hook)
                if _sha256(current) != receipt.before_hashes[str(path)] or exists != change["existed"] or mode != receipt.target_modes[str(path)]:
                    raise ValueError("preview is stale; target changed before replacement")
                mutation_started = True
                if change["remove"]:
                    _remove_target(path)
                    receipt.after_hashes[str(path)] = _sha256(b"")
                    receipt.after_modes[str(path)] = None
                    self._record_step(receipt, path)
                    self._fault("after_replace:{0}".format(index))
                    if _read_target(path)[1]:
                        raise ValueError("removal left the target in place")
                    receipt.validations[str(path)] = {"pre": True, "post": True, "passed": True}
                    self._record_step(receipt, path)
                    continue
                self._replace_target(path, change["content"].encode("utf-8"), change["adapter"], receipt.target_modes[str(path)])
                receipt.after_hashes[str(path)] = _sha256(change["content"].encode("utf-8"))
                receipt.after_modes[str(path)] = (
                    receipt.target_modes[str(path)]
                    if receipt.target_modes[str(path)] is not None else 0o600
                )
                self._record_step(receipt, path)
                self._fault("after_replace:{0}".format(index))
                after, after_exists, after_mode = _read_target(path)
                change["adapter"].validate(after.decode("utf-8"))
                if not after_exists or (receipt.target_modes[str(path)] is not None and after_mode != receipt.target_modes[str(path)]):
                    raise ValueError("replacement mode does not match the reviewed target mode")
                receipt.after_hashes[str(path)] = _sha256(after)
                receipt.after_modes[str(path)] = after_mode
                receipt.validations[str(path)] = {"pre": True, "post": True, "passed": True}
                self._record_step(receipt, path)
            receipt.validations["health_check"] = self._run_health_checks()
            if receipt.validations["health_check"]["passed"]:
                receipt.status = "applied"
                self._persist(receipt)
            else:
                self._finish_restore(receipt)
        except Exception as error:
            receipt.validations["error"] = {"passed": False, "message": redact_secrets(str(error))}
            if not journal_written and not mutation_started:
                receipt.status = "failed"
                return receipt
            self._finish_restore(receipt)
        finally:
            if self._journal_fd is not None:
                os.close(self._journal_fd)
                self._journal_fd = None
        return receipt

    def _normalize_expected_current(self, expected_current):
        if expected_current is None:
            return None
        if not isinstance(expected_current, dict):
            raise ValueError("expected_current must map every target to its current state")
        targets = {str(change["path"]) for change in self._changes}
        if set(expected_current) != targets:
            raise ValueError("expected_current targets do not match the preview")
        normalized = {}
        for target in sorted(targets):
            state = expected_current[target]
            if not isinstance(state, dict) or set(state) != {"hash", "exists", "mode"}:
                raise ValueError("expected_current state must include hash, exists, and mode")
            if not isinstance(state["hash"], str) or not _HASH.match(state["hash"]):
                raise ValueError("expected_current hash is invalid")
            if not isinstance(state["exists"], bool) or (state["mode"] is not None and not isinstance(state["mode"], int)):
                raise ValueError("expected_current existence or mode is invalid")
            normalized[target] = {"hash": state["hash"], "exists": state["exists"], "mode": state["mode"]}
        return normalized

    def rollback(self, receipt_path):
        return rollback(receipt_path)

    def _prepare_journal(self):
        self._fault("before_journal_capture")
        captured = []
        for change in self._changes:
            before, exists, mode = _read_target(change["path"], self.path_race_hook)
            if _sha256(before) != change["before_hash"] or exists != change["existed"] or mode != change["mode"]:
                raise ValueError("preview is stale; target changed before journal capture")
            captured.append((before, exists, mode))
        self._fault("after_journal_capture")
        for index, change in enumerate(self._changes):
            before, exists, mode = _read_target(change["path"], self.path_race_hook)
            if _sha256(before) != change["before_hash"] or exists != change["existed"] or mode != change["mode"]:
                raise ValueError("preview is stale; target changed after journal capture")
            captured[index] = (before, exists, mode)
        receipts_dir, receipts_fd = _walk_directory(self.receipts_dir or self._changes[0]["path"].parent / ".mlx-agent-receipts", create=True)
        transaction_id = self.transaction_id or str(uuid.uuid4())
        root = receipts_dir / transaction_id
        try:
            self._fault("before_transaction_root_create")
            os.mkdir(transaction_id, 0o700, dir_fd=receipts_fd)
            os.fsync(receipts_fd)
            root_fd = os.open(transaction_id, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW, dir_fd=receipts_fd)
            try:
                os.fsync(root_fd)
            finally:
                os.close(root_fd)
        finally:
            os.close(receipts_fd)
        targets = [str(change["path"]) for change in self._changes]
        receipt = Receipt(
            schema_version=RECEIPT_SCHEMA_VERSION, transaction_id=transaction_id, adapter_version=ConfigAdapter.version,
            timestamp=_timestamp(), transaction_root=str(root), targets=targets,
            target_roots={str(change["path"]): str(change["path"].parent) for change in self._changes},
            target_modes={str(change["path"]): captured[index][2] for index, change in enumerate(self._changes)},
            after_modes={str(change["path"]): captured[index][2] for index, change in enumerate(self._changes)},
            before_hashes={}, after_hashes={}, backup_paths={}, validations={
                "concurrency": {"scope": "advisory_cooperative_target_scoped", "note": COOPERATIVE_CONCURRENCY_NOTE, "passed": True},
            }, status="pending",
            preview=self._preview, preview_hash=self._preview_hash,
            lock_root=str(self._safe_lock_root()) if self.lock_root is not None else None,
            lock_migration=LEGACY_LOCK_MIGRATION if self.lock_root is not None else None,
            receipt_path=str(root / "receipt.json"),
        )
        for index, change in enumerate(self._changes):
            path = change["path"]
            before, exists, mode = captured[index]
            target = str(path)
            receipt.before_hashes[target] = _sha256(before)
            receipt.after_hashes[target] = _sha256(before)
            if exists:
                backup = root / "backup-{0}.bin".format(index)
                _atomic_in_directory(root, backup.name, before, mode or 0o600)
                receipt.backup_paths[target] = str(backup)
            else:
                receipt.backup_paths[target] = None
        return receipt

    def _replace_target(self, path, content, adapter, mode):
        _assert_safe_target(path)
        _atomic_in_directory(path.parent, path.name, content, mode if mode is not None else 0o600, adapter.validate)

    def _persist(self, receipt):
        root = _assert_safe_directory(receipt.transaction_root)
        if self.receipt_writer is not None:
            self.receipt_writer(Path(receipt.receipt_path), receipt.to_dict())
            return
        _write_receipt(root, receipt)

    def _record_step(self, receipt, path):
        """Journal one target's progress without rewriting the whole receipt."""
        if self.receipt_writer is not None:
            self._persist(receipt)
            return
        target = str(path)
        step = {"target": target, "after_hash": receipt.after_hashes[target], "after_mode": receipt.after_modes[target]}
        if target in receipt.validations:
            step["validation"] = receipt.validations[target]
        if self._journal_fd is None:
            self._journal_fd = _open_directory(receipt.transaction_root)
        _append_step(self._journal_fd, step)

    def _finish_restore(self, receipt):
        if _restore_receipt(receipt, expected_current=_receipt_after_state(receipt)):
            receipt.status = "rolled_back"
        else:
            receipt.status = "recovery_required"
        try:
            self._persist(receipt)
        except Exception as error:
            receipt.status = "recovery_required"
            receipt.validations["receipt_write"] = {"passed": False, "message": redact_secrets(str(error))}

    def _run_health_checks(self):
        checks = []
        for change in self._changes:
            endpoint = change.get("endpoint")
            if not endpoint:
                continue
            passed = bool(self.health_checker(endpoint)) if self.health_checker else ConfigAdapter.health_check(endpoint)
            checks.append({"endpoint": redact_endpoint(endpoint), "passed": passed})
        return {"passed": all(item["passed"] for item in checks), "endpoints": checks}

    def _fault(self, point):
        if self.fault_injector is not None:
            self.fault_injector(point)

    @staticmethod
    def _bounded(value):
        return value if len(value) <= MAX_PREVIEW_CHARS else value[:MAX_PREVIEW_CHARS] + "\n... [preview truncated]"


def _restore_receipt(receipt, expected_current=None):
    """Preflight every backup, then restore and prove byte-for-byte hashes."""
    planned = []
    try:
        root = _assert_safe_directory(receipt.transaction_root)
        if expected_current is not None:
            _assert_expected_states(
                receipt.targets, expected_current, "rollback target changed before recovery"
            )
        for index, target_name in enumerate(receipt.targets):
            target = _assert_safe_target(target_name)
            expected = receipt.before_hashes[target_name]
            backup_name = receipt.backup_paths[target_name]
            if backup_name is None:
                if expected != _sha256(b""):
                    raise ValueError("missing backup has a non-empty hash")
                planned.append((target, None, receipt.target_modes[target_name], expected))
                continue
            backup = _assert_safe_target(backup_name)
            backup_data, backup_exists, _backup_mode = _read_target(backup)
            if backup.parent != root or backup.name != "backup-{0}.bin".format(index) or not backup_exists:
                raise ValueError("backup is missing or outside transaction root")
            if _sha256(backup_data) != expected:
                raise ValueError("backup hash does not match receipt")
            planned.append((target, backup_data, receipt.target_modes[target_name], expected))
        for target, data, mode, expected in planned:
            if data is None:
                _current, exists, _current_mode = _read_target(target)
                if exists:
                    _remove_target(target)
            else:
                _atomic_in_directory(target.parent, target.name, data, mode if mode is not None else 0o600)
            actual_content, actual_exists, actual_mode = _read_target(target)
            actual = _sha256(actual_content)
            if actual != expected or actual_exists != (mode is not None) or actual_mode != mode:
                raise ValueError("restore hash does not match receipt")
            receipt.after_hashes[str(target)] = actual
            receipt.after_modes[str(target)] = actual_mode
        receipt.validations["rollback"] = {"passed": True, "targets": [str(item[0]) for item in planned]}
        return True
    except Exception as error:
        receipt.validations["rollback"] = {"passed": False, "message": redact_secrets(str(error))}
        return False


def _remove_target(path):
    _assert_safe_target(path)
    _content, exists, _mode = _read_target(path)
    if not exists:
        return
    directory = _open_directory(path.parent)
    try:
        item = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
        if not stat.S_ISREG(item.st_mode):
            raise ValueError("refusing non-regular target removal")
        os.unlink(path.name, dir_fd=directory)
        _fsync_directory(directory)
    finally:
        os.close(directory)


def _current_state(target_name):
    content, exists, mode = _read_target(target_name)
    return {"hash": _sha256(content), "exists": exists, "mode": mode}


def _write_receipt(root, receipt):
    """Replace receipt.json; a finished receipt supersedes its step journal."""
    _atomic_in_directory(root, "receipt.json", (json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8"), 0o600)
    if receipt.status == "pending":
        return
    directory = _open_directory(root)
    try:
        os.unlink(STEP_JOURNAL_NAME, dir_fd=directory)
        os.fsync(directory)
    except FileNotFoundError:
        pass
    finally:
        os.close(directory)


def _append_step(directory, step):
    """Append one fsynced record to a pending transaction's step journal through its open root."""
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(STEP_JOURNAL_NAME, flags | os.O_EXCL, 0o600, dir_fd=directory)
        created = True
    except FileExistsError:
        descriptor = os.open(STEP_JOURNAL_NAME, flags, 0o600, dir_fd=directory)
        created = False
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("receipt step journal is not a regular file")
        _write_all(descriptor, (json.dumps(step, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if created:
        os.fsync(directory)


def replay_step_journal(value, root):
    """Apply the journaled steps of a pending transaction to its decoded receipt."""
    if not isinstance(value, dict) or value.get("status") != "pending":
        return value
    content, exists, _mode = _read_target(Path(root) / STEP_JOURNAL_NAME)
    if not exists:
        return value
    targets = value.get("targets")
    maps = [value.get(name) for name in ("after_hashes", "after_modes", "validations")]
    if not isinstance(targets, list) or not all(isinstance(item, dict) for item in maps):
        raise ValueError("receipt fields are malformed or untrusted")
    known = set(targets)
    # The last segment is empty, or a record an interrupted append never finished.
    for line in content.split(b"\n")[:-1]:
        try:
            step = json.loads(line.decode("utf-8"))
        except ValueError:
            raise ValueError("receipt step journal is malformed")
        if (
            not isinstance(step, dict)
            or not {"target", "after_hash", "after_mode"} <= set(step) <= {"target", "after_hash", "after_mode", "validation"}
            or step["target"] not in known
            or not isinstance(step["after_hash"], str) or len(step["after_hash"]) != 64
            or any(character not in "0123456789abcdef" for character in step["after_hash"])
            or not (step["after_mode"] is None or type(step["after_mode"]) is int)
            or not isinstance(step.get("validation", {}), dict)
        ):
            raise ValueError("receipt step journal is malformed")
        maps[0][step["target"]] = step["after_hash"]
        maps[1][step["target"]] = step["after_mode"]
        if "validation" in step:
            maps[2][step["target"]] = step["validation"]
    return value


def load_receipt(receipt_path):
    """Read a receipt, replaying the step journal of a transaction that did not finish."""
    location = _assert_safe_target(receipt_path)
    value = json.loads(_read_regular(location).decode("utf-8"))
    return Receipt.from_dict(replay_step_journal(value, location.parent), str(location))


def _receipt_after_state(receipt):
    return {
        target: {
            "hash": receipt.after_hashes[target],
            "exists": receipt.after_modes[target] is not None,
            "mode": receipt.after_modes[target],
        }
        for target in receipt.targets
    }


def _rollback_restore_plan(receipt):
    return [
        {
            "path": target,
            "root": receipt.target_roots[target],
            "hash": receipt.before_hashes[target],
            "exists": receipt.target_modes[target] is not None,
            "mode": receipt.target_modes[target],
            "backup_path": receipt.backup_paths[target],
        }
        for target in receipt.targets
    ]


def _rollback_receipt_binding(receipt):
    """Return every validated receipt field that can change rollback behavior."""
    return {
        "transaction_id": receipt.transaction_id,
        "transaction_root": receipt.transaction_root,
        "targets": list(receipt.targets),
        "restore": _rollback_restore_plan(receipt),
        "lock_root": receipt.lock_root,
        "lock_migration": receipt.lock_migration,
    }


def _rollback_receipt_hash(receipt):
    return _sha256(
        json.dumps(
            _rollback_receipt_binding(receipt),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def _assert_expected_states(targets, expected, message):
    if not isinstance(expected, dict) or set(expected) != set(targets):
        raise ValueError("reviewed rollback state does not match receipt targets")
    for target in targets:
        if _current_state(target) != expected[target]:
            raise ValueError(message)


def _rollback_preview_locked(receipt, location):
    if receipt.status == "rolled_back":
        state = {
            target: {
                "hash": receipt.before_hashes[target],
                "exists": receipt.target_modes[target] is not None,
                "mode": receipt.target_modes[target],
            }
            for target in receipt.targets
        }
        _assert_expected_states(
            receipt.targets, state, "rollback target differs from recorded before-state"
        )
    else:
        if receipt.status not in {"applied", "rollback_failed", "recovery_required"}:
            raise ValueError("normal rollback requires an applied receipt")
        state = _receipt_after_state(receipt)
        _assert_expected_states(
            receipt.targets, state, "rollback target differs from recorded after-state"
        )
    restore = _rollback_restore_plan(receipt)
    receipt_binding = _rollback_receipt_binding(receipt)
    binding = {
        "operation": "wire-rollback",
        "receipt_path": str(location),
        "receipt_status": receipt.status,
        "current": state,
        "operational_receipt": receipt_binding,
    }
    return {
        "targets": [{"path": target, **state[target]} for target in receipt.targets],
        "restore": restore,
        "operational_receipt_hash": _rollback_receipt_hash(receipt),
        "preview_hash": _sha256(
            json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "requires_confirmation": receipt.status != "rolled_back",
        "already_rolled_back": receipt.status == "rolled_back",
    }


def preview_rollback(receipt_path):
    """Return a hash-bound, non-secret snapshot of the current rollback targets."""
    location = _assert_safe_target(receipt_path)
    initial = load_receipt(location)
    lock_context = (
        _migrate_legacy_target_locks(initial.targets, initial.lock_root)
        if initial.lock_root is not None else nullcontext()
    )
    with lock_context:
        with _target_locks(initial.targets, lock_root=initial.lock_root):
            receipt = load_receipt(location)
            return _rollback_preview_locked(receipt, location)


def rollback(
    receipt_path,
    preview_hash=None,
    expected_after_hashes=None,
    expected_receipt_hash=None,
):
    """Restore a receipt through a user preview hash or installer-internal CAS."""
    location = _assert_safe_target(receipt_path)
    initial = load_receipt(location)
    lock_context = (
        _migrate_legacy_target_locks(initial.targets, initial.lock_root)
        if initial.lock_root is not None else nullcontext()
    )
    with lock_context:
        with _target_locks(initial.targets, lock_root=initial.lock_root):
            receipt = load_receipt(location)
            if (
                expected_receipt_hash is not None
                and _rollback_receipt_hash(receipt) != expected_receipt_hash
            ):
                raise ValueError("rollback receipt changed after the reviewed plan")
            if expected_after_hashes is not None:
                if not isinstance(expected_after_hashes, dict) or set(expected_after_hashes) != set(receipt.targets):
                    raise ValueError("reviewed rollback hashes do not match receipt targets")
                for target_name in receipt.targets:
                    current, exists, _mode = _read_target(target_name)
                    expected_exists = receipt.after_modes[target_name] is not None
                    if exists != expected_exists or _sha256(current) != expected_after_hashes[target_name]:
                        raise ValueError("receipt target changed after reviewed rollback preview")
            else:
                if preview_hash is None:
                    raise PermissionError(
                        "rollback requires the hash from a reviewed rollback preview"
                    )
                preview = _rollback_preview_locked(receipt, location)
                if preview["already_rolled_back"]:
                    return receipt
                if preview_hash != preview["preview_hash"]:
                    raise PermissionError(
                        "rollback preview hash does not match current target state"
                    )
            if receipt.status == "rolled_back":
                current_matches = True
                for target_name in receipt.targets:
                    current, exists, mode = _read_target(target_name)
                    expected_absent = receipt.backup_paths[target_name] is None
                    if _sha256(current) != receipt.before_hashes[target_name] or exists == expected_absent or mode != receipt.target_modes[target_name]:
                        current_matches = False
                        break
                if current_matches:
                    return receipt
            expected_current = _receipt_after_state(receipt)
            if _restore_receipt(receipt, expected_current=expected_current):
                receipt.status = "rolled_back"
            else:
                receipt.status = "rollback_failed"
            try:
                _write_receipt(Path(receipt.transaction_root), receipt)
            except Exception as error:
                receipt.status = "recovery_required"
                receipt.validations["receipt_write"] = {"passed": False, "message": redact_secrets(str(error))}
            return receipt
