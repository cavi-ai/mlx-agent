"""Bounded discovery of engine-owned services across receipt locations."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from .transactions import (
    _assert_safe_directory,
    _atomic_in_directory,
    _physical_absolute,
    _target_locks,
    _walk_directory,
)

MAX_ROOTS = 32
MAX_INDEX_FILES = 256
MAX_RECORD_BYTES = 16_384
MAX_PROCESS_CHARS = 2_000_000
MAX_PROCESS_ROWS = 65_536
VERIFY_RESERVE_SECONDS = 1
_LIVE_GATEWAY_SCRIPTS = ('/mlx_agent/jit_serve.py', '/mlx_agent/task_serve.py')


def _is_stale_root_error(error, target_path):
    message = str(error)
    if message.startswith('path component does not exist:'):
        return True
    cause = getattr(error, '__cause__', None)
    if isinstance(cause, OSError) and cause.errno == errno.ENOTDIR:
        try:
            physical = _physical_absolute(Path(target_path).expanduser().absolute())
        except ValueError:
            return False
        current = Path('/')
        for part in physical.parts[1:]:
            current = current / part
            try:
                st = os.lstat(current)
            except FileNotFoundError:
                return True
            except OSError:
                return False
            if stat.S_ISLNK(st.st_mode):
                return False
            if not stat.S_ISDIR(st.st_mode):
                return True
    return False


def registry_root():
    return Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local/state') / 'mlx-agent/services'


def _safe_root(value):
    return _assert_safe_directory(Path(value).expanduser().absolute()).resolve()


def _read_registration(location, dir_fd=None):
    descriptor = os.open(location, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    with os.fdopen(descriptor, 'rb') as source:
        metadata = os.fstat(source.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_size > MAX_RECORD_BYTES:
            raise ValueError('Invalid service location record')
        raw = source.read(MAX_RECORD_BYTES + 1)
        if len(raw) > MAX_RECORD_BYTES:
            raise ValueError('Service location record is too large')
        record = json.loads(raw)
    if not isinstance(record, dict) or record.get('schema_version') != 1 or not isinstance(record.get('receipts_dir'), str):
        raise ValueError('Unsupported service location record')
    return record, metadata


def _index_names(directory):
    """Read at most one bounded page, including unrelated directory entries."""
    names = []
    overflow = False
    with os.scandir(directory) as entries:
        for entry in entries:
            if len(names) == MAX_INDEX_FILES:
                overflow = True
                break
            names.append(entry.name)
    return sorted(name for name in names if name.endswith('.json')), overflow


def _prune_stale_registrations(index, keep_name=None):
    """Remove only unchanged owned records whose receipt roots have disappeared."""
    _, directory = _walk_directory(index)
    unlinked = False
    try:
        names, _overflow = _index_names(directory)
        for name in names:
            if name == keep_name:
                continue
            try:
                record, metadata = _read_registration(name, dir_fd=directory)
                try:
                    _safe_root(record['receipts_dir'])
                    continue
                except ValueError as error:
                    if not _is_stale_root_error(error, record['receipts_dir']):
                        continue
                current = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if (not stat.S_ISREG(current.st_mode) or current.st_uid != os.getuid()
                        or (current.st_dev, current.st_ino) != (metadata.st_dev, metadata.st_ino)):
                    continue
                os.unlink(name, dir_fd=directory)
                unlinked = True
            except (OSError, ValueError, TypeError):
                continue
        if unlinked:
            try:
                os.fsync(directory)
            except OSError:
                pass
    finally:
        os.close(directory)


def prune_stale_registrations(registry=None):
    """Bounded cleanup serialized with managed registrations."""
    index = Path(registry) if registry is not None else registry_root()
    if not os.path.lexists(index):
        return
    with _target_locks([index], blocking=True):
        _assert_safe_directory(index)
        _prune_stale_registrations(index)


def register_receipts(receipts_dir, registry=None):
    """Index one explicit location under the shared registry lock."""
    root = _safe_root(receipts_dir)
    index = Path(registry) if registry is not None else registry_root()
    name = hashlib.sha256(str(root).encode()).hexdigest() + '.json'
    with _target_locks([index], create_parents=True, blocking=True):
        _assert_safe_directory(index, create=True)
        _atomic_in_directory(index, name, json.dumps({
            'schema_version': 1, 'receipts_dir': str(root),
        }, sort_keys=True).encode(), 0o600)
        _prune_stale_registrations(index, keep_name=name)


def _read_roots(registry, errors):
    index = Path(registry) if registry is not None else registry_root()
    if not index.exists() and not index.is_symlink():
        return []
    _, directory = _walk_directory(index)
    roots, seen = [], set()
    try:
        names, limit_reached = _index_names(directory)
        for name in names:
            location = index / name
            try:
                try:
                    record, _metadata = _read_registration(name, dir_fd=directory)
                except FileNotFoundError:
                    continue
                try:
                    resolved = str(_safe_root(record['receipts_dir']))
                except ValueError as error:
                    if not _is_stale_root_error(error, record['receipts_dir']):
                        raise
                    continue
                if resolved in seen:
                    continue
                if len(roots) >= MAX_ROOTS:
                    limit_reached = True
                    break
                seen.add(resolved)
                roots.append(resolved)
            except (OSError, ValueError, TypeError) as error:
                errors.append({'source': str(location), 'message': str(error)})
    finally:
        os.close(directory)
    if limit_reached:
        errors.append({'source': str(index), 'message': 'Service location limit reached.'})
    return roots


def registered_roots(registry=None):
    return _read_roots(registry, [])


def _decode_arguments(raw):
    return [value.decode(errors='replace') for value in raw[:-1].split(b'\0')]


def _process_arguments(pid):
    try:
        if sys.platform != 'darwin':
            return [value.decode(errors='replace') for value in Path('/proc/{}/cmdline'.format(pid)).read_bytes().split(b'\0') if value]
        from .process_table import darwin_argument_buffer, darwin_arguments
        return _decode_arguments(darwin_arguments(pid, darwin_argument_buffer()))
    except (AttributeError, OSError, ValueError):
        return None


def _scan_error(errors, message):
    if errors is not None:
        errors.append({'source': 'local processes', 'message': message})


def _darwin_gateways(deadline, errors):
    from .process_table import darwin_argument_buffer, darwin_arguments, darwin_process_uid, darwin_user_pids
    uid = os.getuid()
    buffer = darwin_argument_buffer()
    remaining = MAX_PROCESS_CHARS
    scripts = tuple(script.encode() for script in _LIVE_GATEWAY_SCRIPTS)
    for index, pid in enumerate(darwin_user_pids(uid, MAX_PROCESS_ROWS)):
        if time.monotonic() >= deadline:
            _scan_error(errors, 'Gateway process scan timed out.')
            return
        if index >= MAX_PROCESS_ROWS:
            _scan_error(errors, 'Gateway process scan limit reached.')
            return
        try:
            raw = darwin_arguments(pid, buffer)
        except (OSError, ValueError):
            if darwin_process_uid(pid) != uid:  # Exited, awaiting reaping or no longer ours.
                continue
            raise
        remaining -= len(raw)
        if remaining < 0:
            _scan_error(errors, 'Gateway process scan limit reached.')
            return
        # A PID may have changed hands between enumeration and the argument read.
        if any(script in raw for script in scripts) and darwin_process_uid(pid) == uid:
            yield _decode_arguments(raw)


def _ps_gateways(process_rows, deadline, errors):
    live = process_rows is None
    if live:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _scan_error(errors, 'Gateway process scan timed out.')
            return
        try:
            result = subprocess.run(['ps', '-ww', '-axo', 'pid=,uid=,command='], capture_output=True,
                                    text=True, timeout=remaining, check=True)
            process_rows = result.stdout
        except (OSError, subprocess.SubprocessError, UnicodeError) as error:
            _scan_error(errors, str(error))
            return
    truncated = len(process_rows) > MAX_PROCESS_CHARS
    if truncated:
        # A cut-off command can end in the middle of a config path.
        process_rows = process_rows[:MAX_PROCESS_CHARS].rpartition('\n')[0]
    lines = process_rows.splitlines()
    if truncated or len(lines) > MAX_PROCESS_ROWS:
        _scan_error(errors, 'Gateway process scan limit reached.')
    uid = str(os.getuid())
    for row in lines[:MAX_PROCESS_ROWS]:
        fields = row.strip().split(None, 2)
        if len(fields) != 3 or fields[1] != uid:
            continue
        if not any(script in fields[2] for script in _LIVE_GATEWAY_SCRIPTS):
            continue
        if live and time.monotonic() >= deadline:
            _scan_error(errors, 'Gateway process scan timed out.')
            return
        try:
            yield _process_arguments(int(fields[0])) if live else shlex.split(fields[2])
        except ValueError:
            continue


def _gateway_arguments(process_rows, errors):
    deadline = time.monotonic() + 2
    if process_rows is None and sys.platform == 'darwin':
        try:
            yield from _darwin_gateways(deadline, errors)
            return
        except (AttributeError, OSError, ValueError):
            # Keep earlier matches if the fallback also fails. The caller deduplicates roots.
            pass
    yield from _ps_gateways(process_rows, deadline, errors)


def live_receipt_roots(process_rows=None, errors=None):
    """Locate legacy gateways using the current user's live arguments, never a walk."""
    roots = []
    for args in _gateway_arguments(process_rows, errors):
        if not args:
            _scan_error(errors, 'A gateway argument list could not be read.')
            continue
        try:
            if not any(value.endswith(_LIVE_GATEWAY_SCRIPTS) for value in args[:4]) or '--config' not in args:
                continue
            config = Path(args[args.index('--config') + 1])
            if not config.is_absolute() or config.parent.name != 'serve' or config.parent.parent.name != '.mlx-agent-receipts':
                continue
            if not config.name.endswith('.jit-config.json'):
                continue
            root = str(config.parent.parent.parent)
            if root in roots:
                continue
            if len(roots) >= MAX_ROOTS:
                _scan_error(errors, 'Gateway location limit reached.')
                break
            roots.append(root)
        except (ValueError, IndexError):
            continue
    return roots


def _routing_batch(groups, deadline, errors):
    """Share one process lookup across roots, isolating a failed lookup by source."""
    from .serve import verify_routing_receipts
    if len(groups) > 1:
        try:
            return verify_routing_receipts([row for _, rows in groups for row in rows], deadline)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            pass
    routes = []
    for source, rows in groups:
        try:
            routes.extend(verify_routing_receipts(rows, deadline))
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            errors.append({'source': source, 'message': str(error)})
    return routes


def _services(root, entries):
    for entry in entries:
        receipt = Path(entry['receipt'])
        if receipt.parent.resolve() != Path(root) / '.mlx-agent-receipts/serve':
            raise ValueError('Receipt is outside its service location')
        yield dict(entry, receipts_dir=root)


def _status_batch(groups, deadline, errors, *, ownership_only=False):
    """Share process observations while keeping status and ownership checks local to each root."""
    from .model_serving import attach_receipt_endpoints
    from .serve import status_entries, status_identities
    observed = status_identities((row for _, rows in groups for row in rows), deadline)
    services = []
    for root, rows in groups:
        try:
            entries = status_entries(rows, observed, deadline, errors, ownership_only=ownership_only)
            services.extend(_services(root, entries))
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append({'source': root, 'message': str(error)})
    attach_receipt_endpoints(services, deadline, errors)
    return services


def discover_ownership():
    """Include eager and stopped receipts and verify owners without contacting gateways."""
    return discover_services(ownership_only=True)


def discover_services(receipts_dirs=(), registry=None, process_roots=None, inspect=None, *,
                      routing_only=False, ownership_only=False):
    """Read authoritative receipts without adopting or changing any service."""
    from .serve import MAX_RECEIPTS, routing_candidates, status_candidates
    if ownership_only and (routing_only or inspect is not None):
        raise ValueError('Ownership checks require the full set of service receipts.')
    errors = []
    deadline = time.monotonic() + 8
    try:
        indexed = _read_roots(registry, errors)
    except (OSError, ValueError) as error:
        indexed = []
        errors.append({'source': str(registry or registry_root()), 'message': str(error)})
    roots = list(dict.fromkeys([str(value) for value in receipts_dirs] + indexed +
                              (live_receipt_roots(errors=errors) if process_roots is None else list(process_roots))))
    scan_deadline = deadline
    verify_batch = _routing_batch if routing_only else partial(_status_batch, ownership_only=ownership_only)
    if routing_only or inspect is None:
        # Leave time for ps to verify receipts collected before a slow directory.
        remaining = max(0, deadline - time.monotonic())
        scan_deadline -= min(VERIFY_RESERVE_SECONDS, remaining / 2)
    if len(roots) > MAX_ROOTS:
        errors.append({'source': 'discovery', 'message': 'Service location limit reached; narrow registered locations.'})
    services = []
    pending = []
    seen = set()
    for value in roots[:MAX_ROOTS]:
        try:
            if time.monotonic() >= scan_deadline:
                raise TimeoutError('Service routing discovery timed out.' if routing_only
                                   else 'Service discovery deadline reached')
            root = str(_safe_root(value))
            if root in seen:
                continue
            seen.add(root)
            if time.monotonic() >= scan_deadline:
                raise TimeoutError('Service discovery deadline reached')
            if inspect is None or routing_only:
                receipts = Path(root) / '.mlx-agent-receipts/serve'
                if receipts.exists() or receipts.is_symlink():
                    _assert_safe_directory(receipts)
            if inspect is not None and not routing_only:
                from .model_serving import attach_receipt_endpoints
                entries = list(_services(root, inspect(root)))
                for index in range(0, len(entries), MAX_RECEIPTS):
                    attach_receipt_endpoints(entries[index:index + MAX_RECEIPTS], deadline, errors)
                services.extend(entries)
                continue
            candidates = (routing_candidates(root, scan_deadline) if routing_only
                          else list(status_candidates(root, scan_deadline, errors)))
            if not candidates:
                continue
            if sum(len(rows) for _, rows in pending) + len(candidates) > MAX_RECEIPTS:
                services.extend(verify_batch(pending, deadline, errors))
                pending.clear()
            pending.append((str(value) if routing_only else root, candidates))
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append({'source': str(value), 'message': str(error)})
    if pending:
        services.extend(verify_batch(pending, deadline, errors))
    return {'schema_version': 1, 'services': services, 'errors': errors,
            'capabilities': {'scoped_doctor': True, 'scoped_watch': True, 'model_update_preparation': True, 'model_storage_admission': True, 'expected_pid_stop': True}}
