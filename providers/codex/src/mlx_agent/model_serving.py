"""Host-wide model serving identity and duplicate policy."""
import json
import os
import stat
import subprocess
import time
import re
from pathlib import Path
from typing import NamedTuple

from .service_registry import registry_root
from .transactions import _atomic_in_directory, _assert_safe_directory


def state_root():
    return registry_root().parent / 'model-serving'


def resolve_model(selector, hf_cache=None):
    """Resolve a local model directory or an already-cached repository."""
    from .convert import cached_snapshot
    if not isinstance(selector, str) or not selector or '*' in selector:
        raise ValueError('An exact model path or cached repository is required.')
    path = Path(selector).expanduser()
    if not path.exists():
        path = cached_snapshot(selector, hf_cache)
    if path is None:
        raise ValueError('The local model identity is unavailable.')
    path = path.resolve(strict=True)
    if path.is_file() and path.suffix.lower() == '.gguf':
        from .gguf import read_gguf_header
        read_gguf_header(path)
        return str(path)
    if not path.is_dir():
        raise ValueError('The local model identity is unavailable.')
    from .strata_runtime import MODEL_MARKER, read_model
    if (path / MODEL_MARKER).exists():
        return str(Path(read_model(path)['gguf']).resolve(strict=True))
    if not (path / 'config.json').exists():
        ggufs = sorted(item for item in path.glob('*.gguf') if 'mmproj' not in item.name.lower())
        if ggufs:
            from .splash_runtime import read_target
            read_target(path)
            return str(ggufs[0].resolve(strict=True))
    return str(path)



def read_policy(root=None):
    root = Path(root) if root is not None else state_root()
    path = root / 'policy.json'
    if not os.path.lexists(path):
        return {'schema_version': 1, 'duplicate_model_allowlist': []}
    _state_dir(root)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 65536:
            raise ValueError('Invalid model serving policy file.')
        value = json.loads(stream.read(65537))
    if isinstance(value, dict):
        value.setdefault('duplicate_model_allowlist', [])
    if (not isinstance(value, dict) or set(value) - {'schema_version', 'duplicate_model_allowlist'}
            or type(value.get('schema_version')) is not int or value['schema_version'] != 1
            or not isinstance(value.get('duplicate_model_allowlist', []), list)
            or len(value['duplicate_model_allowlist']) > 256
            or any(not isinstance(item, str) or not Path(item).is_absolute() or '*' in item for item in value['duplicate_model_allowlist'])
            or len(set(value['duplicate_model_allowlist'])) != len(value['duplicate_model_allowlist'])):
        raise ValueError('Invalid model serving policy.')
    value.setdefault('duplicate_model_allowlist', [])
    return value


def write_policy(selectors, root=None):
    if not isinstance(selectors, list) or len(selectors) > 256:
        raise ValueError('Policy permits at most 256 exact model selectors.')
    models = sorted(set(resolve_model(item) for item in selectors))
    value = {'schema_version': 1, 'duplicate_model_allowlist': models}
    root = Path(root) if root is not None else state_root()
    encoded = (json.dumps(value, sort_keys=True) + '\n').encode()
    if len(encoded) > 65536:
        raise ValueError('Model serving policy exceeds 64 KiB.')
    _state_dir(root)
    _atomic_in_directory(root, 'policy.json', encoded, 0o600)
    return value


class ModelServingError(RuntimeError):
    def __init__(self, code, message, remediation, data=None):
        super().__init__(message)
        self.code = code
        self.remediation = remediation
        self.data = data or {}


def _state_dir(root):
    _assert_safe_directory(root, create=True)
    info = root.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Model serving state must be a private owned directory.')


def _unknown():
    return ModelServingError('model_serving_state_unknown', 'Model ownership cannot be established.',
                             'Inspect the model service and its owned processes before retrying.')


def _lock(root, key):
    import contextlib
    import fcntl

    @contextlib.contextmanager
    def locked():
        _state_dir(root)
        fd = os.open(root / (key + '.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_nlink != 1:
                raise ValueError('Invalid model ownership lock.')
            deadline = time.monotonic() + 5
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise _unknown()
                    time.sleep(0.01)
            yield
        finally:
            os.close(fd)
    return locked()


def _read_claims(root, key):
    path = root / (key + '.json')
    if not os.path.lexists(path):
        return []
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 262144:
            raise ValueError('Invalid model ownership record.')
        rows = json.loads(stream.read(262145))
    if not isinstance(rows, list) or len(rows) > 256:
        raise ValueError('Invalid model ownership record.')
    for row in rows:
        if (not isinstance(row, dict) or set(row) - {'generation', 'pid', 'birth', 'state', 'kind',
                'service', 'pgid', 'jit', 'ready', 'state_path', 'receipt_path', 'command_sha256',
                'workflow_refs', 'retiring'}
                or not isinstance(row.get('generation'), str) or not re.fullmatch('[0-9a-f]{64}', row['generation'])
                or type(row.get('pid')) is not int or row['pid'] <= 0
                or not isinstance(row.get('birth'), str) or not row['birth'] or len(row['birth']) > 256
                or row.get('state') not in ('reserved', 'launching', 'active')
                or row.get('kind') not in ('service', 'execution')
                or ('pgid' in row and (type(row['pgid']) is not int or row['pgid'] <= 0))
                or ('jit' in row and type(row['jit']) is not bool)
                or ('ready' in row and type(row['ready']) is not bool)
                or ('state_path' in row and row['state_path'] is not None and
                    (not isinstance(row['state_path'], str) or not Path(row['state_path']).is_absolute()))):
            raise ValueError('Invalid model ownership record.')
        if row['kind'] == 'service':
            _service_info(row, verify=False)
            refs = row.get('workflow_refs', [])
            if (not isinstance(refs, list) or len(refs) > 256
                    or any(not isinstance(ref, str) or not re.fullmatch(r'[0-9a-f-]{36}:[a-z][a-z0-9_-]{0,63}', ref)
                           for ref in refs) or len(set(refs)) != len(refs)
                    or type(row.get('retiring', False)) is not bool):
                raise ValueError('Invalid workflow references.')
        elif row.get('service') is not None:
            raise ValueError('Invalid model ownership record.')
    return rows


def _write_claims(root, key, rows):
    encoded = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    if len(encoded) > 262144 or len(rows) > 256:
        raise ValueError('Too many model ownership records.')
    _atomic_in_directory(root, key + '.json', encoded, 0o600)


def _live(row):
    from .compute import process_alive, process_birth_identity, group_members
    pid, birth, state = row['pid'], row['birth'], row['state']
    if type(pid) is not int or not isinstance(birth, str) or not birth or state not in ('reserved', 'launching', 'active'):
        raise ValueError('Invalid model ownership record.')
    actual = process_birth_identity(pid)
    if actual == birth:
        return True
    if actual is None and process_alive(pid):
        raise _unknown()
    if state == 'reserved':
        return False
    if state == 'launching':
        raise _unknown()
    if row.get('jit'):
        _check_stale_worker(row)
    pgid = row.get('pgid')
    if type(pgid) is not int or pgid <= 0:
        raise _unknown()
    if group_members(pgid):
        raise _unknown()
    return False


def _check_stale_worker(row):
    from .compute import process_alive, process_birth_identity, group_members
    path = row.get('state_path')
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise _unknown()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 65536:
            raise _unknown()
        state = json.loads(stream.read(65537))
    if (not isinstance(state, dict) or state.get('gateway_pid') != row['pid']
            or state.get('worker_launch_pending') is not False):
        raise _unknown()
    worker = state.get('worker_pid')
    if worker is None:
        return
    birth = state.get('worker_started_at')
    if type(worker) is not int or worker <= 0 or not isinstance(birth, str) or not birth:
        raise _unknown()
    actual = process_birth_identity(worker)
    if actual == birth or actual is None and process_alive(worker):
        raise _unknown()
    if group_members(worker):
        raise _unknown()


class Claim:
    def __init__(self, root, key, generation):
        self.root, self.key, self.generation = root, key, generation

    def update(self, **changes):
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            matches[0].update(changes)
            _write_claims(self.root, self.key, rows)

    def workflow_reference(self, reference, action, absent_owner=None):
        """Attach, detach, or reserve retirement of one exact live generation."""
        if not isinstance(reference, str) or not re.fullmatch(r'[0-9a-f-]{36}:[a-z][a-z0-9_-]{0,63}', reference):
            raise ValueError('Invalid workflow reference.')
        if action not in ('attach', 'detach', 'retire', 'cancel_retire', 'validate', 'confirm_absent'):
            raise ValueError('Invalid workflow reference action.')
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation and row.get('kind') == 'service']
            if not matches and action in ('detach', 'confirm_absent') and absent_owner is not None:
                from .compute import process_alive, process_birth_identity, group_members
                pid, birth = absent_owner
                if (type(pid) is int and pid > 0 and isinstance(birth, str) and birth
                        and not process_alive(pid) and process_birth_identity(pid) is None and not group_members(pid)):
                    return True
            if len(matches) != 1:
                raise _unknown()
            if action == 'confirm_absent':
                raise _unknown()
            row = matches[0]
            refs = row.setdefault('workflow_refs', [])
            if action == 'attach':
                if row.get('retiring') or not row.get('ready') or not _live(row):
                    raise _unknown()
                _verify_ready_service(row)
                if reference not in refs:
                    if len(refs) >= 256:
                        raise ValueError('Too many workflow references.')
                    refs.append(reference)
            elif action == 'validate':
                if reference not in refs or row.get('retiring') or not row.get('ready') or not _live(row):
                    raise _unknown()
                _verify_ready_service(row)
                return _service_info(row, verify=False)
            elif action == 'detach':
                if reference in refs:
                    refs.remove(reference)
            elif action == 'retire':
                if reference not in refs or any(value != reference for value in refs):
                    return False
                row['retiring'] = True
            else:
                if reference not in refs:
                    raise _unknown()
                row['retiring'] = False
            _write_claims(self.root, self.key, rows)
            return True

    def cancel_reserved(self):
        from .compute import process_birth_identity
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            row = matches[0]
            if row['state'] != 'reserved':
                return False
            if row['pid'] != os.getpid() or row['birth'] != process_birth_identity(os.getpid()):
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])
            return True

    def cancel_unstarted_gateway(self):
        from .compute import process_birth_identity
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            row = matches[0]
            if (row['state'] != 'active' or not row.get('jit') or row.get('ready')
                    or row['pid'] != os.getpid() or row['birth'] != process_birth_identity(os.getpid())):
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])

    def cancel_failed_exec(self):
        from .compute import process_birth_identity
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            row = matches[0]
            if (row['state'] != 'active' or row.get('kind') != 'service' or row.get('jit')
                    or row.get('ready') or row['pid'] != os.getpid()
                    or row['birth'] != process_birth_identity(os.getpid())):
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])

    def complete_execution(self, pgid, birth):
        from .compute import group_members, process_birth_identity
        if type(pgid) is not int or pgid <= 0 or group_members(pgid):
            raise _unknown()
        if birth and process_birth_identity(pgid) == birth:
            raise _unknown()
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            row = matches[0]
            if row.get('kind') != 'execution':
                raise _unknown()
            if row['state'] == 'launching':
                if row['pid'] != os.getpid() or row['birth'] != process_birth_identity(os.getpid()):
                    raise _unknown()
            elif row['state'] != 'active' or row['pid'] != pgid or row['birth'] != birth or row.get('pgid') != pgid:
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])

    def cancel_failed_spawn(self):
        from .compute import process_birth_identity
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            row = matches[0]
            if row['state'] != 'launching' or row['pid'] != os.getpid() or row['birth'] != process_birth_identity(os.getpid()):
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])

    def cancel_stopped_launch(self, pid):
        """Release only this failed service generation after its child has been reaped."""
        from .compute import group_members, process_birth_identity, process_alive
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row['generation'] == self.generation]
            if not matches:
                return  # A gateway may release its own claim during shutdown.
            if len(matches) != 1 or matches[0]['kind'] != 'service' or type(pid) is not int or pid <= 0:
                raise _unknown()
            row = matches[0]
            if row['state'] == 'launching':
                if (row['pid'] != os.getpid() or row['birth'] != process_birth_identity(os.getpid())
                        or process_alive(pid) or group_members(pid)):
                    raise _unknown()
            elif (row['state'] != 'active' or row['pid'] != pid or row.get('pgid') != pid or _live(row)):
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])

    def release(self):
        from .compute import process_birth_identity
        with _lock(self.root, self.key):
            rows = _read_claims(self.root, self.key)
            matches = [row for row in rows if row.get('generation') == self.generation]
            if len(matches) != 1:
                raise _unknown()
            row = matches[0]
            owned_here = row['pid'] == os.getpid() and row['birth'] == process_birth_identity(os.getpid())
            if row['state'] == 'reserved' and owned_here:
                pass
            elif row['state'] == 'active' and owned_here and row.get('jit'):
                _check_stale_worker(row)
            elif row['state'] == 'active' and not _live(row):
                pass
            else:
                raise _unknown()
            _write_claims(self.root, self.key, [item for item in rows if item is not row])


def _receipt_is_missing(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def _service_receipt(item):
    """Read an explicit receipt, recovering only missing JIT receipts from verified live state."""
    from .serve import _read_receipt, _recovered_jit_receipt, receipts_root
    path = Path(item['receipt'])
    receipt = _read_receipt(path)
    if receipt is not None:
        return receipt
    if not _receipt_is_missing(path):
        return None
    port = item.get('port')
    receipts_dir = item.get('receipts_dir')
    if type(port) is not int or not 1 <= port <= 65535 or not isinstance(receipts_dir, str) or not receipts_dir:
        return None
    root = receipts_root(receipts_dir)
    if path.parent.resolve() != root.resolve() or path.name != f'{port}.json':
        return None
    return _recovered_jit_receipt(root, str(port))


def _legacy_owners(services):
    """Resolve receipts once. A stopped JIT gateway only blocks its own model."""
    from .serve import _jit_config, receipts_root
    owners = {}
    for item in services:
        receipt = _service_receipt(item)
        if receipt is None:
            raise _unknown()
        if (receipt.get('pid') != item.get('pid') or receipt.get('port') != item.get('port')
                or receipt.get('runtime') != item.get('runtime')
                or receipt.get('api_key_sha256') != item.get('api_key_sha256')):
            raise _unknown()
        root = receipts_root(item['receipts_dir'])
        if not item.get('alive') and not receipt.get('jit'):
            from .compute import process_alive, process_birth_identity, group_members
            try:
                pid = receipt['pid']
                if type(pid) is not int or pid <= 0 or process_alive(pid) or process_birth_identity(pid) is not None or group_members(pid):
                    raise _unknown()
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
                raise _unknown() from None
            continue
        try:
            if receipt.get('jit'):
                config = _jit_config(receipt, root)
                digest = config.get('api_key_sha256', config.get('access_key_sha256'))
                if item.get('alive') and (digest != receipt.get('api_key_sha256')
                                          or (config.get('access_key_file') is not None and not digest)):
                    raise _unknown()
                selector = config['local_path']
            else:
                selector = (receipt.get('model_artifact') or receipt.get('splash_model_dir')
                            or receipt.get('path') or receipt.get('repo'))
            model = resolve_model(selector)
            if item.get('alive') and receipt.get('jit') and receipt.get('model_artifact') not in (None, model):
                raise _unknown()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError):
            raise _unknown() from None
        owners.setdefault(model, []).append((item, receipt.get('process_started_at')))
    return owners


def _legacy_endpoints(candidates):
    matches = []
    for item, started in candidates:
        if not item.get('alive'):
            # Matching legacy JIT state has no pre-spawn marker.
            raise _unknown()
        if not item.get('argv_match') or not started or item.get('process_started_at') != started:
            raise _unknown()
        from .endpoint_contract import descriptor
        matches.append(descriptor(item['port'], item['runtime'], item['service_id'], 'unknown',
                                  bool(item.get('api_key_sha256'))))
    return sorted(matches, key=lambda item: item['service_id'])[:256]


def _legacy_matches(model, services):
    return _legacy_endpoints(_legacy_owners(services).get(model, ()))


def _verify_ready_service(row, *, identity=None, expected_receipt=None):
    import hashlib
    from .compute import process_birth_identity, process_identity
    from .serve import _read_receipt, _recovered_jit_receipt, _pid_command, _argv_matches
    birth = process_birth_identity(row['pid']) if identity is None else identity[0]
    if birth != row['birth']:
        raise _unknown()
    path = row.get('receipt_path')
    if path:
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise _unknown()
        path = Path(path)
        port = row['service']['port']
        receipt = _read_receipt(path)
        command = _pid_command(row['pid']) if identity is None else identity[1]
        if (receipt is None and expected_receipt and expected_receipt.get('receipt_missing') is True
                and row.get('jit') is True and path.name == f'{port}.json' and _receipt_is_missing(path)):
            receipt = _recovered_jit_receipt(
                path.parent, str(port),
                pid_alive=lambda pid: pid == row['pid'],
                pid_command=lambda _: command,
                pid_start=lambda _: birth,
            )
            if not _receipt_is_missing(path):
                raise _unknown()
        if (not receipt or (expected_receipt is not None and receipt != expected_receipt)
                or receipt.get('pid') != row['pid'] or receipt.get('port') != port
                or receipt.get('runtime') != row['service']['runtime']
                or bool(receipt.get('api_key_sha256')) != row['service']['auth_required']
                or receipt.get('process_started_at') != row['birth']
                or not _argv_matches(receipt, command)):
            raise _unknown()
    else:
        command = process_identity(row['pid'])
        expected = row.get('command_sha256')
        if not command or not isinstance(expected, str) or hashlib.sha256(command.encode()).hexdigest() != expected:
            raise _unknown()

def _service_info(row, verify=True):
    import hashlib
    service = row.get('service')
    if not isinstance(service, dict) or type(service.get('port')) is not int or not 1 <= service['port'] <= 65535:
        raise _unknown()
    if service.get('runtime') not in ('tasks', 'mlx_lm', 'mlx-vlm', 'strata', 'splash') or type(service.get('auth_required')) is not bool:
        raise _unknown()
    if verify and row.get('ready'):
        _verify_ready_service(row)
    from .endpoint_contract import descriptor
    return descriptor(service['port'], service['runtime'], hashlib.sha256(row['generation'].encode()).hexdigest(),
                      'unknown' if row.get('retiring') else 'ready' if row.get('ready') else 'starting',
                      service['auth_required'])


class _ReceiptClaim(NamedTuple):
    key: str
    row: dict
    receipt: dict


def _matching_claim(key, receipt, path):
    root = state_root()
    if os.path.lexists(root):
        _assert_safe_directory(root)
        info = root.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise _unknown()
    rows = _read_claims(root, key)
    matches = [row for row in rows if row.get('kind') == 'service'
               and row.get('pid') == receipt['pid'] and row.get('birth') == receipt['process_started_at']]
    if not matches:
        return None
    if len(matches) > 1 or not matches[0].get('ready') or matches[0].get('receipt_path') != path:
        raise _unknown()
    return matches[0]


def _receipt_source(item):
    """Return a legacy descriptor or a matching claim that still needs live verification."""
    import hashlib
    from .serve import _jit_config, receipts_root
    receipt = _service_receipt(item)
    if (not receipt or not item.get('alive') or not item.get('argv_match')
            or not receipt.get('process_started_at')
            or item.get('pid') != receipt.get('pid') or item.get('port') != receipt.get('port')
            or item.get('runtime') != receipt.get('runtime')
            or ('api_key_sha256' in item and item['api_key_sha256'] != receipt.get('api_key_sha256'))
            or receipt['process_started_at'] != item.get('process_started_at')):
        return None, None
    selector = receipt.get('model_artifact') or (
        _jit_config(receipt, receipts_root(item['receipts_dir']))['local_path'] if receipt.get('jit')
        else receipt.get('splash_model_dir') or receipt.get('path') or receipt.get('repo'))
    model = resolve_model(selector)
    key = hashlib.sha256(model.encode()).hexdigest()
    row = _matching_claim(key, receipt, item['receipt'])
    if row:
        return None, _ReceiptClaim(key, row, receipt)
    identity = json.dumps([str(Path(item['receipt']).resolve()), receipt['pid'], receipt['process_started_at']], separators=(',', ':'))
    from .endpoint_contract import descriptor
    return descriptor(receipt['port'], receipt['runtime'], hashlib.sha256(identity.encode()).hexdigest(),
                      'unknown', bool(item.get('api_key_sha256'))), None


def resolve_receipt_endpoint(item):
    """Describe a verified claim or legacy process generation without changing it."""
    endpoint, claim = _receipt_source(item)
    if claim:
        _verify_ready_service(claim.row, expected_receipt=claim.receipt)
        return _service_info(claim.row, verify=False)
    return endpoint


def attach_receipt_endpoints(items, deadline, errors):
    """Recheck ready owners in one fresh snapshot after reading the claims for this batch."""
    from .serve import process_identities, retry_identity
    from .service_registry import VERIFY_RESERVE_SECONDS

    def expired(item, cutoff=deadline):
        if time.monotonic() < cutoff:
            return False
        error = {'source': item['receipts_dir'], 'message': 'Service ownership verification deadline reached'}
        if error not in errors:
            errors.append(error)
        return True

    def attach(item, endpoint):
        if endpoint and not expired(item):
            item['service_id'] = endpoint['service_id']
            item['endpoint'] = endpoint

    failures = (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError)
    pending = []
    # Verify collected claims before starting more receipt reads near the deadline.
    remaining = max(0, deadline - time.monotonic())
    claim_cutoff = deadline - min(VERIFY_RESERVE_SECONDS, remaining / 2)
    for item in items:
        item['service_id'] = None
        item.pop('endpoint', None)
        if expired(item, claim_cutoff if pending else deadline):
            continue
        try:
            endpoint, claim = _receipt_source(item)
            if claim:
                pending.append((item, claim))
            else:
                attach(item, endpoint)
        except failures:
            continue

    if not pending:
        return
    observed = process_identities({claim.row['pid'] for _, claim in pending}, deadline)
    for item, claim in pending:
        if expired(item):
            continue
        try:
            pid = claim.row['pid']
            if pid not in observed:
                observed[pid] = retry_identity(pid, deadline)
            if expired(item):
                continue
            # A service could have retired or changed generation while ps was running.
            current = _matching_claim(claim.key, claim.receipt, item['receipt'])
            if current == claim.row:
                _verify_ready_service(current, identity=observed[pid], expected_receipt=claim.receipt)
                attach(item, _service_info(current, verify=False))
        except failures:
            continue


class _OwnedClaim:
    def update(self, **changes):
        pass

    def cancel_reserved(self):
        pass

    def release(self):
        pass

    def cancel_failed_spawn(self):
        pass

    def complete_execution(self, pgid, birth):
        pass


def _owned_ancestor(row):
    from .compute import process_birth_identity
    from .process_table import rows
    target = row.get('pid')
    if row.get('kind') != 'service' or row.get('state') != 'active':
        return False
    pid = os.getpid()
    for _ in range(64):
        if pid == target:
            return process_birth_identity(pid) == row.get('birth')
        item = rows([pid]).get(pid)
        if not item or item[0] <= 1 or item[0] == pid:
            return False
        pid = item[0]
    raise _unknown()

def acquire(selector, *, kind='execution', service=None, root=None, discover=None, owner_claim=None):
    import hashlib
    import secrets
    from .compute import process_birth_identity
    from .service_registry import discover_ownership
    try:
        model = resolve_model(selector)
        root = Path(root) if root is not None else state_root()
        key = hashlib.sha256(model.encode()).hexdigest()
        birth = process_birth_identity(os.getpid())
        if not birth:
            raise _unknown()
        with _lock(root, key):
            policy = read_policy(root)
            rows = [row for row in _read_claims(root, key) if _live(row)]
            if (kind == 'execution' and isinstance(owner_claim, Claim) and owner_claim.root == root
                    and owner_claim.key == key and any(row.get('generation') == owner_claim.generation
                    and _owned_ancestor(row) for row in rows)):
                return _OwnedClaim()
            if rows and model not in policy['duplicate_model_allowlist']:
                if any(row.get('kind') == 'service' for row in rows):
                    services = [_service_info(row) for row in rows if row.get('kind') == 'service']
                    raise ModelServingError('model_already_served', 'This model already has a service.',
                                            'Check its state and use the compatible endpoint with your authorized key.',
                                            {'existing_services': sorted(services, key=lambda value: value['service_id'])})
                raise ModelServingError('model_load_in_progress', 'This model is already in use.',
                                        'Wait for the existing model operation to finish.')
            found = (discover or discover_ownership)()
            if discover is None and any(error.get('source') == str(registry_root())
                    and error.get('message') == 'Service location limit reached.' for error in found.get('errors', [])):
                from .service_registry import prune_stale_registrations
                prune_stale_registrations()
                found = discover_ownership()
            if found.get('errors'):
                raise _unknown()
            legacy = _legacy_matches(model, found.get('services', []))
            if legacy and model not in policy['duplicate_model_allowlist']:
                raise ModelServingError('model_already_served', 'This model already has a service.',
                                        'Use the existing compatible endpoint with its authorized key.',
                                        {'existing_services': legacy})
            generation = secrets.token_hex(32)
            rows.append({'generation': generation, 'pid': os.getpid(), 'birth': birth,
                         'state': 'reserved', 'kind': kind, 'service': service})
            _write_claims(root, key, rows)
        return Claim(root, key, generation)
    except ModelServingError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
        raise _unknown() from None


def adopt_gateway(config):
    """Bind a private parent reservation, or claim a foreground gateway."""
    from .compute import process_birth_identity
    model = resolve_model(config['local_path'])
    token = config.get('model_serving_claim')
    if token is None:
        service = {'port': config['port'], 'runtime': config['runtime'],
                   'auth_required': bool(config.get('api_key_sha256') or config.get('access_key_file'))}
        claim = acquire(model, kind='service', service=service)
        birth = process_birth_identity(os.getpid())
        if not birth:
            raise _unknown()
        claim.update(state='active', pid=os.getpid(), birth=birth, pgid=os.getpgrp(), jit=True, ready=False,
                     state_path=config.get('state_path'))
        return claim
    import hashlib
    import re
    if not isinstance(token, dict) or set(token) != {'key', 'generation'} or not all(
            isinstance(token[x], str) and re.fullmatch('[0-9a-f]{64}', token[x]) for x in token):
        raise _unknown()
    if token['key'] != hashlib.sha256(model.encode()).hexdigest():
        raise _unknown()
    claim = Claim(state_root(), token['key'], token['generation'])
    with _lock(claim.root, claim.key):
        rows = _read_claims(claim.root, claim.key)
        matches = [row for row in rows if row.get('generation') == claim.generation]
        if len(matches) != 1:
            raise _unknown()
        row = matches[0]
        parent = os.getppid()
        own = os.getpid()
        if not ((row.get('state') == 'launching' and row.get('pid') == parent
                 and row.get('birth') == process_birth_identity(parent))
                or (row.get('state') == 'active' and row.get('pid') == own
                    and row.get('birth') == process_birth_identity(own))):
            raise _unknown()
        birth = process_birth_identity(own)
        if not birth:
            raise _unknown()
        row.update(state='active', pid=own, birth=birth, pgid=os.getpgrp(), jit=True)
        _write_claims(claim.root, claim.key, rows)
    return claim


def release_stopped_service(receipt):
    """Release only the exact receipt owner after its processes have exited."""
    import hashlib
    from .compute import group_members
    artifact = receipt.get('model_artifact')
    if artifact is None:
        return
    if (not isinstance(artifact, str) or not artifact.startswith('/') or '\x00' in artifact
            or os.path.normpath(artifact) != artifact):
        raise _unknown()
    key = hashlib.sha256(artifact.encode()).hexdigest()
    root = state_root()
    with _lock(root, key):
        rows = _read_claims(root, key)
        matching = [row for row in rows if row.get('kind') == 'service' and row.get('pid') == receipt.get('pid')
                    and row.get('birth') == receipt.get('process_started_at')]
        if not matching:
            return
        if len(matching) != 1:
            raise _unknown()
        row = matching[0]
        if _live(row) or group_members(row['pgid']):
            raise _unknown()
        _write_claims(root, key, [item for item in rows if item is not row])


def public_error_data(data):
    """Validate and copy only bounded endpoint details safe for result envelopes."""
    if not isinstance(data, dict) or set(data) != {'existing_services'} or not isinstance(data['existing_services'], list) or len(data['existing_services']) > 256:
        raise ValueError('Invalid service error details.')
    services = []
    for row in data['existing_services']:
        if not isinstance(row, dict) or set(row) != {'origin', 'api_base', 'service_id', 'runtime', 'state', 'auth_required'}:
            raise ValueError('Invalid service error details.')
        match = re.fullmatch(r'http://127\.0\.0\.1:([0-9]{1,5})', row.get('origin', ''))
        if (not match or not 1 <= int(match.group(1)) <= 65535 or row.get('api_base') != row['origin'] + '/v1'
                or not isinstance(row.get('service_id'), str) or not re.fullmatch('[0-9a-f]{64}', row['service_id'])
                or row.get('runtime') not in ('tasks', 'mlx_lm', 'mlx-vlm', 'strata', 'splash')
                or row.get('state') not in ('ready', 'starting', 'unknown') or type(row.get('auth_required')) is not bool):
            raise ValueError('Invalid service error details.')
        services.append(dict(row))
    return {'existing_services': services}


def mark_foreground_ready(claim):
    import hashlib
    from .compute import process_identity
    command = process_identity(os.getpid())
    if not command:
        raise _unknown()
    claim.update(ready=True, command_sha256=hashlib.sha256(command.encode()).hexdigest())


def verify_private_worker(selector, descriptor):
    """Require an inherited Unix listener and its live owning gateway ancestor."""
    import hashlib
    import socket
    try:
        if type(descriptor) is not int or descriptor < 3 or not os.get_inheritable(descriptor):
            raise _unknown()
        with socket.socket(fileno=os.dup(descriptor)) as listener:
            if listener.family != socket.AF_UNIX or listener.type != socket.SOCK_STREAM:
                raise _unknown()
            name = listener.getsockname()
            if not isinstance(name, str) or not name:
                raise _unknown()
            info = os.lstat(name)
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise _unknown()
            try:
                if listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) != 1:
                    raise _unknown()
            except OSError as error:
                import errno
                if error.errno != errno.ENOPROTOOPT:
                    raise
        model = resolve_model(selector)
        root = state_root()
        key = hashlib.sha256(model.encode()).hexdigest()
        with _lock(root, key):
            rows = _read_claims(root, key)
            if not any(row.get('jit') and row.get('pid') != os.getpid() and _live(row)
                       and _owned_ancestor(row) for row in rows):
                raise _unknown()
    except ModelServingError:
        raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError):
        raise _unknown() from None

def live_claims(root, key, *, retiring_only=False):
    """Read live claims under the model lock, optionally probing only retiring services."""
    claim_root = Path(root) if root is not None else state_root()
    if not os.path.lexists(claim_root):
        return []
    _state_dir(claim_root)
    with _lock(claim_root, key):
        rows = _read_claims(claim_root, key)
        if retiring_only:
            rows = [row for row in rows if row['kind'] == 'service' and row.get('retiring')]
        return [row for row in rows if _live(row)]


def _private_json_file(path):
    from .transactions import _walk_directory
    _, directory = _walk_directory(path.parent)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                    or info.st_nlink != 1 or info.st_size > 1024 * 1024):
                raise ValueError('Unsafe service sidecar.')
            value = json.loads(stream.read(1024 * 1024 + 1))
            if not isinstance(value, dict):
                raise ValueError('Invalid service sidecar.')
            return value
    finally:
        os.close(directory)


def _normalize_argv_for_match(argv, *, ignore_model=True):
    if not isinstance(argv, list) or any(not isinstance(item, str) for item in argv):
        return None
    normalized = list(argv)
    index = 0
    while index < len(normalized):
        token = normalized[index]
        if token == '--port' and index + 1 < len(normalized):
            normalized[index + 1] = '{port}'
            index += 2
            continue
        if ignore_model and token == '--model' and index + 1 < len(normalized):
            normalized[index + 1] = '{model}'
            index += 2
            continue
        index += 1
    return normalized


def _plan_model_selector(plan):
    if not isinstance(plan, dict):
        raise ValueError('A serving plan dictionary is required.')
    return plan.get('local_path') or plan.get('splash_model_dir') or plan.get('path') or plan.get('repo')


def _verify_reusable_row(row, key, plan=None, model=None, *, hf_cache=None):
    """Verify live PID, birth, argv_match, exact api_key_sha256, and runtime/profile compatibility."""
    import hashlib
    from .compute import process_alive, process_birth_identity
    from .serve import _read_receipt, _pid_command, _argv_matches

    if (not isinstance(row, dict) or row.get('kind') != 'service' or row.get('retiring')
            or row.get('state') != 'active' or row.get('ready') is not True):
        return None
    pid = row.get('pid')
    birth = row.get('birth')
    if type(pid) is not int or pid <= 0 or not isinstance(birth, str) or not birth:
        return None
    if not process_alive(pid) or process_birth_identity(pid) != birth:
        return None

    try:
        endpoint = _service_info(row, verify=False)
    except ModelServingError:
        return None
    service = row['service']

    receipt_path_raw = row.get('receipt_path')
    receipt = None
    jit_config = None
    if receipt_path_raw:
        if not isinstance(receipt_path_raw, str) or not Path(receipt_path_raw).is_absolute():
            return None
        receipt_path = Path(receipt_path_raw)
        receipt = _read_receipt(receipt_path)
        if (not receipt or receipt.get('pid') != pid or receipt.get('port') != service['port']
                or receipt.get('runtime') != service['runtime']
                or bool(receipt.get('api_key_sha256')) != service['auth_required']
                or receipt.get('process_started_at') != birth
                or not _argv_matches(receipt, _pid_command(pid))):
            return None
        receipt_artifact = receipt.get('model_artifact')
        if receipt_artifact is not None:
            if not isinstance(receipt_artifact, str):
                return None
            if model is not None and receipt_artifact != model:
                return None
            if hashlib.sha256(receipt_artifact.encode()).hexdigest() != key:
                return None
        elif model is not None:
            fallback_selector = (receipt.get('splash_model_dir') or receipt.get('path') or receipt.get('repo'))
            try:
                if resolve_model(fallback_selector, hf_cache) != model:
                    return None
            except (OSError, ValueError, TypeError, RuntimeError):
                return None
    else:
        if plan is not None:
            return None
        try:
            _verify_ready_service(row)
        except ModelServingError:
            return None

    if plan is not None:
        if receipt.get('runtime') != plan.get('runtime'):
            return None
        expected_key = plan.get('api_key_sha256')
        if receipt.get('api_key_sha256') != expected_key:
            return None
        if bool(expected_key or plan.get('access_key_file')) != service['auth_required']:
            return None
        if bool(receipt.get('jit')) != bool(plan.get('jit')) or bool(row.get('jit')) != bool(plan.get('jit')):
            return None
        for field in ('adapter_path', 'adapter_identity', 'training_binding',
                      'prefill_kernel', 'decode_profile', 'vision_profile',
                      'ssd_moe_profile', 'strata_decoding', 'task_kinds'):
            if receipt.get(field) != plan.get(field):
                return None
        if plan.get('runtime') == 'splash' and receipt.get('splash_served_model') != plan.get('splash_served_model'):
            return None
        if plan.get('jit'):
            config_path = Path(receipt_path_raw).parent / '{}.jit-config.json'.format(receipt['port'])
            try:
                jit_config = _private_json_file(config_path)
            except (OSError, ValueError):
                return None
            if jit_config.get('runtime') != plan.get('runtime'):
                return None
            if jit_config.get('api_key_sha256') != expected_key:
                return None
            if ('model_serving_claim' in jit_config
                    and jit_config.get('model_serving_claim') != {'key': key, 'generation': row['generation']}):
                return None
            if 'fingerprint' in plan and jit_config.get('fingerprint') != plan.get('fingerprint'):
                return None
            if jit_config.get('memory_policy') != plan.get('memory_policy'):
                return None
            if jit_config.get('request_defaults') != plan.get('request_defaults'):
                return None
            if (jit_config.get('shared_prefix_cache') != plan.get('shared_prefix_cache')
                    or jit_config.get('prefix_cache') != plan.get('prefix_cache')):
                return None
            if 'max_tokens' in plan and 'max_tokens' in jit_config and jit_config.get('max_tokens') != plan.get('max_tokens'):
                return None
            if plan.get('runtime') == 'strata':
                if (jit_config.get('strata_expert_memory_gb') != plan.get('strata_expert_memory_gb')
                        or jit_config.get('strata_context_tokens', 131072) != plan.get('strata_context_tokens', 131072)
                        or jit_config.get('strata_speculation', False) != plan.get('strata_speculation', False)
                        or jit_config.get('strata_decoding') != plan.get('strata_decoding')):
                    return None
            if plan.get('runtime') == 'splash':
                for field in ('splash_served_model', 'splash_max_memory_gb', 'splash_draft_model',
                              'splash_chat_template_sha256', 'splash_model_fingerprint', 'splash_draft_fingerprint'):
                    if jit_config.get(field) != plan.get(field):
                        return None
            if plan.get('runtime') == 'tasks':
                for field in ('task_identity', 'task_kinds', 'task_runtime_fingerprint'):
                    if field in plan and jit_config.get(field) != plan.get(field):
                        return None
            if 'worker_argv' in plan and 'worker_argv' in jit_config:
                if (_normalize_argv_for_match(jit_config.get('worker_argv'))
                        != _normalize_argv_for_match(plan.get('worker_argv'))):
                    return None
        elif 'argv' in plan:
            if (_normalize_argv_for_match(receipt.get('argv'))
                    != _normalize_argv_for_match(plan.get('argv'))):
                return None

    result = {
        'key': key,
        'generation': row['generation'],
        'pid': pid,
        'process_started_at': birth,
        'receipt_path': receipt_path_raw,
        'receipt': receipt,
        'endpoint': endpoint,
    }
    if jit_config is not None and 'memory_policy' in jit_config:
        result['memory_policy'] = jit_config['memory_policy']
    return result


def find_reusable_claim(root, plan, *, hf_cache=None):
    """Return a verified live ready service claim compatible with plan, or None."""
    import hashlib
    try:
        model = resolve_model(_plan_model_selector(plan), hf_cache)
        key = hashlib.sha256(model.encode()).hexdigest()
        claim_root = Path(root) if root is not None else state_root()
        if not os.path.lexists(claim_root):
            return None
        _state_dir(claim_root)
        with _lock(claim_root, key):
            rows = [row for row in _read_claims(claim_root, key) if _live(row)]
            matches = []
            for row in rows:
                matched = _verify_reusable_row(row, key, plan, model, hf_cache=hf_cache)
                if matched is not None:
                    matches.append(matched)
        if not matches:
            return None
        return min(matches, key=lambda item: item['endpoint']['service_id'])
    except ModelServingError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError):
        raise _unknown() from None


def wait_for_claim_ready(root, key, timeout_seconds=120.0, *, plan=None, poll_interval=0.05,
                         clock=time.monotonic, sleep=time.sleep, hf_cache=None):
    """Wait for an in-flight model service claim to become ready and verified.

    Returns the verified claim match when ready and compatible, or None if the
    in-flight claim disappears (e.g. leader cancelled/exited) so the caller can
    attempt acquisition. Raises ModelServingError on incompatible ready service
    or timeout.
    """
    import hashlib
    import math
    if not isinstance(key, str) or not re.fullmatch('[0-9a-f]{64}', key):
        raise ValueError('Invalid model claim key.')
    if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds) or timeout_seconds < 0):
        raise ValueError('timeout_seconds must be a finite non-negative number.')
    claim_root = Path(root) if root is not None else state_root()
    model = None
    if plan is not None:
        model = resolve_model(_plan_model_selector(plan), hf_cache)
        if hashlib.sha256(model.encode()).hexdigest() != key:
            raise ValueError('Plan model identity does not match claim key.')
    deadline = clock() + float(timeout_seconds)
    while True:
        if not os.path.lexists(claim_root):
            return None
        _state_dir(claim_root)
        with _lock(claim_root, key):
            rows = [row for row in _read_claims(claim_root, key) if _live(row)]
            if not rows:
                return None
            ready_rows = [row for row in rows if row.get('kind') == 'service'
                          and row.get('state') == 'active' and row.get('ready') is True
                          and not row.get('retiring')]
            if ready_rows:
                matches = []
                for row in ready_rows:
                    matched = _verify_reusable_row(row, key, plan, model, hf_cache=hf_cache)
                    if matched is not None:
                        matches.append(matched)
                if matches:
                    return min(matches, key=lambda item: item['endpoint']['service_id'])
                in_flight = [row for row in rows if row.get('kind') == 'service'
                             and not row.get('retiring') and not row.get('ready')]
                if not in_flight:
                    services = sorted(
                        (_service_info(row, verify=False) for row in ready_rows),
                        key=lambda value: value['service_id'],
                    )
                    raise ModelServingError(
                        'model_already_served',
                        'This model already has an incompatible service.',
                        'Use the existing compatible endpoint with its authorized key, or adjust your request.',
                        {'existing_services': services},
                    )
            remaining = deadline - clock()
            if remaining <= 0:
                services = sorted(
                    (_service_info(row, verify=False) for row in rows if row.get('kind') == 'service'),
                    key=lambda value: value['service_id'],
                )
                raise ModelServingError(
                    'model_load_in_progress',
                    'Timed out waiting for the existing model service to become ready.',
                    'Inspect the launching service or retry with a longer timeout.',
                    {'existing_services': services} if services else None,
                )
        sleep(min(poll_interval, remaining))


def ensure_service(plan, *, root=None, timeout_seconds=120.0, discover=None, hf_cache=None,
                   poll_interval=0.05, clock=time.monotonic, sleep=time.sleep):
    """Single-flight service admission: reuse ready, wait for leader, or acquire as new leader."""
    import hashlib
    model = resolve_model(_plan_model_selector(plan), hf_cache)
    key = hashlib.sha256(model.encode()).hexdigest()
    claim_root = Path(root) if root is not None else state_root()
    service = {
        'port': plan['port'],
        'runtime': plan['runtime'],
        'auth_required': bool(plan.get('api_key_sha256') or plan.get('access_key_file')),
    }
    deadline = clock() + float(timeout_seconds)
    for _ in range(8):
        reusable = find_reusable_claim(claim_root, plan, hf_cache=hf_cache)
        if reusable is not None:
            return {
                'status': 'reused',
                'claim': None,
                'receipt': reusable['receipt'],
                'endpoint': reusable['endpoint'],
                'reused': reusable,
            }
        try:
            claim = acquire(model, kind='service', service=service, root=claim_root, discover=discover)
            return {'status': 'acquired', 'claim': claim}
        except ModelServingError as error:
            if error.code not in ('model_already_served', 'model_load_in_progress'):
                raise
            remaining = max(0.0, deadline - clock())
            matched = wait_for_claim_ready(
                claim_root, key, timeout_seconds=remaining, plan=plan,
                poll_interval=poll_interval, clock=clock, sleep=sleep, hf_cache=hf_cache,
            )
            if matched is not None:
                return {
                    'status': 'reused',
                    'claim': None,
                    'receipt': matched['receipt'],
                    'endpoint': matched['endpoint'],
                    'reused': matched,
                }
            if clock() >= deadline:
                raise
    raise ModelServingError(
        'model_load_in_progress',
        'Could not acquire or reuse the model service after repeated leader retries.',
        'Inspect the model service and retry.',
    )
