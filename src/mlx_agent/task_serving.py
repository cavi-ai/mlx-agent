"""Capability-bound serving plans and durable inference over a resident backend."""
import json
import math
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from . import task_kinds
from .admission_queue import FairAdmissionQueue, QueueClosedError, QueueFullError
from .backends import backend_environment, backend_python, load_manifests, load_registries, lookup, normalize_type
from .compute import ComputeBusy, ComputeLease, process_identity
from . import allocator_cache
from .inference_runner import InferenceError
from .identity_pass import recheck_bound_identity
from .jit_serve import GatewayError, ModelWorker, model_fingerprint
from .memory_policy import (PolicyRejected, RUNTIME_ALLOWANCE_GB, TASK_CONTEXT, execution_wait_seconds,
                            reject_task_context, releases_after_request, validate as validate_memory_policy)
from .resident_runner import ResidentRunner
from .residency import MemoryAdmissionError
from .task_contracts import TaskError, validate_request
from .task_identity import capture_identity, check_identity
from .task_runtime import _artifact_reference, _error, _finish, task_result, task_status
from .task_store import TaskStore

_TASK_IDENTITY_KEYS = ("model_path", "model_fingerprint", "executable", "executable_identity", "backend_manifest_hash")
WORKER_MARGIN_BYTES = 512_000_000
TASK_MAX_QUEUED = 32


def submission_kind(body, supported):
    """Validate the worker envelope after any routing selectors have been consumed."""
    if set(body) != {'kind', 'parameters'} or body['kind'] not in supported:
        raise GatewayError(400, 'unsupported_task', 'Use a kind advertised by this model endpoint and its parameters.')
    return task_kinds.get(body['kind'])


def submission_request(body, config):
    kind = submission_kind(body, config['task_kinds'])
    return kind, validate_request({'schema': kind.request_schema, 'kind': kind.name,
        'model_path': config['local_path'], 'parameters': body['parameters']})


def same_task_identity(left, right):
    """True when both records name the same checked model, executable and backend."""
    return isinstance(left, dict) and isinstance(right, dict) and all(
        left.get(key) == right.get(key) for key in _TASK_IDENTITY_KEYS)

def runtime_fingerprint(backend):
    source = Path(__file__).parent
    from .resident_worker import RUNNERS
    files = [source / (name + '.py') for name in sorted(RUNNERS)]
    files += [source / name for name in ('resident_worker.py', 'runner_model_cache.py','worker_telemetry.py','allocator_cache.py')]
    files += sorted((source / 'resources' / 'ports' / backend).rglob('*.py'))
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(source)).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _trellis_component_budget(model_path, kind, plan, telemetry, *, warm):
    """Return selected cold checkpoint bytes and missing warm checkpoint bytes."""
    if kind != 'mesh_generation':
        return None
    path = Path(model_path)
    config = json.loads((path / 'config.json').read_text())
    if config.get('model_type') != 'trellis2':
        return None
    from importlib import import_module
    components = import_module('mlx_agent.resources.ports.mlx-3d.trellis2.components')
    argv = plan['argv']
    resolution = int(argv[argv.index('--resolution') + 1])
    names = components.required_components(config, resolution)
    sizes = components.checkpoint_bytes(path, names)
    if not warm:
        return sum(sizes.values()), 0
    resident = None if not isinstance(telemetry, dict) else telemetry.get('components')
    if resident is None:
        from .memory_policy import _weight_bytes
        missing = _weight_bytes(path)
    else:
        from .worker_telemetry import validate
        validate(telemetry)
        missing = sum(size for name, size in sizes.items() if name not in resident['resident'])
    return sum(sizes.values()), math.ceil(missing * 1.10)


TASKS = {'speech_to_text': ['transcribe'], 'text_to_speech': ['speak'], 'source_separation': ['source_separation'],
         'embedding': ['embedding'], 'classification': ['classification'], 'music_generation': ['music_generation'],
         'image_generation': ['image_generation'], 'video_generation': ['video_generation'],
         'mesh_generation': ['mesh_generation'], 'image_segmentation': ['image_segmentation']}


def resolve_model(path, manifests=None, registries=None, root=None, capture=True):
    from .serve import ServeError
    from .taxonomy import classify
    manifests = load_manifests() if manifests is None else manifests
    registries = load_registries(manifests, root) if registries is None else registries
    if path is None:
        raise ServeError("model_not_local", "Select an existing local model.", "Serving never downloads models.")
    local = Path(path).expanduser().resolve()
    try:
        config_path = local / 'config.json'
        if config_path.stat().st_size > 1024 * 1024:
            raise ValueError('config too large')
        config = json.loads(config_path.read_text())
        name = local.name + ' ' + str(config.get('_name_or_path', ''))
        if local.parent.name == 'snapshots':
            name += ' ' + local.parent.parent.name
        task = classify(name, model_type=config.get('model_type'), config_keys=config.keys(),
                        manifests=manifests, registries=registries, local=True)
        task_type = task['type']
        if (local / 'modules.json').is_file() and task_type == 'text_llm':
            task_type = 'embedding'
        hits = [hit for hit in lookup(config.get('model_type'), manifests, registries) if hit['category'] == task_type]
        if task_type not in TASKS or not hits:
            raise ValueError('No vetted task adapter implements this model type.')
        if task_type == 'embedding':
            from .embed import TEXT_MODELS
            if normalize_type(config.get('model_type')) not in TEXT_MODELS:
                raise ValueError('No vetted text embedding adapter implements this architecture.')
        manifest = manifests[sorted(hits, key=lambda hit: hit['backend'])[0]['backend']]
        if not manifest['builtin'] and not registries.get(manifest['id'], {}).get('installed'):
            raise ServeError('runtime_not_installed', 'The model backend is not installed.', 'Install ' + manifest['id'] + ' first.')
        executable = str(backend_python(manifest, root))
        evidence = capture_identity(local, manifest, Path(executable)) if capture else None
        return TASKS[task_type], executable, evidence
    except (OSError, ValueError, TypeError, AttributeError) as error:
        raise ServeError('unsupported_runtime', str(error), 'Select a supported local model with an installed backend.') from error


def plan_start(repo, path, port, receipts_dir, hf_cache, memory_policy, *, manifests=None, registries=None):
    from .convert import cached_snapshot
    from .serve import ServeError, _preview_hash, receipts_root
    has_repo, has_path = isinstance(repo, str) and bool(repo.strip()), isinstance(path, str) and bool(path.strip())
    if has_repo == has_path:
        raise ServeError('invalid_arguments', 'Select exactly one local path or cached repository.', 'Use --path or --repo.')
    if has_repo and '/' not in repo:
        raise ServeError('invalid_repo', 'A repository ID must be publisher/model.', 'Select an existing cached repository.')
    local = Path(path).expanduser() if path else cached_snapshot(repo, hf_cache) if repo else None
    if local is None or not local.is_dir():
        raise ServeError('model_not_local', 'Task serving needs existing local model files.', 'Select a local model; serving never downloads weights.')
    local = local.resolve()
    kinds, executable, identity = resolve_model(local, manifests=manifests, registries=registries)
    port = 8085 if port is None else port
    if type(port) is not int or not 1 <= port <= 65535:
        raise ServeError('invalid_arguments', 'Port must be between 1 and 65535.', 'Choose a valid loopback port.')
    try:
        policy = validate_memory_policy({'release_after_request': True} if memory_policy is None else memory_policy)
        if policy.get('context_tokens') is not None:
            raise ValueError(TASK_CONTEXT)
    except ValueError as error:
        raise ServeError('invalid_arguments', str(error), 'Review the memory policy.') from error
    root = receipts_root(receipts_dir).absolute()
    config = str(root / '{}.jit-config.json'.format(port))
    model = repo or str(local)
    plan = {'repo': repo, 'path': str(local), 'runtime': 'tasks', 'port': port, 'max_tokens': 0, 'adapter_path': None,
            'jit': True, 'local_path': str(local), 'fingerprint': model_fingerprint(local), 'task_identity': identity,
            'task_kinds': kinds, 'task_runtime_fingerprint': runtime_fingerprint(identity['backend']), 'memory_policy': policy, 'control_config': config, 'bind': '127.0.0.1',
            'worker_argv': [executable, str(Path(__file__).with_name('resident_worker.py')), '--model', str(local), '--port', str(port)],
            'argv': [sys.executable, str(Path(__file__).with_name('task_serve.py')), '--model', model, '--port', str(port), '--config', config],
            'readiness': 'http://127.0.0.1:{}/v1/models'.format(port)}
    plan['preview_hash'] = _preview_hash(plan)
    return plan


class TaskModelWorker(ModelWorker):
    MAX_WORKSPACE_BYTES = 16 * 1024**3

    def __init__(self, config):
        super().__init__(config)
        max_queued = config.get('max_queued_tasks', TASK_MAX_QUEUED)
        self.admission_queue = FairAdmissionQueue(
            max_active=1,
            max_queued=TASK_MAX_QUEUED if max_queued is None else max_queued,
            estimator=self._estimate_queue_wait_ms,
            track_admitted=True,
        )
        self.store = TaskStore(config['task_state_dir'])
        self.resident = ResidentRunner(config['worker_argv'][0], config['local_path'],
            environment=dict(backend_environment(), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1'),
            log_path=config.get('log_path'), port=config['port'])
        self.job_thread = None
        self._worker_running = False
        self._current_task_id = None
        self._task_events = {}

    def _recheck_identity(self):
        from .serve import ServeError
        try:
            recheck_bound_identity(self.config)
        except ServeError as error:
            raise TaskError(error.code, str(error), error.remediation) from error

    def _task_cancelled(self, identifier):
        return self.closed or self.store.cancel_requested(identifier)

    def _confirm_identity(self, record=None):
        """One identity pass for this boundary. A matching task record is not walked again."""
        self._recheck_identity()
        if record is not None and not same_task_identity(record.get("identity"), self.config.get("task_identity")):
            check_identity(record["identity"])

    def _allocator_cache_status(self):
        desired = allocator_cache.from_memory(self.memory_policy)
        state = self.resident.cache_state or {}
        applied = state.get('applied_policy')
        pending = (allocator_cache.requested(desired) if applied is None else applied != desired)
        return {'supported': True, 'available': state.get('available'),
                'policy_fields': sorted(allocator_cache.FIELDS), 'reclaim_modes': list(allocator_cache.MODES),
                'control_path': '/_mlx/cache', 'configured_policy': desired, 'applied_policy': applied,
                'pending': pending or bool(state.get('error')), 'active': self.cache_control_active,
                'last_reclaim': state.get('last_reclaim'), 'error': state.get('error')}

    def configure(self, changes):
        try:
            reject_task_context(changes)
        except PolicyRejected as error:
            raise GatewayError(400, error.code, str(error)) from error
        try:
            desired = validate_memory_policy(dict(self.memory_policy, **changes))
        except (ValueError, TypeError) as error:
            raise GatewayError(400, 'invalid_policy', str(error)) from error
        if (self.resident.loaded and (self.resident.cache_state or {}).get('available') is False
                and allocator_cache.requested(desired)):
            raise GatewayError(400, 'cache_control_unavailable', 'This worker does not expose allocator cache controls.')
        super().configure(changes)
        if self._allocator_cache_status()['pending']:
            self._cache_operation(None)
        return self.status()

    def _control_cache_in_lease(self, lease, desired, reason):
        """Run cache control on the owned worker under an existing compute lease."""
        try:
            lease.bind_process_group(self.resident.process.pid)
            success = self.resident.control_cache(desired, reclaim=reason)
            lease.release_idle_process_group(self.resident.process.pid, self.resident.idle_members())
        except (OSError, ValueError, subprocess.SubprocessError):
            self._stop_worker()
            with self.condition:
                self.model_state = 'unloaded'
            raise
        return success, self._settle_task_memory()

    def _cache_operation(self, reason, manual=False, expected=None):
        with self.condition:
            if (self.closed or self.active_requests or self.cache_control_active
                    or self.admission_queue.active_count > 0 or self.admission_queue.queued_count > 0
                    or self.model_state != 'loaded' or not self.resident.loaded):
                if manual:
                    raise GatewayError(409, 'model_busy', 'Cache reclaim requires an idle loaded worker.')
                return False
            if expected is not None and expected != (self.process, self.activity_revision, self.policy_revision):
                return False
            self.cache_control_active = True
            desired = allocator_cache.from_memory(self.memory_policy)
            if reason is None and desired['cache_reclaim'] == 'idle':
                reason = 'policy'
        try:
            with ComputeLease('cache:' + self.config['local_path'], self.config.get('compute_state_dir'), shared=True) as lease:
                success, settled = self._control_cache_in_lease(lease, desired, reason)
                if success and settled:
                    self.last_error = None
            if not success:
                self.last_error = (self.resident.cache_state or {}).get('error') or 'Allocator cache control is unavailable.'
                if manual:
                    raise GatewayError(503, 'cache_control_unavailable', self.last_error)
                return False
            return True
        except ComputeBusy as error:
            if manual:
                raise GatewayError(503, 'compute_busy', str(error)) from error
            return False
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            with self.condition:
                self.process = self.resident.process
                self.model_state = 'failed' if self.process else 'unloaded'
                self.execution_unresolved = self.process is not None
                self.last_error = str(error)
            if self.process is None:
                self._release_memory()
            if manual:
                raise GatewayError(503, 'cache_control_failed', str(error)) from error
            return False
        finally:
            with self.condition:
                self.cache_control_active = False
                self.condition.notify_all()

    def reclaim_cache(self):
        self._cache_operation('manual', manual=True)
        return self.status()

    def unload_if_idle(self):
        with self.condition:
            state = self._allocator_cache_status()
            if (self.model_state == 'loaded' and not self.active_requests and not self.cache_control_active
                    and self.admission_queue.active_count == 0 and self.admission_queue.queued_count == 0
                    and not state['error']):
                pending = state['pending']
                pressure = (state['available'] and self.memory_policy.get('cache_reclaim') == 'pressure'
                            and (self.worker_memory or {}).get('cache_bytes', 0))
                expected = (self.process, self.activity_revision, self.policy_revision)
                reserve = self.memory_policy['minimum_headroom_gb']
            else:
                pending = pressure = False
        if pending:
            return self._cache_operation(None, expected=expected)
        if pressure:
            available = self.memory_probe()
            if type(available) is not int or not 0 <= available < reserve * 1e9:
                # A second sample could bypass cache reclaim. Still honor idle and budget releases.
                return self._unload_if_idle(pressure_checked=True)
            if self._cache_operation('pressure', expected=expected):
                return True
        return super().unload_if_idle()

    def _stop_worker(self):
        try:
            self.resident.close()
            self.worker_launch_pending = False
            self.execution_unresolved = False
            self._release_memory()
        finally:
            with self.condition:
                self.process = self.resident.process
                self.worker_argv = list(self.process.args) if self.process is not None else None

    def _settle_task_memory(self):
        memory = self.resident.telemetry
        self.worker_memory = memory
        resident = None
        if memory['active_bytes'] is not None and memory['cache_bytes'] is not None:
            resident = memory['active_bytes'] + memory['cache_bytes']
            if memory['peak_bytes'] is not None:
                observed = max(0, memory['peak_bytes'] - memory['active_bytes'])
                baseline = math.ceil((self.memory_policy.get('runtime_allowance_gb') or RUNTIME_ALLOWANCE_GB) * 1e9)
                budget_gb = self.memory_policy.get('model_memory_budget_gb')
                ceiling = math.ceil(budget_gb * 1e9) if budget_gb is not None else max(baseline, self.MAX_WORKSPACE_BYTES)
                bounded = min(max(baseline, observed), ceiling)
                if bounded >= self.workspace_bytes:
                    self.workspace_bytes = bounded
                else:
                    # Decay previous spike toward current bounded observation instead of pinning max() forever.
                    self.workspace_bytes = max(bounded, (self.workspace_bytes + bounded) // 2)
        try:
            self.memory_reservation = self.memory_registry.settle(self.memory_token,resident_bytes=resident,telemetry=memory)
        except MemoryAdmissionError as error:
            if error.code != 'memory_registry_busy':
                raise
            self.last_error = 'Memory reservation remains pending: ' + str(error)
            return False
        self.memory_materialized = True
        return True

    def _queue_full_error(self, error):
        return GatewayError(
            429,
            'queue_full',
            str(error),
            headers={
                'Retry-After': str(error.retry_after_seconds),
                'X-MLX-Queue-Position': str(error.depth),
                'X-MLX-Estimated-Wait-Ms': str(error.estimated_wait_ms),
                'X-MLX-Active-Requests': str(error.active),
            },
        )

    def task_response(self, record):
        """Use one queue snapshot for the task body and its HTTP headers."""
        info = self.admission_queue.ticket_info(record['id'])
        metadata = {
            'position': info['position'],
            'depth': info['depth'],
            'estimated_wait_seconds': info['estimated_wait_seconds'],
        }
        headers = {
            'X-MLX-Queue-Position': str(info['position']),
            'X-MLX-Estimated-Wait-Ms': str(info['estimated_wait_ms']),
            'X-MLX-Active-Requests': str(info['active_requests']),
        }
        return dict(record, queue=metadata), headers

    def record_with_queue(self, identifier):
        return self.task_response(self.record(identifier))

    def _signal_task_done(self, identifier):
        with self.condition:
            event = self._task_events.pop(identifier, None)
            if event is not None:
                event.set()
            self.condition.notify_all()

    def wait_task(self, identifier):
        with self.condition:
            event = self._task_events.get(identifier)
        if event is not None:
            event.wait()
        with self.condition:
            self.condition.wait_for(lambda: self._current_task_id != identifier)

    def cancel_task(self, identifier):
        self.record(identifier)
        record = self.store.request_cancel(identifier)
        if self.admission_queue.cancel(identifier):
            _finish(self.store, identifier, 'cancelled', error=None, execution_unresolved=False)
            self._signal_task_done(identifier)
            return self.record(identifier)
        return record

    def _stopped_task_error(self):
        return _error(TaskError('endpoint_stopped', 'The model endpoint stopped during inference.',
            'Inspect its status, then restart the endpoint before starting a new job.'))

    def _fail_unfinished_task(self, identifier, stopped_error=None):
        cancelled = False
        try:
            cancelled = self.store.cancel_requested(identifier)
        except (TaskError, OSError, ValueError):
            cancelled = False
        try:
            _finish(
                self.store,
                identifier,
                'cancelled' if cancelled else 'failed',
                error=None if cancelled else (stopped_error or self._stopped_task_error()),
                execution_unresolved=False,
            )
        except (TaskError, OSError, ValueError):
            pass
        self._signal_task_done(identifier)

    def _drain_admitted_on_close(self):
        stopped_error = self._stopped_task_error()
        while True:
            ticket = self.admission_queue.next_admitted()
            if ticket is None:
                break
            identifier = ticket.payload
            self.admission_queue.release(ticket)
            self._fail_unfinished_task(identifier, stopped_error)
        with self.condition:
            if self.closed and self._current_task_id is None and self.active_requests > 0:
                self.active_requests = 0
                self.activity_revision += 1
                self.condition.notify_all()

    def _drain_loop(self):
        stopped = False
        try:
            while True:
                with self.condition:
                    if self.closed:
                        return
                    ticket = self.admission_queue.next_admitted()
                    if ticket is None:
                        # Publish the empty decision before a submitter can rely on this worker.
                        self._worker_running = False
                        stopped = True
                        self.condition.notify_all()
                        return
                identifier = ticket.payload
                executed = False
                try:
                    with self.condition:
                        ready = self.condition.wait_for(
                            lambda: self.closed or (not self.cache_control_active and self.model_state != 'unloading'),
                            timeout=30,
                        )
                        if self.closed or not ready:
                            should_execute = False
                            if self.active_requests:
                                self.active_requests -= 1
                                self.activity_revision += 1
                                self.condition.notify_all()
                        else:
                            should_execute = True
                            if self.active_requests == 0:
                                self.active_requests = 1
                                self.activity_revision += 1
                            self._current_task_id = identifier
                    if should_execute:
                        executed = True
                        self._execute(identifier)
                    else:
                        error = None if ready else _error(TaskError(
                            "maintenance_timeout", "Model maintenance did not finish in time.",
                            "Retry after cache control or unload finishes."))
                        self._fail_unfinished_task(identifier, error)
                finally:
                    with self.condition:
                        self._current_task_id = None
                    promoted = self.admission_queue.release(ticket)
                    try:
                        if executed:
                            self.release()
                    finally:
                        if promoted is not None:
                            with self.condition:
                                if not self.closed and self.active_requests == 0:
                                    self.active_requests = 1
                                    self.activity_revision += 1
                        self._signal_task_done(identifier)
        finally:
            if not stopped:
                if self.closed:
                    self._drain_admitted_on_close()
                with self.condition:
                    self._worker_running = False
                    self.condition.notify_all()

    def submit(self, body, caller='default'):
        kind, request = submission_request(body, self.config)
        with self.condition:
            if self.closed:
                raise GatewayError(503, 'endpoint_stopping', 'Endpoint is stopping.')
            if self.execution_unresolved:
                raise GatewayError(503, 'worker_unavailable', 'The previous backend execution has not stopped.')
        try:
            self.admission_queue.check_capacity()
        except QueueFullError as error:
            raise self._queue_full_error(error) from None
        except QueueClosedError:
            raise GatewayError(503, 'endpoint_stopping', 'Endpoint is stopping.') from None
        staged = None
        record = None
        ticket = None
        claimed_active = False
        try:
            self._confirm_identity()
            from .task_inputs import needs_named
            if needs_named(request):
                staged = self.store.stage_inputs(request)
            elif kind.input_media:
                staged = self.store.stage_input(request['parameters'][kind.input_field], kind.input_media)
            with tempfile.TemporaryDirectory(prefix='mlx-task-endpoint-plan-') as directory:
                media = staged.get('paths', staged.get('staging_path')) if staged else None
                plan = kind.plan(request, Path(directory), media)
                if plan['backend'] != self.config['task_identity']['backend'] or plan['argv'][0] != self.resident.executable:
                    raise TaskError('identity_changed', 'The model task backend changed; review serving again.')
            record = self.store.create(request, self.config['task_identity'],
                input_artifact=staged.get('reference') if staged else None, staged_input=staged)
            staged = None
            owner = process_identity(os.getpid())
            if not owner:
                raise TaskError('task_identity_unavailable', 'Cannot establish the serving process identity.')
            record = self.store.transition(record['id'], ('starting',), {'supervisor': {'pid': os.getpid(), 'identity': owner}})
            with self.condition:
                if self.closed:
                    raise GatewayError(503, 'endpoint_stopping', 'Endpoint is stopping.')
                # Start under the condition so the loop cannot observe an empty
                # queue until the ticket is published. Never enqueue without a consumer.
                if not self._worker_running:
                    thread = threading.Thread(target=self._drain_loop, daemon=True)
                    thread.start()
                    self.job_thread = thread
                    self._worker_running = True
                self._task_events[record['id']] = threading.Event()
                try:
                    ticket = self.admission_queue.enqueue(caller, ticket_id=record['id'], payload=record['id'])
                except QueueFullError as error:
                    err = self._queue_full_error(error)
                    _finish(self.store, record['id'], 'failed', error=_error(err))
                    raise err from None
                except QueueClosedError:
                    raise GatewayError(503, 'endpoint_stopping', 'Endpoint is stopping.') from None
                if ticket.state == 'active' and self.active_requests == 0:
                    self.active_requests = 1
                    self.activity_revision += 1
                    claimed_active = True
            return record
        except BaseException as error:
            if isinstance(error, GatewayError) and error.status == 429:
                if record is not None:
                    self._signal_task_done(record['id'])
                if staged:
                    self.store.discard_staged_input(staged)
                raise
            unresolved = False
            should_stop_worker = False
            with self.condition:
                other_active = self.active_requests > (1 if claimed_active else 0) or self._worker_running
                should_stop_worker = not other_active
            try:
                if should_stop_worker:
                    try:
                        self._stop_worker()
                    except (OSError, subprocess.SubprocessError):
                        unresolved = True
                        error = TaskError('task_stop_unconfirmed', 'The owned model worker has not stopped safely.')
                    with self.condition:
                        self.model_state = 'failed' if unresolved else 'unloaded'
                        self.last_error = str(error)
                        self._persist()
                if record is not None:
                    _finish(self.store, record['id'], 'failed', error=_error(error), execution_unresolved=unresolved)
                if staged:
                    self.store.discard_staged_input(staged)
            finally:
                if ticket is not None:
                    if ticket.state == 'queued':
                        self.admission_queue.cancel(ticket)
                    else:
                        self.admission_queue.release(ticket)
                if record is not None:
                    self._signal_task_done(record['id'])
                if claimed_active:
                    self.release()
            raise error

    def _admit_task_memory(self, request, plan, budget_gb, lease, check_cancelled, diagnostics=None):
        """Retry complete admission once after an opted-in idle cache reclaim."""
        for attempt in range(2):
            try:
                component_budget = _trellis_component_budget(self.config['local_path'], request['kind'], plan,
                    self.resident.telemetry if self.resident.loaded else None, warm=self.resident.loaded)
                if self.resident.loaded:
                    self._reserve_workspace(0 if component_budget is None else component_budget[1])
                else:
                    self._check_memory(weight_bytes=None if component_budget is None else component_budget[0])
                try:
                    return self.memory_registry.reserve_execution(self.memory_token,
                        None if budget_gb is None else math.ceil(budget_gb * 1e9), self.memory_probe, diagnostics,
                        overhead_bytes=WORKER_MARGIN_BYTES if budget_gb is None else 0)
                except MemoryAdmissionError as error:
                    self._record_memory_failure('task_admission', error.code, error.details)
                    raise GatewayError(503, error.code, str(error)) from error
            except GatewayError as error:
                if attempt or error.code not in ('insufficient_headroom', 'agent_memory_budget_exceeded', 'job_memory_cap_exceeded'):
                    raise
                if not self.resident.loaded and error.code in ('insufficient_headroom', 'agent_memory_budget_exceeded'):
                    check_cancelled()
                    if self._evict_one_idle_sibling():
                        check_cancelled()
                        self._confirm_identity()
                        continue
                    raise
                with self.condition:
                    desired = allocator_cache.from_memory(self.memory_policy)
                    cache = self.resident.cache_state or {}
                    memory = self.resident.telemetry or {}
                    eligible = (not self.closed and self.active_requests == 1 and not self.cache_control_active
                        and self.model_state == 'loaded' and self.resident.loaded and self.resident.process is not None
                        and desired['cache_reclaim'] == 'pressure' and cache.get('available') is True
                        and type(memory.get('cache_bytes')) is int and memory['cache_bytes'] > 0)
                    if eligible:
                        self.cache_control_active = True
                if not eligible:
                    raise
                try:
                    check_cancelled()
                    success, settled = self._control_cache_in_lease(lease, desired, 'pressure')
                    if not success:
                        raise error
                    if not settled:
                        raise GatewayError(503, 'memory_registry_busy', 'Memory reservation remains pending after cache reclaim.')
                    check_cancelled()
                    self._confirm_identity()
                finally:
                    with self.condition:
                        self.cache_control_active = False
                        self.condition.notify_all()

    def _execute(self, identifier):
        lease = None
        leased = False
        dispatched = False
        cancelled_before_dispatch = False
        try:
            with self.condition:
                self.memory_guard_error = None
                budget_gb = self.memory_policy.get('model_memory_budget_gb')
                self.execution_capped = budget_gb is not None
            # Memory admission below decides whether this job fits beside other model jobs.
            lease = ComputeLease("task:" + identifier, self.config.get('compute_state_dir'), shared=True)
            lease.enter_wait(execution_wait_seconds(self.memory_policy),
                cancelled=lambda: self._task_cancelled(identifier))
            leased = True
            record = self.store.get(identifier)
            if record['cancel_requested'] or self.closed:
                cancelled_before_dispatch = True
                raise InterruptedError('Inference cancelled.')
            self._confirm_identity(record)
            request = self.store.read_request(identifier)
            kind = task_kinds.get(request['kind'])
            directory = self.store.artifact_path(identifier, 'result.json').parent
            if record['schema'] == 'task-run/3':
                media = self.store.verify_named_inputs(identifier, request, record['input_artifacts'])
            else:
                media = str(self.store.verify_input_artifact(identifier, record['input_artifact'], kind.input_media)) if kind.input_media else None
            plan = kind.plan(request, directory, media)
            if plan['backend'] != record['identity']['backend'] or plan['argv'][0] != self.resident.executable:
                raise TaskError('identity_changed', 'The model task backend changed.')
            def check_cancelled():
                nonlocal cancelled_before_dispatch
                if self._task_cancelled(identifier):
                    cancelled_before_dispatch = True
                    raise InterruptedError('Inference cancelled.')
            memory_admission = {}
            capacity = self._admit_task_memory(request, plan, budget_gb, lease, check_cancelled, memory_admission)
            check_cancelled()
            worker_limit = (None if capacity is None else capacity if budget_gb is None
                            else max(1, capacity - WORKER_MARGIN_BYTES))
            with self.condition:
                if self.closed:
                    raise InterruptedError('Endpoint stopping.')
                self.model_state = 'loading' if not self.resident.loaded else 'loaded'
            if self.resident.process is None:
                cold_started = time.monotonic()
                self._launching_memory()
                with self.condition:
                    self.worker_launch_pending = True
                    self._persist()
                self.resident._start(cancelled=lambda: self._task_cancelled(identifier))
                self.inference_telemetry.record_cold_load(time.monotonic() - cold_started)
            with self.condition:
                if self.closed:
                    raise InterruptedError('Endpoint stopping.')
                self.process = self.resident.process
                self.worker_argv = list(self.process.args)
                self.worker_launch_pending = False
                self._persist()
            lease.bind_process_group(self.process.pid)
            worker_identity = process_identity(self.process.pid)
            if not worker_identity:
                raise TaskError('task_identity_unavailable', 'Cannot establish the model worker identity.')
            if not self.memory_materialized:
                self._bind_memory(self.process, worker_identity)
            self.store.transition(identifier, ('starting',), {'state': 'running', 'execution': {'pid': self.process.pid, 'identity': worker_identity}})
            dispatched = True
            from functools import partial
            policy = self.memory_policy
            runner = partial(self.resident.run,
                cancelled=lambda: self._task_cancelled(identifier),
                cache_policy=allocator_cache.from_memory(policy), memory_limit_bytes=worker_limit)
            if (kind.name == 'video_generation' and releases_after_request(policy)
                    and self.admission_queue.queued_count == 0):
                plan['argv'].append('--no-retain-weights')
            exec_started = time.monotonic()
            result = kind.run(plan, runner=runner)
            self.inference_telemetry.record_duration(time.monotonic() - exec_started)
            result['memory_admission'] = memory_admission
            self._confirm_identity(record)
            self.store.read_request(identifier)
            if record['schema'] == 'task-run/3':
                result['input_artifacts'] = record['input_artifacts']
            elif kind.input_media:
                result['input_artifact'] = record['input_artifact']
            if kind.output:
                output = self.store.artifact_path(identifier, kind.output)
                kind.check_output(output, plan)
                result['output_artifact'] = _artifact_reference(output)
            if self._task_cancelled(identifier):
                raise InterruptedError('Inference cancelled.')
            reference = self.store.write_result(identifier, result)
            desired = allocator_cache.from_memory(self.memory_policy)
            if self.resident.cache_state and self.resident.cache_state['applied_policy'] != desired:
                self.resident.control_cache(desired, reclaim='policy' if desired['cache_reclaim'] == 'idle' else None)
            # The protocol acknowledges completion before retaining idle weights.
            lease.release_idle_process_group(self.process.pid, self.resident.idle_members())
            memory_settled = self._settle_task_memory()
            with self.condition:
                self.model_state = 'loaded' if self.resident.loaded else 'unloaded'
                self.last_error = None if memory_settled else self.last_error
                self._persist()
            _finish(self.store, identifier, 'succeeded', result=reference, error=None)
        except BaseException as error:
            unresolved = False
            admission_denied = cancelled_before_dispatch or (isinstance(error, (ComputeBusy, InterruptedError)) and not leased)
            admission_denied |= (not dispatched and isinstance(error,GatewayError)
                and error.code in ('insufficient_headroom','memory_unknown','memory_registry_busy', 'agent_memory_budget_exceeded', 'job_memory_cap_exceeded'))
            if admission_denied and leased and self.memory_reservation is not None:
                if self.resident.process is None:
                    self._release_memory()
                elif self.memory_materialized:
                    try:
                        self.memory_reservation = self.memory_registry.settle(self.memory_token)
                    except MemoryAdmissionError as settle_error:
                        if settle_error.code == 'memory_registry_busy':
                            error = GatewayError(503, 'memory_registry_busy',
                                'Memory reservation remains pending: ' + str(settle_error))
                        else:
                            admission_denied = False
                            error = GatewayError(503, settle_error.code, str(settle_error))
            # No work was dispatched when admission was denied or cancelled here. Keep the
            # existing idle worker and its state available for the next request.
            if not admission_denied:
                try:
                    self._stop_worker()
                except (OSError, subprocess.SubprocessError):
                    unresolved = True
            if isinstance(error, ComputeBusy):
                error = TaskError('compute_busy', str(error), 'Wait for the current host model operation to finish, then start a new job.')
            if unresolved:
                error = TaskError('task_stop_unconfirmed', 'The owned model worker has not stopped safely.', 'Inspect the worker and retry the owned endpoint stop; its identity is retained.')
            if not unresolved and self.memory_guard_error is not None:
                error = GatewayError(503, *self.memory_guard_error)
            cancelled = self.store.cancel_requested(identifier)
            if isinstance(error, InterruptedError) and not cancelled:
                error = TaskError('endpoint_stopped', 'The model endpoint stopped during inference.',
                    'Inspect its status, then restart the endpoint before starting a new job.')
            with self.condition:
                if not admission_denied:
                    self.model_state = 'failed' if unresolved else 'unloaded'
                self.last_error = str(error)
                self._persist()
            _finish(self.store, identifier, 'cancelled' if cancelled and not unresolved else 'failed',
                    error=None if cancelled and not unresolved else _error(error), execution_unresolved=unresolved)
        finally:
            with self.condition:
                self.memory_guard_error = None
                self.execution_capped = False
            if leased:
                lease.__exit__(None, None, None)

    def close(self):
        with self.condition:
            self.shutdown_requested = True
            self.closed = True
            self.condition.notify_all()
        cancelled = self.admission_queue.close()
        stopped_error = self._stopped_task_error()
        for ticket in cancelled:
            self._fail_unfinished_task(ticket.payload, stopped_error)
        super().close()
        self._drain_admitted_on_close()
        with self.condition:
            remaining = list(self._task_events)
        for identifier in remaining:
            self._fail_unfinished_task(identifier, stopped_error)

    def _halt(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.job_thread:
            self.job_thread.join(timeout=10)
        if self.job_thread and self.job_thread.is_alive():
            raise OSError('The owned model job is still stopping.')
        self._drain_admitted_on_close()
        super()._halt()

    def record(self, identifier):
        record = task_status(identifier, self.store.root)
        if record['model_path'] != self.config['local_path'] or record['kind'] not in self.config['task_kinds']:
            raise TaskError('task_not_found', 'This endpoint does not own that model job.')
        return record
