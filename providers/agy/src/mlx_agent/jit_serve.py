"""Loopback OpenAI gateway with one owned, lazily started local-model worker.

No runtime imports or downloads. Inference goes to the existing recipe's
server process; a request lease lasts through the final streamed byte.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import selectors
import secrets
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socketserver import TCPServer
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlx_agent import chat_completions, responses_api
from mlx_agent.http_relay import BodyFramingError, ClientDisconnected, RelayLimits, Reply, client_closed, read_bounded_body
from mlx_agent.messages_api import (MessagesRequestError, StreamTranslator, WorkerResponseError, error_body,
                                    from_chat_response, to_chat_request)
from mlx_agent.transactions import _atomic_in_directory
from mlx_agent.residency import MemoryRegistry, MemoryAdmissionError
from mlx_agent import allocator_cache
from mlx_agent.admission_queue import (
    FairAdmissionQueue, QueueCancelledError, QueueClosedError, QueueFullError, caller_key,
)
from mlx_agent.inference_telemetry import InferenceTelemetry
from mlx_agent.contextfit import kv_bytes_per_token
from mlx_agent import inference_defaults
from mlx_agent.compute import ComputeBusy, ComputeLease, ExecutionAdmission, group_members, process_identity, process_birth_identity
from mlx_agent.process_table import identities
from mlx_agent.identity_pass import listed_paths, recheck_bound_identity
from mlx_agent.memory_policy import (DEFAULT_AVAILABLE_PAGES, RUNTIME_ALLOWANCE_GB, PolicyRejected, enforce_configure,
                                     execution_wait_seconds, model_architecture, reject_cache_outside_tasks, release_reason,
                                     releases_after_request, reservation, validate as validate_memory_policy)

MAX_BODY = 16 * 1024 * 1024
MAX_REQUESTS = 32
DEFAULT_MAX_ACTIVE = 4
DEFAULT_MAX_QUEUED = 64
DEFAULT_QUEUE_KEEPALIVE_SECONDS = 1.0
STORED_RESPONSES = 64
DRAIN_TIMEOUT_SECONDS = 30


def available_memory_bytes(pages=None):
    """Fresh OS headroom, or unknown. Runs on the worker-loading thread.

    On macOS ``pages`` names the vm_stat page classes counted as available
    (defaulting missing optional labels to 0); Linux reports MemAvailable.
    """
    try:
        if sys.platform == "darwin":
            output = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=2, check=True).stdout
            page_size = int(re.search(r"page size of (\d+) bytes", output)[1])
            selected = DEFAULT_AVAILABLE_PAGES if pages is None else pages
            total_pages = 0
            matched = False
            for name in selected:
                found = re.search(r"^Pages {}:\s+(\d+)".format(re.escape(name)), output, re.M)
                if found is not None:
                    total_pages += int(found[1])
                    matched = True
            if not matched:
                return None
            return total_pages * page_size
        if sys.platform.startswith("linux"):
            return int(re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.M)[1]) * 1024
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        pass
    return None


class GatewayError(RuntimeError):
    def __init__(self, status, code, message, headers=None):
        super().__init__(message)
        self.status, self.code = status, code
        self.headers = dict(headers) if headers else None


def public_model_name(local_path):
    """Path-free name of a local model: its Hub repository for cache snapshots, else its directory."""
    local = Path(local_path)
    if local.parent.name == "snapshots" and local.parent.parent.name.startswith("models--"):
        return local.parent.parent.name[len("models--"):].replace("--", "/")
    return local.name


def model_aliases(config):
    """Request names accepted for an endpoint's one configured local model."""
    return {config["model"], config["local_path"], "default_model", Path(config["local_path"]).name,
            public_model_name(config["local_path"])}


def model_fingerprint(path):
    """File identity manifest, deliberately not a model-quality assessment."""
    root = Path(path)
    rows = []
    for item in listed_paths(root):
        if any(part.startswith(".") for part in item.relative_to(root).parts):
            continue
        if item.is_file():
            stat = item.stat()
            rows.append([str(item.relative_to(root)), str(item.resolve()), stat.st_dev,
                         stat.st_ino, stat.st_size, stat.st_mtime_ns])
        if len(rows) > 20000:
            raise ValueError("Model directory has too many files.")
    if not root.is_dir() or not rows:
        raise ValueError("Local model files are unavailable.")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _prefix_hint(body):
    """Hint for queue ordering only. The worker still verifies the exact token boundary."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return None
        if message.get("role") == "system":
            if not isinstance(message.get("content"), str):
                return None
            continue
        if not index or message.get("role") != "user":
            return None
        # Preserve the order in which templates may render tool definitions.
        prefix = (messages[:index], body.get("tools"), body.get("chat_template_kwargs"))
        try:
            encoded = json.dumps(prefix, separators=(",", ":"), allow_nan=False).encode()
            return hashlib.sha256(encoded).digest(), len(encoded)
        except (ValueError, TypeError, RecursionError):
            return None
    return None


class ModelWorker:
    def __init__(self, config):
        self.config = config
        self.condition = threading.Condition()
        self.process = None
        self.worker_port = None
        self.private_endpoint = None
        self.worker_argv = None
        self.model_state = "unloaded"
        self.splash_context_tokens = None
        self.active_requests = 0
        self.inference_telemetry = InferenceTelemetry()
        max_active = config.get("max_active_requests", DEFAULT_MAX_ACTIVE)
        prefix = config.get("shared_prefix_cache") or {}
        self.prefix_scheduling = prefix.get("scheduling") if config.get("runtime") == "mlx_lm" else None
        if self.prefix_scheduling == "serial":
            max_active = 1
        prefix_budget = 0
        if self.prefix_scheduling == "capacity":
            architecture = model_architecture(config["local_path"])
            # Exact prefix snapshots currently admit only plain KV layers.
            per_token = None if architecture and architecture.get("recurrent_layers") else kv_bytes_per_token(architecture)
            if per_token:
                # Approximate serialized bytes at four bytes per token. This is only
                # a scheduling hint. The worker checks actual tokens and KV sizes.
                prefix_budget = 4 * (prefix["mib"] * 2**20 // per_token)
        max_queued = config.get("max_queued_requests", DEFAULT_MAX_QUEUED)
        self.queue_keepalive_seconds = float(config.get("queue_keepalive_seconds", DEFAULT_QUEUE_KEEPALIVE_SECONDS))
        self.admission_queue = FairAdmissionQueue(
            max_active=DEFAULT_MAX_ACTIVE if max_active is None else max_active,
            max_queued=DEFAULT_MAX_QUEUED if max_queued is None else max_queued,
            adaptive_prefix=self.prefix_scheduling == "adaptive",
            auto_prefix=self.prefix_scheduling in ("auto", "capacity"),
            prefix_budget=prefix_budget,
            estimator=self._estimate_queue_wait_ms,
        )
        defaults = config.get('request_defaults', {})
        allowed_defaults = {
            'system_prompt', 'temperature', 'top_p', 'top_k', 'min_p',
            'repetition_penalty', 'presence_penalty', 'frequency_penalty', 'seed',
        }
        if not isinstance(defaults, dict) or set(defaults) - allowed_defaults:
            raise ValueError('Invalid request defaults.')
        self.request_defaults = inference_defaults.validate(
            defaults.get('system_prompt'), defaults.get('temperature'), defaults.get('top_p'),
            top_k=defaults.get('top_k'), min_p=defaults.get('min_p'),
            repetition_penalty=defaults.get('repetition_penalty'),
            presence_penalty=defaults.get('presence_penalty'),
            frequency_penalty=defaults.get('frequency_penalty'),
            seed=defaults.get('seed'),
        )
        # Cold and resident memory admission decide whether this model runs beside others.
        self.execution = ExecutionAdmission("serve:" + config.get("model", config["local_path"]), config.get("compute_state_dir"),
            shared=True)
        self.worker_group = None
        self.worker_identity = None
        self.worker_birth_identity = None
        self.worker_launch_pending = False
        self._persisted_worker = None
        self._persisted_worker_start = None
        self.execution_unresolved = False
        self.last_error = None
        self.memory_guard_error = None
        self.last_memory_failure = None
        self.closed = False
        self.shutdown_requested = False
        self.log = None
        self.memory_policy = validate_memory_policy(config.get("memory_policy"))
        reject_cache_outside_tasks(self.memory_policy, config.get("runtime"))
        self.memory_check = None
        self.resident_memory_check = None
        self.request_blocked_reason = None
        self.load_blocked_reason = None
        self.last_unload_reason = None
        self.last_activity = None
        self.last_activity_at = None
        self.activity_revision = 0
        self.policy_revision = 0
        self.memory_budget_pending = False
        self.strata_children = {}
        self.owned_session = None
        self.clock = time.monotonic
        self.memory_probe = lambda: available_memory_bytes(self.memory_policy.get("available_pages"))
        self.memory_registry = MemoryRegistry(config.get('memory_state_dir'))
        self.memory_token = secrets.token_hex(16)
        self.memory_reservation = None
        self.worker_memory = None
        self.cache_control_active = False
        self.workspace_bytes = math.ceil(RUNTIME_ALLOWANCE_GB * 1e9)
        self.growth_bytes = 0
        self.memory_materialized = False
        self.memory_transition_blocked = False
        # Only a job admitted under a route cap is stopped for exceeding its own reservation.
        self.execution_capped = False

    def _persist(self):
        state_path = self.config.get("state_path")
        if state_path:
            path = Path(state_path)
            if path.is_symlink():
                raise OSError("Refusing a symbolic-link worker state file.")
            state = {"gateway_pid": os.getpid(), "worker_pid": self.process.pid if self.process else None,
                     "worker_launch_pending": self.worker_launch_pending,
                     "worker_argv": self.worker_argv, "model_state": self.model_state,
                     "last_memory_failure": self.last_memory_failure}
            if self.process:
                from mlx_agent.serve import _pid_start
                if self._persisted_worker is not self.process or self._persisted_worker_start is None:
                    self._persisted_worker = self.process
                    self._persisted_worker_start = _pid_start(self.process.pid)
                state["worker_started_at"] = self._persisted_worker_start
            else:
                self._persisted_worker = None
                self._persisted_worker_start = None
            _atomic_in_directory(path.parent, path.name, json.dumps(state).encode(), 0o600)

    def _record_memory_failure(self, source, reason, details=None):
        from mlx_agent.memory_diagnostics import memory_decision
        with self.condition:
            worker = self.process
            data = dict(details or {})
            allocation = (self.memory_reservation or {}).get('allocation') or {}
            for field, key in (('registry_resident_bytes', 'resident_bytes'),
                               ('workspace_bytes', 'workspace_bytes'), ('growth_bytes', 'growth_bytes'),
                               ('pending_bytes', 'reserved_bytes'), ('headroom_bytes', 'headroom_bytes')):
                if field not in data:
                    data[field] = allocation.get(key)
            owner = allocation.get('owner')
            if isinstance(owner, (list, tuple)) and len(owner) == 2 and isinstance(owner[1], str):
                data['registry_owner_identity_sha256'] = hashlib.sha256(owner[1].encode()).hexdigest()
            telemetry = self.worker_memory or {}
            for field in ('cache_bytes', 'active_bytes'):
                data[field] = telemetry.get(field)
            bound = allocation.get('worker') if isinstance(allocation.get('worker'), dict) else {}
            matches = worker is not None and bound.get('pid') == worker.pid
            self.last_memory_failure = memory_decision(source, reason, data,
                pid=worker.pid if worker else None,
                pgid=self.worker_group if self.worker_group is not None else (bound.get('pgid') if matches else None),
                identity=self.worker_identity if self.worker_identity is not None else (bound.get('identity') if matches else None))
            try:
                self._persist()
            except OSError:
                self.last_memory_failure['persistence_error'] = 'initial_state_write_failed'

    def _refresh(self):
        if self.process and self.process.poll() is not None and self.model_state == "loaded":
            if self.worker_group is not None:
                try:
                    self._stop_group()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    self.model_state = "failed"
                    self.last_error = str(error)
                    self._persist()
                    return
            self.process = None
            if self.private_endpoint is not None:
                self.private_endpoint.close()
                self.private_endpoint = None
            if self.config.get("runtime") == "strata":
                from mlx_agent.process_tree import session_children
                self.strata_children.update(session_children(self.owned_session))
            if self.strata_children:
                from mlx_agent.process_tree import remaining
                try:
                    self.strata_children = remaining(self.strata_children)
                except (OSError, subprocess.SubprocessError):
                    pass
                if self.strata_children:
                    self.model_state = "failed"
                    self.last_error = "The Strata frontend exited while its engine may still be running."
                    self._persist()
                    return
            self.model_state = "unloaded"
            self.memory_budget_pending = False
            self._release_memory()
            self._persist()

    def status(self):
        with self.condition:
            self._refresh()
            result = {"model_state": self.model_state, "active_requests": self.active_requests,
                    "worker_pid": self.process.pid if self.process and self.process.poll() is None else None,
                    "inference_telemetry": self.inference_telemetry.snapshot(),
                    "queue": self.admission_queue.snapshot(),
                    "ewma": self.inference_telemetry.ewma_snapshot(),
                    "request_defaults": inference_defaults.summary(self.request_defaults),
                    "worker_port": self.worker_port if self.model_state == "loaded" else None,
                    "last_error": self.last_error, "memory_policy": dict(self.memory_policy),
                    "execution": {"active_requests": self.execution.users, "waiting_requests": self.execution.waiting},
                    "memory_check": self.memory_check, "last_memory_failure": self.last_memory_failure, "load_blocked_reason": self.load_blocked_reason,
                    "memory_reservation": self.memory_reservation, "worker_memory": self.worker_memory,
                    "allocator_cache": self._allocator_cache_status(),
                    "resident_memory_check": self.resident_memory_check,
                    "request_blocked_reason": self.request_blocked_reason,
                    "last_unload_reason": self.last_unload_reason,
                    "last_activity_at": self.last_activity_at,
                    "api_key_sha256": self.config.get("api_key_sha256", self.config.get("access_key_sha256"))}
            if self.prefix_scheduling in ("serial", "adaptive", "auto", "capacity"):
                result["queue"]["prefix_scheduling"] = self.prefix_scheduling
            if self.config.get("runtime") == "splash":
                result["splash_configured_context_tokens"] = self.config.get("splash_max_context_tokens")
                result["splash_effective_context_tokens"] = self.splash_context_tokens if self.model_state == "loaded" else None
            if self.config.get("private_worker"):
                result["worker_transport"] = "inherited-unix-v1"
            if self.config.get("runtime") == "strata":
                result.update(memory_allocation=self.config.get("strata_memory_allocation"),
                              strata_decoding=self.config.get("strata_decoding"),
                              memory_budget_pending=self.memory_budget_pending)
            return result

    def enqueue_inference(self, headers, body, *, chat, request_bytes):
        hint = None
        if self.prefix_scheduling in ("serial", "adaptive", "auto", "capacity") and chat and request_bytes <= 256 * 1024:
            hint = _prefix_hint(body)
        key, size = hint or (None, 0)
        return self.admission_queue.enqueue(caller_key(headers), prefix_key=key, prefix_size=size)

    def _estimate_queue_wait_ms(self, *, position=0, active_requests=0, max_active=1):
        cold = self.model_state != "loaded"
        return self.inference_telemetry.estimate_wait_ms(
            position=position,
            active_requests=active_requests,
            max_active=max_active,
            cold_load=cold,
        )

    def _allocator_cache_status(self):
        return {'supported': False, 'available': False, 'pending': False,
                'control_path': None, 'policy_fields': [], 'reclaim_modes': [], 'active': False,
                'configured_policy': allocator_cache.from_memory(self.memory_policy),
                'applied_policy': None, 'last_reclaim': None, 'error': None}

    def reclaim_cache(self):
        raise GatewayError(400, 'cache_control_unavailable', 'This runtime does not expose allocator cache controls.')

    def _strata_speculation(self):
        if "strata_decoding" in self.config:
            return self.config["strata_decoding"] == "mtp"
        argv = self.config.get("worker_argv", [])
        return self.config.get("strata_speculation", "--speculation" in argv
                               and argv[argv.index("--speculation") + 1] == "on")

    def configure(self, changes):
        with self.condition:
            try:
                policy = validate_memory_policy(dict(self.memory_policy, **changes))
                enforce_configure(policy, self.config.get("runtime"), changes)
            except PolicyRejected as error:
                raise GatewayError(400, error.code, str(error)) from error
            except (ValueError, TypeError) as error:
                raise GatewayError(400, "invalid_policy", str(error)) from error
            # Only live updates omit reset values. Launch plans retain explicit defaults for stable hashes.
            if policy.get("execution_wait_seconds") == 0:
                del policy["execution_wait_seconds"]
            if policy.get("release_after_request") is False:
                del policy["release_after_request"]
            config = dict(self.config, memory_policy=policy)
            budget_changed = policy.get("model_memory_budget_gb") != self.memory_policy.get("model_memory_budget_gb")
            if budget_changed and self.config.get("runtime") == "strata":
                if self.model_state in ("loading", "unloading"):
                    raise GatewayError(409, "model_busy", "Finish the current model transition before changing its budget.")
                from mlx_agent.strata_runtime import (StrataError, memory_allocation, memory_estimate,
                                                       memory_growth_allowance, read_model)
                budget = policy.get("model_memory_budget_gb")
                try:
                    model = read_model(config["local_path"])
                    context = config.get("strata_context_tokens", 131072)
                    speculation = self._strata_speculation()
                    allocation = None if budget is None else memory_allocation(model, budget, context, speculation)
                    if allocation is not None:
                        capacity = 0 if allocation["mode"] == "resident" else allocation["expert_memory_gb"]
                        estimate = allocation["estimated_resident_bytes"]
                    else:
                        capacity = config.get("strata_expert_memory_gb")
                        estimate = memory_estimate(model, capacity, context, speculation)
                    growth = memory_growth_allowance(model, context, capacity, speculation)
                except StrataError as error:
                    raise GatewayError(400, error.code, str(error)) from error
                argv, old = [], iter(config["worker_argv"])
                for value in old:
                    if value in ("--memory-budget-gb", "--expert-memory-gb"):
                        next(old)
                    else:
                        argv.append(value)
                if budget is not None:
                    argv += ["--memory-budget-gb", str(budget)]
                elif config.get("strata_expert_memory_gb") is not None:
                    argv += ["--expert-memory-gb", str(config["strata_expert_memory_gb"])]
                config.update(worker_argv=argv, strata_memory_allocation=allocation,
                              strata_memory_estimate_bytes=estimate, strata_memory_growth_bytes=growth)
            self._set_memory_headroom(max(policy['minimum_headroom_gb'] or 0,self.memory_policy['minimum_headroom_gb'] or 0))
            if config.get("config_path"):
                path = Path(config["config_path"])
                try:
                    if path.is_symlink():
                        raise OSError("Refusing a symbolic-link JIT configuration.")
                    _atomic_in_directory(path.parent, path.name, json.dumps(config).encode(), 0o600)
                except OSError as error:
                    raise GatewayError(503, "policy_not_saved", str(error)) from error
            self.config.update(config)
            self.memory_policy = policy
            self._set_memory_headroom(policy['minimum_headroom_gb'] or 0)
            if budget_changed and self.config.get("runtime") == "strata" and self.model_state == "loaded":
                self.memory_budget_pending = True
            self.policy_revision += 1
            return self.status()

    def _match_serving_plan(self):
        # serve imports the identity pass, so ServeError is imported when the pass runs.
        from mlx_agent.serve import ServeError
        try:
            recheck_bound_identity(self.config)
        except ServeError as error:
            raise GatewayError(503, error.code, str(error)) from error

    def _observed_worker_bytes(self):
        process = self.process
        if process is None or process.poll() is not None or sys.platform != "darwin":
            return None
        try:
            from mlx_agent.memory_budget import _physical_bytes
            pgid = self.worker_group if self.worker_group is not None else process.pid
            pids = set(group_members(pgid)) | {process.pid}
            total = 0
            for pid in pids:
                try:
                    value = _physical_bytes(pid)
                except ProcessLookupError:
                    continue
                if type(value) is not int or value < 0:
                    return None
                total += value
            return total if total > 0 else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def _discover_evictable_siblings(self):
        """Return [(port, control_token)] for idle, non-pinned sibling gateways, LRU-first."""
        from mlx_agent.compute import compute_root
        from mlx_agent.service_registry import discover_services

        self_memory_dir = Path(self.memory_registry.root).resolve()
        default_memory_dir = compute_root().resolve()
        own_roots = []
        for item in self.config.get("receipts_dirs") or ():
            if isinstance(item, str) and item not in own_roots:
                own_roots.append(item)
        config_path = self.config.get("config_path")
        self_config_resolved = None
        if isinstance(config_path, str) and config_path:
            cfg = Path(config_path)
            try:
                self_config_resolved = cfg.resolve()
            except OSError:
                self_config_resolved = cfg
            if cfg.parent.name == "serve" and cfg.parent.parent.name == ".mlx-agent-receipts":
                root_dir = str(cfg.parent.parent.parent)
                if root_dir not in own_roots:
                    own_roots.append(root_dir)
        try:
            if self_memory_dir == default_memory_dir:
                discovered = discover_services(receipts_dirs=own_roots)
            elif own_roots:
                discovered = discover_services(
                    receipts_dirs=own_roots,
                    registry=self_memory_dir / "_isolated_no_service_registry",
                    process_roots=[],
                )
            else:
                return []
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            return []

        self_port = self.config.get("port")
        candidates = []
        seen_ports = set()
        for service in discovered.get("services") or ():
            if (not isinstance(service, dict) or not service.get("jit")
                    or not service.get("alive") or not service.get("argv_match")
                    or service.get("model_state") != "loaded"):
                continue
            port = service.get("port")
            if type(port) is not int or not 1 <= port <= 65535 or port in seen_ports:
                continue
            if self_port is not None and port == self_port:
                continue
            if self_port is None and service.get("pid") == os.getpid():
                continue
            if (service.get("active_requests") or 0) > 0:
                continue
            execution = service.get("execution") or {}
            if (execution.get("active_requests") or 0) > 0 or (execution.get("waiting_requests") or 0) > 0:
                continue
            policy = service.get("memory_policy") or {}
            if policy.get("keep_loaded") is True:
                continue
            receipt = service.get("receipt")
            if not isinstance(receipt, str) or not receipt:
                continue
            peer_config_path = Path(receipt).with_name(f"{port}.jit-config.json")
            try:
                if self_config_resolved is not None and peer_config_path.resolve() == self_config_resolved:
                    continue
                fd = os.open(peer_config_path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                            or info.st_mode & 0o077 or info.st_size > 65536):
                        continue
                    peer_config = json.loads(stream.read(65537))
            except (OSError, ValueError):
                continue
            if not isinstance(peer_config, dict):
                continue
            token = peer_config.get("control_token")
            if not isinstance(token, str) or len(token) < 16:
                continue
            try:
                peer_mem_raw = peer_config.get("memory_state_dir")
                peer_memory_dir = Path(peer_mem_raw).resolve() if peer_mem_raw else default_memory_dir
            except OSError:
                continue
            if peer_memory_dir != self_memory_dir:
                continue
            last_at = service.get("last_activity_at")
            if not isinstance(last_at, (int, float)):
                telemetry = service.get("inference_telemetry") or {}
                last_at = telemetry.get("last_completed_at")
            sort_time = float(last_at) if isinstance(last_at, (int, float)) else 0.0
            seen_ports.add(port)
            candidates.append((sort_time, port, token))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return [(port, token) for _, port, token in candidates]

    @staticmethod
    def _unload_sibling(port, token, timeout=5):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            body = b"{}"
            connection.request(
                "POST",
                "/_mlx/unload",
                body=body,
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Authorization": "Bearer " + token,
                    "Content-Type": "application/json",
                    "Content-Length": str(len(body)),
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            response.read(4096)
            return response.status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            connection.close()

    def _evict_one_idle_sibling(self):
        for port, token in self._discover_evictable_siblings():
            if self._unload_sibling(port, token):
                return True
        return False

    def _check_memory(self, *, weight_bytes=None):
        with self.condition:
            self.load_blocked_reason = None
            policy = dict(self.memory_policy)
            config = dict(self.config)
        outcome = reservation(policy, config, weight_bytes=weight_bytes)
        if outcome is None:
            self.load_blocked_reason = "Model or context memory estimate is unavailable."
            self._record_memory_failure('cold_admission', 'memory_unknown')
            raise GatewayError(503, "memory_unknown", self.load_blocked_reason)
        self.workspace_bytes = outcome["workspace_bytes"]
        self.growth_bytes = outcome["growth_bytes"]
        from mlx_agent.memory_policy import model_key
        registry_model_key = model_key(self.config)

        def reserve_once():
            return self.memory_registry.reserve(
                self.memory_token, registry_model_key,
                outcome["reserve_bytes"], outcome["workspace_bytes"],
                lambda: math.ceil((self.memory_policy["minimum_headroom_gb"] or 0) * 1e9),
                self.memory_probe,
                growth_bytes=outcome["growth_bytes"],
            )

        try:
            self.memory_reservation = reserve_once()
            self.memory_check = self.memory_reservation
            return
        except MemoryAdmissionError as first_error:
            error = first_error
            if error.code in ("insufficient_headroom", "agent_memory_budget_exceeded"):
                for peer_port, token in self._discover_evictable_siblings():
                    if not self._unload_sibling(peer_port, token):
                        continue
                    try:
                        self.memory_reservation = reserve_once()
                        self.memory_check = self.memory_reservation
                        return
                    except MemoryAdmissionError as retry_error:
                        error = retry_error
                        if error.code not in ("insufficient_headroom", "agent_memory_budget_exceeded"):
                            break
            self.memory_check = error.details
            self._record_memory_failure('cold_admission', error.code, dict(error.details,
                workspace_bytes=outcome['workspace_bytes'], growth_bytes=outcome['growth_bytes']))
            self.load_blocked_reason = str(error)
            raise GatewayError(503, error.code, str(error)) from error

    def _release_memory(self):
        if self.memory_reservation is not None:
            self.memory_registry.release(self.memory_token)
            self.memory_reservation = None
        self.worker_memory = None
        self.memory_materialized = False
        self.memory_transition_blocked = False

    def _set_memory_headroom(self, gigabytes):
        if self.memory_reservation is not None:
            try:
                self.memory_reservation = self.memory_registry.set_headroom(self.memory_token, math.ceil(gigabytes * 1e9))
            except MemoryAdmissionError as error:
                raise GatewayError(503, error.code, str(error)) from error

    def _launching_memory(self):
        if self.memory_reservation is not None:
            self.memory_reservation = self.memory_registry.launching(self.memory_token)

    def _bind_memory(self, process, identity):
        if self.memory_reservation is not None:
            self.memory_reservation = self.memory_registry.bind_worker(
                self.memory_token, process.pid, identity, os.getpgid(process.pid))

    def _materialized_memory(self):
        # Readiness alone does not prove that an asynchronous model loader has
        # allocated its weights. Keep cold allocations reserved until output.
        if self.memory_reservation is not None and not self.memory_materialized and not self.memory_transition_blocked:
            observed = self._observed_worker_bytes()
            existing = (self.memory_reservation.get("allocation") or {}).get("resident_bytes")
            resident = observed if observed is not None and (existing is None or observed < existing) else None
            try:
                self.memory_reservation = self.memory_registry.settle(
                    self.memory_token,
                    resident_bytes=resident,
                    workspace_bytes=self.workspace_bytes + self.growth_bytes,
                )
            except MemoryAdmissionError as error:
                if error.code != "memory_registry_busy":
                    raise GatewayError(503, error.code, str(error)) from error
                self.memory_transition_blocked = True
                self.last_error = "Memory reservation remains pending: " + str(error)
                return
            self.memory_materialized = True
            self.last_error = None

    def _settle_idle_memory(self, activity_revision):
        """Release idle workspace reservation and refresh settled resident_bytes when active_requests == 0."""
        if not self.memory_materialized:
            return
        allocation = (self.memory_reservation or {}).get("allocation") or {}
        if allocation.get("reserved_bytes", 0) <= 0:
            return
        observed = self._observed_worker_bytes()
        with self.condition:
            if (self.activity_revision != activity_revision or self.active_requests
                    or self.closed or self.model_state != "loaded"):
                return
            self.memory_reservation = self.memory_registry.settle(
                self.memory_token,
                resident_bytes=observed,
                workspace_bytes=0,
            )
            self.condition.notify_all()

    def _reserve_workspace(self, extra_bytes=0):
        try:
            self.memory_check = self.memory_registry.reserve_workspace(
                self.memory_token, self.workspace_bytes + extra_bytes, self.memory_probe)
            self.memory_reservation = self.memory_check
        except MemoryAdmissionError as error:
            self.memory_check = error.details
            self._record_memory_failure('workspace_admission', error.code, error.details)
            raise GatewayError(503, error.code, str(error)) from error

    def _resident_check(self, policy, available, scope):
        known = type(available) is int and available >= 0
        required = math.ceil(policy["minimum_headroom_gb"] * 1e9)
        self.resident_memory_check = {
            "available_bytes": available if known else None,
            "minimum_available_bytes": required, "captured_at": time.time(),
            "scope": scope, "estimated": True,
        }
        if not known:
            return GatewayError(503, "memory_unknown", "OS memory headroom is unavailable for the resident model guard.")
        if available < required:
            return GatewayError(503, "insufficient_headroom", "Insufficient memory headroom for the configured reserve.")
        return None

    def _check_resident_memory(self, policy):
        workspace = self.workspace_bytes + self.growth_bytes if self.memory_materialized else None
        try:
            reservation = self.memory_registry.admit_resident(self.memory_token, workspace_bytes=workspace)
        except MemoryAdmissionError as error:
            self._record_memory_failure('resident_guard', error.code, error.details)
            raise GatewayError(503, error.code, str(error)) from error
        if reservation is not None:
            self.memory_reservation = reservation
        if not policy.get("unload_under_pressure"):
            return
        # The admission already holds a request lease, so an idle reaper cannot
        # evict the worker while this bounded OS probe runs outside the lock.
        available = self.memory_probe()
        with self.condition:
            error = self._resident_check(policy, available, "request")
            self.request_blocked_reason = str(error) if error else None
        if error:
            self._record_memory_failure('resident_guard', error.code,
                {'available_bytes': available, 'headroom_bytes': math.ceil(policy['minimum_headroom_gb'] * 1e9)})
            raise error

    def acquire(self, cancelled=lambda: False):
        with self.condition:
            if not self.condition.wait_for(lambda: self.model_state != "unloading" or self.closed, timeout=10):
                raise GatewayError(503, "model_unloading", "Model unload has not finished.")
            if self.closed:
                raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.")
            self._refresh()
            if self.execution_unresolved:
                raise GatewayError(503, "worker_unavailable", "The previous backend execution has not stopped.")
            if self.memory_budget_pending:
                raise GatewayError(503, "model_reconfiguring", "The model is applying a memory budget; retry when it is idle.")
            if self.active_requests >= MAX_REQUESTS:
                raise GatewayError(503, "endpoint_busy", "Too many inference requests.")
            self.active_requests += 1
            self.memory_transition_blocked = False
            self.activity_revision += 1
            policy = dict(self.memory_policy)
            self.request_blocked_reason = None
        admitted = False
        try:
            self.execution.acquire(execution_wait_seconds(policy), lambda: self.closed or cancelled())
            admitted = True
            with self.condition:
                starter = self.model_state not in ("loaded", "loading")
                if starter:
                    self.model_state = "loading"
                    self.last_error = None
            if starter:
                self._start()
            else:
                with self.condition:
                    self.condition.wait_for(lambda: self.model_state != "loading" or self.closed,
                                            timeout=self.config.get("worker_readiness_seconds", 60) + 5)
            with self.condition:
                if self.closed or self.model_state != "loaded":
                    raise GatewayError(503, "model_load_failed", self.last_error or "Model is not ready.")
            self.execution.bind(self.process.pid)
            self._check_resident_memory(policy)
            with self.condition:
                if self.closed or self.model_state != "loaded":
                    raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.")
                return self.worker_port
        except BaseException as error:
            self.release(compute=admitted)
            if isinstance(error, MemoryAdmissionError):
                raise GatewayError(503, error.code, str(error)) from error
            if isinstance(error, ComputeBusy):
                raise GatewayError(503, "compute_busy", str(error)) from error
            if isinstance(error, InterruptedError):
                raise GatewayError(503, "execution_cancelled", str(error)) from error
            raise

    def _start(self):
        load_started = time.monotonic()
        try:
            if self.strata_children:
                from mlx_agent.process_tree import remaining
                self.strata_children = remaining(self.strata_children)
                if self.strata_children:
                    raise GatewayError(503, "model_unload_failed", "A previous Strata engine is still releasing memory.")
            self._match_serving_plan()
            if self.config.get("splash_project_cache_dir"):
                from mlx_agent.splash_runtime import prepare_project_cache
                try:
                    prepare_project_cache(self.config["splash_project_cache_dir"])
                except (OSError, ValueError) as error:
                    raise GatewayError(503, "unsafe_splash_cache", str(error)) from error
            self._check_memory()
            self._launching_memory()
            private = self.config.get("private_worker")
            if private:
                from mlx_agent.private_serve import PrivateEndpoint
                self.private_endpoint = PrivateEndpoint()
                port = 0
            else:
                with socket.socket() as reservation:
                    reservation.bind(("127.0.0.1", 0))
                    port = reservation.getsockname()[1]
            argv = [str(port) if value == "{worker_port}" else value for value in self.config["worker_argv"]]
            extra = {}
            if private:
                from mlx_agent.private_serve import worker_command
                descriptor = self.private_endpoint.listener.fileno()
                argv = worker_command(argv, self.config["local_path"], descriptor, self.config.get("shared_prefix_cache"))
                extra["pass_fds"] = (descriptor,)
            environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            if self.config.get("prefix_cache"):
                # MLX-VLM prefix caching: resident only, bounded by the reviewed budget. Hybrid models
                # resume from checkpoints; eight keep the last interval boundaries of a growing chat.
                environment.update(APC_ENABLED="1", APC_DISK_ENABLED="0", APC_NUM_BLOCKS="16384",
                                   APC_CHECKPOINT_ENTRIES="8",
                                   APC_MEMORY_MAX_GB=str(self.config["prefix_cache"]["gib"]))
            splash = self.config.get("runtime") == "splash"
            if splash:
                # Splash execs its server over this worker, so it watches the gateway itself.
                environment.pop("SPLASH_API_KEY", None)
                environment["SPLASH_APP_PID"] = str(os.getpid())
            if private or self.config.get("api_key_sha256") is not None:
                from mlx_agent.protected_worker import command, WORKER_DIGEST
                self.worker_key = secrets.token_urlsafe(32)
                if splash:
                    # Splash checks its own key on every route but /health, /ready and its chat page.
                    environment["SPLASH_API_KEY"] = self.worker_key
                else:
                    environment[WORKER_DIGEST] = hashlib.sha256(self.worker_key.encode()).hexdigest()
                    if not private:
                        argv = command(argv, self.config.get("runtime") or "mlx_lm")
            from mlx_agent.owned_worker import command as owned_command
            ready_read, ready_write = os.pipe()
            gate_read, gate_write = os.pipe()
            try:
                argv = owned_command(argv, ready_write, gate_read)
                extra["pass_fds"] = (*extra.get("pass_fds", ()), ready_write, gate_read)
                log = open(self.config["log_path"], "ab", buffering=0) if self.config.get("log_path") else subprocess.DEVNULL
                with self.condition:
                    if self.closed:
                        if log != subprocess.DEVNULL:
                            log.close()
                        raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.")
                    self.log = log
                    self.worker_launch_pending = True
                    self._persist()
                    self.process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, env=environment, start_new_session=True, **extra)
                    self.worker_group = self.process.pid
                    if private:
                        self.private_endpoint.listener.close()
                    self.worker_port, self.worker_argv = (None if private else port), argv
                    self.worker_launch_pending = False
                    self._persist()
                    process = self.process
                os.close(ready_write)
                ready_write = None
                os.close(gate_read)
                gate_read = None
                with selectors.DefaultSelector() as selector:
                    selector.register(ready_read, selectors.EVENT_READ)
                    if not selector.select(5) or os.read(ready_read, 1) != b'R':
                        raise GatewayError(503, "model_load_failed", "Model worker startup was not acknowledged.")
                self.execution.bind(process.pid)
                self.worker_identity = process_identity(process.pid)
                if splash:
                    self.worker_birth_identity = process_birth_identity(process.pid)
                    if not self.worker_birth_identity or os.getpgid(process.pid) != self.worker_group:
                        raise OSError("The owned model worker identity is unavailable.")
                os.write(gate_write, b'G')
            finally:
                for descriptor in (ready_read, ready_write, gate_read, gate_write):
                    if descriptor is not None:
                        os.close(descriptor)
            from mlx_agent.inference_auth import loopback_opener
            opener = loopback_opener()
            readiness_seconds = self.config.get("worker_readiness_seconds", 60)
            deadline = time.monotonic() + readiness_seconds
            vlm = self.config.get("runtime") == "mlx-vlm"
            readiness_path = "/health" if vlm else "/v1/models"
            splash_context_tokens = None
            while time.monotonic() < deadline:
                if process.poll() is not None or self.closed:
                    raise GatewayError(503, "model_load_failed", "Model worker exited before readiness.")
                try:
                    if private:
                        from mlx_agent.private_serve import PRIVATE_PROTOCOL
                        connection = self.connection(timeout=1)
                        try:
                            connection.request("GET", "/_mlx/private", headers={"Authorization": "Bearer " + self.worker_key})
                            response = connection.getresponse()
                            ready = response.status == 200 and response.getheader("X-MLX-Agent-Transport") == PRIVATE_PROTOCOL
                            response.read(1024)
                        finally:
                            connection.close()
                        if ready:
                            break
                    else:
                        request = urllib.request.Request("http://127.0.0.1:{}{}".format(port, readiness_path),
                            headers={"Authorization": "Bearer " + self.worker_key} if self.config.get("api_key_sha256") is not None else {})
                        with opener.open(request, timeout=1) as response:
                            if response.status == 200:
                                if not vlm:
                                    if splash:
                                        try:
                                            from mlx_agent.splash_runtime import reported_context_tokens
                                            body = response.read(65537)
                                            if len(body) <= 65536:
                                                splash_context_tokens = reported_context_tokens(json.loads(body))
                                        except (ValueError, OSError, http.client.HTTPException):
                                            pass
                                    break
                                # MLX-VLM answers /v1/models before its startup preload is ready.
                                health = json.loads(response.read(65537))
                                if (isinstance(health, dict) and health.get("model_ready") is True
                                        and health.get("loaded_model") == self.config["local_path"]):
                                    break
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                time.sleep(0.1)
            else:
                raise GatewayError(503, "model_load_failed",
                                   "Model worker did not become ready in {} seconds.".format(readiness_seconds))
            if splash:
                # Splash's launcher execs its server over the owned worker: bind the server that answered.
                self.worker_identity = process_identity(process.pid)
                self.execution.bind(process.pid, refresh=True)
            self._bind_memory(process,process_identity(process.pid))
            self._match_serving_plan()
            if self.config.get("runtime") == "strata":
                from mlx_agent.process_tree import descendants
                self.strata_children.update(descendants(process.pid))
            self.inference_telemetry.record_cold_load(time.monotonic() - load_started)
            with self.condition:
                if self.closed:
                    raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.")
                self.splash_context_tokens = splash_context_tokens
                self.model_state = "loaded"
                self.last_activity_at = time.time()
                self._persist()
                self.condition.notify_all()
        except BaseException as error:
            failure = error
            try:
                self._stop_worker()
            except BaseException as cleanup_error:
                failure = GatewayError(503, "model_unload_failed", str(cleanup_error))
            with self.condition:
                self.model_state = "failed"
                self.last_error = str(failure)
                self._persist()
                self.condition.notify_all()
            if isinstance(failure, GatewayError):
                if failure is error:
                    raise
                raise failure from error
            raise GatewayError(503, "model_load_failed", str(failure)) from failure

    def _idle_execution(self, lease):
        process = self.process
        if process is None:
            return
        try:
            if self.execution_unresolved:
                raise ComputeBusy("The upstream execution did not complete.")
            if process.poll() is not None:
                raise ComputeBusy("The model worker exited.")
            pids = group_members(process.pid)
            members = identities(pids)
            if set(members) != set(pids) or not all(members.values()):
                raise ComputeBusy("The idle backend group cannot be inspected.")
            lease.release_idle_process_group(process.pid, members)
        except (ComputeBusy, OSError, ValueError, subprocess.SubprocessError):
            self.execution_unresolved = True
            self._stop_worker()
            with self.condition:
                self.model_state = "unloaded"
                self._persist()

    def release(self, compute=True):
        try:
            if compute:
                self.execution.release(self._idle_execution)
        finally:
            self._release_request()

    def _release_request(self):
        with self.condition:
            self.active_requests -= 1
            self.activity_revision += 1
            activity_revision = self.activity_revision
            became_idle = self.active_requests == 0
            if became_idle:
                self.last_activity = self.clock()
                self.last_activity_at = time.time()
            idle_loaded = became_idle and self.model_state == "loaded"
            queue_busy = self.admission_queue.queued_count > 0 or self.admission_queue.active_count > 0
            release = idle_loaded and not queue_busy and releases_after_request(self.memory_policy)
            settle_idle = idle_loaded and not release
            if release:
                self.model_state = "unloading"
            self.condition.notify_all()
        if release:
            self._finish_unload("request_complete")
        elif settle_idle:
            try:
                self._settle_idle_memory(activity_revision)
            except MemoryAdmissionError:
                pass

    def connection(self, timeout=120):
        if self.private_endpoint is not None:
            return self.private_endpoint.connection(timeout)
        return http.client.HTTPConnection("127.0.0.1", self.worker_port, timeout=timeout)

    def _stop_worker(self):
        if self.worker_group is not None:
            self._stop_group()
            self.worker_launch_pending = False
            return
        with self.condition:
            process = self.process
        if self.config.get("runtime") == "strata":
            from mlx_agent.process_tree import session_children
            self.strata_children.update(session_children(self.owned_session))
        if self.config.get("runtime") == "strata" and process and process.poll() is None:
            from mlx_agent.process_tree import descendants
            self.strata_children.update(descendants(process.pid))
        if process and process.poll() is None:
            process.terminate()
            try:
                # Strata's frontend closes its engine in three bounded 20-second stages.
                process.wait(timeout=65 if self.config.get("runtime") == "strata" else 3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if self.strata_children or self.owned_session is not None:
            from mlx_agent.process_tree import remaining, session_children, terminate
            for _ in range(3):
                # A launcher can exec or create the engine while the frontend is exiting.
                self.strata_children.update(session_children(self.owned_session))
                terminate(self.strata_children)
                self.strata_children = remaining(session_children(self.owned_session))
                if not self.strata_children:
                    break
            if self.strata_children:
                raise OSError("The owned Strata session still has live engines; model reload is blocked.")
        with self.condition:
            self.process = None
            if self.log not in (None, subprocess.DEVNULL):
                self.log.close()
            self.log = None
            if self.private_endpoint is not None:
                self.private_endpoint.close()
                self.private_endpoint = None
        self._release_memory()
        self.worker_launch_pending = False

    def _stop_group(self):
        with self.condition:
            process, group = self.process, self.worker_group
        if process is not None and process.poll() is None:
            if self.config.get("runtime") == "splash":
                try:
                    owned = (self.worker_birth_identity is not None
                             and process_birth_identity(process.pid) == self.worker_birth_identity
                             and group == process.pid and os.getpgid(process.pid) == group)
                except ProcessLookupError:
                    owned = False
                if not owned:
                    raise OSError("The model worker identity changed; shutdown is blocked.")
            elif self.worker_identity is not None and process_identity(process.pid) != self.worker_identity:
                raise OSError("The model worker identity changed; shutdown is blocked.")
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=65 if self.config.get("runtime") == "strata" else 3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=3)
        if group_members(group):
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 3
            while group_members(group) and time.monotonic() < deadline:
                time.sleep(.05)
            if group_members(group):
                raise OSError("The owned model process group has not stopped.")
        with self.condition:
            self.process = None
            self.worker_group = self.worker_identity = self.worker_birth_identity = None
            self.execution_unresolved = False
            self.strata_children = {}
            if self.log not in (None, subprocess.DEVNULL):
                self.log.close()
            self.log = None
            if self.private_endpoint is not None:
                self.private_endpoint.close()
                self.private_endpoint = None
        self._release_memory()

    def unload_if_idle(self):
        return self._unload_if_idle(pressure_checked=False)

    def _unload_if_idle(self, *, pressure_checked):
        with self.condition:
            self._refresh()
            policy = dict(self.memory_policy)
            budget_reload = self.memory_budget_pending
            busy = (self.closed or self.model_state != "loaded" or self.active_requests
                    or self.cache_control_active
                    or self.admission_queue.active_count > 0 or self.admission_queue.queued_count > 0)
            idle_seconds = None if self.last_activity is None else self.clock() - self.last_activity
            reason = release_reason(policy, busy=busy, idle_seconds=idle_seconds,
                                     budget_reload=budget_reload)
            if reason is None or (reason == "probe" and pressure_checked):
                return False
            if reason != "probe":
                self.model_state = "unloading"
            worker = self.process
            revisions = self.activity_revision, self.policy_revision
        if reason == "probe":
            available = self.memory_probe()
            with self.condition:
                if (self.closed or self.model_state != "loaded" or self.active_requests
                        or self.cache_control_active
                        or self.admission_queue.active_count > 0 or self.admission_queue.queued_count > 0
                        or self.process is not worker or self.memory_policy != policy
                        or revisions != (self.activity_revision, self.policy_revision)):
                    return False
                idle_seconds = None if self.last_activity is None else self.clock() - self.last_activity
                reason = release_reason(policy, busy=False, idle_seconds=idle_seconds,
                                         budget_reload=False, available=available)
                if reason is None:
                    return False
                self.model_state = "unloading"
        try:
            with ComputeLease("idle-unload:" + self.config.get("model", self.config["local_path"]),
                              self.config.get("compute_state_dir"), shared=True):
                self._finish_unload(reason)
        except ComputeBusy:
            with self.condition:
                self.model_state = "loaded"
                self.condition.notify_all()
            return False
        return True

    def guard_agent_budget(self):
        """Stop this owned worker on a measured breach; never signal external agents."""
        with self.condition:
            worker = self.process
            if worker is None or self.closed or self.model_state not in ('loading', 'loaded'):
                return
        try:
            snapshot = self.memory_registry.snapshot()
            budget = snapshot.get('agent_budget')
        except MemoryAdmissionError as error:
            if error.code == 'memory_registry_busy':
                return  # Admission is serialized; contention is not a measured breach.
            budget = {'status': 'unavailable', 'error': str(error)}
        if budget is None:
            return
        allocation = budget.get('allocations', {}).get(self.memory_token, {})
        ceiling = allocation.get('execution_bytes') if self.execution_capped else None
        job_breach = ceiling is not None and allocation.get('observed_bytes', 0) > ceiling
        if budget.get('status') == 'unavailable' or not budget.get('within_budget', False) or job_breach:
            with self.condition:
                if (self.process is not worker or self.closed
                        or self.model_state not in ('loading', 'loaded')):
                    return
                # Claim this transition before a concurrent manual or idle unload.
                self.model_state = 'unloading'
                self.memory_guard_error = (
                    'job_memory_cap_exceeded' if job_breach else 'agent_memory_budget_exceeded',
                    'Job memory cap exceeded; increase --memory-budget-gb.' if job_breach
                    else 'The shared agent memory admission was exceeded or unavailable.')
            self._record_memory_failure('agent_guard', self.memory_guard_error[0],
                dict(allocation, limit_bytes=ceiling, agent_budget=budget))
            self._halt()
            with self.condition:
                self.last_error = (('Job memory cap exceeded; increase --memory-budget-gb.' if job_breach
                    else 'Agent memory guard stopped the owned model worker.')
                    + (' ' + budget['error'] if budget.get('error') else ''))
                self.model_state = 'failed'
                # Only the worker stops; the next request passes memory admission again.
                self.closed = self.shutdown_requested
                self.condition.notify_all()
                self._persist()

    def begin_idle_stop(self):
        """Seal admission only if the Splash worker has no in-flight work."""
        with self.condition:
            if self.config.get("runtime") != "splash":
                raise GatewayError(400, "unsupported_runtime", "Idle stop requires a Splash endpoint.")
            if self.closed or self.shutdown_requested:
                raise GatewayError(409, "endpoint_stopping", "Endpoint is already stopping.")
            if (self.active_requests or self.cache_control_active or self.execution_unresolved
                    or self.memory_budget_pending or self.worker_launch_pending
                    or self.model_state in ("loading", "unloading")
                    or self.execution.users or self.execution.waiting
                    or self.admission_queue.active_count > 0
                    or self.admission_queue.queued_count > 0):
                raise GatewayError(409, "model_busy", "Finish active requests before stopping.")
            self.closed = True
            self.shutdown_requested = True
            self.condition.notify_all()

    def unload(self):
        with self.condition:
            if self.closed:
                raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.")
            if (self.active_requests or self.cache_control_active or self.model_state == "unloading"
                    or self.admission_queue.active_count > 0
                    or self.admission_queue.queued_count > 0):
                raise GatewayError(409, "model_busy", "Finish active requests before unloading.")
            self.model_state = "unloading"
        self._finish_unload("manual")
        return self.status()

    def _finish_unload(self, reason):
        try:
            self._stop_worker()
            with self.condition:
                self.model_state = "unloaded"
                self.memory_budget_pending = False
                self.last_error = None
                self.load_blocked_reason = None
                self.last_unload_reason = reason
                self._persist()
                self.condition.notify_all()
        except BaseException:
            with self.condition:
                self.model_state = "failed"
                self.condition.notify_all()
            raise

    def close(self):
        with self.condition:
            self.shutdown_requested = True
        self.admission_queue.close()
        self._halt()
        self.execution.close()
        with self.condition:
            self.model_state = "unloaded"
            self._persist()

    def _halt(self):
        """Refuse new work, cancel running work and stop the owned worker."""
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self._stop_worker()


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 64

    def __init__(self, address, config):
        self.relay_limits = RelayLimits.from_environment()
        if config.get("api_key_sha256") is not None:
            from mlx_agent.inference_auth import validate_digest
            validate_digest(config["api_key_sha256"])
        self.controller = ModelWorker(config)
        self.config = config
        slot_budget = max(MAX_REQUESTS, self.controller.admission_queue.max_active + self.controller.admission_queue.max_queued) + 16
        self.slots = threading.BoundedSemaphore(slot_budget)
        self.responses = collections.OrderedDict()
        self.responses_lock = threading.Lock()
        self.end_text = chat_completions.end_of_sequence(config["local_path"])
        self.tool_parser = chat_completions.vlm_tool_parser(config["local_path"]) if config.get("runtime") == "mlx-vlm" else None
        super().__init__(address, GatewayHandler)

    def remember(self, response):
        """Keep the most recent stored Responses objects for this gateway process."""
        with self.responses_lock:
            self.responses[response["id"]] = response
            while len(self.responses) > STORED_RESPONSES:
                self.responses.popitem(last=False)

    def recall(self, identifier):
        with self.responses_lock:
            return self.responses.get(identifier)

    def server_bind(self):
        # HTTPServer normally performs reverse DNS here. This gateway binds
        # a numeric loopback address and must start without network discovery.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def serve_forever(self, poll_interval=0.5):
        stopped = threading.Event()

        def reclaim_idle():
            while not stopped.wait(0.5):
                try:
                    self.controller.guard_agent_budget()
                    self.controller.unload_if_idle()
                except OSError:
                    # Persist/stop failures remain visible in controller state.
                    pass

        timer = threading.Thread(target=reclaim_idle, daemon=True)
        timer.start()
        try:
            super().serve_forever(poll_interval)
        finally:
            stopped.set()
            timer.join(timeout=7)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "MLX-JIT"
    sys_version = ""

    def setup(self):
        self.request.settimeout(120)
        super().setup()

    def log_message(self, *args):
        pass

    def _guard(self, control=False):
        port = self.server.server_port
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0] not in ("127.0.0.1:{}".format(port), "localhost:{}".format(port)):
            raise GatewayError(403, "invalid_host", "Use the loopback endpoint address.")
        origins = self.headers.get_all("Origin")
        if origins is not None and (len(origins) != 1 or origins[0] not in ("http://127.0.0.1:{}".format(port), "http://localhost:{}".format(port))):
            raise GatewayError(403, "invalid_origin", "Cross-origin access is refused.")
        if control and not hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                               ("Bearer " + self.server.config["control_token"]).encode()):
            raise GatewayError(403, "control_denied", "Endpoint control authorization required.")
        protected = self.server.config.get("api_key_sha256") is not None or self.server.config.get("access_key_file") is not None
        if not control and protected and not (self.command == "GET" and self.path == "/health"):
            from mlx_agent.serving_access import read_access_key
            from mlx_agent.inference_auth import validate_digest, authorized_headers
            try:
                from mlx_agent.private_serve import identity
                if self.server.config.get("private_worker") and self.server.config["private_worker"] != identity():
                    raise ValueError("Protected worker configuration changed.")
                digest = validate_digest(self.server.config.get("api_key_sha256", self.server.config.get("access_key_sha256")))
                if self.server.config.get("access_key_file") is not None:
                    read_access_key(self.server.config["access_key_file"], digest)
            except (OSError, ValueError, KeyError):
                raise GatewayError(503, "access_key_unavailable", "The reviewed serving key is unavailable or changed.") from None
            if not authorized_headers(self.headers, digest):
                raise GatewayError(401, "access_denied", "Inference authorization required.")

    def _json(self, status, value, headers=None):
        encoded = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        if headers:
            for header_name, header_value in headers.items():
                self.send_header(header_name, str(header_value))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.write(encoded)

    def _error(self, error):
        headers = getattr(error, "headers", None)
        if self.path == "/v1/messages":
            self._json(error.status, error_body(error.status, str(error)), headers=headers)
        elif self.path.startswith("/v1/responses"):
            self._json(error.status, responses_api.error_body(error.status, error.code, str(error)), headers=headers)
        else:
            self._json(error.status, {"error": {"code": error.code, "message": str(error)}}, headers=headers)

    @staticmethod
    def _worker_failure(response):
        detail = response.read(4096)
        try:
            reason = json.loads(detail).get("error")
        except (ValueError, AttributeError):
            reason = None
        message = "Model worker returned HTTP {}".format(response.status)
        return GatewayError(502, "worker_error", message + (": {}".format(reason) if isinstance(reason, str) else "."))

    def _client_gone(self):
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(self.connection, selectors.EVENT_READ)
                if not selector.select(0):
                    return False
            return client_closed(self.connection)
        except OSError:
            return True

    def _memory_output(self, payload):
        measurement = getattr(self, '_measurement', None)
        if measurement is not None:
            measurement.observe_json(payload)
        controller = self.server.controller
        if controller.memory_materialized or controller.memory_transition_blocked or controller.memory_reservation is None:
            return
        try:
            value = json.loads(payload)
        except (ValueError,TypeError):
            return
        if isinstance(value,dict):
            controller._materialized_memory()

    def _relay(self, response, translate, extra_headers=None):
        """Answer a non-streamed request from the worker's translated chat completion."""
        if response.status != 200:
            raise self._worker_failure(response)
        payload = response.read(MAX_BODY + 1)
        try:
            if len(payload) > MAX_BODY:
                raise WorkerResponseError("Model worker response exceeds 16 MiB.")
            original = json.loads(payload)
            if getattr(self, '_measurement', None) is not None:
                self._measurement.observe(original)
            value = translate(original)
        except WorkerResponseError as error:
            raise GatewayError(502, "invalid_worker_response", str(error))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            raise GatewayError(502, "invalid_worker_response", "Model worker returned an invalid response.")
        self.server.controller._materialized_memory()
        self._json(200, value, headers=extra_headers)
        self._inference_success = True
        return value

    def _stream(self, response, translator, extra_headers=None, headers_sent=False):
        """Translate the worker's chat-completion chunks into client events as they arrive."""
        if response.status != 200:
            if headers_sent:
                failure = self._worker_failure(response)
                self.wfile.write(b"".join(translator.fail(str(failure))))
                self.wfile.flush()
                return
            raise self._worker_failure(response)
        if not headers_sent:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            if extra_headers:
                for header_name, header_value in extra_headers.items():
                    self.send_header(header_name, str(header_value))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
        self.wfile.write(b"".join(translator.start()))
        finished = False
        try:
            while line := response.readline(MAX_BODY):
                if line.startswith(b":"):
                    # Prompt-progress comments keep the client stream active before the first token.
                    self.wfile.write(b"".join(translator.keepalive()))
                    self.wfile.flush()
                    continue
                if not line.startswith(b"data: "):
                    continue
                data = line[len(b"data: "):].strip()
                if data == b"[DONE]":
                    self.wfile.write(b"".join(translator.finish()))
                    finished = True
                    break
                if getattr(self, '_measurement', None) is not None:
                    self._measurement.observe_json(data)
                events = translator.chunk(json.loads(data))
                self.server.controller._materialized_memory()
                self.wfile.write(b"".join(events))
                self.wfile.flush()
            else:
                raise WorkerResponseError("Model worker stream ended early.")
        except WorkerResponseError as error:
            self.wfile.write(b"".join(translator.fail(str(error))))
        except (ValueError, TypeError, AttributeError):
            self.wfile.write(b"".join(translator.fail("Model worker returned an invalid streamed response.")))
        self.wfile.flush()
        self._inference_success = finished

    def do_GET(self):
        try:
            self._guard(control=self.path == "/_mlx/status")
            if self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": self.server.config["model"], "object": "model"}]})
            elif self.path == "/health":
                self._json(200, {"status": "ok"})
            elif self.path == "/_mlx/status":
                self._json(200, self.server.controller.status())
            elif self.path.startswith("/v1/responses/"):
                stored = self.server.recall(self.path[len("/v1/responses/"):])
                if stored is None:
                    raise GatewayError(404, "not_found", "No stored response has that id.")
                self._json(200, stored)
            else:
                raise GatewayError(404, "not_found", "Unknown endpoint.")
        except GatewayError as error:
            self._error(error)

    def _dispatch_control(self, body):
        """Shared unload, cache, and policy routes for chat and task endpoints."""
        if self.path == "/_mlx/idle-stop":
            from mlx_agent.serve import _pid_start
            pid, birth = body.get("pid"), body.get("process_started_at")
            if (set(body) != {"pid", "process_started_at"} or type(pid) is not int or pid != os.getpid()
                    or not isinstance(birth, str) or not birth or _pid_start(pid) != birth):
                raise GatewayError(409, "server_changed", "The selected endpoint generation changed.")
            self.server.controller.begin_idle_stop()
            try:
                self._json(200, {"accepted": True, "pid": pid, "process_started_at": birth})
            finally:
                threading.Thread(target=self.server.shutdown, daemon=True).start()
        elif self.path == "/_mlx/unload":
            self._json(200, self.server.controller.unload())
        elif self.path == "/_mlx/cache":
            if body:
                raise GatewayError(400, "invalid_body", "Cache reclaim requires an empty object.")
            self._json(200, self.server.controller.reclaim_cache())
        elif self.path == "/_mlx/policy":
            self._json(200, self.server.controller.configure(body))
        else:
            return False
        return True

    def do_POST(self):
        if self.path.startswith('/v1/messages?'):
            self.path = '/v1/messages'
        self._measurement = None
        self._inference_success = False
        connection = None
        leased = False
        ticket = None
        response_started = False
        sse_headers_sent = False
        response = reply = None
        submitted = False
        reply_failed = False
        try:
            self._guard(control=self.path in ("/_mlx/unload", "/_mlx/policy", "/_mlx/cache", "/_mlx/idle-stop"))
            limit = MAX_BODY
            if self.server.config.get("private_worker"):
                from mlx_agent.private_serve import MAX_BODY as PRIVATE_MAX_BODY
                limit = PRIVATE_MAX_BODY
            try:
                raw = read_bounded_body(self.headers, self.rfile, limit)
            except BodyFramingError as error:
                raise GatewayError(error.status, error.code, str(error)) from None
            try:
                body = json.loads(raw) if raw else {}
            except (ValueError, UnicodeError):
                raise GatewayError(400, "invalid_body", "Expected a JSON object.") from None
            if not isinstance(body, dict):
                raise GatewayError(400, "invalid_body", "Expected a JSON object.")
            if self._dispatch_control(body):
                return
            translated = self.path in ("/v1/messages", "/v1/responses")
            runtime = self.server.config.get("runtime")
            allow_images = runtime == "mlx-vlm"
            if self.path == "/v1/messages":
                try:
                    from mlx_agent.splash_runtime import supports_system_messages
                    body = to_chat_request(body, allow_images=allow_images,
                                           allow_system_messages=runtime == "splash" and supports_system_messages(
                                               self.server.config.get("splash_version")))
                except MessagesRequestError as error:
                    raise GatewayError(400, "invalid_request", str(error))
            elif self.path == "/v1/responses":
                try:
                    from mlx_agent.splash_runtime import supports_reasoning_effort
                    aliases = {}
                    fields, body = responses_api.envelope(body), responses_api.to_chat_request(
                        body, allow_images=allow_images, aliases=aliases,
                        allow_reasoning_effort=runtime == "splash" and supports_reasoning_effort(
                            self.server.config.get("splash_version")))
                except responses_api.ResponsesRequestError as error:
                    raise GatewayError(400, "invalid_request", str(error))
            elif self.path not in ("/v1/chat/completions", "/v1/completions"):
                raise GatewayError(404, "not_found", "Unknown inference endpoint.")
            requested = body.get("model", "default_model")
            if not isinstance(requested, str) or requested not in model_aliases(self.server.config):
                raise GatewayError(400, "model_not_allowed", "This endpoint serves only its configured local model.")
            if any(body.get(key) not in (None, "default_model") for key in ("adapter_path", "adapter", "draft_model", "draft_adapter")):
                raise GatewayError(400, "model_not_allowed", "Request-selected adapters and draft models are refused.")
            tokens = body.get("max_tokens", self.server.config["max_tokens"])
            if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
                raise GatewayError(400, "invalid_body", "max_tokens must be a positive integer.")
            body["max_tokens"] = min(tokens, self.server.config["max_tokens"])
            # Splash answers only to its served name.
            body["model"] = self.server.config["splash_served_model" if runtime == "splash" else "local_path"]
            # Existing receipts predate the runtime field; recognize only the
            # exact native console entrypoint for those configurations.
            legacy_mlx = runtime is None and Path(self.server.config["worker_argv"][0]).name == "mlx_lm.server"
            if runtime == "mlx_lm" or legacy_mlx:
                chat_completions.decode_tool_arguments(body)
            elif runtime == "mlx-vlm" and self.server.tool_parser and body.get("tools"):
                body.setdefault("tool_parser", self.server.tool_parser)
            body = inference_defaults.apply(body, self.server.controller.request_defaults)
            queue = self.server.controller.admission_queue
            try:
                ticket = self.server.controller.enqueue_inference(
                    self.headers, body, chat=translated or self.path == "/v1/chat/completions", request_bytes=len(raw))
            except QueueFullError as error:
                raise GatewayError(
                    429,
                    "queue_full",
                    str(error),
                    headers={
                        "Retry-After": str(error.retry_after_seconds),
                        "X-MLX-Queue-Position": str(error.depth),
                        "X-MLX-Estimated-Wait-Ms": str(error.estimated_wait_ms),
                        "X-MLX-Active-Requests": str(error.active),
                    },
                ) from None
            except QueueClosedError:
                raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.") from None
            queue_headers = {
                "X-MLX-Queue-Position": str(ticket.initial_position),
                "X-MLX-Estimated-Wait-Ms": str(ticket.initial_estimated_wait_ms),
                "X-MLX-Active-Requests": str(queue.active_count),
            }
            if ticket.state == "queued":
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    for header_name, header_value in queue_headers.items():
                        self.send_header(header_name, header_value)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    response_started = True
                    sse_headers_sent = True

                    def emit_keepalive(pos, _depth, eta_ms, _active):
                        self.wfile.write(f": mlx-queue pos={pos} eta_ms={eta_ms}\n\n".encode("ascii"))
                        self.wfile.flush()

                    try:
                        ticket.wait(
                            poll_interval=0.05,
                            cancelled=self._client_gone,
                            on_wait=emit_keepalive,
                            keepalive_interval=self.server.controller.queue_keepalive_seconds,
                        )
                    except QueueCancelledError:
                        raise ClientDisconnected() from None
                    except QueueClosedError:
                        raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.") from None
                else:
                    try:
                        ticket.wait(poll_interval=0.05, cancelled=self._client_gone)
                    except QueueCancelledError:
                        raise ClientDisconnected() from None
                    except QueueClosedError:
                        raise GatewayError(503, "endpoint_stopping", "Endpoint is stopping.") from None
            queue_headers["X-MLX-Active-Requests"] = str(queue.active_count)
            self._measurement = self.server.controller.inference_telemetry.begin(enqueued_at=ticket.enqueued_at)
            port = self.server.controller.acquire(cancelled=self._client_gone)
            self._measurement.mark_ready()
            leased = True
            connection = self.server.controller.connection(timeout=120)
            connection.connect()
            submitted = True
            connection.request("POST", "/v1/chat/completions" if translated else self.path, json.dumps(body),
                               dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + self.server.controller.worker_key}
                                   if self.server.config.get("private_worker") or self.server.config.get("api_key_sha256") is not None else {})))
            reply = Reply(connection, self.server.relay_limits)
            # MLX-LM writes nothing until an unstreamed answer is complete or a queued request starts.
            reply.wait_for_headers(self.connection)
            response = reply.getresponse()
            if self.server.config.get("private_worker"):
                from mlx_agent.private_serve import PRIVATE_PROTOCOL
                if response.getheader("X-MLX-Agent-Transport") != PRIVATE_PROTOCOL:
                    raise GatewayError(503, "private_protocol_missing", "The private model worker protocol is unavailable.")
            if translated and response.status != 200 and not sse_headers_sent:
                raise self._worker_failure(response)

            def trimmed(value):
                chat_completions.trim_end(value, self.server.end_text)
                return value

            if self.path == "/v1/messages" and body.get("stream"):
                response_started = True
                self._stream(response, StreamTranslator(requested), extra_headers=queue_headers, headers_sent=sse_headers_sent)
                return
            if self.path == "/v1/messages":
                self._relay(response, lambda value: from_chat_response(trimmed(value), requested), extra_headers=queue_headers)
                return
            if self.path == "/v1/responses":
                if body.get("stream"):
                    response_started = True
                    stream = responses_api.ResponseStream(requested, fields, aliases)
                    self._stream(response, stream, extra_headers=queue_headers, headers_sent=sse_headers_sent)
                    result = stream.response
                else:
                    result = self._relay(response, lambda value: responses_api.from_chat_response(trimmed(value), requested, fields, aliases), extra_headers=queue_headers)
                if fields["store"]:
                    self.server.remember(result)
                return
            if not sse_headers_sent:
                self.send_response(response.status)
                self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
                for header_name, header_value in queue_headers.items():
                    self.send_header(header_name, header_value)
                self.send_header("Connection", "close")
                self.end_headers()
                response_started = True
                self.close_connection = True
            elif response.status != 200:
                failure = self._worker_failure(response)
                self.wfile.write(b"data: " + json.dumps({"error": {"code": failure.code, "message": str(failure)}}).encode() + b"\n\n")
                self.wfile.flush()
                return
            if response.status == 200 and body.get("stream") and self.path == "/v1/chat/completions":
                stream = chat_completions.ChunkStream()
                finished = False
                while line := response.readline(MAX_BODY):
                    if line.strip() == b'data: [DONE]':
                        finished = True
                    if line.startswith(b'data: ') and line.strip() != b'data: [DONE]':
                        self._memory_output(line[len(b'data: '):])
                    self.wfile.write(stream.line(line))
                    self.wfile.flush()
                self._inference_success = finished
                return
            if response.status == 200 and not body.get("stream"):
                payload = response.read(MAX_BODY + 1)
                if payload:
                    self._memory_output(payload)
                self.wfile.write(chat_completions.complete_body(payload, self.server.end_text)
                                 if len(payload) <= MAX_BODY else payload)
            while chunk := response.read1(65536):
                if body.get('stream'):
                    self._measurement.feed(chunk)
                self.wfile.write(chunk)
                self.wfile.flush()
            self._inference_success = response.status == 200 and (not body.get('stream') or self._measurement.stream_done)
        except GatewayError as error:
            if not self._client_gone():
                if sse_headers_sent:
                    try:
                        self.wfile.write(b"data: " + json.dumps({"error": {"code": error.code, "message": str(error)}}).encode() + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                elif not response_started:
                    self._error(error)
        except ClientDisconnected:
            pass
        except TimeoutError:
            reply_failed = True
            if not response_started and not self._client_gone():
                self._error(GatewayError(504, "worker_timeout", "The model worker reply timed out."))
        except (OSError, http.client.HTTPException):
            if not response_started and not self._client_gone():
                self._error(GatewayError(503, "worker_unavailable", "Model worker connection failed."))
        finally:
            if self._measurement is not None:
                self._measurement.finish(success=self._inference_success)
            try:
                if leased and submitted and (response is None or not response.isclosed()):
                    try:
                        if reply is None or reply_failed:
                            raise OSError("The worker reply could not be drained safely.")
                        reply.drain(DRAIN_TIMEOUT_SECONDS)
                        if response is None:
                            response = reply.getresponse()
                        while not response.isclosed():
                            if not response.read1(65536):
                                break
                    except (OSError, http.client.HTTPException):
                        self.server.controller.execution_unresolved = True
                        try:
                            self.server.controller._stop_worker()
                        finally:
                            with self.server.controller.condition:
                                self.server.controller.model_state = "failed" if self.server.controller.process else "unloaded"
                                self.server.controller._persist()
            finally:
                if response is not None:
                    response.close()
                if connection:
                    connection.close()
                try:
                    if ticket is not None:
                        if ticket.state == "queued":
                            ticket.cancel()
                        else:
                            ticket.release(successful=self._inference_success)
                finally:
                    if leased:
                        self.server.controller.release()



def make_server(config, port):
    return GatewayServer(("127.0.0.1", port), config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    path = Path(args.config)
    if path.is_symlink():
        raise ValueError("Refusing a symbolic-link JIT configuration.")
    config = json.loads(path.read_text())
    if args.model != config["model"]:
        raise ValueError("JIT configuration identity changed.")
    from mlx_agent.model_serving import adopt_gateway
    config["port"] = args.port
    claim = adopt_gateway(config)
    server = None
    try:
        server = make_server(config, args.port)
        server.controller._persist()
    except BaseException as failure:
        if server is not None:
            server.server_close()
        try:
            claim.cancel_unstarted_gateway()
        except Exception as cleanup_error:
            failure.add_note('Model ownership cleanup failed: ' + str(cleanup_error))
        raise
    if not config.get("model_serving_claim"):
        from mlx_agent.model_serving import mark_foreground_ready
        mark_foreground_ready(claim)
    if config.get("runtime") == "strata":
        if os.getpgrp() != os.getpid() or os.getsid(0) != os.getpid():
            server.server_close()
            raise ValueError("Launch Strata through serve start in its owned gateway session.")
        server.controller.owned_session = os.getpid()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    finally:
        server.controller.close()
        server.server_close()
        claim.release()


if __name__ == "__main__":
    main()
