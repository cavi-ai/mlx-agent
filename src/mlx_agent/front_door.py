"""Loopback front door that routes requests to verified model endpoints."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from functools import lru_cache
import http.client
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import threading
import time

from .jit_serve import GatewayError, GatewayHandler, MAX_BODY, MAX_REQUESTS, public_model_name
from .http_relay import BodyFramingError, ClientDisconnected, RelayLimits, Reply, read_bounded_body

CHAT_PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses")
EMBEDDINGS_PATH = "/v1/embeddings"
SYSTEMONE_PATH = "/v1/systemone"
TASKS_PATH = "/v1/tasks"
# Typed-route endpoints and the task kind a route must serve to answer them.
TASK_PATHS = {EMBEDDINGS_PATH: "embedding", SYSTEMONE_PATH: "classification"}
REFRESH_SECONDS = 5
REFRESH_WAIT_SECONDS = 12
REFRESH_RETRY_SECONDS = 1
MAX_STALE_SECONDS = 30
MAX_FALLBACK_KEYS = 64
MAX_TASK_ROUTES = 512
TASK_LOOKUP_SECONDS = 10
MAX_FLEET_BYTES = 1024 * 1024
_TASK_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")
_INVALID_RESPONSE_HEADER_VALUE = re.compile(r"[^\t\x20-\x7e\x80-\xff]")
OPERATION = "serve-front-door"
FORWARDED_RESPONSE_HEADERS = {
    "x-mlx-queue-position": "X-MLX-Queue-Position",
    "x-mlx-estimated-wait-ms": "X-MLX-Estimated-Wait-Ms",
    "x-mlx-queue-wait-ms": "X-MLX-Queue-Wait-Ms",
    "x-mlx-active-requests": "X-MLX-Active-Requests",
    "retry-after": "Retry-After",
}


class FrontDoorError(ValueError):
    """A startup step that failed, with the recovery a host can show."""

    def __init__(self, code, message, remediation):
        super().__init__(message)
        self.code, self.remediation = code, remediation


def _safe_header_value(value):
    if not isinstance(value, str):
        return None
    single_line = value.replace("\r", "").replace("\n", "")
    if single_line != value or _INVALID_RESPONSE_HEADER_VALUE.search(single_line):
        return None
    return single_line.strip() or None


def _claim_matches_retiring(row, pid, birth, port):
    if not isinstance(row, dict) or row.get("kind") != "service" or row.get("retiring") is not True:
        return False
    if type(pid) is int and pid > 0 and isinstance(birth, str) and birth:
        row_birth = row.get("birth")
        if row.get("pid") != pid or not isinstance(row_birth, str):
            return False
        if " ".join(row_birth.split()) != " ".join(birth.split()):
            return False
        service = row.get("service")
        if (type(port) is int and 1 <= port <= 65535
                and isinstance(service, dict) and type(service.get("port")) is int):
            return service["port"] == port
        return True
    if type(port) is int and 1 <= port <= 65535:
        service = row.get("service")
        if isinstance(service, dict) and service.get("port") == port:
            return True
    return False


def _is_retiring(entry, retiring_claims):
    if entry.get("retiring") is True or entry.get("state") == "retiring":
        return True
    for nested_key in ("claim", "endpoint"):
        nested = entry.get(nested_key)
        if isinstance(nested, dict) and (nested.get("retiring") is True or nested.get("state") == "retiring"):
            return True
    pid, birth, port = entry.get("pid"), entry.get("process_started_at"), entry.get("port")
    has_identity = type(pid) is int and pid > 0 and isinstance(birth, str) and bool(birth)
    has_port = type(port) is int and 1 <= port <= 65535
    if not (has_identity or has_port):
        return False
    try:
        import hashlib
        import re
        from .model_serving import resolve_model, state_root
        root = state_root()
        if not root.is_dir():
            return False
        keys = []
        for field in ("model_artifact", "splash_model_dir", "path", "repo"):
            selector = entry.get(field)
            if not isinstance(selector, str) or not selector:
                continue
            resolved = None
            try:
                resolved = resolve_model(selector)
            except (OSError, ValueError, TypeError, RuntimeError):
                if (field == "model_artifact" and selector.startswith("/")
                        and "\x00" not in selector and os.path.normpath(selector) == selector):
                    resolved = selector
            if resolved:
                key = hashlib.sha256(resolved.encode()).hexdigest()
                if key not in keys:
                    keys.append(key)
        if not keys and (has_identity or isinstance(entry.get("repo"), str)):
            with os.scandir(root) as entries:
                for item in entries:
                    if re.fullmatch(r"[0-9a-f]{64}\.json", item.name):
                        keys.append(item.name[:-5])
                        if len(keys) >= MAX_FALLBACK_KEYS:
                            break
        for key in keys:
            if not os.path.lexists(root / (key + ".json")):
                continue
            try:
                rows = retiring_claims(root, key)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                continue
            for row in rows:
                if _claim_matches_retiring(row, pid, birth, port):
                    return True
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        pass
    return False


def _normalize_model_key(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        return os.path.realpath(value)
    except OSError:
        return value


def _load_role_aliases(fleet_path):
    """Read enabled role -> modelPath mappings from endpoint-fleet.json safely."""
    roles = {}
    if not fleet_path:
        return roles
    try:
        path = Path(fleet_path)
        if not path.exists() or path.is_symlink():
            return roles
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_size > MAX_FLEET_BYTES:
                return roles
            data = stream.read(MAX_FLEET_BYTES + 1)
            if len(data) > MAX_FLEET_BYTES:
                return roles
            raw = json.loads(data)
    except (OSError, ValueError):
        return roles
    fleet = raw[-1] if isinstance(raw, list) and raw else raw
    if not isinstance(fleet, dict):
        return roles
    slots = fleet.get("slots")
    if not isinstance(slots, list):
        return roles
    for slot in slots:
        if not isinstance(slot, dict) or slot.get("enabled") is not True:
            continue
        role = slot.get("role")
        model_path = slot.get("modelPath")
        if isinstance(role, str) and role and isinstance(model_path, str) and model_path:
            roles[role] = model_path
    # Keep normalization local to this snapshot. Re-reading the fleet must
    # pick up replaced symlinks and the last enabled binding for each role.
    targets = {}
    for role, target in roles.items():
        targets.setdefault(target, set()).add(role)
    indexed = {}
    for target, names in targets.items():
        for key in {target, _normalize_model_key(target)}:
            indexed.setdefault(key, set()).update(names)
    return indexed


def _roles_for_entry(entry, role_aliases):
    if not role_aliases:
        return []
    matched = set()
    for raw_key in (entry.get("path"), entry.get("repo")):
        if raw_key:
            matched.update(role_aliases.get(raw_key, ()))
            matched.update(role_aliases.get(_normalize_model_key(raw_key), ()))
    return sorted(matched)


def _route_aliases(name, entry, role_aliases):
    aliases = {name}
    repo = entry.get("repo")
    if isinstance(repo, str) and repo:
        aliases.add(repo)
    val = entry.get("path")
    if isinstance(val, str) and val:
        aliases.add(Path(val).name)
    for role in _roles_for_entry(entry, role_aliases):
        aliases.add(role)
    return aliases


def route_table(services, digest):
    """Stable name to route for live routes verifying `digest` (or unauthenticated when `digest` is None)."""
    table, _ = _routing_tables(services, digest)
    return table


def _routing_tables(services, digest):
    # Share locked reads across aliases and fallback scans for this refresh only.
    @lru_cache(maxsize=MAX_FALLBACK_KEYS)
    def retiring_claims(root, key):
        from .model_serving import live_claims
        return live_claims(root, key, retiring_only=True)

    table = {}
    task_workers = []
    for entry in services:
        port = entry.get("port")
        key_matches = (entry.get("api_key_sha256") is None) if digest is None else (entry.get("api_key_sha256") == digest)
        if not (entry.get("alive") and entry.get("argv_match") and key_matches
                and (entry.get("jit") or entry.get("runtime") == "tasks") and type(port) is int and 1 <= port <= 65535):
            continue
        if _is_retiring(entry, retiring_claims):
            continue
        name = public_model_name(entry["path"]) if entry.get("path") else entry.get("repo")
        if isinstance(name, str) and name:
            table[name] = None if name in table else entry
            # Existing tasks belong to workers even when their model name collides.
            if entry.get("runtime") == "tasks":
                task_workers.append(entry)
    return table, tuple(task_workers)


class FrontDoorServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    request_queue_size = 64

    def __init__(self, address, config, discover):
        self.relay_limits = RelayLimits.from_environment()
        super().__init__(address, FrontDoorHandler)
        self.config, self.discover = config, discover
        self.digest = config.get("api_key_sha256") or config.get("access_key_sha256")
        self.fleet_file = config.get("fleet_file")
        self.slots = threading.BoundedSemaphore(MAX_REQUESTS + 80)
        self.condition = threading.Condition()
        self.table, self.loaded_at = None, None
        self.task_workers = ()
        self.attempted_at = float("-inf")
        self.refreshing = self.degraded = False
        self.task_lock = threading.Lock()
        self.task_routes = OrderedDict()

    def remember_task_route(self, task_id, route):
        if not isinstance(task_id, str) or not _TASK_ID_RE.fullmatch(task_id):
            return
        identity = _task_route_identity(route)
        if identity is None:
            return
        with self.task_lock:
            self.task_routes[task_id] = identity
            self.task_routes.move_to_end(task_id)
            while len(self.task_routes) > MAX_TASK_ROUTES:
                self.task_routes.popitem(last=False)

    def cached_task_route(self, task_id):
        with self.task_lock:
            identity = self.task_routes.get(task_id)
            if identity is not None:
                self.task_routes.move_to_end(task_id)
            return identity

    def role_aliases(self):
        return _load_role_aliases(self.fleet_file)

    def routes(self, *, wait=False, refresh=False):
        table, _, _ = self.route_snapshot(wait=wait, refresh=refresh)
        return table

    def route_snapshot(self, *, wait=False, refresh=False):
        with self.condition:
            now = time.monotonic()
            elapsed = now - self.attempted_at
            interval = REFRESH_RETRY_SECONDS if refresh else REFRESH_SECONDS
            if not self.refreshing and elapsed >= interval:
                self.refreshing = True
                try:
                    threading.Thread(target=self._refresh_routes, daemon=True).start()
                except (RuntimeError, OSError):
                    # No worker will reset the flags. Keep the previous table's original expiry.
                    self.refreshing = False
                    self.degraded = True
                    self.attempted_at = now
            expired = self.table is None or now - self.loaded_at > MAX_STALE_SECONDS
            if self.refreshing and (wait or expired):
                self.condition.wait_for(lambda: not self.refreshing, timeout=REFRESH_WAIT_SECONDS)
                now = time.monotonic()
            if self.table is None or now - self.loaded_at > MAX_STALE_SECONDS:
                raise GatewayError(503, "route_discovery_unavailable", "Model route discovery is unavailable.")
            return self.table, self.task_workers, self.degraded or self.refreshing

    def _refresh_routes(self):
        table = None
        degraded = True
        try:
            found = self.discover()
            routes, task_workers = _routing_tables(found["services"], self.digest)
            degraded = bool(found.get("errors"))
            if routes or not degraded:
                table = routes
        except (OSError, ValueError, TypeError, KeyError):
            pass
        finally:
            with self.condition:
                self.attempted_at = time.monotonic()
                if table is not None:
                    self.table = table
                    self.task_workers = task_workers
                    self.loaded_at = self.attempted_at
                self.degraded = degraded
                self.refreshing = False
                self.condition.notify_all()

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


def _task_route_identity(route):
    pid, birth = route.get("pid"), route.get("process_started_at")
    if type(pid) is int and pid > 0 and isinstance(birth, str) and birth:
        return route["port"], pid, birth
    return None


def _worker_payload(path, parsed, raw, name, route):
    """Translate exactly once, always from the original client request."""
    if path != TASKS_PATH and parsed.get("model") == name and "role" not in parsed:
        return raw
    body = dict(parsed)
    body.pop("role", None)
    if path == TASKS_PATH:
        from .task_serving import submission_kind

        body.pop("model", None)
        if "task_kind" in body and "kind" not in body:
            body["kind"] = body.pop("task_kind")
        submission_kind(body, route.get("task_kinds", ()))
        return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8", errors="backslashreplace")
    else:
        body["model"] = route.get("path") or route.get("repo") or name
    return json.dumps(body).encode()


def _response_headers(fields):
    forwarded = set()
    for name, value in fields:
        canonical = FORWARDED_RESPONSE_HEADERS.get(name.lower())
        if canonical and canonical not in forwarded:
            safe = _safe_header_value(value)
            if safe is not None:
                forwarded.add(canonical)
                yield canonical, safe


class FrontDoorHandler(GatewayHandler):
    server_version = "MLX-Front-Door"

    def _task_request_parts(self):
        path = self.path.split("?", 1)[0]
        parts = path.split("/")
        # /v1/tasks/<id> -> ['', 'v1', 'tasks', '<id>']
        if len(parts) >= 4 and parts[1:3] == ["v1", "tasks"] and _TASK_ID_RE.fullmatch(parts[3]) and parts[3] not in (".", ".."):
            return parts[3], parts[4:]
        return None, None

    def _resolve_task_port(self, task_id):
        from .serve import verify_routing_receipts

        _, task_workers, incomplete = self.server.route_snapshot(wait=True)
        deadline = time.monotonic() + TASK_LOOKUP_SECONDS
        candidates = {}
        for worker in task_workers:
            identity = _task_route_identity(worker)
            if identity is None:
                incomplete = True
            else:
                candidates[identity] = worker
        try:
            verified = verify_routing_receipts(candidates.values(), deadline)
        except (TimeoutError, subprocess.TimeoutExpired) as error:
            raise GatewayError(504, "route_timeout", "Task lookup timed out.") from error
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise GatewayError(503, "route_discovery_unavailable", "Task route discovery is unavailable.") from error
        cached = self.server.cached_task_route(task_id)
        headers = self._forwarded_headers()
        for route in verified:
            port = route["port"]
            if _task_route_identity(route) == cached:
                return port
        incomplete = incomplete or len(verified) != len(candidates)
        timed_out = False
        for route in verified:
            remaining = min(5, deadline - time.monotonic())
            if remaining <= 0:
                raise GatewayError(504, "route_timeout", "Task lookup timed out.")
            port = route["port"]
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=remaining)
            reply = None
            try:
                conn.request("GET", f"/v1/tasks/{task_id}", headers=headers)
                relay = Reply(conn, self.server.relay_limits, client=self.connection)
                relay.drain(max(0, min(remaining, deadline - time.monotonic())))
                reply = relay.getresponse()
                if 200 <= reply.status < 300:
                    self.server.remember_task_route(task_id, route)
                    return port
                if reply.status != 404:
                    incomplete = True
            except ClientDisconnected:
                return None
            except TimeoutError:
                timed_out = True
            except (OSError, http.client.HTTPException):
                incomplete = True
            finally:
                if reply is not None:
                    reply.close()
                conn.close()
        if timed_out:
            raise GatewayError(504, "route_timeout", "Task lookup timed out.")
        if incomplete:
            raise GatewayError(503, "route_discovery_unavailable", "Task lookup is incomplete.")
        return None

    def do_GET(self):
        try:
            self._guard()
            if self.path == "/health":
                self._json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                role_aliases = self.server.role_aliases()
                data = []
                for name, route in sorted(self.server.routes().items()):
                    if route is None:
                        continue
                    item = {"id": name, "object": "model", "owned_by": "mlx-agent"}
                    if route.get("task_kinds"):
                        item["task_kinds"] = route["task_kinds"]
                    roles = _roles_for_entry(route, role_aliases)
                    if roles:
                        item["roles"] = roles
                    data.append(item)
                self._json(200, {"object": "list", "data": data})
            else:
                task_id, tail = self._task_request_parts()
                if task_id is not None and (tail == [] or tail == ["result"] or (len(tail) == 2 and tail[0] == "artifacts")):
                    port = self._resolve_task_port(task_id)
                    if port is None:
                        raise GatewayError(404, "task_not_found", "Unknown task ID.")
                    self._relay_direct("GET", port, self.path.split("?", 1)[0])
                else:
                    raise GatewayError(404, "not_found", "Unknown endpoint.")
        except GatewayError as error:
            if not self._client_gone():
                self._error(error)

    def do_POST(self):
        if self.path.startswith("/v1/messages?"):
            self.path = "/v1/messages"
        try:
            self._guard()
            task_id, tail = self._task_request_parts()
            is_task_cancel = task_id is not None and tail == ["cancel"]
            if self.path not in CHAT_PATHS and self.path not in TASK_PATHS and self.path != TASKS_PATH and not is_task_cancel:
                raise GatewayError(404, "not_found", "Unknown inference endpoint.")
            try:
                payload = read_bounded_body(self.headers, self.rfile, MAX_BODY)
            except BodyFramingError as error:
                raise GatewayError(error.status, error.code, str(error)) from None
            try:
                parsed = json.loads(payload) if payload else ({} if is_task_cancel else None)
            except (ValueError, UnicodeError):
                raise GatewayError(400, "invalid_body", "Expected a JSON object.") from None
            if not isinstance(parsed, dict):
                raise GatewayError(400, "invalid_body", "Expected a JSON object.")
            if is_task_cancel:
                port = self._resolve_task_port(task_id)
                if port is None:
                    raise GatewayError(404, "task_not_found", "Unknown task ID.")
                self._relay_direct("POST", port, self.path.split("?", 1)[0], payload)
                return
            _, route, forward_payload = self._route_request(parsed, payload)
            remember_task = self.path == TASKS_PATH
            self._forward_route(route, forward_payload, parsed, payload, remember_task=remember_task)
        except GatewayError as error:
            if not self._client_gone():
                self._error(error)

    def _lookup_alias(self, table, role_aliases, selector):
        if selector in table:
            return selector, table[selector]
        matches = []
        for name, route in table.items():
            if route is None:
                continue
            aliases = _route_aliases(name, route, role_aliases)
            if selector in aliases:
                matches.append((name, route))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return selector, None
        return None, None

    def _route_request(self, parsed, raw_payload, *, refresh=False):
        role_aliases = self.server.role_aliases()
        raw_model = parsed.get("model")
        raw_role = parsed.get("role")
        if raw_model is not None and not isinstance(raw_model, str):
            raise GatewayError(400, "invalid_body", "Model must be a string.")
        if "role" in parsed and not isinstance(raw_role, str):
            raise GatewayError(400, "invalid_body", "Role must be a string.")
        selector = None
        if isinstance(raw_model, str) and raw_model.strip() and raw_model.strip() not in ("auto", "default"):
            selector = raw_model.strip()
        elif isinstance(raw_role, str) and raw_role.strip():
            selector = raw_role.strip()

        task_kind_hint = (parsed.get("kind") or parsed.get("task_kind")) if self.path == TASKS_PATH else None
        if selector is None and not (isinstance(task_kind_hint, str) and task_kind_hint.strip()):
            raise GatewayError(400, "invalid_body", "Name a model or role listed at /v1/models.")

        table, _, incomplete = self.server.route_snapshot(wait=refresh, refresh=refresh)
        canonical_name, route = self._lookup_alias(table, role_aliases, selector) if selector else (None, None)
        if canonical_name is None and not refresh:
            table, _, incomplete = self.server.route_snapshot(wait=True)
            canonical_name, route = self._lookup_alias(table, role_aliases, selector) if selector else (None, None)

        if selector is None and canonical_name is None and self.path == TASKS_PATH and isinstance(task_kind_hint, str) and task_kind_hint.strip():
            hint = task_kind_hint.strip()
            kind_matches = [
                (name, item) for name, item in table.items()
                if item is not None and item.get("runtime") == "tasks" and hint in item.get("task_kinds", ())
            ]
            if len(kind_matches) == 1:
                canonical_name, route = kind_matches[0]
            elif len(kind_matches) > 1:
                raise GatewayError(409, "ambiguous_model", "More than one route serves that task kind.")

        if canonical_name is None:
            if incomplete:
                raise GatewayError(503, "route_discovery_unavailable", "Model route discovery is incomplete.")
            raise GatewayError(404, "model_not_found", "No route serves that model or role.")
        if route is None:
            raise GatewayError(409, "ambiguous_model", "More than one route serves that model or role.")

        if self.path == TASKS_PATH:
            if route.get("runtime") != "tasks":
                raise GatewayError(400, "unsupported_endpoint", "That model's route does not serve /v1/tasks.")
        else:
            typed, kind = route.get("runtime") == "tasks", TASK_PATHS.get(self.path)
            if (kind is not None) != typed or (typed and kind not in route.get("task_kinds", ())):
                raise GatewayError(400, "unsupported_endpoint", "That model's route does not serve this endpoint.")

        return canonical_name, route, _worker_payload(self.path, parsed, raw_payload, canonical_name, route)

    def _connect_port(self, port):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.connect()
            return connection
        except OSError:
            connection.close()
            raise GatewayError(503, "route_unavailable", "The model route is unavailable.") from None

    def _forwarded_headers(self):
        headers = {"Content-Type": "application/json"}
        if self.server.digest is not None:
            for name in ("Authorization", "x-api-key"):
                value = self.headers.get(name)
                if value is not None:
                    if "\r" in value or "\n" in value or "\x00" in value:
                        raise GatewayError(400, "invalid_header", "Request header contains invalid control characters.")
                    headers[name] = value
        agent_values = (self.headers.get_all("X-MLX-Agent-Id")
                        if hasattr(self.headers, "get_all") else
                        ([self.headers["X-MLX-Agent-Id"]] if self.headers.get("X-MLX-Agent-Id") is not None else None))
        if agent_values:
            if len(agent_values) > 1:
                raise GatewayError(400, "invalid_header", "Multiple X-MLX-Agent-Id headers are not allowed.")
            raw_agent = agent_values[0]
            if not isinstance(raw_agent, str) or "\r" in raw_agent or "\n" in raw_agent or "\x00" in raw_agent:
                raise GatewayError(400, "invalid_header", "X-MLX-Agent-Id contains invalid control characters.")
            cleaned_agent = raw_agent.strip()
            if cleaned_agent:
                headers["X-MLX-Agent-Id"] = cleaned_agent[:128]
        return headers

    def _relay_direct(self, method, port, path, payload=None):
        headers = self._forwarded_headers()
        connection = None
        response = None
        started = False
        try:
            connection = self._connect_port(port)
            if self._client_gone():
                return
            connection.request(method, path, payload, headers)
            response = Reply(connection, self.server.relay_limits, client=self.connection).getresponse()
            self.send_response(response.status)
            content_type = _safe_header_value(response.getheader("Content-Type", "application/json")) or "application/json"
            self.send_header("Content-Type", content_type)
            for name, value in _response_headers(response.getheaders()):
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            started = True
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except ClientDisconnected:
            pass
        except TimeoutError:
            if not started and not self._client_gone():
                raise GatewayError(504, "route_timeout", "The model route reply timed out.") from None
        except (OSError, http.client.HTTPException):
            if not started and not self._client_gone():
                raise GatewayError(503, "route_unavailable", "The model route is unavailable.") from None
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()

    def _forward_route(self, route, payload, parsed, raw_payload, *, remember_task=False):
        headers = self._forwarded_headers()
        connection = None
        response = None
        started = False
        try:
            try:
                connection = self._connect_port(route["port"])
            except GatewayError:
                if self._client_gone():
                    return
                _, refreshed_route, payload = self._route_request(parsed, raw_payload, refresh=True)
                if refreshed_route["port"] == route["port"]:
                    raise
                route = refreshed_route
                connection = self._connect_port(route["port"])
            if self._client_gone():
                return
            connection.request("POST", self.path, payload, headers)
            response = Reply(connection, self.server.relay_limits, client=self.connection).getresponse()
            buffered_body = None
            if remember_task and 200 <= response.status < 300:
                buffered_body = response.read(MAX_BODY + 1)
                if len(buffered_body) > MAX_BODY:
                    raise GatewayError(502, "task_response_limit", "The task receipt exceeded the response limit.")
                try:
                    submitted = json.loads(buffered_body)
                    task_id = submitted.get("id") or submitted.get("task_id") if isinstance(submitted, dict) else None
                    if task_id:
                        self.server.remember_task_route(task_id, route)
                except (ValueError, UnicodeError):
                    pass
            self.send_response(response.status)
            content_type = _safe_header_value(response.getheader("Content-Type", "application/json")) or "application/json"
            self.send_header("Content-Type", content_type)
            if buffered_body is not None:
                self.send_header("Content-Length", str(len(buffered_body)))
            if response.status == 401:
                self.send_header("WWW-Authenticate", "Bearer")
            for name, value in _response_headers(response.getheaders()):
                self.send_header(name, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            started = True
            if buffered_body is not None:
                self.wfile.write(buffered_body)
                self.wfile.flush()
            else:
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except ClientDisconnected:
            pass
        except TimeoutError:
            if not started and not self._client_gone():
                raise GatewayError(504, "route_timeout", "The model route reply timed out.") from None
        except (OSError, http.client.HTTPException):
            if not started and not self._client_gone():
                raise GatewayError(503, "route_unavailable", "The model route is unavailable.") from None
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()


def key_configuration(api_key_file, api_key_sha256):
    """Resolve exactly one router key source before opening a listener."""
    from .inference_auth import configuration_digest

    try:
        digest = configuration_digest(key_file=api_key_file, key_sha256=api_key_sha256)
        if digest is None:
            raise ValueError("Missing key source.")
    except (OSError, ValueError):
        raise FrontDoorError("front_door_key_unavailable", "The front door API key is unavailable.",
                             "Pass an owned private key file or a lowercase SHA-256 key digest.") from None
    if api_key_file is not None:
        return {"access_key_file": str(Path(api_key_file).absolute()), "access_key_sha256": digest}
    return {"api_key_sha256": digest}


def _listen(args, parent):
    """Bind the listener, naming the startup step that failed."""
    from .service_registry import discover_services
    if args.watch_parent and parent <= 1:
        raise FrontDoorError("front_door_parent_unavailable", "--watch-parent requires a live parent.",
                             "Start the front door from the process that owns it.")
    config = {} if getattr(args, "open_loopback", False) else key_configuration(args.api_key_file, args.api_key_sha256)
    if getattr(args, "fleet_file", None):
        fleet = Path(args.fleet_file).absolute()
        if fleet.is_symlink():
            raise FrontDoorError("front_door_invalid_fleet", "Refusing a symbolic-link fleet file.",
                                 "Pass a regular fleet configuration file.")
        config["fleet_file"] = str(fleet)
    receipts = [str(Path(value).absolute()) for value in args.receipts_dir]
    try:
        return FrontDoorServer(("127.0.0.1", args.port), config,
                               lambda: discover_services(receipts, routing_only=True))
    except ValueError as error:
        raise FrontDoorError("front_door_invalid_limits", str(error), "Correct the relay timeout settings.") from None
    except OSError:
        raise FrontDoorError("front_door_port_unavailable", "Port {} is unavailable on 127.0.0.1.".format(args.port),
                             "Choose another port or stop the process using it.") from None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mlx-agent serve front-door", description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    key = parser.add_mutually_exclusive_group(required=True)
    key.add_argument("--api-key-file")
    key.add_argument("--api-key-sha256")
    key.add_argument("--open-loopback", action="store_true")
    parser.add_argument("--receipts-dir", action="append", default=[])
    parser.add_argument("--fleet-file")
    parser.add_argument("--watch-parent", action="store_true", help="stop when the launching process exits")
    parser.add_argument("--json", action="store_true", help="print one result when listening or when startup fails")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    from .contracts import ResultEnvelope
    parent = os.getppid()
    try:
        server = _listen(args, parent)
    except FrontDoorError as error:
        if not args.json:
            raise
        print(json.dumps(ResultEnvelope.fail(OPERATION, error.code, str(error), error.remediation).to_dict(), indent=2))
        return 2

    def watch_parent():
        while os.getppid() == parent:
            time.sleep(.25)
        server.shutdown()

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
        if args.watch_parent:
            threading.Thread(target=watch_parent, daemon=True).start()
        if args.json:
            # The listener already accepts connections; a host reads this line as readiness.
            print(json.dumps(ResultEnvelope.ok(OPERATION, {
                "state": "listening", "port": args.port, "api_base": "http://127.0.0.1:{}/v1".format(args.port),
                "pid": os.getpid()}).to_dict()), flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0
