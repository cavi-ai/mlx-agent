"""Discover model provider routes for live mlx-agent chat endpoints."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import sys
import time

from .inference_runner import InferenceError
from .jit_serve import public_model_name

CHAT_RUNTIMES = ("mlx_lm", "mlx-vlm", "strata", "splash")


def _list_model_rows(port, secret, timeout):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        headers = {"Authorization": "Bearer " + secret} if secret is not None else {}
        connection.request("GET", "/v1/models", headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            return []
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            return []
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get("object") != "list" or not isinstance(value.get("data"), list):
            return []
        return [row for row in value["data"] if isinstance(row, dict)]
    except (OSError, ValueError, http.client.HTTPException):
        return []
    finally:
        connection.close()


def _front_door_models(url, secret, discover):
    """Authenticate one explicitly selected loopback front door before listing models."""
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1", url or "")
    if not match or int(match.group(1)) > 65535 or not isinstance(secret, str):
        return []
    try:
        token = secret.encode("ascii")
    except UnicodeEncodeError:
        return []
    if not 1 <= len(token) <= 512 or any(value < 33 or value > 126 for value in token):
        return []
    rows = _list_model_rows(int(match.group(1)), secret, timeout=5)
    if not rows:
        return []
    from .front_door import route_table
    try:
        hints = route_table(discover().get("services", []), hashlib.sha256(token).hexdigest())
    except (OSError, ValueError, TypeError, KeyError):
        hints = {}
    counts = {}
    for row in rows:
        if isinstance(row.get("id"), str) and row["id"]:
            counts[row["id"]] = counts.get(row["id"], 0) + 1
    models = []
    for row in rows:
        name = row.get("id")
        if (not isinstance(name, str) or not name or counts[name] != 1
                or row.get("object") != "model" or row.get("owned_by") != "mlx-agent"
                or "task_kinds" in row):
            continue
        if name in hints and (hints[name] is None or hints[name].get("runtime") not in CHAT_RUNTIMES):
            continue
        runtime = hints[name]["runtime"] if name in hints else "front_door"
        models.append({"id": name, "runtime": runtime, "settings": {"baseURL": url, "apiKey": secret}})
    return sorted(models, key=lambda item: item["id"])


def provider_models(discover=None, key=None):
    """List direct chat endpoints or routes from an explicitly selected front door."""
    if discover is None:
        from .service_registry import discover_services as discover
    if "MLX_AGENT_FRONT_DOOR_URL" in os.environ or "MLX_AGENT_FRONT_DOOR_KEY" in os.environ:
        return _front_door_models(os.environ.get("MLX_AGENT_FRONT_DOOR_URL"),
                                  os.environ.get("MLX_AGENT_FRONT_DOOR_KEY"), discover)
    if key is None:
        from .served import _key as key
    services = discover().get("services", [])
    catalog_deadline = time.monotonic() + 5
    table = {}
    for service in services:
        port = service.get("port")
        runtime = service.get("runtime")
        if not (service.get("alive") and service.get("argv_match") and runtime in CHAT_RUNTIMES
                and type(port) is int and 1 <= port <= 65535):
            continue
        path = service.get("path")
        has_path = isinstance(path, str) and bool(path)
        base = "http://127.0.0.1:{0}/v1".format(port)
        endpoint = service.get("endpoint")
        if not has_path and not (isinstance(endpoint, dict) and endpoint.get("api_base") == base):
            continue
        # Direct Splash advertises its own ID and limits. JIT aliases belong to the gateway.
        use_path_id = has_path and (runtime != "splash" or service.get("jit"))
        unkeyed = (isinstance(endpoint, dict) and endpoint.get("auth_required") is False
                   and service.get("api_key_sha256") is None)
        try:
            secret = None if unkeyed else key(service)
        except InferenceError:
            if use_path_id:
                table[public_model_name(path)] = None
            continue
        settings = {"baseURL": base}
        if secret is not None:
            settings["apiKey"] = secret
        if use_path_id:
            rows = [{"id": public_model_name(path), "object": "model"}]
        else:
            remaining = catalog_deadline - time.monotonic()
            if remaining <= 0:
                continue
            rows = _list_model_rows(port, secret, timeout=remaining)
        for row in rows:
            name = row.get("id")
            if not isinstance(name, str) or not name or row.get("object") != "model" or "task_kinds" in row:
                continue
            model = {"id": name, "runtime": runtime, "settings": settings}
            context_window = row.get("max_model_len") or row.get("context_length")
            if type(context_window) is int and context_window > 0:
                model["contextWindow"] = context_window
            if row.get("vision") is True:
                model["vision"] = True
            table[name] = None if name in table else model
    return [row for _, row in sorted(table.items()) if row is not None]


def main():
    json.dump({"models": provider_models()}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
