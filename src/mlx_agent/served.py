"""Run a convert verb on a typed endpoint that already serves the same model, so the model loads once."""

import hashlib
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .inference_runner import InferenceError

TERMINAL = ("succeeded", "failed", "cancelled")
POLL_SECONDS = 0.5
DEFAULT_QUEUE_TIMEOUT_SECONDS = 600
# convert verb -> (task kind, CLI argument names that are task parameters)
VERBS = {
    "speak": ("speak", ("text", "voice", "speed", "lang_code", "ref_audio", "ref_text",
                        "instruct", "temperature", "top_p", "seed")),
    "music": ("music_generation", ("caption", "lyrics", "duration", "steps", "seed", "bpm", "time_signature",
                                   "reference", "key", "keep_caption", "guidance", "shift", "planner_mode",
                                   "planner_temp", "language", "lora", "task", "source", "cover_strength",
                                   "repaint_start", "repaint_end", "tracks")),
    "generate": ("image_generation", ("prompt", "width", "height", "steps", "seed")),
    "video": ("video_generation", ("prompt", "width", "height", "frames", "steps", "seed", "fps", "denoiser_cache",
                                   "cache_memory_mib", "image", "audio", "audio_start")),
    "mesh": ("mesh_generation", ("steps", "seed", "resolution", "guidance", "max_faces", "denoiser_cache",
                                 "cache_memory_mib", "ss_steps", "slat_steps", "tex_steps", "ss_guidance",
                                 "slat_guidance", "tex_guidance", "no_texture", "decimate_aggression")),
}
REMEDIATION = {
    "model_busy": "The served model is running another job; wait for it to finish and retry.",
    "queue_full": "The served model queue is full; wait for queued jobs to drain and retry.",
}


def execution_limit(kind):
    """Seconds an endpoint lets one job of this kind run: its backend runner's default timeout."""
    from . import describe, generate, mesh, music, separate, speak, transcribe, video
    modules = {"speak": speak, "music_generation": music, "image_generation": generate,
               "video_generation": video, "image_understanding": describe, "video_understanding": describe,
               "mesh_generation": mesh, "source_separation": separate, "transcribe": transcribe}
    return modules[kind].DEFAULT_TIMEOUT_SECONDS


def request(verb, arguments):
    """The task kind and its parameters for a convert verb, taken from the CLI arguments."""
    if verb == "describe":
        media = "video" if arguments.video else "image"
        names = ("prompt", "max_tokens", "temperature", "max_pixels") + (("fps",) if media == "video" else ())
        parameters = {name: getattr(arguments, name) for name in names}
        parameters[media + "_path"] = str(Path(getattr(arguments, media)).expanduser().resolve())
        kind = media + "_understanding"
    elif verb == "mesh":
        kind, names = VERBS[verb]
        parameters = {name: getattr(arguments, name, None) for name in names}
        if not parameters.get("no_texture"):
            parameters.pop("no_texture", None)
        parameters["image_path"] = str(Path(arguments.image).expanduser().absolute())
        if getattr(arguments, "view", None):
            parameters["views"] = [str(Path(path).expanduser().absolute()) for path in arguments.view]
        if getattr(arguments, "guide", None) is not None:
            parameters["guide"] = str(Path(arguments.guide).expanduser().absolute())
        if getattr(arguments, "bbox", None) is not None:
            parameters["bbox"] = list(arguments.bbox)
    else:
        kind, names = VERBS[verb]
        parameters = {name: getattr(arguments, name, None) for name in names}
        if verb == "music":
            if not parameters.get("keep_caption"):
                parameters.pop("keep_caption", None)
            if parameters.get("task") == "text2music":
                parameters.pop("task", None)
            if parameters.get("tracks") is None:
                cli_tracks = getattr(arguments, "track", None)
                if cli_tracks:
                    parameters["tracks"] = list(cli_tracks)
        if verb == "video":
            for name in ("image", "audio"):
                if parameters[name] is not None:
                    parameters[name] = str(Path(parameters[name]).expanduser().absolute())
    return kind, {name: value for name, value in parameters.items() if value is not None}


def endpoint(model, kind, discover=None):
    """The live typed endpoint bound to this model directory that advertises this kind, or None."""
    if discover is None:
        from .service_registry import discover_ownership as discover
    wanted = Path(model).expanduser().resolve()
    try:
        services = discover()["services"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for service in services:
        try:
            if (service.get("runtime") == "tasks" and service.get("alive") and service.get("argv_match")
                    and kind in (service.get("task_kinds") or ()) and Path(service["path"]).resolve() == wanted):
                return service
        except (OSError, TypeError, KeyError):
            continue
    return None


def _key(service):
    from .serve import receipts_root
    from .serving_access import read_access_key
    from .workflow_sets import _private_json
    try:
        config = _private_json(receipts_root(service["receipts_dir"]) / "{0}.jit-config.json".format(service["port"]))
        if config.get("access_key_file") is None:
            if config.get("api_key_sha256") is None:
                return None
            raise ValueError("no key file")
        return read_access_key(config["access_key_file"], config.get("api_key_sha256"))[0]
    except (OSError, ValueError, KeyError) as error:
        raise InferenceError(
            "endpoint_key_unavailable",
            "The model is served on port {0}, but its access key is unreadable: {1}".format(service["port"], error),
            "Run as the endpoint's owner, or stop that endpoint before running the model locally.",
        ) from None


def _open(port, key, method, path, body=None, timeout=30):
    from .inference_auth import loopback_opener
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = None if body is None else json.dumps(body).encode()
    call = urllib.request.Request("http://127.0.0.1:{0}{1}".format(port, path), data=data, headers=headers,
                                  method=method)
    try:
        return loopback_opener().open(call, timeout=timeout)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error)["error"]
            code, message = str(detail["code"]), str(detail["message"])
        except (ValueError, KeyError, TypeError):
            code, message = "endpoint_failed", "The model endpoint answered HTTP {0}.".format(error.code)
        raise InferenceError(code, message, REMEDIATION.get(code, "Inspect the endpoint with serve discover.")) from None
    except OSError as error:
        raise InferenceError("endpoint_unavailable", "The model endpoint on port {0} did not answer: {1}".format(port, error),
                             "Inspect the endpoint with serve discover.") from None


def _json(port, key, method, path, body=None):
    with _open(port, key, method, path, body) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise InferenceError("endpoint_failed", "The model endpoint returned an invalid answer.",
                             "Inspect the endpoint with serve discover.")
    return value


def _download(port, key, identifier, out, reference):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    digest, size = hashlib.sha256(), 0
    with _open(port, key, "GET", "/v1/tasks/{0}/artifacts/output".format(identifier), timeout=120) as response:
        descriptor = os.open(out, flags, 0o644)
        # out is new; every unsuccessful exit removes it.
        try:
            with os.fdopen(descriptor, "wb") as target:
                for chunk in iter(lambda: response.read(65536), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    if size > reference.get("bytes", -1):
                        raise InferenceError("artifact_changed", "The served output exceeds its recorded size.",
                                             "Run the job again.")
                    target.write(chunk)
            if size != reference.get("bytes") or digest.hexdigest() != reference.get("sha256"):
                raise InferenceError("artifact_changed", "The served output does not match its recorded digest.",
                                     "Run the job again.")
        except (OSError, http.client.HTTPException) as error:
            Path(out).unlink(missing_ok=True)
            raise InferenceError("artifact_incomplete",
                                 "The served output stopped after {0} bytes: {1}".format(size, error),
                                 "Run the job again.") from None
        except BaseException:
            Path(out).unlink(missing_ok=True)
            raise


def _is_queued(record):
    if record.get("state") != "starting":
        return False
    queue = record.get("queue")
    if not isinstance(queue, dict):
        return False
    position = queue.get("position")
    return type(position) is int and position > 0


def run(service, kind, parameters, out, timeout, clock=time.monotonic, sleep=time.sleep, queue_timeout=None):
    """Submit one job to the endpoint, wait for it, and write its output artifact to out.

    Queue wait time is tracked separately so waiting behind other callers does not
    consume active execution_limit(kind) timeout budget."""
    port = service["port"]
    limit = execution_limit(kind)
    if timeout > limit:
        raise InferenceError(
            "served_timeout_limit",
            "The model is served on port {0}, which stops {1} jobs after {2} s; --timeout is {3} s.".format(
                port, kind, limit, timeout),
            "Use --timeout {0} or less, or stop that endpoint before running the model locally.".format(limit),
        )
    key = _key(service)
    queue_budget = max(timeout, DEFAULT_QUEUE_TIMEOUT_SECONDS) if queue_timeout is None else queue_timeout
    queue_deadline = clock() + queue_budget
    record = _json(port, key, "POST", "/v1/tasks", {"kind": kind, "parameters": parameters})
    identifier = record["id"]
    active_deadline = None if _is_queued(record) else clock() + timeout
    while record["state"] not in TERMINAL:
        if active_deadline is None:
            if not _is_queued(record):
                active_deadline = clock() + timeout
            elif clock() >= queue_deadline:
                _json(port, key, "POST", "/v1/tasks/{0}/cancel".format(identifier), {})
                raise InferenceError("served_queue_timeout",
                                     "The served job waited in queue more than {0} s and was cancelled.".format(queue_budget),
                                     "Wait for the endpoint queue to drain and retry.")
        if active_deadline is not None and clock() >= active_deadline:
            _json(port, key, "POST", "/v1/tasks/{0}/cancel".format(identifier), {})
            raise InferenceError("served_timeout", "The served job exceeded {0} s and was cancelled.".format(timeout),
                                 "Raise --timeout or lower the job size.")
        sleep(POLL_SECONDS)
        record = _json(port, key, "GET", "/v1/tasks/{0}".format(identifier))
        if active_deadline is None and record["state"] not in TERMINAL and not _is_queued(record):
            active_deadline = clock() + timeout
    if record["state"] != "succeeded":
        error = record.get("error") if isinstance(record.get("error"), dict) else {}
        raise InferenceError(str(error.get("code", "task_" + record["state"])),
                             str(error.get("message", "The served job ended {0}.".format(record["state"]))),
                             "Inspect the job with the endpoint's task status.")
    outcome = _json(port, key, "GET", "/v1/tasks/{0}/result".format(identifier))
    result = outcome.get("result")
    if result is None:
        result = _json(port, key, "GET", "/v1/tasks/{0}/artifacts/result".format(identifier))
    if out is not None:
        _download(port, key, identifier, out, result["output_artifact"])
    value = {name: item for name, item in result.items() if name != "output_artifact"}
    if out is not None:
        value["path"] = str(out)
    value["served"] = {"port": port, "task_id": identifier}
    return value
