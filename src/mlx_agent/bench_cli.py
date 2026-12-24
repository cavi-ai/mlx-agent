"""Bench command runners. Argparse stays in cli.py."""

import json
import os
from pathlib import Path

from .contracts import ResultEnvelope

_BENCH_RUNTIMES = ("ollama", "lmstudio", "mlx_lm", "mlx-vlm", "litellm", "strata", "splash")
_MLX_LM_BENCH_REPO = "mlx-community/Qwen3-0.6B-4bit"

_BENCH_ORIGINS = {"ollama": "http://127.0.0.1:11434", "lmstudio": "http://127.0.0.1:1234",
                  "mlx-vlm": "http://127.0.0.1:8083", "mlx_lm": "http://127.0.0.1:8080", "litellm": "http://127.0.0.1:4000",
                  "strata": "http://127.0.0.1:8084", "splash": "http://127.0.0.1:8086"}


def _bench_runtime_client(name, base_url=None, *, api_key_file=None):
    from .verification import LMStudioRuntimeClient, MLXVLMRuntimeClient, OllamaRuntimeClient, OpenAICompatibleRuntimeClient
    if name not in _BENCH_ORIGINS:
        raise ValueError("unsupported bench runtime: {0}".format(name))
    origin = base_url or _BENCH_ORIGINS[name]
    if api_key_file is not None:
        if not base_url or name == "ollama":
            raise ValueError("--api-key-file requires an explicit OpenAI-compatible loopback --base-url")
        return OpenAICompatibleRuntimeClient(name, origin, api_key_file=api_key_file)
    if name == "ollama":
        return OllamaRuntimeClient(base_url=origin)
    if name == "lmstudio":
        return LMStudioRuntimeClient(base_url=origin)
    if name == "mlx-vlm":
        return MLXVLMRuntimeClient(base_url=origin)
    return OpenAICompatibleRuntimeClient(name, origin)


def _require_unloaded_jit(origin, receipts_dir):
    """A cold measurement needs an owned JIT endpoint at the origin whose model is unloaded."""
    from urllib.parse import urlsplit
    from .bench import BenchError
    from .serve import status_serve
    port = urlsplit(origin).port
    entry = next((item for item in status_serve(receipts_dir) if item["port"] == port and item.get("jit")), None)
    if entry is None:
        raise BenchError("jit_required", "No owned JIT endpoint serves port {0}.".format(port),
                         "Point --base-url at a serve start --jit endpoint and pass its --receipts-dir.")
    if entry.get("model_state") != "unloaded":
        raise BenchError("model_loaded", "The endpoint model is {0}, not unloaded.".format(entry.get("model_state")),
                         "Run serve unload --port {0} first.".format(port))


def run_bench(arguments):
    from .bench import BenchError, measure_runtime
    from .host import HostInventory
    from .verification import _http_json_get
    operation = "bench-{0}".format(arguments.bench_command)
    try:
        if arguments.bench_command == "coding":
            return _run_coding_bench(arguments)
        if arguments.bench_command == "aggregate":
            from .bench import aggregate_exports

            exports_dir = Path(arguments.exports)
            if not exports_dir.is_dir():
                raise BenchError(
                    "invalid_arguments",
                    "The exports directory does not exist: {0}".format(arguments.exports),
                    "Point --exports at a directory of bench export .jsonl files.",
                )
            files = sorted(exports_dir.glob("*.jsonl"))
            aggregate = aggregate_exports(files)
            if arguments.out:
                destination = Path(arguments.out)
                content = (json.dumps(aggregate, indent=2, sort_keys=True) + "\n").encode("utf-8")
                destination.write_bytes(content)
            data = {
                "entries": aggregate["entries"],
                "sources": len(files),
                "written": str(arguments.out) if arguments.out else None,
            }
            result = ResultEnvelope.ok(operation, data)
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Aggregate: {0} entries from {1} export file(s){2}".format(
                    len(aggregate["entries"]), len(files),
                    " -> {0}".format(arguments.out) if arguments.out else "",
                ))
            return 0
        from .bench import validate_workload
        repo = arguments.repo
        if repo is None:
            if arguments.runtime != "mlx_lm":
                raise ValueError("--repo is required for {0}".format(arguments.runtime))
            repo = _MLX_LM_BENCH_REPO
        validate_workload(arguments.workload, arguments.runs, arguments.concurrency)
        if arguments.export and arguments.workload != "chat":
            raise ValueError("--export records the chat workload only")
        client = _bench_runtime_client(arguments.runtime, arguments.base_url, api_key_file=arguments.api_key_file)
        if arguments.workload == "cold":
            _require_unloaded_jit(arguments.base_url or _BENCH_ORIGINS[arguments.runtime], arguments.receipts_dir)
        chip = None
        ram = None
        try:
            host, _ = HostInventory.inspect(_http_json_get)
            ram = host.ram_gb
            chip = host.chip
        except Exception:
            chip = None
        measurement = measure_runtime(
            repo,
            client,
            runs=arguments.runs,
            gen_tokens=arguments.gen_tokens,
            timeout=arguments.timeout,
            chip=chip,
            workload=arguments.workload,
            concurrency=arguments.concurrency,
            seed=arguments.seed, turns=arguments.turns, ttft_budget_ms=arguments.ttft_budget_ms,
            latency_budget_ms=arguments.latency_budget_ms, host_ram_gib=ram,
        )
        # Runtime-measured evidence is the chat probe; other workloads are diagnostics.
        evidence = measurement.to_evidence(role=arguments.role).to_dict() if arguments.workload == "chat" else None
        data = {"measurement": measurement.to_dict(), "evidence": evidence}
        if arguments.base_url:
            data["base_url"] = arguments.base_url
        if arguments.export:
            from . import __version__
            from .bench import append_export, export_record

            destination = append_export(
                arguments.export, export_record(measurement, __version__)
            )
            data["exported"] = str(destination)
        result = ResultEnvelope.ok(operation, data)
        if arguments.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print("Bench: {0} on {1} ({2} runs{3})".format(
                measurement.repo, measurement.runtime, measurement.runs,
                "" if arguments.workload == "chat" else ", {0} workload".format(arguments.workload)
            ))
            ttft = "{0} ms".format(measurement.ttft_ms) if measurement.ttft_ms is not None else "n/a"
            prefill = (
                "{0} tok/s".format(measurement.prefill_toks)
                if measurement.prefill_toks is not None
                else "n/a"
            )
            decode = (
                "{0} tok/s (spread {1}%)".format(measurement.decode_toks, measurement.spread_pct)
                if measurement.decode_toks is not None else "n/a"
            )
            end_to_end = (
                "{0} tok/s".format(measurement.end_to_end_toks)
                if measurement.end_to_end_toks is not None else "n/a"
            )
            print("  decode:  {0}".format(decode))
            print("  ttft:    {0}".format(ttft))
            print("  prefill: {0}".format(prefill))
            print("  end-to-end: {0}".format(end_to_end))
            print("  method:  {0}".format(measurement.measurement_method))
            if arguments.workload != "chat":
                details = measurement.to_dict()
                if arguments.workload in ("replay", "mixed", "system-prefix"):
                    print("  replay: " + json.dumps(details["replay"], sort_keys=True))
                for label, key, unit in (("first ttft", "first_ttft_ms", " ms"), ("cached", "cached_tokens", " tokens"),
                                         ("prompt", "prompt_tokens", " tokens"), ("aggregate", "aggregate_end_to_end_toks", " tok/s")):
                    if details.get(key) is not None:
                        print("  {0:<8} {1}{2}".format(label + ":", details[key], unit))

        return 0
    except BenchError as error:
        if arguments.bench_command == "run" and arguments.repo is None and error.code == "model_not_serving":
            error = BenchError(error.code, "MLX-LM is not serving {0}.".format(_MLX_LM_BENCH_REPO),
                               "Pass --repo with a model ID advertised by the runtime.")
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (TypeError, ValueError) as error:
        result = ResultEnvelope.fail(
            operation,
            "invalid_arguments",
            str(error),
            "Correct the bench arguments and retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("bench failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _run_coding_bench(arguments):
    from .coding_bench import run_coding_workload, validate_coding_bounds
    validate_coding_bounds(arguments.gen_tokens, arguments.timeout)
    if arguments.timeout < 1:
        raise ValueError("coding timeout must be at least one second")
    # Reserve the trace before inference so an existing file cannot waste a run
    # or be overwritten. The mode applies even under a permissive umask.
    trace = None
    if arguments.out:
        try:
            descriptor = os.open(arguments.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            trace = os.fdopen(descriptor, "w", encoding="utf-8")
        except OSError as error:
            raise ValueError("Cannot create the coding trace: {0}".format(error)) from error
    try:
        data = run_coding_workload(arguments.repo, _bench_runtime_client(arguments.runtime, arguments.base_url),
                                   gen_tokens=arguments.gen_tokens, timeout=arguments.timeout)
        if trace:
            json.dump(data, trace, indent=2)
            trace.write("\n")
    finally:
        if trace:
            trace.close()
    data = {key: value for key, value in data.items() if key != "transcript"}
    data["trace"] = arguments.out
    result = ResultEnvelope.ok("bench-coding", data)
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print("Coding workload: {0}; {1} request(s), {2} ms".format(data["reason"], len(data["turns"]), data["elapsed_ms"]))
        for turn in data["turns"]:
            print("  {0}: {1} ms; cached tokens: {2} ({3})".format(
                turn["name"], turn["elapsed_ms"], turn["cached_tokens"], turn["cache_source"] or "unknown"))
    return 0 if data["quality_passed"] else 1
