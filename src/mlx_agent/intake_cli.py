"""Intake command runners. Argparse stays in cli.py."""

import json

from .contracts import ResultEnvelope


def _emit_serve_result(result, as_json, human=None):
    from .cli import _emit_serve_result as emit
    return emit(result, as_json, human)


def _intake_resolve_human(payload):
    reasons = " ({0})".format(", ".join(payload["reasons"])) if payload["reasons"] else ""
    lines = ["{0}: {1}{2}".format(payload["source"]["repo"], payload["verdict"], reasons)]
    if payload["backend"]:
        lines.append("  backend: {0} ({1})".format(
            payload["backend"], "installed" if payload["backend_installed"] else "not installed"
        ))
    features = payload.get("mlx_lm_features")
    if features:
        lines.append("  MLX-LM " + ", ".join(f"{name}={features[name]}" for name in
                                            ("loader", "private_transport", "thinking", "shared_prefix")))
    task = payload.get("task")
    if task:
        lines.append("  task: {0} [{1}] via {2}".format(task["type"], ", ".join(task["use_cases"]), task["source"]))
    for component in payload["components"]:
        if component["matches"]:
            match = component["matches"][0]
            target = "{0} {1} ({2})".format(match["backend"], match["module"], match["match"])
        else:
            target = "no MLX implementation"
        lines.append("  {0}: {1} -> {2}".format(component["role"], component["model_type"], target))
    if payload["mlx_conversions"]:
        lines.append("  MLX conversions on the Hub:")
        for entry in payload["mlx_conversions"]:
            lines.append("    {0} ({1} downloads)".format(entry["repo"], entry["downloads"]))
    for warning in payload["warnings"]:
        lines.append("  warning: {0}".format(warning))
    return "\n".join(lines)


def run_intake(arguments):
    from .intake import resolve as intake_resolve
    from .intake_fetch import FetchError, plan_fetch, start_fetch, status_fetch
    from .intake_source import IntakeSourceError
    from .port_analysis import PortAnalysisError, analyze as port_analyze
    from .port_plan import draft_port_plan
    operation = "intake-{0}".format(arguments.intake_command)
    try:
        if arguments.intake_command == "resolve":
            payload = intake_resolve(arguments.source, revision=arguments.revision)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, payload), arguments.json,
                human=_intake_resolve_human(payload),
            )
        if arguments.intake_command == "status":
            jobs = status_fetch(arguments.receipts_dir)
            return _emit_serve_result(ResultEnvelope.ok(operation, {"jobs": jobs}), arguments.json)
        if arguments.intake_command == "fetch":
            from .fetch_storage import default_root
            from .source_evidence import immutable_revision
            storage = arguments.storage_root
            if arguments.local_dir:
                from .intake_source import parse_hf_source
                requested_revision = arguments.revision or parse_hf_source(arguments.source)["revision"]
                if not immutable_revision(requested_revision):
                    raise FetchError("immutable_revision_required", "A local model destination requires an immutable resolved commit.",
                                     "Resolve the source, then pass its resolved_revision through --revision.")
                if arguments.hf_cache:
                    raise FetchError("invalid_arguments", "A managed destination cannot copy a shared Hugging Face cache.",
                                     "Use the existing cache in place, or omit --hf-cache for source-admitted managed storage.")
                if storage is None:
                    storage = default_root()
            plan = plan_fetch(arguments.source, revision=arguments.revision, file=arguments.file, additional_files=arguments.additional_file,
                              hf_cache=arguments.hf_cache, local_dir=arguments.local_dir,
                              model_type=arguments.model_type, downloads_dir=arguments.downloads_dir, storage_root=storage)
            outcome = start_fetch(plan, receipts_dir=arguments.receipts_dir,
                                  confirm=arguments.confirm, preview_hash=arguments.preview_hash)
            if outcome["status"] == "preview":
                result = ResultEnvelope.ok(operation, {"plan": plan, "requires_confirmation": True})
                if arguments.json:
                    print(json.dumps(result.to_dict(), indent=2))
                else:
                    print("Fetch plan: {0} {1}; preview_hash: {2}".format(
                        plan["repo"], plan["file"] or "(snapshot)", plan["preview_hash"]))
                    print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
                return 2
            return _emit_serve_result(ResultEnvelope.ok(operation, outcome), arguments.json)
        if arguments.intake_command == "port-analysis":
            payload = port_analyze(arguments.source, revision=arguments.revision)
            return _emit_serve_result(ResultEnvelope.ok(operation, payload), arguments.json)
        if arguments.intake_command == "port-plan":
            if not 1024 <= arguments.context_tokens <= 1048576 or not 256 <= arguments.max_tokens <= 32768:
                raise ValueError("--context-tokens must be 1024..1048576 and --max-tokens 256..32768")
            result = draft_port_plan(
                arguments.source, arguments.endpoint, arguments.model, revision=arguments.revision,
                context_tokens=arguments.context_tokens, max_tokens=arguments.max_tokens,
                out_dir=arguments.out_dir,
            )
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json,
                human="port plan draft written: {0}".format(result["path"]),
            )
        raise ValueError("unknown intake command")
    except IntakeSourceError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except PortAnalysisError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except FetchError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation, "intake_failed", str(error),
            "Check the pasted link and your network, then retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("intake failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2
