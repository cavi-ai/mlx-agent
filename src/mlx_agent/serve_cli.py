"""Serve command runners. Argparse stays in cli.py."""

import http.client
import json
import os
import sys
from pathlib import Path

from .contracts import ResultEnvelope
from .envelopes import _emit_serve_result, _receipt_data


def _splash_tuning(arguments):
    from .splash_runtime import TUNING
    return {key: getattr(arguments, key) for key in TUNING if getattr(arguments, key) is not None}



def _memory_arguments(arguments):
    from .memory_policy import from_cli
    return from_cli(arguments)


def _run_tailnet(arguments):
    import hmac
    import sys
    import uuid
    from . import tailnet
    operation = "serve-tailnet-{}".format(arguments.tailnet_command)
    parent = os.getppid()
    emitted = False
    try:
        if arguments.tailnet_command == "status":
            data = tailnet.status()
        elif arguments.tailnet_command == "stop":
            expected = str(uuid.UUID(arguments.expected_share_id)) if arguments.expected_share_id else None
            data = tailnet.stop(expected)
        else:
            if arguments.preview_hash and not arguments.confirm:
                raise ValueError("--preview-hash requires --confirm.")
            if arguments.watch_parent and (not arguments.confirm or parent <= 1):
                raise ValueError("--watch-parent requires a confirmed session with a live parent.")
            if arguments.share_id and not arguments.confirm:
                raise ValueError("--share-id requires --confirm.")
            if arguments.share_id:
                uuid.UUID(arguments.share_id)
            data, binding, binary = tailnet.preview(arguments.port, arguments.https_port, arguments.receipts_dir)
            if arguments.confirm:
                if not arguments.preview_hash or not hmac.compare_digest(arguments.preview_hash, data["preview_hash"]):
                    raise tailnet.TailnetError("tailnet_preview_changed", "The reviewed sharing preview changed.", "Preview sharing again.")
            elif arguments.json:
                if arguments.preview_hash:
                    raise ValueError("--preview-hash requires --confirm.")
                return _emit_serve_result(ResultEnvelope.ok(operation, data), True)
            else:
                if not sys.stdin.isatty():
                    raise ValueError("Interactive sharing requires a terminal.")
                print(json.dumps(data, indent=2))
                if input("Share this endpoint with the tailnet? [y/N] ").strip().lower() not in ("y", "yes"):
                    return 0
            def ready(value):
                nonlocal emitted
                emitted = True
                if arguments.json:
                    print(json.dumps(ResultEnvelope.ok(operation, value).to_dict()), flush=True)
                else:
                    print(json.dumps(value, indent=2), flush=True)
            tailnet.run_session(data, binding, binary, ready, arguments.watch_parent, arguments.share_id, parent)
            return 0
        return _emit_serve_result(ResultEnvelope.ok(operation, data), arguments.json)
    except tailnet.TailnetError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, ValueError, TypeError) as error:
        result = ResultEnvelope.fail(operation, "tailnet_unavailable", str(error), "Check sharing settings and retry.")
    if emitted:
        print("Sharing stopped: {}".format(result.error.message), file=sys.stderr, flush=True)
        return 2
    return _emit_serve_result(result, arguments.json)


def _run_serve_key(arguments):
    from .inference_auth import validate_digest
    from .serving_access import create_access_key, read_access_key

    action = arguments.key_command
    operation = "serve-key-" + action
    try:
        path = Path(arguments.api_key_file).absolute()
        expected = getattr(arguments, "expected_sha256", None)
        if expected is not None:
            validate_digest(expected)
        if action == "inspect":
            _, digest = read_access_key(path, expected)
        elif action == "import":
            source = getattr(sys.stdin, "buffer", None)
            if source is None:
                raise ValueError("Pipe the serving key through standard input.")
            digest = create_access_key(path, source=source, expected_digest=expected)
        else:
            digest = create_access_key(path)
        result = ResultEnvelope.ok(operation, {"api_key_file": str(path), "api_key_sha256": digest})
    except FileExistsError:
        result = ResultEnvelope.fail(operation, "key_file_exists", "The key file already exists.",
                                     "Inspect the existing key or select a new file for rotation.")
    except OSError:
        result = ResultEnvelope.fail(operation, "key_file_unavailable", "Cannot access the serving key file.",
                                     "Check the parent directory, file type and permissions.")
    except ValueError as error:
        result = ResultEnvelope.fail(operation, "invalid_access_key", str(error),
                                     "Check the key source and expected digest.")
    return _emit_serve_result(result, arguments.json)


def _run_serve_chat(arguments):
    from .verification import OpenAICompatibleRuntimeClient

    operation = "serve-chat"
    prompt = arguments.prompt
    if not isinstance(prompt, str) or not prompt.strip():
        return _emit_serve_result(ResultEnvelope.fail(
            operation, "invalid_prompt", "The prompt must be non-empty text.",
            "Pass --prompt with the text to send."), arguments.json)
    try:
        client = OpenAICompatibleRuntimeClient(
            "mlx-agent", arguments.base_url, api_key_file=arguments.api_key_file)
    except ValueError as error:
        return _emit_serve_result(ResultEnvelope.fail(
            operation, "chat_refused", str(error),
            "Use a loopback --base-url and an owned private --api-key-file."), arguments.json)
    try:
        response = client.complete(prompt, model=arguments.model)
        choices = response.get("choices") if isinstance(response, dict) else None
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        text = None
        if isinstance(message, dict) and message.get("role", "assistant") == "assistant":
            text = message.get("content")
        if not isinstance(text, str) or not text:
            raise ValueError("The endpoint returned no completion.")
    except (OSError, TimeoutError, http.client.HTTPException, json.JSONDecodeError,
            UnicodeDecodeError, ValueError):
        return _emit_serve_result(ResultEnvelope.fail(
            operation, "chat_unavailable", "The keyed endpoint did not return a completion.",
            "Check the loopback endpoint, serving key file, and --model."), arguments.json)
    return _emit_serve_result(
        ResultEnvelope.ok(operation, {"completion": text}), arguments.json, human=text)


def _run_serve(arguments):
    if arguments.serve_command == "key":
        return _run_serve_key(arguments)
    if arguments.serve_command == "chat":
        return _run_serve_chat(arguments)
    if arguments.serve_command == "tailnet":
        return _run_tailnet(arguments)
    if arguments.serve_command == "inspect-ssd-moe":
        from .ssd_moe_cli import run_inspect_ssd_moe
        return run_inspect_ssd_moe(arguments)
    from .serve import (
        ServeError, configure_serve_memory, ensure_serve, reclaim_serve_cache, default_model_present, load_recipes, plan_start, resolve_serve_runtime,
        load_serve_backends, start_serve, status_serve, stop_serve, unload_serve, wired_port_claim,
    )
    operation = "serve-{0}".format(arguments.serve_command)
    try:
        if arguments.serve_command == "duplication-policy":
            from .model_serving import read_policy, resolve_model, write_policy
            selection = arguments.allow_model is not None or arguments.clear
            if arguments.confirm and not selection:
                raise ValueError("--confirm requires --allow-model or --clear.")
            if not selection:
                data = read_policy()
            else:
                models = sorted(set(resolve_model(item) for item in (arguments.allow_model or [])))
                data = (write_policy(models) if arguments.confirm else
                        {"schema_version": 1, "duplicate_model_allowlist": models, "status": "preview"})
            return _emit_serve_result(ResultEnvelope.ok(operation, data), arguments.json,
                                      human=json.dumps(data, indent=2))
        if arguments.serve_command == 'budget':
            import math
            from .residency import MemoryRegistry
            registry = MemoryRegistry()
            if arguments.limit_gb is None:
                if arguments.include_pid:
                    raise ValueError('--include-pid requires --limit-gb.')
                data = registry.snapshot()
            else:
                if any(not math.isfinite(value) for value in (arguments.limit_gb, arguments.reserve_gb)):
                    raise ValueError('Memory limits must be finite gigabyte values.')
                data = registry.configure_budget(round(arguments.limit_gb * 1e9),
                    round(arguments.reserve_gb * 1e9), arguments.include_pid)
            return _emit_serve_result(ResultEnvelope.ok(operation, data), arguments.json,
                                      human=json.dumps(data, indent=2))
        if arguments.serve_command == "profile":
            from . import serve_profiles
            command = arguments.profile_command
            if command == "save":
                keys = ("memory_budget_gb", "min_headroom_gb", "strata_context_tokens", "strata_decoding",
                        "splash_max_memory_gb", "splash_max_context_tokens", "ssd_moe_expert_memory_gb",
                        "idle_timeout", "keep_loaded", "unload_under_pressure")
                settings = {key: getattr(arguments, key) for key in keys if getattr(arguments, key) is not None}
                settings.update(_splash_tuning(arguments))
                strata = any(key in settings for key in ("strata_context_tokens", "strata_decoding"))
                if strata:
                    settings.setdefault("strata_context_tokens", 16384)
                    settings.setdefault("strata_decoding", "plain")
                from .memory_policy import ADMISSION_FIELDS
                for key in ("execution_wait_seconds", "release_after_request", "allocator_cache_limit_mib", "cache_reclaim",
                            *ADMISSION_FIELDS):
                    if getattr(arguments, key) is not None:
                        settings[key] = getattr(arguments, key)
                if arguments.clear_allocator_cache_limit:
                    settings['allocator_cache_limit_mib'] = None
                result = {"name": arguments.name, "settings": serve_profiles.save_profile(
                    arguments.name, settings, arguments.receipts_dir, replace=arguments.replace)}
            elif command == "show":
                result = {"name": arguments.name, "settings": serve_profiles.load_profile(arguments.name, arguments.receipts_dir)}
            elif command == "list":
                result = {"profiles": serve_profiles.list_profiles(arguments.receipts_dir)}
            else:
                serve_profiles.delete_profile(arguments.name, arguments.receipts_dir)
                result = {"name": arguments.name, "deleted": True}
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json,
                                      human=json.dumps(result, indent=2))
        if arguments.serve_command == "workflow":
            from . import workflow_sets
            command = arguments.workflow_command
            if command in ("stage", "handoff"):
                from . import workflow_operations
                if command == "stage":
                    data = workflow_operations.stage(arguments.name, arguments.role, receipts_dir=arguments.receipts_dir)
                else:
                    data = workflow_operations.handoff(arguments.name, arguments.role, arguments.task_id,
                                                       out=arguments.out, receipts_dir=arguments.receipts_dir)
            elif command in ("start", "status", "stop", "resolve"):
                from . import workflow_activation
                if command == "start":
                    data = workflow_activation.start_workflow(arguments.name, arguments.preview_hash, receipts_dir=arguments.receipts_dir)
                elif command == "status":
                    data = workflow_activation.status_workflow(arguments.name, receipts_dir=arguments.receipts_dir)
                elif command == "resolve":
                    data = workflow_activation.resolve_workflow_role(arguments.name, arguments.role, receipts_dir=arguments.receipts_dir)
                else:
                    data = workflow_activation.stop_workflow(arguments.name, receipts_dir=arguments.receipts_dir)
            elif command == "save":
                with open(arguments.file, "rb") as stream:
                    raw = stream.read(workflow_sets.MAX_BYTES + 1)
                if len(raw) > workflow_sets.MAX_BYTES:
                    raise ValueError("Workflow definition is too large.")
                data = workflow_sets.save_workflow(arguments.name, json.loads(raw), arguments.receipts_dir)
            elif command == "list":
                data = {"workflows": workflow_sets.list_workflows(arguments.receipts_dir)}
            elif command == "delete":
                workflow_sets.delete_workflow(arguments.name, arguments.receipts_dir)
                data = {"name": arguments.name, "deleted": True}
            else:
                definition = workflow_sets.load_workflow(arguments.name, arguments.receipts_dir)
                data = workflow_sets.preview_workflow(definition, receipts_dir=arguments.receipts_dir) if command == "preview" else definition
            if data.get('error_code') == 'model_already_served':
                return _emit_serve_result(ResultEnvelope.fail(operation, data['error_code'], data['error'],
                    'Use the existing compatible endpoint with your authorized key.', data=data['error_data']),
                    arguments.json)
            return _emit_serve_result(ResultEnvelope.ok(operation, data), arguments.json,
                                      human=json.dumps(data, indent=2))
        if arguments.serve_command == "discover":
            from .service_registry import discover_services
            data = discover_services(arguments.receipts_dir)
            return _emit_serve_result(ResultEnvelope.ok(operation, data), arguments.json,
                                      human=_serve_status_human(data["services"]))
        if arguments.serve_command == "status":
            entries = status_serve(arguments.receipts_dir)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, {"servers": entries}), arguments.json,
                human=_serve_status_human(entries),
            )
        if arguments.serve_command == "stop":
            outcome = stop_serve(arguments.port, arguments.receipts_dir, **(
                {**({"expected_pid": arguments.expected_pid} if arguments.expected_pid is not None else {}),
                 **({"expected_start": arguments.expected_start} if arguments.expected_start is not None else {}),
                 **({"if_idle": True} if arguments.if_idle else {})}))
            return _emit_serve_result(
                ResultEnvelope.ok(operation, outcome), arguments.json,
                human="serve {0}: port {1} (pid {2})".format(
                    outcome["status"], outcome["port"], outcome["pid"]
                ),
            )
        if arguments.serve_command == "unload":
            outcome = unload_serve(arguments.port, arguments.receipts_dir, arguments.expected_pid, **(
                {"expected_start": arguments.expected_start} if arguments.expected_start is not None else {}))
            return _emit_serve_result(ResultEnvelope.ok(operation, outcome), arguments.json,
                human="Model unloaded; endpoint remains reachable on port {}.".format(arguments.port))
        if arguments.serve_command == 'reclaim-cache':
            outcome = reclaim_serve_cache(arguments.port, arguments.receipts_dir, arguments.expected_pid,
                                         expected_start=arguments.expected_start)
            return _emit_serve_result(ResultEnvelope.ok(operation, outcome), arguments.json,
                                      human='Allocator cache reclaimed on port {}.'.format(arguments.port))
        if arguments.serve_command == "policy":
            outcome = configure_serve_memory(arguments.port, _memory_arguments(arguments), arguments.receipts_dir, arguments.expected_pid, **(
                {"expected_start": arguments.expected_start} if arguments.expected_start is not None else {}))
            return _emit_serve_result(ResultEnvelope.ok(operation, outcome), arguments.json,
                                      human="JIT memory policy saved and applied on port {}.".format(arguments.port))
        recipes = load_recipes()
        if arguments.profile:
            from .serve_profiles import load_profile
            settings = load_profile(arguments.profile, arguments.receipts_dir)
            for key, value in settings.items():
                if key == 'allocator_cache_limit_mib' and arguments.clear_allocator_cache_limit:
                    continue
                if key == "strata_decoding" and arguments.strata_speculation is not None:
                    continue
                if key == "memory_budget_gb" and arguments.strata_expert_memory_gb is not None:
                    continue
                if getattr(arguments, key) is None:
                    setattr(arguments, key, value)
        if arguments.training_receipt and arguments.launchd:
            raise ServeError("invalid_arguments", "Receipt-bound adapter serving requires supervised startup.",
                             "Use serve start without --launchd.")
        selected_runtime = "mlx_lm" if arguments.training_receipt and arguments.runtime == "auto" else arguments.runtime
        manifests, registries = load_serve_backends(selected_runtime)
        runtime, executable = resolve_serve_runtime(
            arguments.repo, arguments.path, selected_runtime, recipes, hf_cache=arguments.hf_cache,
            manifests=manifests, registries=registries)
        if arguments.profile and any(key in settings for key in ("strata_context_tokens", "strata_decoding")) and runtime != "strata":
            raise ServeError("invalid_arguments", "Profiles with Strata settings require the Strata runtime.",
                             "Select a prepared Strata model or a profile containing only common settings.")
        from .serve_profiles import SPLASH_FIELDS
        if arguments.profile and SPLASH_FIELDS & set(settings) and runtime != "splash":
            raise ServeError("invalid_arguments", "Profiles with Splash settings require the Splash runtime.",
                             "Select the Splash runtime or a profile containing only common settings.")
        if arguments.profile and "ssd_moe_expert_memory_gb" in settings and runtime != "mlx_lm":
            raise ServeError("invalid_arguments", "Profiles with SSD-MoE settings require the MLX-LM runtime.",
                             "Select the MLX-LM runtime or a profile containing only common settings.")
        if arguments.strata_speculation is not None and runtime != "strata":
            raise ServeError("invalid_arguments", "--strata-speculation requires the Strata runtime.", "Select a prepared local Strata profile.")
        reuse_existing = arguments.serve_command == "ensure" or bool(getattr(arguments, "reuse_existing", False))
        if arguments.launchd and reuse_existing:
            raise ServeError(
                "invalid_arguments",
                "--reuse-existing cannot be combined with --launchd.",
                "Use serve start --reuse-existing or serve ensure without --launchd.",
            )
        from .serving_plan import cli_start_kwargs, normalize_start
        policy = normalize_start(cli_start_kwargs(
            arguments, runtime, recipes, executable, manifests, registries, reuse_existing,
        ))
        plan = plan_start(policy=policy)
        if arguments.launchd:
            if plan.get("jit"):
                raise ServeError("invalid_arguments", "JIT endpoints require the supervised serve lifecycle.",
                                 "Use the app's endpoint supervisor instead of --launchd.")
            return _run_serve_launchd(arguments, plan, operation)
        if not arguments.confirm:
            if reuse_existing:
                outcome = ensure_serve(
                    plan,
                    receipts_dir=arguments.receipts_dir,
                    confirm=False,
                    hf_cache=arguments.hf_cache,
                )
                if outcome["status"] == "reused":
                    receipt = outcome["receipt"]
                    served_model = receipt["repo"] or receipt.get("path")
                    return _emit_serve_result(
                        ResultEnvelope.ok(operation, outcome), arguments.json,
                        human="serve reused: {0} on 127.0.0.1:{1} (pid {2})\n  log: {3}".format(
                            served_model, receipt["port"], receipt["pid"], receipt.get("log_path", "")
                        ),
                    )
            result = ResultEnvelope.ok(
                operation, {"plan": plan, "requires_confirmation": True}
            )
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Serve plan: {0} on 127.0.0.1:{1}".format(plan["repo"] or plan["path"], plan["port"]))
                print("  argv: {0}".format(" ".join(plan["argv"])))
                print("  readiness: {0}".format(plan["readiness"]))
                print("  preview_hash: {0}".format(plan["preview_hash"]))
                if reuse_existing and arguments.port is None:
                    print("Confirmation required: rerun with --port {0} --confirm --preview-hash PREVIEW_HASH.".format(plan["port"]))
                else:
                    print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
            return 2
        wired_claims = wired_port_claim([
            arguments.receipts_dir or str(Path.cwd())
        ])
        if arguments.serve_command == "ensure":
            outcome = ensure_serve(
                plan,
                receipts_dir=arguments.receipts_dir,
                confirm=True,
                preview_hash=arguments.preview_hash,
                model_present=default_model_present(arguments.hf_cache),
                wired_claims=wired_claims,
                hf_cache=arguments.hf_cache,
            )
        else:
            outcome = start_serve(
                plan,
                receipts_dir=arguments.receipts_dir,
                confirm=True,
                preview_hash=arguments.preview_hash,
                model_present=default_model_present(arguments.hf_cache),
                wired_claims=wired_claims,
                hf_cache=arguments.hf_cache,
                reuse_existing=reuse_existing,
            )
        receipt = outcome["receipt"]
        served_model = receipt["repo"] or receipt.get("path")
        return _emit_serve_result(
            ResultEnvelope.ok(operation, outcome), arguments.json,
            human="serve {0}: {1} on 127.0.0.1:{2} (pid {3})\n  log: {4}".format(
                outcome["status"], served_model, receipt["port"], receipt["pid"], receipt.get("log_path", "")
            ),
        )
    except RuntimeError as error:
        # Loading inference backends just to name their exceptions slows every status poll.
        from .backends import BackendError
        from .model_serving import ModelServingError
        from .inference_runner import InferenceError
        from .task_contracts import TaskError
        if isinstance(error, (ServeError, ModelServingError)):
            result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation, data=error.data)
        elif isinstance(error, (BackendError, InferenceError, TaskError)):
            result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
        else:
            raise
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation,
            "serve_failed",
            str(error),
            "Correct the serve arguments or receipt state, then retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("serve failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
        if result.data.get('existing_services'):
            print(json.dumps(result.data['existing_services'], indent=2))
    return 2


def _run_serve_launchd(arguments, plan, operation):
    """Preview-confirm installation of a launchd agent for a serve plan."""
    from .serve import default_model_present, receipts_root
    from .transactions import Transaction
    from .serve import LaunchdPlistAdapter, launchd_label, render_launchd_plist

    launchd_dir = Path(arguments.launchd_dir) if arguments.launchd_dir else (
        Path.home() / "Library" / "LaunchAgents"
    )
    target = launchd_dir / "{0}.plist".format(launchd_label(plan["port"]))
    log_path = str(receipts_root(arguments.receipts_dir) / "{0}.log".format(plan["port"]))
    if target.exists():
        result = ResultEnvelope.fail(
            operation,
            "output_exists",
            "A launchd plist already exists at {0}.".format(target),
            "Unload and remove it yourself; serve never overwrites launchd agents.",
        )
        return _emit_serve_result(result, arguments.json)
    if not launchd_dir.is_dir():
        result = ResultEnvelope.fail(
            operation,
            "invalid_arguments",
            "The launchd directory does not exist: {0}".format(launchd_dir),
            "Create it yourself, or pass --launchd-dir.",
        )
        return _emit_serve_result(result, arguments.json)
    if plan["repo"] is not None and not default_model_present(arguments.hf_cache)(plan["repo"]):
        result = ResultEnvelope.fail(
            operation,
            "model_not_local",
            "The model is not present in the local Hugging Face cache.",
            "Download it with the runtime's own pull command first; serve never downloads.",
        )
        return _emit_serve_result(result, arguments.json)
    if plan["path"] is not None and not (Path(plan["path"]).is_dir()
                                               or plan["runtime"] == "splash" and Path(plan["path"]).is_file()):
        result = ResultEnvelope.fail(
            operation,
            "model_not_local",
            "The model directory is not present: {0}.".format(plan["path"]),
            "Point --path at an existing local model directory; serve never downloads models.",
        )
        return _emit_serve_result(result, arguments.json)
    content = render_launchd_plist(plan, log_path=log_path, hf_cache=arguments.hf_cache)
    adapter = LaunchdPlistAdapter(target)
    adapter.validate(content)
    transaction = Transaction(receipts_dir=arguments.receipts_dir)
    preview = transaction.preview([{
        "path": str(target), "content": content, "runtime": "launchd",
        "adapter": adapter, "endpoint": None,
    }])
    if not arguments.confirm:
        result = ResultEnvelope.ok(
            operation, {"preview": preview, "requires_confirmation": True}
        )
        if arguments.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(preview["diff"])
            print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
        return 2
    if not arguments.preview_hash:
        result = ResultEnvelope.fail(
            operation,
            "preview_hash_required",
            "--confirm requires the preview hash from a prior preview.",
            "Run serve start --launchd without --confirm, inspect the preview, then pass --preview-hash.",
        )
        return _emit_serve_result(result, arguments.json)
    if arguments.preview_hash != preview["preview_hash"]:
        result = ResultEnvelope.fail(
            operation,
            "preview_stale",
            "The supplied preview hash does not match the current preview.",
            "Generate and inspect a new preview before confirming this mutation.",
        )
        return _emit_serve_result(result, arguments.json)
    receipt = transaction.apply(arguments.preview_hash)
    data = {"receipt": _receipt_data(receipt), "plist": str(target)}
    result = ResultEnvelope.ok(operation, data)
    return _emit_serve_result(
        result, arguments.json,
        human="launchd agent installed: {0}\n  load it with: launchctl bootstrap gui/$(id -u) {1}".format(
            target, target
        ),
    )


def _serve_status_human(entries):
    if not entries:
        return "No serve receipts."
    lines = []
    for entry in entries:
        state = "alive" if entry["alive"] else "dead"
        if entry["alive"] and not entry["argv_match"]:
            state = "alive (argv mismatch)"
        lines.append("  127.0.0.1:{0} {1} ({2}) pid {3} - {4}".format(
            entry["port"], entry["repo"], entry["runtime"], entry["pid"], state
        ))
    return "Serve receipts:\n" + "\n".join(lines)



run_serve = _run_serve
