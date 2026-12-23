"""Command-line entry points for the dependency-free MLX agent core."""

import argparse
import json
import os
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from .contracts import ErrorDetail, ResultEnvelope

# Each command imports its own modules when it runs, so one command never loads every other command.


FIXTURE_WARNING = {
    "code": "synthetic_fixture",
    "message": "Fixture-backed discovery; this is not live Hugging Face evidence.",
}


def _fixture_http_get(payload):

    def get(url, timeout=10.0):
        del timeout
        if "/api/datasets" in url:
            return payload.get("datasets", [])
        if "/tree/main" in url:
            repo = urllib.parse.unquote(url.split("/api/models/", 1)[1].split("/tree/main", 1)[0])
            return payload["trees"].get(repo, [])
        if "/api/models/" in url:
            repo = urllib.parse.unquote(url.split("/api/models/", 1)[1])
            return payload["details"].get(repo, {})
        if url.startswith("http://127.0.0.1") or url.startswith("http://localhost"):
            raise OSError("fixture does not emulate local runtime endpoints")
        query = urllib.parse.urlsplit(url).query
        params = urllib.parse.parse_qs(query)
        filters = params.get("filter", [])
        if "peft" in filters:
            return payload.get("adapters", [])
        return payload["models"]

    return get


def _discovery_service_from_environment(state_dir=None):
    from .discovery import DiscoveryService
    from .host import HostInventory
    from .huggingface import HuggingFaceClient
    fixture = os.environ.get("MLX_AGENT_FIXTURE")
    if not fixture:
        return DiscoveryService(state_dir=state_dir), None, None
    try:
        payload = json.loads(Path(fixture).read_text())
        _validate_fixture(payload)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        return None, None, ResultEnvelope.fail(
            "discover", "invalid_fixture", "MLX_AGENT_FIXTURE is invalid: {0}".format(error),
            "Use a valid test fixture or unset MLX_AGENT_FIXTURE to run live discovery.",
        )
    service = DiscoveryService(
        host=HostInventory(**payload["host"]),
        huggingface=HuggingFaceClient(
            http_get=_fixture_http_get(payload),
            card_get=lambda url, timeout=8: None,
        ),
        state_dir=state_dir,
        cache_enabled=False,
    )
    return service, FIXTURE_WARNING, None


def _validate_fixture(payload):
    if not isinstance(payload, dict):
        raise ValueError("fixture root must be an object")
    if not isinstance(payload.get("models"), list):
        raise ValueError("fixture.models must be a list")
    for index, model in enumerate(payload["models"]):
        if not isinstance(model, dict):
            raise ValueError("fixture.models[{0}] must be an object".format(index))
        identifiers = [model[key] for key in ("id", "modelId") if key in model]
        if not identifiers:
            raise ValueError("fixture.models[{0}] must contain id or modelId".format(index))
        if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
            raise ValueError("fixture.models[{0}].id and modelId must be non-empty strings".format(index))
        for counter in ("downloads", "likes"):
            if counter in model and (not isinstance(model[counter], int) or isinstance(model[counter], bool)):
                raise ValueError("fixture.models[{0}].{1} must be an integer".format(index, counter))
    if not isinstance(payload.get("details"), dict):
        raise ValueError("fixture.details must be an object")
    if not isinstance(payload.get("trees"), dict):
        raise ValueError("fixture.trees must be an object")
    host = payload.get("host")
    if not isinstance(host, dict):
        raise ValueError("fixture.host must be an object")
    if set(host) != {"ram_gb", "chip", "ollama", "lmstudio"}:
        raise ValueError("fixture.host must contain only ram_gb, chip, ollama, and lmstudio")
    if host["ram_gb"] is not None and (not isinstance(host["ram_gb"], int) or isinstance(host["ram_gb"], bool)):
        raise ValueError("fixture.host.ram_gb must be an integer or null")
    if host["chip"] is not None and not isinstance(host["chip"], str):
        raise ValueError("fixture.host.chip must be a string or null")
    if not isinstance(host["ollama"], bool) or not isinstance(host["lmstudio"], bool):
        raise ValueError("fixture.host runtime flags must be booleans")


def _add_discovery_arguments(parser):
    from .models import DISCOVERY_ROLES
    parser.add_argument("--role", choices=DISCOVERY_ROLES)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--memory-gb", type=float, help="maximum host memory budget in GB (keeps 20%% runtime headroom)")
    parser.add_argument("--quantization", help="normalized quantization such as 4bit or q8")
    parser.add_argument("--license", dest="licenses", action="append", help="allow only this license (repeatable)")
    parser.add_argument("--publisher", dest="publishers", action="append", help="allow only this publisher (repeatable)")
    parser.add_argument("--runtime", choices=["ollama", "lmstudio", "mlx_lm", "mlx-vlm", "litellm"], help="require a runtime compatible with the model role")
    parser.add_argument("--context", dest="context_tokens", type=int, default=None, help="tighten fit checks to weights plus KV cache at this context length")
    parser.add_argument("--exclude-gated", dest="include_gated", action="store_false", default=True, help="exclude gated repositories")
    parser.add_argument("--include-gated", dest="include_gated", action="store_true", help="include gated repositories (the legacy default)")
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument("--refresh", action="store_true", help="bypass a fresh cache and fetch live evidence")
    cache_group.add_argument("--offline", action="store_true", help="use only a matching local cache entry")
    parser.add_argument("--state-dir", help="directory for versioned discovery cache entries")
    parser.add_argument("--new", action="store_true", help="sort by most-recently-updated")
    parser.add_argument("--sort", choices=["downloads", "trending", "likes", "newest"],
                        help="rank each role by this Hugging Face order (newest: reputable publishers only)")
    parser.add_argument("--search", help="match repository names on Hugging Face")
    parser.add_argument("--fast", action="store_true", help="skip per-model enrichment (name heuristics only)")
    parser.add_argument("--local-status", action="store_true",
                        help="mark each candidate with its local copies (exact, variant or absent)")
    parser.add_argument("--exclude-local", action="store_true",
                        help="leave out models present locally in any version before ranking (implies --local-status)")
    parser.add_argument("--gguf-root", action="append", default=None, dest="gguf_roots",
                        help="local model folder read for local status (repeatable; well-known folders by default)")
    parser.add_argument("--mlx-root", action="append", default=None, dest="mlx_roots",
                        help="MLX model folder read for local status (repeatable; defaults to the GGUF roots)")
    parser.add_argument("--receipts-dir", default=None, help="conversion receipts read for local status")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--wire", metavar="REPO", help="emit setup + config for a model, instead of discovering")
    parser.add_argument("--target", choices=["ollama", "lmstudio", "mlx_lm", "mlx-vlm", "litellm", "openclaw"], default="mlx_lm")
    parser.add_argument("--port", type=int, default=None)


def _run_discovery(arguments, legacy):
    from .discovery import DiscoveryRequest
    from .host import HostInventory
    from .models import render_md, wire
    if arguments.wire:
        port = arguments.port if arguments.port is not None else (8090 if arguments.target == "openclaw" else 8083 if arguments.target == "mlx-vlm" else 8080)
        print(wire(arguments.wire, arguments.target, port))
        return 0
    if arguments.context_tokens is not None and not 1024 <= arguments.context_tokens <= 1048576:
        result = ResultEnvelope.fail(
            "discover",
            "invalid_arguments",
            "--context must be between 1024 and 1048576 tokens.",
            "Pass a bounded context length, or omit --context for weights-only fit.",
        )
        if arguments.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            error = result.to_dict()["error"]
            print("discover failed [{0}]: {1}\nremediation: {2}".format(error["code"], error["message"], error["remediation"]))
        return 2
    local_models = None
    if arguments.local_status or arguments.exclude_local:
        from .convert import ConvertError
        from .local_status import scan
        try:
            local_models = scan(_scan_roots(arguments, allow_empty=True), mlx_roots=arguments.mlx_roots or (),
                                receipts=_scan_receipts(arguments), signature=False)["local_models"]
        except ConvertError as error:
            result = ResultEnvelope.fail("discover", error.code, str(error), error.remediation)
            print(json.dumps(result.to_dict(), indent=2) if arguments.json else "discover failed [{0}]: {1}\nremediation: {2}".format(
                error.code, error, error.remediation))
            return 2
    service, fixture_warning, fixture_error = _discovery_service_from_environment(arguments.state_dir)
    result = fixture_error or service.discover(DiscoveryRequest(
        role=arguments.role,
        memory_gb=arguments.memory_gb,
        quantization=arguments.quantization,
        licenses=arguments.licenses,
        include_gated=arguments.include_gated,
        publishers=arguments.publishers,
        runtime=arguments.runtime,
        refresh=arguments.refresh,
        offline=arguments.offline,
        limit=arguments.limit,
        new=arguments.new,
        fast=arguments.fast,
        context_tokens=arguments.context_tokens,
        sort=arguments.sort,
        search=arguments.search,
        local_models=local_models,
        exclude_local=arguments.exclude_local,
    ))
    if fixture_warning:
        result = ResultEnvelope.ok("discover", result.data, warnings=[fixture_warning])
        print("warning: synthetic fixture-backed discovery; not live Hugging Face evidence.", file=sys.stderr)
    value = result.to_dict()
    if legacy:
        report = value["data"] if result.status == "ok" else {"host": service.host.to_dict() if service else HostInventory().to_dict(), "error": value["error"]["message"], "roles": {}}
        print(json.dumps(report, indent=2) if arguments.json else render_md(report))
        return 0 if result.status == "ok" else 2
    if arguments.json:
        print(json.dumps(value, indent=2))
    elif result.status == "ok":
        print(render_md(value["data"]))
    else:
        error = value["error"]
        print("discover failed [{0}]: {1}\nremediation: {2}".format(error["code"], error["message"], error["remediation"]))
    return 0 if result.status == "ok" else 2


def _add_inspect_host_arguments(parser):
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--runtime-eligibility", action="store_true",
                        help="explain local MLX acceleration compatibility without loading a model")


def _run_inspect_host(arguments):
    from .host import HostInventory, runtime_eligibility
    from .huggingface import HuggingFaceClient
    host, warnings = HostInventory.inspect(HuggingFaceClient()._http_get)
    data = host.to_dict()
    if arguments.runtime_eligibility:
        data["runtime_eligibility"] = runtime_eligibility()
    result = ResultEnvelope.ok("inspect-host", data, warnings=warnings)
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print("Host inventory: {0}".format(json.dumps(data, sort_keys=True)))
        for warning in warnings:
            print("warning [{0}/{1}]: {2}".format(warning["code"], warning["probe"], warning["message"]))
    return 0


def _adoption_state_path(arguments):
    return arguments.state or os.environ.get("MLX_AGENT_ADOPTION_STATE")


def _emit_adoption_result(result, as_json):
    value = result.to_dict()
    if as_json:
        print(json.dumps(value, indent=2))
    elif result.status == "ok":
        state = result.data["state"]
        print("Adoption {0}: {1}".format(state["status"], state["phase"]))
        if state["recommendations"]:
            for item in state["recommendations"]:
                print("{0}: {1} [{2}]".format(item["role"], item["repo"], item["evidence_strength"]))
        requested_roles = state.get("request", {}).get("roles", [])
        recommended_roles = {
            item.get("role") for item in state.get("recommendations", [])
        }
        if (
            state.get("status") == "complete"
            and "tool-use" in requested_roles
            and "tool-use" not in recommended_roles
        ):
            print("No verified tool-use model was found.")
            print(
                "No model was downloaded. Install a shortlisted candidate in a "
                "supported local runtime and start adoption again."
            )
    else:
        error = value["error"]
        print("{0} failed [{1}]: {2}\nremediation: {3}".format(
            result.operation, error["code"], error["message"], error["remediation"]
        ))
    return 0 if result.status == "ok" else 2


def _run_adoption(arguments):
    from .adoption import ADOPTION_SCHEMA_VERSION, AdoptionRequest, AdoptionWorkflow
    from .discovery import DiscoveryService
    from .verification import Verifier
    operation = "adopt-{0}".format(arguments.adopt_command)
    state_path = _adoption_state_path(arguments)
    if not state_path:
        return _emit_adoption_result(ResultEnvelope.fail(
            operation,
            "state_path_required",
            "No adoption state path was supplied.",
            "Pass --state PATH or set MLX_AGENT_ADOPTION_STATE.",
        ), arguments.json)

    if arguments.adopt_command == "status":
        workflow = AdoptionWorkflow(
            discovery_service=DiscoveryService(), verifier=Verifier(), state_path=state_path
        )
        try:
            state = workflow.status(state_path)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            return _emit_adoption_result(ResultEnvelope.fail(
                operation,
                "adoption_state_invalid",
                "Adoption state could not be read: {0}".format(error),
                "Check --state PATH and restore a schema-version {0} adoption handoff.".format(
                    ADOPTION_SCHEMA_VERSION
                ),
            ), arguments.json)
        return _emit_adoption_result(
            ResultEnvelope.ok(operation, {"state": state.to_dict()}), arguments.json
        )

    service, fixture_warning, fixture_error = _discovery_service_from_environment()
    if fixture_error:
        error = fixture_error.to_dict()["error"]
        return _emit_adoption_result(ResultEnvelope.fail(
            operation,
            error["code"],
            error["message"],
            error["remediation"],
            retryable=error["retryable"],
        ), arguments.json)
    workflow = AdoptionWorkflow(
        discovery_service=service,
        verifier=Verifier(metadata_client=getattr(service, "_huggingface", None)),
        state_path=state_path,
    )
    try:
        if arguments.adopt_command == "start":
            state = workflow.start(AdoptionRequest(
                roles=tuple(arguments.roles or ("general",)),
                state_path=state_path,
                shortlist_limit=arguments.shortlist_limit,
                allow_network=arguments.allow_network and not arguments.offline,
                offline=arguments.offline,
                refresh=arguments.refresh,
                fast=arguments.fast,
            ))
        else:
            state = workflow.resume(state_path)
        while state.phase != "complete":
            state = workflow.advance(state)
    except (OSError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        return _emit_adoption_result(ResultEnvelope.fail(
            operation,
            "adoption_failed",
            "Adoption workflow could not continue: {0}".format(error),
            "Inspect the saved state with 'adopt status', resolve the reported issue, and resume.",
        ), arguments.json)
    warnings = [fixture_warning] if fixture_warning else []
    return _emit_adoption_result(
        ResultEnvelope.ok(operation, {"state": state.to_dict()}, warnings=warnings),
        arguments.json,
    )


def _add_adoption_arguments(parser):
    from .models import DISCOVERY_ROLES
    actions = parser.add_subparsers(dest="adopt_command", required=True)
    start = actions.add_parser("start", help="start and durably run a model adoption workflow")
    start.add_argument("--state", help="adoption handoff path")
    start.add_argument("--role", dest="roles", action="append", choices=DISCOVERY_ROLES)
    start.add_argument("--shortlist-limit", type=int, default=4)
    start.add_argument("--offline", action="store_true", help="use cached discovery and no metadata network requests")
    start.add_argument("--refresh", action="store_true", help="refresh model discovery")
    start.add_argument("--fast", action="store_true", help="use heuristic-only discovery enrichment")
    start.add_argument("--no-network", dest="allow_network", action="store_false", default=True, help="do not inspect missing-model metadata")
    start.add_argument("--measure", action="store_true", help="measure verified shortlist candidates (bench) before ranking")
    start.add_argument("--json", action="store_true")
    for name in ("resume", "status"):
        action = actions.add_parser(name, help="{0} an adoption handoff".format(name))
        action.add_argument("--state", help="adoption handoff path")
        action.add_argument("--json", action="store_true")


def _add_research_arguments(parser):
    from .modality import ALL_FACET_IDS, FOUNDATION_IDS
    from .models import DISCOVERY_ROLES
    parser.add_argument("--domain", help="one-line domain description (required unless --interview)")
    parser.add_argument("--role", dest="roles", action="append", choices=DISCOVERY_ROLES, help="model role to research (repeatable)")
    parser.add_argument("--keyword", dest="keywords", action="append", help="domain keyword to prioritize (repeatable)")
    parser.add_argument(
        "--modality",
        dest="modalities",
        action="append",
        choices=list(FOUNDATION_IDS),
        help="foundational modality to seed (repeatable): audio, video, document-vision",
    )
    parser.add_argument(
        "--facet",
        dest="facets",
        action="append",
        choices=list(ALL_FACET_IDS),
        help="modality facet to prioritize (repeatable)",
    )
    parser.add_argument("--license", dest="licenses", action="append", help="allow only this license (repeatable)")
    parser.add_argument("--memory-gb", type=float, help="host memory budget in GB")
    parser.add_argument("--notes", default="", help="free-form constraints")
    parser.add_argument("--project", default=str(Path.cwd()), help="project root; the pack is written under <project>/mlx-research")
    parser.add_argument("--limit", type=int, default=6, help="candidates fetched per role during discovery; the pack is also capped at this many total")
    parser.add_argument("--interview", action="store_true", help="ask questions interactively on stdin")
    parser.add_argument("--no-write", dest="write", action="store_false", default=True, help="render the pack without writing a file")
    parser.add_argument("--json", action="store_true")


def _stdin_reader(question):
    prompt = question["prompt"]
    if question.get("kind") == "multi":
        prompt += " [{0}]".format(", ".join(question.get("choices", ())))
    return input("{0}\n> ".format(prompt))


def _emit_research(result, arguments, markdown=None):
    value = result.to_dict()
    if arguments.json:
        print(json.dumps(value, indent=2))
    elif result.status == "ok":
        if "path" in result.data:
            print("Research pack written to {0}".format(result.data["path"]))
        else:
            print(markdown if markdown is not None else "Research pack generated.")
    else:
        error = value["error"]
        print("research failed [{0}]: {1}\nremediation: {2}".format(
            error["code"], error["message"], error["remediation"]
        ))
    return 0 if result.status == "ok" else 2


def _run_research(arguments):
    from .huggingface import HuggingFaceClient
    from .interview import build_intent, run_interview
    from .modality import resolve_facets, resolve_modalities
    from .research import generate_pack, render_pack, write_pack
    operation = "research"
    try:
        cli_modalities = tuple(arguments.modalities or ())
        cli_facets = tuple(arguments.facets or ())
        if arguments.interview:
            intent = run_interview(
                _stdin_reader,
                preset_modalities=cli_modalities,
                preset_facets=cli_facets,
            )
        elif not arguments.domain:
            return _emit_research(ResultEnvelope.fail(
                operation, "domain_required",
                "No domain description was supplied.",
                "Pass --domain \"...\" or use --interview.",
            ), arguments)
        else:
            detect_text = " ".join(
                [arguments.domain] + list(arguments.keywords or [])
            )
            modalities = resolve_modalities(cli=cli_modalities, text=detect_text)
            if not modalities:
                return _emit_research(ResultEnvelope.fail(
                    operation, "modality_required",
                    "No foundational modality was supplied or detected from the domain text.",
                    "Pass --modality audio|video|document-vision (repeatable), "
                    "or use --interview to choose interactively.",
                ), arguments)
            facets = resolve_facets(modalities, cli=cli_facets, text=detect_text)
            intent = build_intent({
                "domain": arguments.domain,
                "roles": arguments.roles or [],
                "keywords": ",".join(arguments.keywords or []),
                "license": ",".join(arguments.licenses or []),
                "memory_gb": arguments.memory_gb,
                "notes": arguments.notes,
                "modalities": list(modalities),
                "facets": list(facets),
            })
    except (ValueError, EOFError) as error:
        return _emit_research(ResultEnvelope.fail(
            operation, "invalid_intent", str(error),
            "Correct the interview answers or flags and retry.",
        ), arguments)

    service, fixture_warning, fixture_error = _discovery_service_from_environment()
    if fixture_error:
        error = fixture_error.to_dict()["error"]
        return _emit_research(ResultEnvelope.fail(
            operation, error["code"], error["message"], error["remediation"],
        ), arguments)
    hf_client = getattr(service, "_huggingface", None) or HuggingFaceClient()
    moment = datetime.now(timezone.utc)
    try:
        pack = generate_pack(intent, service, hf_client, limit=arguments.limit, now=moment)
    except (OSError, TypeError, ValueError) as error:
        return _emit_research(ResultEnvelope.fail(
            operation, "research_failed",
            "Research could not complete: {0}".format(error),
            "Check network access to huggingface.co, or unset MLX_AGENT_FIXTURE.",
        ), arguments)
    markdown = render_pack(pack)
    data = {"pack": pack.to_dict()}
    if arguments.write:
        try:
            data["path"] = str(write_pack(
                markdown, intent, root=arguments.project, now=moment, pack=pack,
            ))
        except (OSError, ValueError) as error:
            return _emit_research(ResultEnvelope.fail(
                operation, "write_failed",
                "Research pack could not be written: {0}".format(error),
                "Choose a writable --project directory without a symlinked mlx-research folder.",
            ), arguments)
    warnings = [fixture_warning] if fixture_warning else []
    return _emit_research(
        ResultEnvelope.ok(operation, data, warnings=warnings), arguments, markdown
    )


def _add_blueprint_arguments(parser):
    from .modality import FOUNDATION_IDS
    parser.add_argument("--goal", help="one-line project goal (required)")
    parser.add_argument(
        "--modality",
        dest="modalities",
        action="append",
        choices=list(FOUNDATION_IDS),
        help="foundational modality to include (repeatable)",
    )
    parser.add_argument("--memory-gb", type=float, help="host memory budget in GB")
    parser.add_argument("--notes", default="", help="free-form constraints")
    parser.add_argument(
        "--project",
        default=str(Path.cwd()),
        help="project root; the pack is written under <project>/mlx-blueprints",
    )
    parser.add_argument(
        "--no-write",
        dest="write",
        action="store_false",
        default=True,
        help="render the pack without writing a file",
    )
    parser.add_argument("--json", action="store_true")


def _emit_blueprint(result, arguments, markdown=None):
    value = result.to_dict()
    if arguments.json:
        print(json.dumps(value, indent=2))
    elif result.status == "ok":
        if "path" in result.data:
            print("Project design pack written to {0}".format(result.data["path"]))
        else:
            print(markdown if markdown is not None else "Project design pack generated.")
    else:
        error = value["error"]
        print("blueprint failed [{0}]: {1}\nremediation: {2}".format(
            error["code"], error["message"], error["remediation"]
        ))
    return 0 if result.status == "ok" else 2


def _run_blueprint(arguments):
    from .project_blueprint import build_brief, generate_design_pack, render_design_pack, write_design_pack
    operation = "blueprint"
    try:
        if not arguments.goal:
            return _emit_blueprint(ResultEnvelope.fail(
                operation, "goal_required",
                "No project goal was supplied.",
                "Pass --goal \"...\".",
            ), arguments)
        brief = build_brief({
            "goal": arguments.goal,
            "modalities": arguments.modalities or [],
            "memory_gb": arguments.memory_gb,
            "notes": arguments.notes,
        })
    except (ValueError, TypeError) as error:
        return _emit_blueprint(ResultEnvelope.fail(
            operation, "invalid_brief", str(error),
            "Correct the flags and retry.",
        ), arguments)

    moment = datetime.now(timezone.utc)
    pack = generate_design_pack(brief, now=moment)
    markdown = render_design_pack(pack)
    data = {"pack": pack.to_dict()}
    if arguments.write:
        try:
            data["path"] = str(write_design_pack(
                markdown, brief, root=arguments.project, now=moment, pack=pack,
            ))
        except (OSError, ValueError) as error:
            return _emit_blueprint(ResultEnvelope.fail(
                operation, "write_failed",
                "Design pack could not be written: {0}".format(error),
                "Choose a writable --project directory without a symlinked mlx-blueprints folder.",
            ), arguments)
    return _emit_blueprint(ResultEnvelope.ok(operation, data), arguments, markdown)


def _emit_wire_result(result, as_json, human=None):
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
    elif human is not None:
        print(human)
    elif result.status == "ok":
        print(json.dumps(result.data, indent=2))
    else:
        error = result.to_dict()["error"]
        print("{0} failed [{1}]: {2}\nremediation: {3}".format(
            result.operation, error["code"], error["message"], error["remediation"]
        ))
    return 0 if result.status == "ok" else 2


def _receipt_data(receipt):
    value = receipt.to_dict()
    value["receipt_path"] = receipt.receipt_path
    return value


def _wire_failure(operation, code, message, remediation, data=None):
    from .transactions import COOPERATIVE_CONCURRENCY_NOTE
    return ResultEnvelope(
        operation=operation, status="error", data=data or {},
        warnings=[{"code": "cooperative_concurrency", "message": COOPERATIVE_CONCURRENCY_NOTE}],
        error=ErrorDetail(code, message, remediation),
    )


def _wire_ok(operation, data):
    from .transactions import COOPERATIVE_CONCURRENCY_NOTE
    return ResultEnvelope.ok(operation, data, warnings=[{
        "code": "cooperative_concurrency", "message": COOPERATIVE_CONCURRENCY_NOTE,
    }])


def _wire_render(arguments):
    from .transactions import _assert_safe_target, _read_regular
    from .wiring import ConfigAdapter
    path = _assert_safe_target(arguments.path)
    existing = _read_regular(path).decode("utf-8")
    adapter = ConfigAdapter.detect(path, runtime=arguments.target)
    content = adapter.render(arguments.model, arguments.target, existing)
    adapter.validate(content)
    return path, adapter, content


def _run_wire(arguments):
    from .transactions import (
        ConcurrentTransactionError, Receipt, Transaction, _assert_safe_target, _read_regular, preview_rollback, rollback,
    )
    operation = "wire-{0}".format(arguments.wire_command)
    try:
        if arguments.wire_command == "status":
            location = _assert_safe_target(arguments.receipt)
            receipt = Receipt.from_dict(json.loads(_read_regular(location).decode("utf-8")), str(location))
            return _emit_wire_result(_wire_ok(operation, {"receipt": _receipt_data(receipt)}), arguments.json)
        if arguments.wire_command == "rollback":
            if not arguments.confirm:
                preview = preview_rollback(arguments.receipt)
                result = _wire_ok(
                    operation, {"preview": preview, "requires_confirmation": True}
                )
                if arguments.json:
                    print(json.dumps(result.to_dict(), indent=2))
                else:
                    print(json.dumps(preview, indent=2))
                    print(
                        "Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH."
                    )
                return 2
            if not arguments.preview_hash:
                return _emit_wire_result(_wire_failure(
                    operation,
                    "preview_hash_required",
                    "--confirm requires the hash from a reviewed rollback preview.",
                    "Run wire rollback without --confirm, inspect the current-state preview, then pass --preview-hash.",
                ), arguments.json)
            receipt = rollback(arguments.receipt, preview_hash=arguments.preview_hash)
            result = _wire_ok(operation, {"receipt": _receipt_data(receipt)}) if receipt.status == "rolled_back" else _wire_failure(
                operation, receipt.status, "Rollback did not complete; receipt status is {0}.".format(receipt.status),
                "Inspect the receipt validations and restore the verified backup manually.", {"receipt": _receipt_data(receipt)},
            )
            return _emit_wire_result(result, arguments.json)

        path, adapter, content = _wire_render(arguments)
        if arguments.wire_command == "render":
            return _emit_wire_result(_wire_ok(operation, {
                "path": str(path), "runtime": arguments.target, "config": content,
                "validation": {"parse": True},
            }), arguments.json, human=content)
        transaction = Transaction(receipts_dir=arguments.receipts_dir)
        preview = transaction.preview([{
            "path": str(path), "content": content, "runtime": arguments.target,
            "adapter": adapter, "endpoint": arguments.endpoint,
        }])
        if not arguments.confirm:
            result = _wire_ok(operation, {"preview": preview, "requires_confirmation": True})
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(preview["diff"])
                print("Confirmation required: rerun with --confirm to apply this transaction.")
            return 2
        if not arguments.preview_hash:
            return _emit_wire_result(_wire_failure(
                operation, "preview_hash_required", "--confirm requires the preview hash from a prior preview.",
                "Run wire apply without --confirm, inspect the preview, then pass its --preview-hash value.",
                {"preview": preview},
            ), arguments.json)
        if arguments.preview_hash != preview["preview_hash"]:
            return _emit_wire_result(_wire_failure(
                operation, "preview_stale", "The supplied preview hash does not match the current preview.",
                "Generate and inspect a new preview before confirming this mutation.",
                {"preview": preview},
            ), arguments.json)
        if not arguments.json:
            print(preview["diff"])
        receipt = transaction.apply(arguments.preview_hash)
        data = {"preview": preview, "receipt": _receipt_data(receipt)}
        result = _wire_ok(operation, data) if receipt.status == "applied" else _wire_failure(
            operation, receipt.status, "Wire did not apply; receipt status is {0}.".format(receipt.status),
            "Inspect the receipt validation results and use the recorded recovery path before retrying.", data,
        )
        return _emit_wire_result(result, arguments.json)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        code = "cooperative_lock_busy" if isinstance(error, ConcurrentTransactionError) else ("preview_stale" if str(error).startswith("preview is stale") else "wire_failed")
        return _emit_wire_result(_wire_failure(
            operation, code, "Wire could not complete: {0}".format(error),
            "Correct the target configuration or receipt, then render a new preview.",
        ), arguments.json)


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


def _add_bench_arguments(parser):
    from .bench import CONCURRENCY_DEFAULT, GEN_TOKENS_DEFAULT, RUNS_DEFAULT, TIMEOUT_DEFAULT, WORKLOADS
    from .models import DISCOVERY_ROLES
    actions = parser.add_subparsers(dest="bench_command", required=True)
    run = actions.add_parser(
        "run",
        help="measure a model already served by a local runtime (never downloads)",
    )
    run.add_argument("--repo", help="served model ID (mlx_lm defaults to {0}, required for other runtimes)".format(
        _MLX_LM_BENCH_REPO))
    run.add_argument("--runtime", required=True, choices=_BENCH_RUNTIMES)
    run.add_argument("--role", default="general", choices=DISCOVERY_ROLES)
    run.add_argument("--runs", type=int, default=RUNS_DEFAULT, help="timed runs after one warm-up (1-10)")
    run.add_argument("--gen-tokens", type=int, default=GEN_TOKENS_DEFAULT, help="tokens generated per run (16-2048)")
    run.add_argument("--timeout", type=float, default=TIMEOUT_DEFAULT, help="total measurement deadline in seconds")
    run.add_argument("--export", default=None, help="append an anonymized result line to this JSONL file")
    run.add_argument("--base-url", default=None, help="loopback origin of the runtime (default: its standard port)")
    run.add_argument("--api-key-file", help="private serving key for the explicit loopback origin")
    run.add_argument("--workload", default="chat", choices=WORKLOADS,
                     help="chat, prefix (16k user context), system-prefix (shared instructions), prefill (32k prompts), "
                          "concurrent, replay, mixed (shared and unique sessions) or cold (unloaded JIT endpoint)")
    run.add_argument("--concurrency", type=int, default=CONCURRENCY_DEFAULT, help="concurrent streams (2-8) or replay sessions (1, 2, 4)")
    run.add_argument("--seed", type=int, default=42, help="synthetic replay workload seed")
    run.add_argument("--turns", type=int, default=3, help="conversation turns per replay session (1-8)")
    run.add_argument("--ttft-budget-ms", type=float, help="required first-token target for replay")
    run.add_argument("--latency-budget-ms", type=float, help="required total request target for replay")
    run.add_argument("--receipts-dir", default=None, help="serve receipts base of the JIT endpoint for --workload cold")
    run.add_argument("--json", action="store_true")
    aggregate = actions.add_parser(
        "aggregate",
        help="collect the latest bench exports per runtime, method and workload",
    )
    aggregate.add_argument("--exports", required=True, help="directory of .jsonl export files")
    aggregate.add_argument("--out", default=None, help="aggregate output path (default: print only)")
    aggregate.add_argument("--json", action="store_true")
    coding = actions.add_parser("coding", help="run a fixed read-file and coding-edit correctness workload")
    coding.add_argument("--repo", required=True, help="model identifier exactly as the runtime serves it")
    coding.add_argument("--runtime", default="mlx_lm", choices=[name for name in _BENCH_RUNTIMES if name != "ollama"])
    coding.add_argument("--base-url", default=None, help="loopback origin of the runtime")
    coding.add_argument("--gen-tokens", type=int, default=512, help="maximum output tokens per request (256-1024)")
    coding.add_argument("--timeout", type=float, default=180, help="total workload deadline, excluding inventory (1-600 seconds)")
    coding.add_argument("--out", default=None, help="create a private JSON trace; refuses an existing file")
    coding.add_argument("--json", action="store_true")


def _run_bench(arguments):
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


def _add_serve_launch_arguments(subparser, *, max_tokens_default, include_launchd=True, include_reuse_flag=False):
    subparser.add_argument("--repo", default=None, help="publisher/model present in the local Hugging Face cache")
    subparser.add_argument("--path", default=None, help="local model directory to serve instead of a cache repo id")
    subparser.add_argument("--profile", help="saved serving settings; explicit options override the profile")
    subparser.add_argument("--runtime", required=True, choices=["auto", "mlx_lm", "mlx-vlm", "strata", "splash", "tasks"])
    subparser.add_argument("--splash-draft-model", help="local DFlash2 draft directory (default: the family's draft in the Hugging Face cache)")
    subparser.add_argument("--splash-max-memory-gb", type=float, help="Splash Metal memory ceiling in decimal GB (1–1024); it can only lower Splash's own plan")
    subparser.add_argument("--splash-max-context", dest="splash_max_context_tokens", type=int, help="Splash context limit in tokens (512–1010000)")
    _add_splash_tuning_arguments(subparser)
    subparser.add_argument("--splash-chat-template", help="local Jinja chat template file that replaces the model's own")
    decoding = subparser.add_mutually_exclusive_group()
    decoding.add_argument("--strata-speculation", choices=["on", "off"], help="legacy Strata draft-and-verify switch (default: off)")
    decoding.add_argument("--strata-decoding", choices=["plain", "lookup", "mtp"], help="Strata verified decoding mode; lookup needs no draft weights")
    subparser.add_argument("--strata-expert-memory-gb", type=float, help="Strata resident expert budget in decimal GB (0.5–64); other experts remain on disk")
    subparser.add_argument("--strata-context-tokens", type=int, help="Strata context capacity (512–131072 tokens)")
    subparser.add_argument("--port", type=int, default=None, help="loopback port (defaults per runtime recipe; ephemeral when reusing)")
    subparser.add_argument("--max-tokens", type=int, default=max_tokens_default)
    subparser.add_argument("--adapter-path", default=None, help="LoRA adapter directory (mlx_lm only)")
    subparser.add_argument("--training-receipt", default=None, help="completed LoRA receipt selecting its pinned base and adapter")
    subparser.add_argument("--thinking", choices=["default", "off"], default="default",
                           help="off asks the chat template to skip reasoning (mlx_lm, splash); other runtimes report unsupported")
    subparser.add_argument('--system-prompt', help='default chat system prompt when the client supplies none (--jit)')
    subparser.add_argument('--default-temperature', type=float, help='temperature when the client omits it (--jit, 0–2)')
    subparser.add_argument('--default-top-p', type=float, help='top-p when the client omits it (--jit, 0–1)')
    subparser.add_argument('--default-top-k', type=int, help='top-k when the client omits it (--jit, 0–200)')
    subparser.add_argument('--default-min-p', type=float, help='min-p when the client omits it (--jit, 0–1)')
    subparser.add_argument('--default-repetition-penalty', type=float, help='repetition penalty when the client omits it (--jit, 1–2)')
    subparser.add_argument('--default-presence-penalty', type=float, help='presence penalty when the client omits it (--jit, -2–2)')
    subparser.add_argument('--default-frequency-penalty', type=float, help='frequency penalty when the client omits it (--jit, -2–2)')
    subparser.add_argument('--default-seed', type=int, help='seed when the client omits it (--jit, 0–2147483647)')
    subparser.add_argument("--m5-prefill", action="store_true",
                           help="opt-in M5 affine Q4 prompt kernel; unsupported hardware/models use native MLX")
    subparser.add_argument("--prompt-lookup", action="store_true",
                           help="opt-in code-edit decoding; plain greedy requests run one at a time")
    subparser.add_argument("--shared-prefix-cache-mib", type=int, help="reuse instruction prefixes within a keyed project endpoint (16–2048 MiB)")
    scheduling = subparser.add_mutually_exclusive_group()
    scheduling.add_argument("--serial-prefix-scheduling", action="store_true",
                            help="serve one request at a time and favor matching queued prefixes (requires --shared-prefix-cache-mib)")
    scheduling.add_argument("--adaptive-prefix-scheduling", action="store_true",
                            help="group likely prefix hits with one or two active requests (requires --shared-prefix-cache-mib)")
    scheduling.add_argument("--auto-prefix-scheduling", action="store_true",
                            help="wait briefly for repeated prefixes and keep normal parallelism for other prompts (requires --shared-prefix-cache-mib)")
    scheduling.add_argument("--capacity-prefix-scheduling", action="store_true",
                            help="group competing prefixes when the shared cache may be too small (requires --shared-prefix-cache-mib)")
    subparser.add_argument("--prefix-cache-gib", type=int,
                           help="reuse prompt prefixes across requests on a JIT MLX-VLM endpoint (1–64 GiB resident)")
    subparser.add_argument("--vision-cache", action="store_true",
                           help="opt-in bounded Qwen3-VL image feature reuse with MLX-VLM")
    subparser.add_argument("--ssd-moe-expert-memory-gb", type=float, default=None,
                           help="SSD-tiered MLX-LM MoE expert cache budget in GB (0.1–4096; requires --runtime mlx_lm and --jit)")
    subparser.add_argument("--jit", action="store_true", help="keep endpoint reachable; load local weights on inference requests")
    authentication = subparser.add_mutually_exclusive_group()
    authentication.add_argument("--api-key-file", help="private API key file for a supervised inference endpoint")
    authentication.add_argument("--api-key-sha256", help="verification digest for an API key held in a secure credential store")
    _add_memory_arguments(subparser)
    if include_reuse_flag:
        subparser.add_argument(
            "--reuse-existing",
            action="store_true",
            help="reuse a compatible live endpoint or wait for an in-flight launch instead of failing",
        )
    if include_launchd:
        subparser.add_argument("--launchd", action="store_true", help="install a launchd agent plist instead of spawning now")
        subparser.add_argument("--launchd-dir", default=None, help="launchd target directory (defaults to ~/Library/LaunchAgents)")
    subparser.add_argument("--confirm", action="store_true", help="authorize this reviewed server launch")
    subparser.add_argument("--preview-hash", help="hash returned by the separately reviewed serve start preview")
    subparser.add_argument("--receipts-dir", default=None, help="receipt root (defaults to the current directory)")
    subparser.add_argument("--hf-cache", default=None, help="Hugging Face cache root for the local-model gate")
    subparser.add_argument("--json", action="store_true")


def _add_serve_key_arguments(actions):
    key = actions.add_parser("key", help="manage private API key files for model routes and the front door")
    key_actions = key.add_subparsers(dest="key_command", required=True)
    for name, help_text in (
        ("create", "generate a new private key file"),
        ("import", "save an existing key from piped standard input to a new file"),
        ("inspect", "check the file and report its verification digest"),
    ):
        command = key_actions.add_parser(name, help=help_text)
        command.add_argument("--api-key-file", required=True, help="path to the private serving key")
        if name != "create":
            command.add_argument("--expected-sha256", help="require a match with this existing key digest")
        command.add_argument("--json", action="store_true")


def _add_serve_status_arguments(actions):
    status = actions.add_parser("status", help="cross-check serve receipts against live processes")
    status.add_argument("--receipts-dir", default=None)
    status.add_argument("--json", action="store_true")


def _add_serve_discover_arguments(actions):
    discover = actions.add_parser("discover", help="find engine services across registered and live receipt locations")
    discover.add_argument("--receipts-dir", action="append", default=[])
    discover.add_argument("--json", action="store_true")


# These commands do not need launch options, runtime probes or the SSD MoE index.
# Keep the full parser for help, unknown commands and callers inspecting the CLI.
_SERVE_FOCUSED_PARSERS = {
    "key": _add_serve_key_arguments,
    "status": _add_serve_status_arguments,
    "discover": _add_serve_discover_arguments,
}


def _add_serve_arguments(parser, selected=None):
    actions = parser.add_subparsers(dest="serve_command", required=True)
    if selected in _SERVE_FOCUSED_PARSERS:
        _SERVE_FOCUSED_PARSERS[selected](actions)
        return

    from .serve import MAX_TOKENS_DEFAULT
    tailnet = actions.add_parser("tailnet", help="share an authenticated managed endpoint over Tailscale")
    tailnet_actions = tailnet.add_subparsers(dest="tailnet_command", required=True)
    tailnet_start = tailnet_actions.add_parser("start", help="review and supervise one sharing session")
    tailnet_start.add_argument("--port", type=int, required=True)
    tailnet_start.add_argument("--https-port", type=int, default=8443)
    tailnet_start.add_argument("--receipts-dir")
    tailnet_start.add_argument("--confirm", action="store_true")
    tailnet_start.add_argument("--preview-hash")
    tailnet_start.add_argument("--watch-parent", action="store_true")
    tailnet_start.add_argument("--share-id")
    tailnet_start.add_argument("--json", action="store_true")
    tailnet_status = tailnet_actions.add_parser("status", help="inspect the managed share")
    tailnet_status.add_argument("--json", action="store_true")
    tailnet_stop = tailnet_actions.add_parser("stop", help="stop the owned share")
    tailnet_stop.add_argument("--expected-share-id")
    tailnet_stop.add_argument("--json", action="store_true")
    _add_serve_key_arguments(actions)
    service = actions.add_parser("protected-service", help="run an authenticated private-worker gateway in the foreground")
    service.add_argument("--describe", action="store_true")
    service.add_argument("--model")
    service.add_argument("--api-key-file")
    service.add_argument("--port", type=int)
    service.add_argument("--runtime-executable", default="mlx_lm.server")
    service.add_argument("--max-tokens", type=int, default=8192)
    front = actions.add_parser("front-door", help="route one loopback port to discovered model routes by name or role")
    front.add_argument("--port", type=int, required=True)
    front_key = front.add_mutually_exclusive_group(required=True)
    front_key.add_argument("--api-key-file")
    front_key.add_argument("--api-key-sha256")
    front_key.add_argument("--open-loopback", action="store_true", help="allow unauthenticated loopback inference on 127.0.0.1")
    front.add_argument("--receipts-dir", action="append", default=[])
    front.add_argument("--fleet-file", help="optional endpoint-fleet.json file mapping serving roles to models")
    front.add_argument("--watch-parent", action="store_true")
    front.add_argument("--json", action="store_true")
    private = actions.add_parser("private-worker", help="serve an existing model over a supervisor-owned Unix listener")
    private.add_argument("--describe", action="store_true", help="report the private transport protocol without starting a model")
    private.add_argument("--model")
    private.add_argument("--socket-fd", type=int)
    private.add_argument("--runtime-executable", default="mlx_lm.server")
    start = actions.add_parser(
        "start",
        help="preview, then confirmation-gated launch of a local MLX server",
    )
    _add_serve_launch_arguments(start, max_tokens_default=MAX_TOKENS_DEFAULT, include_launchd=True, include_reuse_flag=True)
    ensure = actions.add_parser(
        "ensure",
        help="idempotently reuse a compatible live MLX server or launch one on a free port",
    )
    _add_serve_launch_arguments(ensure, max_tokens_default=MAX_TOKENS_DEFAULT, include_launchd=False, include_reuse_flag=False)
    ensure.set_defaults(launchd=False, launchd_dir=None, reuse_existing=True)
    stop = actions.add_parser("stop", help="stop exactly the server a serve receipt owns")
    stop.add_argument("--port", type=int, required=True)
    stop.add_argument("--receipts-dir", default=None)
    stop.add_argument("--expected-pid", type=int, default=None)
    stop.add_argument("--expected-start", default=None, help="process start identity returned by service discovery")
    stop.add_argument("--if-idle", action="store_true", help="stop a Splash JIT endpoint only when idle")
    stop.add_argument("--json", action="store_true")
    unload = actions.add_parser("unload", help="release JIT model weights while keeping the endpoint reachable")
    unload.add_argument("--port", type=int, required=True)
    unload.add_argument("--expected-pid", type=int, default=None)
    unload.add_argument("--expected-start", default=None)
    unload.add_argument("--receipts-dir", default=None)
    unload.add_argument("--json", action="store_true")
    reclaim = actions.add_parser("reclaim-cache", help="release free allocator buffers from an idle resident task worker")
    reclaim.add_argument("--port", type=int, required=True)
    reclaim.add_argument("--expected-pid", type=int, required=True)
    reclaim.add_argument("--expected-start", default=None)
    reclaim.add_argument("--receipts-dir", default=None)
    reclaim.add_argument("--json", action="store_true")
    policy = actions.add_parser("policy", help="configure owned JIT memory management without restarting")
    policy.add_argument("--port", type=int, required=True)
    policy.add_argument("--expected-pid", type=int, required=True)
    policy.add_argument("--expected-start", default=None)
    policy.add_argument("--receipts-dir", default=None)
    policy.add_argument("--json", action="store_true")
    _add_memory_arguments(policy, clear_budget=True)
    _add_serve_status_arguments(actions)
    duplication = actions.add_parser("duplication-policy", help="inspect or update the host model duplication policy")
    selection = duplication.add_mutually_exclusive_group()
    selection.add_argument("--allow-model", action="append", metavar="MODEL")
    selection.add_argument("--clear", action="store_true")
    duplication.add_argument("--confirm", action="store_true")
    duplication.add_argument("--json", action="store_true")
    budget = actions.add_parser('budget', help='inspect or configure the shared agent memory budget')
    budget.add_argument('--limit-gb', type=float)
    budget.add_argument('--reserve-gb', type=float, default=8)
    budget.add_argument('--include-pid', type=int, action='append')
    budget.add_argument('--json', action='store_true')
    profiles = actions.add_parser("profile", help="save and reuse local memory, residency and execution settings")
    profile_actions = profiles.add_subparsers(dest="profile_command", required=True)
    for command in ("save", "show", "list", "delete"):
        action = profile_actions.add_parser(command)
        if command != "list":
            action.add_argument("name")
        action.add_argument("--receipts-dir", default=None)
        action.add_argument("--json", action="store_true")
        if command == "save":
            action.add_argument("--memory-budget-gb", type=float, default=None)
            action.add_argument("--min-headroom-gb", type=float, required=True)
            action.add_argument("--strata-context-tokens", type=int, default=None)
            action.add_argument("--strata-decoding", choices=["plain", "lookup", "mtp"], default=None)
            action.add_argument("--splash-max-memory-gb", type=float, default=None)
            action.add_argument("--splash-max-context", dest="splash_max_context_tokens", type=int, default=None)
            _add_splash_tuning_arguments(action)
            action.add_argument("--ssd-moe-expert-memory-gb", type=float, default=None,
                                help="SSD-tiered MLX-LM MoE expert cache budget in GB (0.1–4096)")
            action.add_argument("--idle-timeout", type=int, default=300)
            action.add_argument("--keep-loaded", action="store_true")
            action.add_argument("--unload-under-pressure", action=argparse.BooleanOptionalAction, default=True)
            action.add_argument("--execution-wait", dest="execution_wait_seconds", type=int, default=None)
            action.add_argument("--release-after-request", action=argparse.BooleanOptionalAction, default=None)
            _add_allocator_cache_arguments(action)
            _add_admission_arguments(action)
            action.add_argument("--replace", action="store_true")
    workflow = actions.add_parser("workflow", help="manage local serving workflows")
    workflow_actions = workflow.add_subparsers(dest="workflow_command", required=True)
    for command in ("save", "show", "list", "delete", "preview", "start", "status", "stop", "resolve", "stage", "handoff"):
        action = workflow_actions.add_parser(command)
        if command != "list":
            action.add_argument("--name", required=True)
        if command == "save":
            action.add_argument("--file", required=True)
        if command in ("resolve", "handoff"):
            action.add_argument("--role", required=True)
        if command == "stage":
            action.add_argument("--role", action="append", required=True)
        if command == "handoff":
            action.add_argument("--task-id", required=True)
            action.add_argument("--out")
        if command == "start":
            action.add_argument("--confirm", action="store_true", required=True)
            action.add_argument("--preview-hash", required=True)
        action.add_argument("--receipts-dir", default=None)
        action.add_argument("--json", action="store_true")
    _add_serve_discover_arguments(actions)
    from .ssd_moe_cli import add_inspect_ssd_moe_subcommand
    add_inspect_ssd_moe_subcommand(actions)


def _splash_memory_or_off(value):
    if value == "off":
        return "off"
    try:
        return float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a decimal GB value or 'off'") from error


def _add_splash_tuning_arguments(parser):
    from .splash_runtime import EFFORTS
    parser.add_argument("--splash-verify-rows", choices=["auto", "all"],
                        help="rows each decode cycle verifies; all keeps greedy and seeded output repeatable (default: auto)")
    parser.add_argument("--splash-cached-states", choices=["int8", "exact"],
                        help="cached recurrent state storage; exact keeps full precision at about 3x the memory (default: int8)")
    parser.add_argument("--splash-kv-format", choices=["int8", "bf16"],
                        help="KV cache storage; bf16 uses about twice the KV memory (default: int8)")
    parser.add_argument("--splash-reasoning-effort", choices=list(EFFORTS),
                        help="reasoning effort of every request, whatever the client asks; none turns thinking off")
    parser.add_argument("--splash-thinking-budget", dest="splash_thinking_token_budget", type=int,
                        help="thinking tokens of a request that sets no budget (0–1010000)")
    parser.add_argument("--splash-persistent-cache", action=argparse.BooleanOptionalAction, default=None,
                        help="keep Splash's SSD prompt cache across restarts")
    parser.add_argument("--splash-project-cache", help="named project SSD prompt cache")
    parser.add_argument("--splash-max-cache-disk-writes-gb", type=float, help="project cache write cap in decimal GB")
    parser.add_argument("--splash-max-cache-disk-gb", type=float,
                        help="SSD prompt cache quota in decimal GB (0 turns the cache off; default: Splash's own)")
    parser.add_argument("--splash-expert-memory-gb", type=_splash_memory_or_off,
                        help="RAM store for routed MoE experts in decimal GB (<=4096), or 'off' to load all experts (default: Splash's own)")
    parser.add_argument("--splash-ple-memory-gb", type=_splash_memory_or_off,
                        help="RAM row cache for PLE n-gram tables in decimal GB (<=4096), or 'off' to load the whole table (default: Splash's own)")
    parser.add_argument("--splash-sparse-kv-memory-gb", type=float,
                        help="RAM cache for SSD-backed block-sparse KV blocks in decimal GB (<=4096; default: Splash's own)")
    parser.add_argument("--splash-weights", choices=["original", "auto"],
                        help="how Splash loads model weights: original keeps file precision; auto loads BF16/F16 weights as Q8_0 (default: original)")


def _splash_tuning(arguments):
    from .splash_runtime import TUNING
    return {key: getattr(arguments, key) for key in TUNING if getattr(arguments, key) is not None}


def _add_allocator_cache_arguments(parser):
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument('--allocator-cache-limit-mib', type=int, default=None,
                       help='resident task worker free-buffer cache cap in MiB (0 disables caching)')
    limit.add_argument('--clear-allocator-cache-limit', action='store_true',
                       help='restore the worker native default allocator cache limit')
    parser.add_argument('--cache-reclaim', choices=['off', 'idle', 'pressure'], default=None,
                        help='reclaim idle resident worker cache; pressure requires --min-headroom-gb')


def _page_classes(value):
    return [page.strip() for page in value.split(",") if page.strip()]


def _add_admission_arguments(parser):
    from .memory_policy import (ADMISSION_BASES, AVAILABLE_PAGES, DEFAULT_AVAILABLE_PAGES, RUNTIME_ALLOWANCE_GB,
                                STRATA_RUNTIME_ALLOWANCE_GB, WEIGHT_OVERHEAD_RATIO)
    parser.add_argument("--admission-basis", choices=ADMISSION_BASES, default=None,
                        help="cold-load size when the runtime has a memory limit: the limit, or the weight "
                             "estimate bounded by it (default: limit)")
    parser.add_argument("--weight-overhead", dest="weight_overhead_ratio", type=float, default=None,
                        help="fraction added to weight bytes in cold-load estimates (0-1; default {})".format(
                            WEIGHT_OVERHEAD_RATIO))
    parser.add_argument("--runtime-allowance-gb", type=float, default=None,
                        help="GB of runtime workspace in cold-load estimates (default {}; Strata {})".format(
                            RUNTIME_ALLOWANCE_GB, STRATA_RUNTIME_ALLOWANCE_GB))
    parser.add_argument("--available-pages", type=_page_classes, default=None,
                        help="macOS vm_stat page classes counted as available, comma-separated from {} "
                             "(default: {})".format(", ".join(AVAILABLE_PAGES), ",".join(DEFAULT_AVAILABLE_PAGES)))


def _add_memory_arguments(parser, clear_budget=False):
    _add_allocator_cache_arguments(parser)
    _add_admission_arguments(parser)
    budgets = parser.add_mutually_exclusive_group()
    budgets.add_argument("--memory-budget-gb", type=float, default=None,
                        help="Strata model allowance or task job memory cap in GB; default reserve: 2 GB")
    if clear_budget:
        budgets.add_argument("--clear-memory-budget", action="store_true",
                             help="remove the model budget after active requests finish")
    parser.add_argument("--idle-timeout", type=int, default=None, help="unload after this many idle seconds (0 disables)")
    parser.add_argument("--execution-wait", dest="execution_wait_seconds", type=int, default=None, help="wait up to this many seconds for host compute (0-3600; default 0)")
    parser.add_argument("--release-after-request", action=argparse.BooleanOptionalAction, default=None, help="release model weights after each completed inference request")
    parser.add_argument("--keep-loaded", action=argparse.BooleanOptionalAction, default=None, help="prevent automatic idle unload after use")
    parser.add_argument("--unload-under-pressure", action=argparse.BooleanOptionalAction, default=None,
                        help="guard loaded requests and unload idle workers below --min-headroom-gb")
    parser.add_argument("--min-headroom-gb", type=float, default=None, help="reserve GB beyond estimated weights and runtime allowance")
    parser.add_argument("--context-tokens", type=int, default=None,
                        help="also reserve the KV cache for this many context tokens (1024-1048576; needs --min-headroom-gb)")


def _memory_arguments(arguments):
    from .memory_policy import from_cli
    return from_cli(arguments)


def _start_memory_policy(arguments, runtime):
    from .memory_policy import for_start
    return for_start(arguments, runtime)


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


def _run_serve(arguments):
    from . import inference_defaults
    if arguments.serve_command == "key":
        return _run_serve_key(arguments)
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
        plan = plan_start(
            arguments.repo,
            runtime,
            recipes,
            port=arguments.port,
            max_tokens=arguments.max_tokens,
            adapter_path=arguments.adapter_path,
            training_receipt=arguments.training_receipt,
            path=arguments.path,
            jit=arguments.jit,
            api_key_file=arguments.api_key_file,
            api_key_sha256=arguments.api_key_sha256,
            receipts_dir=arguments.receipts_dir,
            hf_cache=arguments.hf_cache,
            runtime_executable=executable,
            manifests=manifests,
            registries=registries,
            strata_speculation=arguments.strata_speculation == "on",
            strata_decoding=arguments.strata_decoding,
            strata_expert_memory_gb=arguments.strata_expert_memory_gb,
            strata_context_tokens=arguments.strata_context_tokens,
            memory_policy=_start_memory_policy(arguments, runtime),
            thinking=arguments.thinking,
            **inference_defaults.plan_options(vars(arguments)),
            m5_prefill=arguments.m5_prefill,
            prompt_lookup=arguments.prompt_lookup,
            shared_prefix_cache_mib=arguments.shared_prefix_cache_mib,
            serial_prefix_scheduling=arguments.serial_prefix_scheduling,
            adaptive_prefix_scheduling=arguments.adaptive_prefix_scheduling,
            auto_prefix_scheduling=arguments.auto_prefix_scheduling,
            capacity_prefix_scheduling=arguments.capacity_prefix_scheduling,
            prefix_cache_gib=arguments.prefix_cache_gib,
            vision_cache=arguments.vision_cache,
            splash_draft_model=arguments.splash_draft_model,
            splash_max_memory_gb=arguments.splash_max_memory_gb,
            splash_max_context_tokens=arguments.splash_max_context_tokens,
            splash_tuning=_splash_tuning(arguments),
            splash_chat_template=arguments.splash_chat_template,
            ssd_moe_expert_memory_gb=arguments.ssd_moe_expert_memory_gb,
            reuse_existing=reuse_existing,
        )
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


def _emit_serve_result(result, as_json, human=None):
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
    elif human:
        print(human)
    elif result.status == "ok":
        print(json.dumps(result.to_dict()["data"], indent=2))
    else:
        payload = result.to_dict()["error"]
        print("{0} failed [{1}]: {2}\nremediation: {3}".format(
            result.operation, payload["code"], payload["message"], payload["remediation"]
        ))
        if result.data.get('existing_services'):
            print(json.dumps(result.data['existing_services'], indent=2))
    return 0 if result.status == "ok" else 2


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


def _add_fleet_arguments(parser):
    actions = parser.add_subparsers(dest="fleet_command", required=True)
    for name in ("render", "apply"):
        action = actions.add_parser(
            name,
            help="{0} a one-shot per-role router configuration".format(name),
        )
        action.add_argument("--path", required=True, help="target router configuration file")
        action.add_argument("--assign", action="append", default=None, metavar="ROLE=REPO",
                            help="per-role model assignment (repeatable)")
        action.add_argument("--from-adoption", default=None, metavar="STATE",
                            help="read role assignments from a completed adopt handoff")
        action.add_argument("--runtime-map", action="append", default=None, metavar="ROLE=RUNTIME",
                            help="per-role runtime override: mlx_lm or mlx-vlm (repeatable)")
        action.add_argument("--port-map", action="append", default=None, metavar="ROLE=PORT",
                            help="per-role api_base port override (repeatable; defaults are mlx_lm 8080, mlx-vlm 8083)")
        action.add_argument("--allow-missing", action="store_true",
                            help="warn instead of failing when a model is not in a local inventory")
        action.add_argument("--json", action="store_true")
        if name == "apply":
            action.add_argument("--confirm", action="store_true", help="explicitly authorize this reviewed mutation")
            action.add_argument("--preview-hash", help="hash returned by the separately reviewed fleet apply preview")
            action.add_argument("--receipts-dir", help="directory for non-secret transaction receipts")
            action.add_argument("--endpoint", help="optional local runtime health endpoint")


def _fleet_inputs(arguments):
    from .fleet import FleetError, assignments_from_adoption, parse_assignments, parse_port_map, parse_runtime_map
    if arguments.assign and arguments.from_adoption:
        raise FleetError(
            "invalid_arguments",
            "--assign and --from-adoption are mutually exclusive.",
            "Pick explicit assignments or an adoption handoff, not both.",
        )
    if arguments.from_adoption:
        assignments = assignments_from_adoption(arguments.from_adoption)
    else:
        assignments = parse_assignments(arguments.assign)
    runtime_map = parse_runtime_map(arguments.runtime_map)
    port_map = parse_port_map(arguments.port_map)
    return assignments, runtime_map, port_map


def _fleet_missing_models(assignments):
    from .verification import LMStudioRuntimeClient, MLXVLMRuntimeClient, OllamaRuntimeClient, OpenAICompatibleRuntimeClient
    from .model_doctor import (
        collect_runtime_inventory,
        default_hf_cache,
        inspect_hf_cache,
    )

    known = {item["id"].casefold() for item in inspect_hf_cache(default_hf_cache())}
    runtime_clients = [
        OllamaRuntimeClient(),
        LMStudioRuntimeClient(),
        OpenAICompatibleRuntimeClient("mlx_lm", "http://127.0.0.1:8080"),
        MLXVLMRuntimeClient(),
        OpenAICompatibleRuntimeClient("litellm", "http://127.0.0.1:4000"),
    ]
    runtime_inventory, _errors = collect_runtime_inventory(runtime_clients)
    known.update(item["id"].casefold() for item in runtime_inventory)
    return sorted(
        repo for repo in set(assignments.values()) if repo.casefold() not in known
    )


def _run_fleet(arguments):
    from .fleet import FleetConfigAdapter, FleetError
    from .transactions import ConcurrentTransactionError, Transaction, _assert_safe_target, _read_regular
    operation = "fleet-{0}".format(arguments.fleet_command)
    try:
        assignments, runtime_map, port_map = _fleet_inputs(arguments)
        path = _assert_safe_target(arguments.path)
        existing = _read_regular(path).decode("utf-8")
        adapter = FleetConfigAdapter(path)
        content = adapter.render(assignments, runtime_map, existing=existing, port_map=port_map)
        missing = _fleet_missing_models(assignments)
        warnings = []
        if missing and not arguments.allow_missing:
            return _emit_wire_result(_wire_failure(
                operation,
                "model_not_local",
                "Models are not present in a local inventory: {0}".format(", ".join(missing)),
                "Download them first, or pass --allow-missing to record a reviewed warning.",
            ), arguments.json)
        if missing:
            warnings.append({
                "code": "model_not_local",
                "message": "Not in a local inventory: {0}".format(", ".join(missing)),
            })
        if arguments.fleet_command == "render":
            result = _wire_ok(operation, {
                "path": str(path), "assignments": assignments, "config": content,
                "validation": {"parse": True},
            })
            result.warnings.extend(warnings)
            return _emit_wire_result(result, arguments.json, human=content)
        transaction = Transaction(receipts_dir=arguments.receipts_dir)
        preview = transaction.preview([{
            "path": str(path), "content": content, "runtime": "litellm",
            "adapter": adapter, "endpoint": arguments.endpoint,
        }])
        if not arguments.confirm:
            result = _wire_ok(operation, {"preview": preview, "requires_confirmation": True})
            result.warnings.extend(warnings)
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(preview["diff"])
                print("Confirmation required: rerun with --confirm to apply this transaction.")
            return 2
        if not arguments.preview_hash:
            return _emit_wire_result(_wire_failure(
                operation, "preview_hash_required", "--confirm requires the preview hash from a prior preview.",
                "Run fleet apply without --confirm, inspect the preview, then pass its --preview-hash value.",
                {"preview": preview},
            ), arguments.json)
        if arguments.preview_hash != preview["preview_hash"]:
            return _emit_wire_result(_wire_failure(
                operation, "preview_stale", "The supplied preview hash does not match the current preview.",
                "Generate and inspect a new preview before confirming this mutation.",
                {"preview": preview},
            ), arguments.json)
        if not arguments.json:
            print(preview["diff"])
        receipt = transaction.apply(arguments.preview_hash)
        data = {"preview": preview, "receipt": _receipt_data(receipt)}
        result = _wire_ok(operation, data) if receipt.status == "applied" else _wire_failure(
            operation, receipt.status, "Fleet did not apply; receipt status is {0}.".format(receipt.status),
            "Inspect the receipt validation results and use the recorded recovery path before retrying.", data,
        )
        result.warnings.extend(warnings)
        return _emit_wire_result(result, arguments.json)
    except FleetError as error:
        return _emit_wire_result(_wire_failure(
            operation, error.code, str(error), error.remediation,
        ), arguments.json)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        code = "cooperative_lock_busy" if isinstance(error, ConcurrentTransactionError) else ("preview_stale" if str(error).startswith("preview is stale") else "fleet_failed")
        return _emit_wire_result(_wire_failure(
            operation, code, "Fleet could not complete: {0}".format(error),
            "Correct the assignments or target configuration, then render a new preview.",
        ), arguments.json)


def _watch_runtime_clients():
    from .verification import LMStudioRuntimeClient, MLXVLMRuntimeClient, OllamaRuntimeClient, OpenAICompatibleRuntimeClient
    return [
        OllamaRuntimeClient(),
        LMStudioRuntimeClient(),
        OpenAICompatibleRuntimeClient("mlx_lm", "http://127.0.0.1:8080"),
        MLXVLMRuntimeClient(),
        OpenAICompatibleRuntimeClient("litellm", "http://127.0.0.1:4000"),
    ]


def _add_watch_arguments(parser):
    actions = parser.add_subparsers(dest="watch_command", required=True)
    for name in ("snapshot", "diff"):
        action = actions.add_parser(
            name,
            help="{0} the owned-model Hugging Face watch state".format(name),
        )
        action.add_argument("--state-dir", default="./.mlx-agent-watch",
                            help="watch state root (default ./.mlx-agent-watch)")
        action.add_argument("--limit", type=int, default=6,
                            help="discovery results per role (default 6)")
        action.add_argument("--wired-root", action="append", default=None,
                            help="exact client file or directory to inspect (repeatable; default current project)")
        cache = action.add_mutually_exclusive_group()
        cache.add_argument("--hf-cache", help="inspect only this Hugging Face cache")
        cache.add_argument("--no-hf-cache", action="store_true", help="do not inspect a Hugging Face cache")
        action.add_argument("--owned-repo", action="append", default=[],
                            help="explicitly owned Hugging Face org/name ID (repeatable)")
        action.add_argument("--json", action="store_true")


def _run_watch(arguments):
    from .discovery import DiscoveryRequest
    from .watch import (
        WatchError, build_snapshot, collect_owned, diff_snapshots, read_baseline,
        snapshot_candidates, validate_owned_repos, write_snapshot,
    )
    operation = "watch-{0}".format(arguments.watch_command)
    try:
        explicit = validate_owned_repos(arguments.owned_repo)
        service, fixture_warning, fixture_error = _discovery_service_from_environment()
        if fixture_error is not None:
            return _emit_wire_result(fixture_error, arguments.json)
        result = service.discover(DiscoveryRequest(limit=arguments.limit))
        if result.status != "ok":
            error = result.to_dict()["error"]
            return _emit_wire_result(ResultEnvelope.fail(
                operation, error["code"], error["message"], error["remediation"]
            ), arguments.json)
        evidence = {}
        owned = collect_owned(_watch_runtime_clients(), hf_cache=arguments.hf_cache,
                              wired_roots=arguments.wired_root, include_hf_cache=not arguments.no_hf_cache,
                              owned_repos=explicit, evidence=evidence)
        candidates = snapshot_candidates(result.data)
        if arguments.watch_command == "snapshot":
            snapshot = build_snapshot(owned, candidates, **evidence)
            destination = write_snapshot(arguments.state_dir, snapshot)
            data = {
                "state": str(destination),
                "owned": len(snapshot["owned"]),
                "candidates": len(snapshot["candidates"]),
                "rotated_previous": snapshot["previous"] is not None,
                **evidence,
            }
            result = ResultEnvelope.ok(operation, data)
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Watch snapshot: {0} owned, {1} tracked repos -> {2}".format(
                    data["owned"], data["candidates"], data["state"]
                ))
            return 0
        baseline = read_baseline(arguments.state_dir)
        current = build_snapshot(owned, candidates, **evidence)
        findings = diff_snapshots(baseline, current)
        data = {
            "baseline_created_at": baseline["created_at"],
            "findings": findings,
            **evidence,
        }
        warnings = [
            {"code": finding["code"], "message": "{0}: {1}".format(finding["repo"], finding["detail"])}
            for finding in findings
        ]
        result = ResultEnvelope.ok(operation, data, warnings=warnings)
        if arguments.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print("Watch diff against {0}: {1} finding(s)".format(
                baseline["created_at"], len(findings)
            ))
            for finding in findings:
                print("  [{0}] {1} - {2}".format(finding["code"], finding["repo"], finding["detail"]))
        return 0
    except WatchError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation,
            "watch_failed",
            str(error),
            "Correct the state directory and retry; watch only writes its own state file.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("watch failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _add_intake_arguments(parser):
    actions = parser.add_subparsers(dest="intake_command", required=True)
    resolve = actions.add_parser(
        "resolve", help="classify a pasted Hugging Face model and say how it converts (read-only)"
    )
    resolve.add_argument("source", help="Hugging Face link or org/name id")
    resolve.add_argument("--revision", default=None)
    resolve.add_argument("--json", action="store_true")
    fetch = actions.add_parser(
        "fetch", help="preview, then confirmation-gated download of a model snapshot or one GGUF file"
    )
    fetch.add_argument("source")
    fetch.add_argument("--file", default=None)
    fetch.add_argument("--additional-file", action="append", default=[], help="exact companion or shard at the same immutable revision (repeatable)")
    fetch.add_argument("--revision", default=None)
    fetch.add_argument("--hf-cache", default=None)
    fetch.add_argument("--local-dir", default=None)
    fetch.add_argument("--storage-root", default=None, help="owned source-admission index (defaults to XDG state for immutable managed fetches)")
    fetch.add_argument("--downloads-dir", default=None, help="reviewed support-file location (inside a managed local destination)")
    fetch.add_argument(
        "--model-type", default=None,
        help="model_type from intake resolve; a ported type downloads only the port's files",
    )
    fetch.add_argument("--confirm", action="store_true")
    fetch.add_argument("--preview-hash")
    fetch.add_argument("--receipts-dir", default=None)
    fetch.add_argument("--json", action="store_true")
    status = actions.add_parser("status", help="cross-check download receipts against live processes")
    status.add_argument("--receipts-dir", default=None)
    status.add_argument("--json", action="store_true")
    analysis = actions.add_parser(
        "port-analysis", help="deterministic facts for porting an unsupported architecture (no weights)"
    )
    analysis.add_argument("source")
    analysis.add_argument("--revision", default=None)
    analysis.add_argument("--json", action="store_true")
    port_plan = actions.add_parser(
        "port-plan", help="draft a porting plan with a local loopback model (writes one Markdown file)"
    )
    port_plan.add_argument("source")
    port_plan.add_argument("--endpoint", required=True, help="loopback OpenAI-compatible base URL")
    port_plan.add_argument("--model", required=True, help="model id the endpoint serves")
    port_plan.add_argument("--revision", default=None)
    port_plan.add_argument("--context-tokens", type=int, default=32768)
    port_plan.add_argument("--max-tokens", type=int, default=4096)
    port_plan.add_argument("--out-dir", default=None)
    port_plan.add_argument("--json", action="store_true")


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


def _run_intake(arguments):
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


def _add_backend_arguments(parser):
    actions = parser.add_subparsers(dest="backend_command", required=True)
    listing = actions.add_parser("list", help="list declared converter backends and their install state")
    listing.add_argument("--receipts-dir", default=None)
    listing.add_argument("--json", action="store_true")
    for name, text in (
        ("install", "preview, then confirmation-gated install of an optional backend into its own venv"),
        ("remove", "preview, then move an installed optional backend to the Trash"),
    ):
        action = actions.add_parser(name, help=text)
        action.add_argument("backend")
        action.add_argument("--confirm", action="store_true")
        action.add_argument("--preview-hash")
        action.add_argument("--receipts-dir", default=None)
        action.add_argument("--json", action="store_true")


def _backend_list_human(report):
    lines = ["Backends under {0}:".format(report["root"])]
    for entry in report["backends"]:
        lines.append("  {0} {1}: {2} ({3} model types, {4})".format(
            entry["id"], entry["version"], entry["state"], entry["model_types"], entry["registry_source"]
        ))
    return "\n".join(lines)


def _run_backend(arguments):
    from .backend_install import list_backends, plan_install, plan_remove, remove_backend, start_install
    from .backends import BackendError
    operation = "backend-{0}".format(arguments.backend_command)
    try:
        if arguments.backend_command == "list":
            report = list_backends(receipts_dir=arguments.receipts_dir)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, report), arguments.json, human=_backend_list_human(report)
            )
        if arguments.backend_command == "install":
            plan = plan_install(arguments.backend)
            outcome = start_install(plan, receipts_dir=arguments.receipts_dir,
                                    confirm=arguments.confirm, preview_hash=arguments.preview_hash)
        else:
            plan = plan_remove(arguments.backend)
            outcome = remove_backend(plan, receipts_dir=arguments.receipts_dir,
                                     confirm=arguments.confirm, preview_hash=arguments.preview_hash)
        if outcome["status"] == "preview":
            result = ResultEnvelope.ok(operation, {"plan": plan, "requires_confirmation": True})
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Backend {0} plan for {1}; preview_hash: {2}".format(
                    arguments.backend_command, plan["id"], plan["preview_hash"]
                ))
                print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
            return 2
        return _emit_serve_result(ResultEnvelope.ok(operation, outcome), arguments.json)
    except BackendError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(operation, "backend_failed", str(error),
                                     "Correct the backend arguments or state, then retry.")
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("backend failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _add_convert_arguments(parser):
    from .convert import Q_BITS_CHOICES, FLOAT_BITS
    actions = parser.add_subparsers(dest="convert_command", required=True)
    start = actions.add_parser(
        "start",
        help="preview, then confirmation-gated quantization of a cached model",
    )
    source = start.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="publisher/model present in the local Hugging Face cache")
    source.add_argument("--gguf", help="path to a local .gguf file to dequantize and convert")
    start.add_argument(
        "--backend", default=None,
        help="optional converter backend for --repo (see backend list); default mlx-lm",
    )
    start.add_argument(
        "--model-type", default=None,
        help="model_type from intake resolve; selects a port's own converter when it ships one",
    )
    start.add_argument("--subfolder", default=None, help="checkpoint folder inside the repository (converts from the cache)")
    start.add_argument("--q-bits", type=int, default=4, choices=Q_BITS_CHOICES + FLOAT_BITS)
    start.add_argument("--out", default=None, help="output directory (default <model>-MLX-<bits>bit)")
    start.add_argument("--confirm", action="store_true", help="authorize this reviewed conversion")
    start.add_argument("--preview-hash", help="hash returned by the separately reviewed convert preview")
    start.add_argument("--receipts-dir", default=None)
    start.add_argument("--hf-cache", default=None)
    start.add_argument("--source-path", default=None, help="exact downloaded checkpoint directory for --repo; no second download")
    start.add_argument("--downloads-dir", default=None, help="exact reviewed support-file directory for --repo")
    start.add_argument("--projector", help="exact matching local vision projector GGUF")
    start.add_argument("--require-projector", action="store_true", help="refuse a missing or ambiguous vision projector")
    start.add_argument("--fetch-receipt", help="completed immutable managed fetch receipt for the primary source")
    start.add_argument("--dependency-fetch-receipt", action="append", default=[], help="completed managed dependency fetch receipt (repeatable)")
    start.add_argument("--require-completion", action="store_true", help="record actual worker exit and normalized output provenance")
    start.add_argument("--attempt-id", default=None, help=argparse.SUPPRESS)
    start.add_argument("--json", action="store_true")
    status = actions.add_parser("status", help="cross-check convert receipts against live processes")
    status.add_argument("--receipts-dir", default=None)
    status.add_argument("--json", action="store_true")
    scan = actions.add_parser(
        "scan",
        help="inventory local GGUF weights: converted, pending, and redundant copies",
    )
    scan.add_argument(
        "--gguf-root", action="append", default=None, dest="gguf_roots",
        help="directory to scan for .gguf files (repeatable)",
    )
    scan.add_argument(
        "--mlx-root", action="append", default=None, dest="mlx_roots",
        help="directory holding MLX outputs (repeatable; defaults to the GGUF roots)",
    )
    scan.add_argument("--receipts-dir", default=None)
    scan.add_argument("--limit", type=int, default=None, help="maximum files to inspect")
    scan.add_argument(
        "--no-signature", action="store_true",
        help="skip content signatures (faster, weaker duplicate detection)",
    )
    scan.add_argument("--compare-assets", action="store_true", help="compare same-size standalone model files by full SHA-256")
    scan.add_argument("--asset-exclude-root", action="append", default=[], help="exclude a directory from standalone model-file scanning (repeatable)")
    scan.add_argument("--pending-only", action="store_true", help="list only unconverted models")
    scan.add_argument("--json", action="store_true")
    transcribe = actions.add_parser(
        "transcribe",
        help="transcribe one audio file with a converted speech model (read-only verification canary)",
    )
    transcribe.add_argument("--path", required=True, help="converted speech model directory")
    transcribe.add_argument("--audio", required=True, help="audio file (WAV, FLAC, MP3)")
    transcribe.add_argument("--language", default=None, help="language code passed to models that take one")
    transcribe.add_argument("--words", action="store_true", help="also return each word's start and end seconds (Whisper models)")
    transcribe.add_argument("--timeout", type=int, default=300, help="seconds before the backend run is stopped")
    transcribe.add_argument("--json", action="store_true")
    separate = actions.add_parser(
        "separate",
        help="split one audio mix into a stem and the rest with a source-separation model",
    )
    separate.add_argument("--path", required=True, help="source-separation model directory")
    separate.add_argument("--audio", required=True, help="audio mix (WAV, FLAC, MP3)")
    separate.add_argument("--out", required=True, help="new absolute .wav path for the stem")
    separate.add_argument("--rest", default=None, help="new absolute .wav path for the mix minus the stem")
    separate.add_argument("--prompt", default=None,
                          help="the sound to separate, such as drums (text-prompted models such as SAM-Audio)")
    separate.add_argument("--anchors", help='SAM-Audio time spans in seconds, e.g. [["+",0,0.5],["-",1,2]] (clips up to 10s)')
    separate.add_argument("--timeout", type=int, default=1800, help="seconds before the backend run is stopped")
    separate.add_argument("--json", action="store_true")
    decide = actions.add_parser(
        "decide",
        help="answer typed questions about a state with a converted classification model (read-only verification canary)",
    )
    decide.add_argument("--path", required=True, help="converted classification model directory")
    decide.add_argument("--request", required=True, help='JSON file: {"state": ..., "questions": {...}}')
    decide.add_argument("--timeout", type=int, default=300, help="seconds before the backend run is stopped")
    decide.add_argument("--json", action="store_true")
    generate = actions.add_parser(
        "generate",
        help="render one prompt with a converted image-generation model to a new PNG (verification canary)",
    )
    generate.add_argument("--path", required=True, help="converted image model directory")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--out", required=True, help="new absolute .png path")
    generate.add_argument("--width", type=int, default=1024)
    generate.add_argument("--height", type=int, default=1024)
    generate.add_argument("--steps", type=int, default=40)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--image", action="append", default=[],
                          help="absolute reference still the render keeps consistent with (repeatable, up to the model's limit)")
    generate.add_argument("--timeout", type=int, default=1800, help="seconds before the backend run is stopped")
    generate.add_argument("--json", action="store_true")
    music = actions.add_parser("music", help="generate music from an existing local music model")
    music.add_argument("--path", required=True)
    music.add_argument("--caption", required=True)
    music.add_argument("--lyrics", default="[instrumental]")
    music.add_argument("--out", required=True)
    music.add_argument("--duration", type=float, default=15.0)
    music.add_argument("--steps", type=int, default=30)
    music.add_argument("--seed", type=int, default=42)
    music.add_argument("--bpm", type=int, help="tempo for ACE-Step models (30..300)")
    music.add_argument("--time-signature", type=int, help="beats per bar for ACE-Step models: 2, 3, 4 or 6")
    music.add_argument("--reference", help="absolute audio file whose style ACE-Step models follow")
    music.add_argument("--key", help='musical key for ACE-Step models, such as "F# minor"')
    music.add_argument("--planner-mode", choices=("auto", "off"), help="ACE-Step planning, prefer a local 4B or skip")
    music.add_argument("--planner-temp", type=float, help="ACE-Step planner sampling temperature (0..2)")
    music.add_argument("--guidance", type=float, help="ACE-Step diffusion guidance scale (0..20)")
    music.add_argument("--shift", type=float, help="ACE-Step diffusion timestep shift (0.1..10)")
    music.add_argument("--keep-caption", action="store_true",
                       help="send the caption to ACE-Step as written instead of the planner's rewrite")
    music.add_argument("--task", choices=("text2music", "cover", "repaint", "complete"), default="text2music",
                       help="ACE-Step models: cover keeps the source's melody, rhythm, chords and structure under the "
                            "caption and lyrics; repaint regenerates the repaint window and keeps the rest; complete "
                            "adds an accompaniment to a single track, such as a vocal stem (base checkpoints)")
    music.add_argument("--source", help="absolute audio file a cover, repaint or complete starts from; the take keeps "
                                        "its length")
    music.add_argument("--track", action="append",
                       help="a track complete adds, such as drums, bass, guitar, keyboard or strings; repeatable; "
                            "leave it out for a full accompaniment")
    music.add_argument("--cover-strength", type=float, help="how much of the source a cover keeps, 0..1 (default 1)")
    music.add_argument("--repaint-start", type=float, help="seconds into the source where the repaint starts")
    music.add_argument("--repaint-end", type=float, help="seconds into the source where the repaint ends")
    music.add_argument("--timeout", type=int, default=3600)
    music.add_argument("--json", action="store_true")
    compose = actions.add_parser(
        "compose", help="plan a song with the ACE-Step planner beside a music model: caption, lyrics, tempo and key (read-only)")
    compose.add_argument("--path", required=True, help="ACE-Step checkpoint directory with the planner beside it")
    compose.add_argument("--caption", required=True, help="style, instruments, mood and vocals (1..2000 characters)")
    compose.add_argument("--lyrics", required=True, help="lyrics under [section] tags, or [instrumental]")
    compose.add_argument("--bpm", type=int, help="tempo the plan keeps (30..300)")
    compose.add_argument("--duration", type=float, help="whole seconds the plan keeps (1..360)")
    compose.add_argument("--key", help='key the plan keeps, such as "F# minor"')
    compose.add_argument("--time-signature", type=int, help="beats per bar the plan keeps: 2, 3, 4 or 6")
    compose.add_argument("--language", help="vocal language code the plan keeps, such as en")
    compose.add_argument("--temperature", type=float, default=0.85, help="planner sampling temperature (0..2)")
    compose.add_argument("--timeout", type=int, default=900, help="seconds before the backend run is stopped")
    compose.add_argument("--json", action="store_true")
    speak = actions.add_parser(
        "speak",
        help="synthesize one text with a converted text-to-speech model to a new WAV (read-only verification canary)",
    )
    speak.add_argument("--path", required=True, help="converted text-to-speech model directory")
    speak.add_argument("--text", required=True, help="text to speak (1..2000 characters)")
    speak.add_argument("--out", required=True, help="new absolute .wav path")
    speak.add_argument("--voice", default=None, help="voice name the model lists, such as af_heart")
    speak.add_argument("--speed", type=float, default=1.0, help="speech speed multiplier (0.5..2.0)")
    speak.add_argument("--lang-code", default=None, help="language code passed to models that take one")
    speak.add_argument("--timeout", type=int, default=600, help="seconds before the backend run is stopped")
    speak.add_argument("--json", action="store_true")
    describe = actions.add_parser(
        "describe",
        help="answer one prompt, about an image, a video or neither, with a converted vision-language model (read-only)",
    )
    describe.add_argument("--path", required=True, help="converted vision-language model directory")
    describe.add_argument("--prompt", required=True, help="question about the media, or a text prompt (1..16000 characters)")
    describe.add_argument("--image", default=None, help="image file (png, jpg, jpeg, webp)")
    describe.add_argument("--video", default=None, help="video file (mp4, mov, m4v)")
    describe.add_argument("--max-tokens", type=int, default=256, help="answer length limit (1..4096)")
    describe.add_argument("--temperature", type=float, default=0.0)
    describe.add_argument("--fps", type=float, default=None, help="frames per second sampled from --video (0.1..8, default 1.0)")
    describe.add_argument("--max-pixels", type=int, default=None, help="shrink the media to at most this many pixels")
    describe.add_argument("--timeout", type=int, default=900, help="seconds before the backend run is stopped")
    describe.add_argument("--json", action="store_true")
    mesh = actions.add_parser("mesh", help="generate a GLB mesh from an image using a converted MLX model")
    mesh.add_argument("--path", required=True)
    mesh.add_argument("--image", required=True)
    mesh.add_argument("--out", required=True)
    mesh.add_argument("--steps", type=int, default=None, help="default: the model's own (TripoSG 50)")
    mesh.add_argument("--seed", type=int, default=42)
    mesh.add_argument("--resolution", type=int, default=None,
                      help="TripoSG 32, 64, 128, 256 or 512 (default); TRELLIS.2 512, 1024 (default) or 1536; "
                           "Pixal3D 1024 or 1536 (default)")
    mesh.add_argument("--guidance", type=float, default=None, help="default: the model's own (TripoSG 7)")
    mesh.add_argument("--max-faces", type=int, default=500000)
    mesh.add_argument('--denoiser-cache', choices=('off','adaptive'), default='off',
                      help='adaptive residual forecasting for TripoSG; may change geometry')
    mesh.add_argument('--cache-memory-mib', type=int, default=256,
                      help='adaptive feature-memory cap in MiB, 8..4096 (default: 256)')
    mesh.add_argument("--view", action="append", default=[],
                      help="TRELLIS.2: another image of the object, conditioning sampler steps in turn; repeatable")
    mesh.add_argument("--guide", default=None,
                      help="TRELLIS.2: a GLB whose surface voxels replace the sampled sparse structure")
    mesh.add_argument("--bbox", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                      help="TRELLIS.2: sizes with z up; the sampled shape takes their proportions and the mesh "
                           "their size")
    mesh.add_argument("--timeout", type=int, default=3600)
    mesh.add_argument("--json", action="store_true")
    video = actions.add_parser(
        "video",
        help="render one prompt with a converted text-to-video model to a new MP4 (verification canary)",
    )
    video.add_argument("--path", required=True, help="converted text-to-video model directory")
    video.add_argument("--prompt", required=True, help="scene description (1..2000 characters)")
    video.add_argument("--out", required=True, help="new absolute .mp4 path")
    video.add_argument("--width", type=int, default=832, help="frame width, a multiple of the model's alignment (16 for Wan2.1)")
    video.add_argument("--height", type=int, default=480, help="frame height, a multiple of the model's alignment (16 for Wan2.1)")
    video.add_argument("--frames", type=int, default=81, help="frames requested, 4n+1 (5..241); the MP4 can hold a few more (Wan2.1 decodes 4 frames per latent step)")
    video.add_argument("--fps", type=int, default=None, help="playback rate written to the MP4 (default: the model's, 16 for Wan2.1)")
    video.add_argument("--steps", type=int, default=None, help="denoising steps (default: the model's, 50 for Wan2.1)")
    video.add_argument("--seed", type=int, default=42)
    video.add_argument("--denoiser-cache", choices=("off", "adaptive"), default="off",
                       help="adaptive residual reuse for Wan2.1 T2V; may change generated frames")
    video.add_argument("--cache-memory-mib", type=int, default=256,
                       help="adaptive feature-memory cap in MiB, 8..4096 (default: 256)")
    video.add_argument("--image", default=None, help="absolute first-frame image (png, jpg, webp); LTX-2.3 models")
    video.add_argument("--audio", default=None,
                       help="absolute audio file the video follows and carries (wav, flac, mp3, m4a, aac); LTX-2.3 models")
    video.add_argument("--audio-start", type=float, default=None, help="seconds into --audio where the video starts (default 0)")
    video.add_argument("--timeout", type=int, default=3600, help="seconds before the backend run is stopped")
    video.add_argument("--json", action="store_true")


def _run_convert(arguments):
    from .compute import ComputeBusy, admitted_run
    from .convert import ConvertError, plan_convert, plan_gguf_convert, start_convert, status_convert
    from .decide import plan_decide, run_decide
    from .describe import plan_describe, run_describe
    from .generate import plan_generate, run_generate
    from .gguf import GGUFError
    from .inference_runner import InferenceError
    from .music import plan_music, run_music
    from .compose import plan_compose, run_compose
    from .separate import plan_separate, run_separate
    from .serve import default_model_present
    from .speak import plan_speak, run_speak
    from .transcribe import plan_transcribe, run_transcribe
    from .video import plan_video, run_video
    from .mesh import plan_mesh, run_mesh
    from .residency import MemoryAdmissionError
    operation = "convert-{0}".format(arguments.convert_command)

    def served_or_local(verb, runner, plan, out):
        # A typed endpoint that already holds this model runs the job; the model never loads twice.
        from . import served
        kind, parameters = served.request(verb, arguments)
        service = served.endpoint(arguments.path, kind)
        if service is not None:
            return served.run(service, kind, parameters, None if out is None else str(Path(out).expanduser()),
                              arguments.timeout)
        return admitted_run(verb, runner, plan, timeout=arguments.timeout)

    try:
        if arguments.convert_command == "status":
            entries = status_convert(arguments.receipts_dir)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, {"jobs": entries}), arguments.json,
                human=_convert_status_human(entries),
            )
        if arguments.convert_command == "transcribe":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            plan = plan_transcribe(arguments.path, arguments.audio, language=arguments.language, words=arguments.words)
            result = admitted_run("transcribe", run_transcribe, plan, timeout=arguments.timeout)
            human = result["text"]
            if arguments.words and not arguments.json:
                lines = ["{start:.3f}s - {end:.3f}s  {word}".format(**word) for word in result["words"]]
                human = "\n".join(([human] if human else []) + lines)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=human,
            )
        if arguments.convert_command == "separate":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            anchors = None
            if arguments.anchors is not None:
                anchors = json.loads(arguments.anchors)
                if anchors is None:
                    raise ValueError("--anchors must be a JSON array of signed time spans.")
            plan = plan_separate(arguments.path, arguments.audio, arguments.out, rest=arguments.rest,
                                 prompt=arguments.prompt, anchors=anchors)
            result = admitted_run("separate", run_separate, plan, timeout=arguments.timeout)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=result["path"],
            )
        if arguments.convert_command == "decide":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            result = admitted_run("decide", run_decide, plan_decide(arguments.path, arguments.request), timeout=arguments.timeout)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, result), arguments.json, human=json.dumps(result["answers"], indent=2),
            )
        if arguments.convert_command == "generate":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            plan = plan_generate(arguments.path, arguments.prompt, arguments.out, width=arguments.width,
                                 height=arguments.height, steps=arguments.steps, seed=arguments.seed,
                                 images=arguments.image)
            if arguments.image:
                # Served endpoints take no reference images, so a referenced render runs in its own process.
                result = admitted_run("generate", run_generate, plan, timeout=arguments.timeout)
            else:
                result = served_or_local("generate", run_generate, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "music":
            if not 1 <= arguments.timeout <= 14400:
                raise ValueError("--timeout must be 1..14400 seconds")
            plan = plan_music(arguments.path, arguments.caption, arguments.lyrics, arguments.out,
                              duration=arguments.duration, steps=arguments.steps, seed=arguments.seed,
                              bpm=arguments.bpm, time_signature=arguments.time_signature, reference=arguments.reference,
                              key=arguments.key, keep_caption=arguments.keep_caption, task=arguments.task,
                              source=arguments.source, cover_strength=arguments.cover_strength,
                              repaint_start=arguments.repaint_start, repaint_end=arguments.repaint_end,
                              tracks=arguments.track, guidance=arguments.guidance, shift=arguments.shift,
                              planner_mode=arguments.planner_mode, planner_temp=arguments.planner_temp)
            if arguments.task != "text2music":
                # Served endpoints take text2music jobs only, so a cover, repaint or complete runs in its own process.
                result = admitted_run("music", run_music, plan, timeout=arguments.timeout)
            else:
                result = served_or_local("music", run_music, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "compose":
            if not 1 <= arguments.timeout <= 3600:
                raise ValueError("--timeout must be 1..3600 seconds")
            plan = plan_compose(arguments.path, arguments.caption, arguments.lyrics, bpm=arguments.bpm,
                                duration=arguments.duration, key=arguments.key,
                                time_signature=arguments.time_signature, language=arguments.language,
                                temperature=arguments.temperature)
            result = admitted_run("compose", run_compose, plan, timeout=arguments.timeout)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["caption"])
        if arguments.convert_command == "speak":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            plan = plan_speak(arguments.path, arguments.text, arguments.out, voice=arguments.voice,
                              speed=arguments.speed, lang_code=arguments.lang_code)
            result = served_or_local("speak", run_speak, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "describe":
            if not 1 <= arguments.timeout <= 7200:
                raise ValueError("--timeout must be 1..7200 seconds")
            plan = plan_describe(arguments.path, arguments.prompt, image=arguments.image, video=arguments.video,
                                 max_tokens=arguments.max_tokens, temperature=arguments.temperature,
                                 fps=arguments.fps, max_pixels=arguments.max_pixels)
            if plan["input"]["kind"] == "text":
                # Served endpoints take image and video tasks; a text prompt runs locally.
                result = admitted_run("describe", run_describe, plan, timeout=arguments.timeout)
            else:
                result = served_or_local("describe", run_describe, plan, None)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["text"])
        if arguments.convert_command == "mesh":
            if not 1 <= arguments.timeout <= 14400:
                raise ValueError("--timeout must be 1..14400 seconds")
            plan = plan_mesh(arguments.path, arguments.image, arguments.out, steps=arguments.steps,
                             seed=arguments.seed, resolution=arguments.resolution, guidance=arguments.guidance,
                             max_faces=arguments.max_faces, denoiser_cache=arguments.denoiser_cache,
                             cache_memory_mib=arguments.cache_memory_mib, views=arguments.view,
                             guide=arguments.guide, bbox=arguments.bbox)
            result = served_or_local("mesh", run_mesh, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "video":
            if not 1 <= arguments.timeout <= 14400:
                raise ValueError("--timeout must be 1..14400 seconds")
            plan = plan_video(arguments.path, arguments.prompt, arguments.out, width=arguments.width,
                              height=arguments.height, frames=arguments.frames, fps=arguments.fps,
                              steps=arguments.steps, seed=arguments.seed,
                              denoiser_cache=arguments.denoiser_cache, cache_memory_mib=arguments.cache_memory_mib,
                              image=arguments.image, audio=arguments.audio, audio_start=arguments.audio_start)
            result = served_or_local("video", run_video, plan, arguments.out)
            return _emit_serve_result(ResultEnvelope.ok(operation, result), arguments.json, human=result["path"])
        if arguments.convert_command == "scan":
            report = _convert_scan(arguments)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, report), arguments.json,
                human=_convert_scan_human(report, arguments.pending_only),
            )
        if arguments.gguf:
            if arguments.source_path is not None:
                raise ConvertError("invalid_arguments", "--source-path is only valid with --repo.", "Pass the GGUF source through --gguf.")
            if arguments.backend not in (None, "mlx-lm"):
                raise ConvertError(
                    "invalid_arguments",
                    "GGUF conversion always uses the built-in mlx-lm backend.",
                    "Drop --backend when converting a GGUF file.",
                )
            plan = plan_gguf_convert(
                arguments.gguf, q_bits=arguments.q_bits, out=arguments.out, projector=arguments.projector,
                require_projector=arguments.require_projector, fetch_receipt=arguments.fetch_receipt,
                dependency_fetch_receipts=arguments.dependency_fetch_receipt, require_completion=arguments.require_completion,
            )
        else:
            plan = plan_convert(arguments.repo, q_bits=arguments.q_bits, out=arguments.out,
                                backend=arguments.backend, model_type=arguments.model_type,
                                subfolder=arguments.subfolder, hf_cache=arguments.hf_cache,
                                source_path=arguments.source_path, fetch_receipt=arguments.fetch_receipt, downloads_dir=arguments.downloads_dir,
                                dependency_fetch_receipts=arguments.dependency_fetch_receipt,
                                require_completion=arguments.require_completion)
            if arguments.projector or arguments.require_projector:
                raise ConvertError("invalid_arguments", "Projector selection is only valid with --gguf.", "Use the GGUF conversion source.")
        if not arguments.confirm:
            result = ResultEnvelope.ok(
                operation, {"plan": plan, "requires_confirmation": True}
            )
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Convert plan [{0}]: {1} -> {2} ({3}bit)".format(
                    plan["source"]["kind"], plan["repo"], plan["out"], plan["q_bits"]
                ))
                print("  argv: {0}".format(" ".join(plan["argv"])))
                if isinstance(plan.get("quantization_advisory"), dict):
                    adv = plan["quantization_advisory"]
                    if adv.get("message"):
                        print("  warning: {0}".format(adv["message"]))
                    if adv.get("recommendation"):
                        print("  advice: {0}".format(adv["recommendation"]))
                print("  preview_hash: {0}".format(plan["preview_hash"]))
                print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
            return 2
        from .compute import guarded_start
        outcome = guarded_start('convert', start_convert,
            plan,
            receipts_dir=arguments.receipts_dir,
            confirm=True,
            preview_hash=arguments.preview_hash,
            attempt_id=arguments.attempt_id,
            model_present=None if arguments.gguf else default_model_present(arguments.hf_cache),
        )
        receipt = outcome["receipt"]
        return _emit_serve_result(
            ResultEnvelope.ok(operation, outcome), arguments.json,
            human="convert started: {0} -> {1} (pid {2})\n  log: {3}".format(
                receipt["repo"], receipt["out"], receipt["pid"], receipt["log_path"]
            ),
        )
    except ComputeBusy as error:
        result = ResultEnvelope.fail(operation, "compute_busy", str(error), "Stop the owning model operation before retrying.")
    except MemoryAdmissionError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error),
                                     "Retry after a running model job finishes or an idle model unloads.",
                                     data={"memory": error.details})
    except (ConvertError, GGUFError, InferenceError) as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation,
            "convert_failed",
            str(error),
            "Correct the convert arguments or receipt state, then retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("convert failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _convert_scan(arguments):
    from .gguf import MAX_SCAN_FILES
    from .local_status import scan
    report = scan(
        _scan_roots(arguments),
        mlx_roots=arguments.mlx_roots or (),
        receipts=_scan_receipts(arguments),
        signature=not arguments.no_signature,
        limit=arguments.limit or MAX_SCAN_FILES,
        compare_assets=arguments.compare_assets,
        asset_exclude_roots=arguments.asset_exclude_root,
    )
    if arguments.pending_only:
        report = dict(report, models=[
            item for item in report["models"] if item["status"] == "pending"
        ])
    from .splash_runtime import annotate_support
    annotate_support(report["outputs"])
    return report


def _scan_roots(arguments, *, allow_empty=False):
    from .convert import ConvertError
    from .gguf import default_gguf_roots
    roots = arguments.gguf_roots if arguments.gguf_roots is not None else (
        [] if arguments.mlx_roots is not None else default_gguf_roots())
    if not allow_empty and not roots and not arguments.mlx_roots:
        raise ConvertError(
            "no_scan_roots",
            "No model roots were given and none of the well-known GGUF directories exist.",
            "Pass --gguf-root PATH or --mlx-root PATH for each model directory.",
        )
    return roots


def _scan_receipts(arguments):
    from .convert import load_receipts
    return load_receipts(arguments.receipts_dir)


def _human_bytes(count):
    value = float(count)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return "{0:.1f}{1}".format(value, unit)
        value /= 1024
    return "{0:.1f}TB".format(value)


def _convert_scan_human(report, pending_only=False):
    totals = report["totals"]
    lines = ["GGUF inventory: {0} files, {1} pending, {2} converted ({3})".format(
        totals["gguf"], totals["pending"], totals["converted"], _human_bytes(totals["bytes"])
    )]
    for item in report["models"]:
        if item["status"] == "shard":
            continue
        if pending_only and item["status"] != "pending":
            continue
        lines.append("  [{0}] {1}  {2} {3} {4}".format(
            item["status"], item["name"], item.get("architecture") or "?",
            item.get("quantization") or "?", _human_bytes(item["bytes"]),
        ))
    if totals["unreadable"]:
        lines.append("  {0} file(s) had unreadable headers.".format(totals["unreadable"]))
    ollama = report.get("ollama") or []
    if ollama:
        lines.append("Ollama models: {0} ({1})".format(len(ollama), _human_bytes(sum(item["bytes"] for item in ollama))))
        for item in ollama:
            lines.append("  {0}  {1} {2} {3}".format(
                item["name"], item["format"], item["quantization"], _human_bytes(item["bytes"]),
            ))
    duplicates = report["duplicates"]
    if duplicates:
        lines.append("Duplicates ({0} reclaimable):".format(
            _human_bytes(totals["reclaimable_bytes"])
        ))
        for group in duplicates:
            if group["kind"] == "exact":
                description = "identical model files" if group.get("verification") == "full_sha256" else "same model and quantization"
                lines.append("  {0}, keep {1}".format(description, group["keep"]))
                for path in group["redundant"]:
                    lines.append("    redundant: {0}".format(path))
            else:
                lines.append("  same model at {0}:".format("/".join(group["quantizations"])))
                for path in group["members"]:
                    lines.append("    variant: {0}".format(path))
    return "\n".join(lines)


def _convert_status_human(entries):
    if not entries:
        return "No convert receipts."
    lines = []
    for entry in entries:
        lines.append("  {0} ({1}bit) -> {2}: {3}".format(
            entry["repo"], entry["q_bits"], entry["out"], entry["state"]
        ))
    return "Convert jobs:\n" + "\n".join(lines)


def _add_lora_arguments(parser):
    from .lora import BATCH_DEFAULT, ITERS_DEFAULT, LAYERS_DEFAULT, LR_DEFAULT
    actions = parser.add_subparsers(dest="lora_command", required=True)
    inspect = actions.add_parser("inspect", help="check local training prerequisites and dataset splits without starting work")
    inspect.add_argument("--repo", default=None)
    inspect.add_argument("--data", default=None)
    inspect.add_argument("--batch-size", type=int, default=BATCH_DEFAULT)
    inspect.add_argument("--mask-prompt", action="store_true", help="check that only the answer can be used for training loss")
    inspect.add_argument("--hf-cache", default=None)
    inspect.add_argument("--json", action="store_true")
    start = actions.add_parser(
        "start",
        help="preview, then confirmation-gated LoRA training on a cached model",
    )
    start.add_argument("--repo", required=True, help="publisher/model base present in the local Hugging Face cache")
    start.add_argument("--data", required=True, help="dataset directory with train.jsonl")
    start.add_argument("--iters", type=int, default=ITERS_DEFAULT)
    start.add_argument("--batch-size", type=int, default=BATCH_DEFAULT)
    start.add_argument("--mask-prompt", action="store_true", help="compute loss only on the completion or final assistant answer")
    start.add_argument("--learning-rate", type=float, default=LR_DEFAULT)
    start.add_argument("--num-layers", type=int, default=LAYERS_DEFAULT, help="-1 trains all layers")
    start.add_argument("--lora-rank", type=int, default=None, help="LoRA rank (1..256)")
    start.add_argument("--lora-alpha", type=float, default=None, help="LoRA scaling alpha (>0)")
    start.add_argument("--lora-keys", default=None, help="comma-separated allowlisted LoRA target module names")
    start.add_argument("--grad-checkpoint", action="store_true", help="enable gradient checkpointing")
    start.add_argument("--max-seq-length", type=int, default=None, help="maximum sequence length (64..131072)")
    start.add_argument("--out", default=None, help="adapter output directory (default <model>-lora)")
    start.add_argument("--confirm", action="store_true", help="authorize this reviewed training run")
    start.add_argument("--preview-hash", help="hash returned by the separately reviewed lora preview")
    start.add_argument("--receipts-dir", default=None)
    start.add_argument("--hf-cache", default=None)
    start.add_argument("--json", action="store_true")
    status = actions.add_parser("status", help="cross-check lora receipts against live processes")
    status.add_argument("--receipts-dir", default=None)
    status.add_argument("--json", action="store_true")

    stop = actions.add_parser("stop", help="cancel a matching receipt-owned training process")
    stop.add_argument("--pid", type=int, required=True)
    stop.add_argument("--receipts-dir", default=None)
    stop.add_argument("--json", action="store_true")


def _run_lora(arguments):
    from .compute import ComputeBusy
    from .lora import LoraError, plan_lora, require_preview_hash, start_lora, status_lora
    from .serve import default_model_present
    operation = "lora-{0}".format(arguments.lora_command)
    try:
        if arguments.lora_command == "inspect":
            from .lora import inspect_lora
            report = inspect_lora(arguments.repo, arguments.data, arguments.batch_size, arguments.hf_cache,
                                  mask_prompt=arguments.mask_prompt)
            return _emit_serve_result(ResultEnvelope.ok(operation, report), arguments.json,
                                      human="\n".join("{0}: {1} — {2}".format(item["id"], item["status"], item["message"])
                                                      for item in report["checks"]))
        if arguments.lora_command == "stop":
            from .lora import stop_lora
            return _emit_serve_result(ResultEnvelope.ok(operation, stop_lora(arguments.pid, arguments.receipts_dir)),
                                      arguments.json, human="Training cancellation requested.")
        if arguments.lora_command == "status":
            entries = status_lora(arguments.receipts_dir)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, {"jobs": entries}), arguments.json,
                human=_lora_status_human(entries),
            )
        plan = plan_lora(
            arguments.repo,
            arguments.data,
            iters=arguments.iters,
            batch_size=arguments.batch_size,
            learning_rate=arguments.learning_rate,
            num_layers=arguments.num_layers,
            out=arguments.out,
            hf_cache=arguments.hf_cache,
            mask_prompt=arguments.mask_prompt,
            lora_rank=arguments.lora_rank,
            lora_alpha=arguments.lora_alpha,
            lora_keys=arguments.lora_keys,
            grad_checkpoint=arguments.grad_checkpoint,
            max_seq_length=arguments.max_seq_length,
        )
        if not arguments.confirm:
            result = ResultEnvelope.ok(
                operation, {"plan": plan, "requires_confirmation": True}
            )
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("LoRA plan: {0} + {1} train lines -> {2}".format(
                    plan["repo"], plan["dataset"]["train_lines"], plan["out"]
                ))
                print("  argv: {0}".format(" ".join(plan["argv"])))
                print("  preview_hash: {0}".format(plan["preview_hash"]))
                print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
            return 2
        from .compute import guarded_start
        require_preview_hash(plan, arguments.preview_hash)
        outcome = guarded_start('lora', start_lora,
            plan,
            receipts_dir=arguments.receipts_dir,
            confirm=True,
            preview_hash=arguments.preview_hash,
            model_present=default_model_present(arguments.hf_cache),
        )
        receipt = outcome["receipt"]
        return _emit_serve_result(
            ResultEnvelope.ok(operation, outcome), arguments.json,
            human="lora started: {0} -> {1} (pid {2})\n  log: {3}".format(
                receipt["repo"], receipt["out"], receipt["pid"], receipt["log_path"]
            ),
        )
    except ComputeBusy as error:
        result = ResultEnvelope.fail(operation, "compute_busy", str(error), "Stop the owning model operation before retrying.")
    except LoraError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation,
            "lora_failed",
            str(error),
            "Correct the lora arguments or receipt state, then retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("lora failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _lora_status_human(entries):
    if not entries:
        return "No lora receipts."
    lines = []
    for entry in entries:
        lines.append("  {0} -> {1}: {2}".format(
            entry["repo"], entry["out"], entry["state"]
        ))
    return "LoRA jobs:\n" + "\n".join(lines)


def _add_fuse_arguments(parser):
    actions = parser.add_subparsers(dest="fuse_command", required=True)
    start = actions.add_parser(
        "start",
        help="preview, then confirmation-gated LoRA fuse into the base model",
    )
    start.add_argument("--repo", required=True, help="publisher/model base present in the local Hugging Face cache")
    start.add_argument("--adapter", required=True, help="completed lora adapter directory")
    start.add_argument("--out", default=None, help="fused output directory (default <model>-fused)")
    start.add_argument("--dequantize", action="store_true", help="dequantize fused weights instead of re-quantizing")
    start.add_argument("--confirm", action="store_true", help="authorize this reviewed fuse")
    start.add_argument("--preview-hash", help="hash returned by the separately reviewed fuse preview")
    start.add_argument("--receipts-dir", default=None)
    start.add_argument("--hf-cache", default=None)
    start.add_argument("--json", action="store_true")
    status = actions.add_parser("status", help="cross-check fuse receipts against live processes")
    status.add_argument("--receipts-dir", default=None)
    status.add_argument("--json", action="store_true")


def _run_fuse(arguments):
    from .compute import ComputeBusy
    from .fuse import FuseError, plan_fuse, start_fuse, status_fuse
    from .serve import default_model_present
    operation = "fuse-{0}".format(arguments.fuse_command)
    try:
        if arguments.fuse_command == "status":
            entries = status_fuse(arguments.receipts_dir)
            return _emit_serve_result(
                ResultEnvelope.ok(operation, {"jobs": entries}), arguments.json,
                human=_fuse_status_human(entries),
            )
        plan = plan_fuse(
            arguments.repo,
            arguments.adapter,
            out=arguments.out,
            hf_cache=arguments.hf_cache,
            dequantize=arguments.dequantize,
        )
        if not arguments.confirm:
            result = ResultEnvelope.ok(
                operation, {"plan": plan, "requires_confirmation": True}
            )
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print("Fuse plan: {0} + {1} -> {2}".format(
                    plan["repo"], plan["adapter"], plan["out"]
                ))
                print("  argv: {0}".format(" ".join(plan["argv"])))
                print("  preview_hash: {0}".format(plan["preview_hash"]))
                print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
            return 2
        from .compute import guarded_start
        outcome = guarded_start("fuse", start_fuse,
            plan,
            receipts_dir=arguments.receipts_dir,
            confirm=True,
            preview_hash=arguments.preview_hash,
            model_present=default_model_present(arguments.hf_cache),
        )
        receipt = outcome["receipt"]
        return _emit_serve_result(
            ResultEnvelope.ok(operation, outcome), arguments.json,
            human="fuse started: {0} -> {1} (pid {2})\n  log: {3}".format(
                receipt["repo"], receipt["out"], receipt["pid"], receipt["log_path"]
            ),
        )
    except ComputeBusy as error:
        result = ResultEnvelope.fail(operation, "compute_busy", str(error), "Stop the owning model operation before retrying.")
    except FuseError as error:
        result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = ResultEnvelope.fail(
            operation,
            "fuse_failed",
            str(error),
            "Correct the fuse arguments or receipt state, then retry.",
        )
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        payload = result.to_dict()["error"]
        print("fuse failed [{0}]: {1}\nremediation: {2}".format(
            payload["code"], payload["message"], payload["remediation"]
        ))
    return 2


def _fuse_status_human(entries):
    if not entries:
        return "No fuse receipts."
    lines = []
    for entry in entries:
        lines.append("  {0} -> {1}: {2}".format(
            entry["repo"], entry["out"], entry["state"]
        ))
    return "Fuse jobs:\n" + "\n".join(lines)


def _add_wire_arguments(parser):
    actions = parser.add_subparsers(dest="wire_command", required=True)
    for name in ("render", "apply"):
        action = actions.add_parser(name, help="{0} a deterministic runtime configuration ({1})".format(name, "advisory lock protects cooperative writers" if name == "apply" else "safe render"))
        action.add_argument("model", help="Hugging Face model repository")
        action.add_argument("--target", choices=["ollama", "lmstudio", "mlx_lm", "mlx-vlm", "litellm", "openclaw"], default="mlx_lm")
        action.add_argument("--path", required=True, help="target configuration file")
        action.add_argument("--json", action="store_true")
        if name == "apply":
            action.add_argument("--confirm", action="store_true", help="explicitly authorize this reviewed mutation")
            action.add_argument("--preview-hash", help="hash returned by the separately reviewed wire apply preview")
            action.add_argument("--receipts-dir", help="directory for non-secret transaction receipts")
            action.add_argument("--endpoint", help="optional local runtime health endpoint")
    status = actions.add_parser("status", help="inspect a Wire receipt")
    status.add_argument("receipt")
    status.add_argument("--json", action="store_true")
    restore = actions.add_parser("rollback", help="restore a Wire receipt's exact backup")
    restore.add_argument("receipt")
    restore.add_argument("--confirm", action="store_true", help="explicitly authorize this rollback")
    restore.add_argument("--preview-hash", help="hash returned by the separately reviewed rollback preview")
    restore.add_argument("--json", action="store_true")


def _plugin_manifest():
    # The plugin tree exists only in a checkout; an installed package carries the runtime alone.
    return Path(__file__).resolve().parents[2] / "plugin.json"


def _env_path(name):
    value = os.environ.get(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _installer_registry():
    from .providers import ProviderRegistry
    home = _env_path("MLX_AGENT_HOME")
    config_root = _env_path("MLX_AGENT_CONFIG_ROOT") or _env_path("XDG_STATE_HOME")
    xdg_config_home = _env_path("XDG_CONFIG_HOME")
    return ProviderRegistry(
        _plugin_manifest(), home=home, config_root=config_root,
        xdg_config_home=xdg_config_home,
        openclaw_state_dir=_env_path("OPENCLAW_STATE_DIR"),
        hermes_home=_env_path("HERMES_HOME"),
        pi_agent_dir=_env_path("PI_CODING_AGENT_DIR"),
    )


def _add_installer_arguments(parser, include_providers=True):
    if include_providers:
        parser.add_argument("providers", nargs="*", help="explicit provider IDs; omit to inspect detected choices")
    parser.add_argument("--scope", choices=["user", "project"], default="user")
    parser.add_argument("--project", default=str(Path.cwd()), help="project root for project-scoped installation")
    parser.add_argument("--dry-run", action="store_true", help="show the reviewed plan without mutating files")
    parser.add_argument("--confirm", action="store_true", help="authorize a separately reviewed installer preview")
    parser.add_argument("--preview-hash", help="preview hash returned by the installer dry run")
    parser.add_argument("--json", action="store_true")


def _add_doctor_arguments(parser):
    _add_installer_arguments(parser)
    parser.add_argument(
        "--wired-root",
        action="append",
        default=None,
        help="root scanned for Wire-managed configs (repeatable; defaults to the project root)",
    )
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument(
        "--hf-cache",
        default=None,
        help="Hugging Face cache root (defaults to ~/.cache/huggingface/hub)",
    )
    cache.add_argument("--no-hf-cache", action="store_true", help="check wired configurations without reading a model cache")
    parser.add_argument(
        "--prune",
        action="store_true",
        help="preview deletion of incomplete HF cache snapshots (requires --confirm --preview-hash to execute)",
    )


def _run_model_doctor(arguments):
    from .verification import LMStudioRuntimeClient, MLXVLMRuntimeClient, OllamaRuntimeClient, OpenAICompatibleRuntimeClient
    from .model_doctor import (
        PruneError,
        default_hf_cache,
        execute_prune,
        plan_prune,
        run_model_doctor,
    )

    operation = "doctor-models"
    wired_roots = arguments.wired_root or [arguments.project]
    hf_cache = None if arguments.no_hf_cache else (arguments.hf_cache or default_hf_cache())
    if arguments.prune:
        if arguments.no_hf_cache:
            return _emit_serve_result(ResultEnvelope.fail(operation, "invalid_arguments", "Cache pruning requires a cache.",
                                      "Remove --no-hf-cache before reviewing cache cleanup."), arguments.json, human="Cache pruning requires a cache.")
        try:
            plan = plan_prune(hf_cache)
            outcome = execute_prune(
                plan,
                confirm=arguments.confirm,
                preview_hash=arguments.preview_hash,
            )
        except PruneError as error:
            result = ResultEnvelope.fail(operation, error.code, str(error), error.remediation)
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                payload = result.to_dict()["error"]
                print("doctor failed [{0}]: {1}\nremediation: {2}".format(
                    payload["code"], payload["message"], payload["remediation"]
                ))
            return 2
        if outcome["status"] == "preview":
            result = ResultEnvelope.ok(
                operation, {"plan": plan, "requires_confirmation": True}
            )
            if arguments.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                if not plan["candidates"]:
                    print("Nothing to prune: no incomplete cache snapshots.")
                for candidate in plan["candidates"]:
                    print("  prune: {0} ({1:.1f} GB) - {2}".format(
                        candidate["repo"], candidate["bytes"] / 1e9, candidate["path"]
                    ))
                if plan["candidates"]:
                    print("IRREVERSIBLE: these cache directories will be deleted permanently.")
                    print("  preview_hash: {0}".format(plan["preview_hash"]))
                    print("Confirmation required: rerun with --prune --confirm --preview-hash PREVIEW_HASH.")
            return 0 if not plan["candidates"] else 2
        result = ResultEnvelope.ok(operation, outcome)
        if arguments.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            removed = [item for item in outcome["removed"] if item.get("removed")]
            print("Pruned {0} incomplete snapshot(s).".format(len(removed)))
            for item in removed:
                print("  removed: {0}".format(item["repo"]))
        return 0
    runtime_clients = [
        OllamaRuntimeClient(),
        LMStudioRuntimeClient(),
        OpenAICompatibleRuntimeClient("mlx_lm", "http://127.0.0.1:8080"),
        MLXVLMRuntimeClient(),
        OpenAICompatibleRuntimeClient("litellm", "http://127.0.0.1:4000"),
    ]
    try:
        report = run_model_doctor(wired_roots, hf_cache, runtime_clients)
    except (OSError, TypeError, ValueError) as error:
        result = ResultEnvelope.fail(
            operation,
            "doctor_failed",
            str(error),
            "Correct the scanned roots and retry; doctor never mutates anything.",
        )
        if arguments.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            payload = result.to_dict()["error"]
            print("doctor failed [{0}]: {1}\nremediation: {2}".format(
                payload["code"], payload["message"], payload["remediation"]
            ))
        return 2
    warnings = [
        {"code": finding["code"], "message": "{0}: {1}".format(
            finding.get("path") or finding.get("model") or finding["code"],
            finding["remediation"],
        )}
        for finding in report["findings"]
    ]
    result = ResultEnvelope.ok(operation, report, warnings=warnings)
    if arguments.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        summary = report["summary"]
        print("Doctor: {0} model(s), {1} wired config(s), {2} finding(s)".format(
            summary["models"], summary["wired_configs"], summary["findings"]
        ))
        print("  hf-cache disk: {0:.1f} GB".format(summary["hf_cache_bytes"] / 1e9))
        for finding in report["findings"]:
            location = finding.get("path") or finding.get("model") or ""
            print("  [{0}] {1} - {2}".format(finding["code"], location, finding["remediation"]))
        for endpoint in report["endpoints"]:
            print("  endpoint {0}: {1}".format(endpoint["endpoint"], endpoint["status"]))
        for runtime_error in report["runtime_errors"]:
            print("  runtime unreachable: {0}".format(runtime_error))
    return 0


def _installer_result(operation, data, as_json, status="ok", error=None):
    result = ResultEnvelope.ok(operation, data) if status == "ok" else ResultEnvelope.fail(
        operation, error[0], error[1], error[2]
    )
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
    elif status == "ok":
        if data.get("selection_required"):
            available = [item["id"] for item in data["providers"] if item["available"]]
            print("No provider was selected. Detected providers: {0}".format(", ".join(available) if available else "none"))
        elif "preview" in data:
            compatibility = data.get("plan", {}).get("compatibility", [])
            if compatibility:
                print("Provider compatibility:")
                for item in compatibility:
                    details = "{0}: {1}".format(item["id"], item["state"])
                    if item.get("version"):
                        details += " (version {0})".format(item["version"])
                    if item.get("error") or item.get("warning"):
                        details += " - {0}".format(item.get("error") or item["warning"])
                    print(details)
            print(data["preview"]["diff"])
            print("Confirmation required: rerun with --confirm --preview-hash PREVIEW_HASH.")
        else:
            print(json.dumps(data, indent=2))
    else:
        print("{0} failed [{1}]: {2}\nremediation: {3}".format(operation, error[0], error[1], error[2]))
    return 0 if status == "ok" else 2


def _run_installer(arguments):
    from .installer import Installer, InstallerConflictError, InstallerPathError
    operation = arguments.command
    if operation == "doctor" and "models" in (getattr(arguments, "providers", None) or []):
        return _run_model_doctor(arguments)
    if not _plugin_manifest().is_file():
        return _installer_result(operation, {}, arguments.json, "error", (
            "plugin_files_unavailable",
            "Provider installation copies the mlx-agent plugin files, which the Python package does not include.",
            "Run this command from a clone of https://github.com/cavi-ai/mlx-agent, or install through the host's plugin marketplace.",
        ))
    try:
        installer = Installer(_installer_registry(), project_root=arguments.project)
        detections = [item.to_dict() for item in installer.detected()]
        selected = tuple(getattr(arguments, "providers", ()) or ())
        if operation == "providers" or not selected:
            return _installer_result(operation, {
                "providers": detections,
                "selection_required": operation != "providers",
                "mutated": False,
            }, arguments.json)
        plan = installer.plan(operation, selected, arguments.scope, arguments.project)
        if arguments.dry_run or (operation != "doctor" and not arguments.confirm):
            return _installer_result(operation, {"plan": plan.to_dict(), "preview": plan.preview, "mutated": False}, arguments.json)
        if operation != "doctor" and not arguments.preview_hash:
            return _installer_result(operation, {"plan": plan.to_dict(), "preview": plan.preview}, arguments.json, "error", (
                "preview_hash_required", "--confirm requires the hash from an inspected preview.",
                "Run the command with --dry-run, inspect its preview, then pass --preview-hash.",
            ))
        if operation != "doctor" and arguments.preview_hash != plan.preview["preview_hash"]:
            return _installer_result(operation, {"plan": plan.to_dict(), "preview": plan.preview}, arguments.json, "error", (
                "preview_stale", "The supplied preview hash does not match the current plan.",
                "Generate and inspect a new preview before confirming this mutation.",
            ))
        result = installer.execute(plan, arguments.preview_hash if operation != "doctor" else False)
        data = result if isinstance(result, dict) else result.to_dict()
        return _installer_result(operation, {"result": data, "mutated": operation != "doctor"}, arguments.json)
    except InstallerPathError as error:
        return _installer_result(operation, {}, arguments.json, "error", (
            "destination_not_writable", str(error), error.remediation,
        ))
    except InstallerConflictError as error:
        lock_code = "legacy_lock_busy" if str(error).startswith("legacy_lock_busy") else (
            "legacy_lock_recreated" if str(error).startswith("legacy_lock_recreated") else "artifact_conflict"
        )
        return _installer_result(operation, {}, arguments.json, "error", (
            lock_code, str(error),
            "Stop older mlx-agent processes and remove only recreated legacy locks." if lock_code != "artifact_conflict" else "Preserve the modified file or restore it to the receipt hash before retrying.",
        ))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        return _installer_result(operation, {}, arguments.json, "error", (
            "installer_failed", str(error), "Inspect the provider selection and preview, then correct the reported path or manifest issue.",
        ))


def legacy_scout_main(argv=None):
    parser = argparse.ArgumentParser(description="Discover MLX models on HuggingFace for this host.")
    _add_discovery_arguments(parser)
    return _run_discovery(parser.parse_args(argv), legacy=True)


def converter_main(argv=None):
    """Entry point for the bundled mlx-converter skill script."""
    parser = argparse.ArgumentParser(
        description="Inventory local GGUF weights and convert them to MLX.",
    )
    _add_convert_arguments(parser)
    return _run_convert(parser.parse_args(argv))


def build_parser(command=None, *, serve_command=None):
    """Build the parser; given a command name, only that command's arguments are defined."""
    def wanted(name):
        return command is None or command == name

    parser = argparse.ArgumentParser(description="MLX agent command-line core.")
    from . import __version__
    parser.add_argument("--version", action="version", version="mlx-agent " + __version__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    task = subcommands.add_parser("task", help="durable local inference tasks")
    if wanted("task"):
        from . import task_cli
        task_cli.add_arguments(task)
    subcommands.add_parser("lab", help="experiments, studies, datasets and training")
    builders = (
        ("discover", "discover MLX models for this host", _add_discovery_arguments),
        ("inspect-host", "inspect local Apple Silicon and runtime inventory without model discovery",
         _add_inspect_host_arguments),
        ("adopt", "run or inspect resumable model adoption", _add_adoption_arguments),
        ("research", "build a read-only domain research pack (markdown)", _add_research_arguments),
        ("blueprint", "emit a read-only MLX project design pack (quant/train guidance; no scaffolding)",
         _add_blueprint_arguments),
        ("wire", "render, apply, inspect, or roll back runtime wiring", _add_wire_arguments),
        ("bench", "measure a locally served model without downloading it", _add_bench_arguments),
        ("serve", "preview and launch a local MLX server (confirmation-gated)",
         lambda parser: _add_serve_arguments(parser, serve_command)),
        ("fleet", "render or apply a one-shot per-role router configuration", _add_fleet_arguments),
        ("watch", "snapshot and diff owned models against Hugging Face", _add_watch_arguments),
        ("convert", "preview and quantize a cached model (confirmation-gated)", _add_convert_arguments),
        ("lora", "preview and run LoRA training on a cached model (confirmation-gated)", _add_lora_arguments),
        ("fuse", "preview and fuse a LoRA adapter into its base (confirmation-gated)", _add_fuse_arguments),
        ("intake", "resolve, download, and analyze pasted Hugging Face models", _add_intake_arguments),
        ("backend", "list, install, or remove optional MLX converter backends (confirmation-gated)",
         _add_backend_arguments),
        ("providers", "list detected supported provider CLIs",
         lambda parser: _add_installer_arguments(parser, include_providers=False)),
        ("install", "install declared provider artifacts safely", _add_installer_arguments),
        ("update", "update declared provider artifacts safely", _add_installer_arguments),
        ("uninstall", "uninstall declared provider artifacts safely", _add_installer_arguments),
        ("doctor", "doctor declared provider artifacts safely", _add_doctor_arguments),
    )
    for name, help_text, add_arguments in builders:
        subparser = subcommands.add_parser(name, help=help_text)
        if wanted(name):
            add_arguments(subparser)
    return parser


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw[:2] == ["serve", "protected-service"]:
        from .protected_service import main as service_main
        from .model_serving import ModelServingError
        try:
            return service_main(raw[2:])
        except ModelServingError as error:
            print(json.dumps(ResultEnvelope.fail('serve-protected-service', error.code, str(error),
                                                 error.remediation, data=error.data).to_dict()), file=sys.stderr)
            return 1
        except (OSError, ValueError, ImportError, RuntimeError):
            print("Protected MLX service unavailable; verify its runtime, private key and local model.", file=sys.stderr)
            return 1
    if raw[:2] == ["serve", "front-door"]:
        from .front_door import main as front_main
        try:
            return front_main(raw[2:])
        except (OSError, ValueError):
            print("MLX front door unavailable; verify its port and private key.", file=sys.stderr)
            return 1
    if raw[:2] == ["serve", "private-worker"]:
        from .private_serve import main as private_main
        try:
            return private_main(raw[2:])
        except (OSError, ValueError, ImportError):
            print("Private MLX worker unavailable; verify the installed runtime and local model.", file=sys.stderr)
            return 1
    if raw and raw[0] == "lab":
        from .lab import run
        return run(raw[1:])
    command = raw[0] if raw and not raw[0].startswith("-") else None
    parser = build_parser(command, serve_command=raw[1] if command == "serve" and len(raw) > 1 else None)
    arguments = parser.parse_args(raw)
    if arguments.command == "task":
        from .task_cli import run
        return run(arguments)
    if arguments.command == "adopt":
        return _run_adoption(arguments)
    if arguments.command == "wire":
        return _run_wire(arguments)
    if arguments.command == "bench":
        return _run_bench(arguments)
    if arguments.command == "serve":
        return _run_serve(arguments)
    if arguments.command == "fleet":
        return _run_fleet(arguments)
    if arguments.command == "watch":
        return _run_watch(arguments)
    if arguments.command == "intake":
        return _run_intake(arguments)
    if arguments.command == "backend":
        return _run_backend(arguments)
    if arguments.command == "convert":
        return _run_convert(arguments)
    if arguments.command == "lora":
        return _run_lora(arguments)
    if arguments.command == "fuse":
        return _run_fuse(arguments)
    if arguments.command in {"providers", "install", "update", "uninstall", "doctor"}:
        return _run_installer(arguments)
    if arguments.command == "inspect-host":
        return _run_inspect_host(arguments)
    if arguments.command == "research":
        return _run_research(arguments)
    if arguments.command == "blueprint":
        return _run_blueprint(arguments)
    return _run_discovery(arguments, legacy=False)
