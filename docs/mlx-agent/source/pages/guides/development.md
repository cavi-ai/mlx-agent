# Development

The core runs from a checkout with Python 3.11+ and the standard library. Execute
it with `python3 scripts/mlx-agent`; a model runtime is needed only for commands
that run models. Development validators require `requirements-dev.txt`.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/mlx_agent/` | CLI, discovery, verification, transactions, and model lifecycle |
| `src/mlx_agent/resources/` | Backend manifests and locks, runtime recipes, probe assets, reference packs |
| `plugin.json`, `skills/`, `commands/`, `agents/` | Canonical provider capabilities and instructions |
| `providers/` | Generated native plugins and portable skill definitions |
| `schemas/` | Result, state, receipt, and integration contracts |
| `tests/` | Unit, integration, and contract tests |
| `docs/mlx-agent/source/` | Documentation navigation and publishable pages |

The legacy `skills/mlx-scout/scripts/scout.py` launcher wraps the shared core.
Use `scripts/mlx-agent` for new CLI examples. All providers use `src/mlx_agent/`.
OpenClaw, Hermes and AgentSkills share one runtime per installation under
`skills/.mlx-agent/`. Codex and Agy use the runtime at the plugin root.

## Local checks

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
PYTHONPATH=src .venv/bin/python scripts/validate_contracts.py
PYTHONPATH=src .venv/bin/python scripts/validate_json_schemas.py
PYTHONPATH=src .venv/bin/python scripts/generate_adapters.py --check
PYTHONPATH=src .venv/bin/python scripts/render_compatibility.py --check
PYTHONPATH=src .venv/bin/python scripts/validate_release_version.py
git diff --check
```

To regenerate one adapter, run `python3 scripts/generate_adapters.py --provider codex`.
Repeat `--provider` to include more adapters. Add `--check` to report drift without
writing files. Both commands leave unselected adapters alone, including the
Claude and Codex files that share the root inventory. Omit `--provider` to check
or regenerate all adapters.

To assemble a standalone plugin from the installer's file list, run
`python3 scripts/generate_adapters.py --provider agy --package-dir <empty-directory>`.
Use `--provider codex` for a standalone Codex marketplace.

Pull requests run the full Python 3.12 suite on Linux and native checks on
Apple Silicon. If GitHub cannot allocate a macOS runner, rerun the failed job.
Retries select the macOS 15 ARM64 image and retain the required check name.

CI audits every backend lock. [The Pillow ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
warns only for Pillow 13.0.0 while the audit reports no fix and project sources
avoid ImageMath. All other findings and incomplete audits fail the check.

The manual **Experiment regressions** workflow covers the
optional `_lab` engine. See [Experiments and training](../lifecycle/laboratory.md).
Fixture tests check contracts. Measuring model behavior requires a live runtime.

The opt-in release live smoke automatically selects only direct local Ollama,
LM Studio, or `mlx_lm` backends. LiteLLM is excluded from automatic live selection
because its loopback endpoint can route to remote or paid backends. Use it for
a live check only after establishing that the selected route stays local.

## MCP regression gate

With [MCP Eval](https://github.com/cavi-ai/mcp-eval) 0.8.0 installed, run the
same manifest used by CI against the stdio server:

```bash
MCPEVAL_HOME="$PWD/.run/mcp-eval" mcpeval probe \
  --server mlx-agent --manifest mcp-eval.manifest.json \
  -- python3 scripts/mlx-agent-mcp
```

The 27-case manifest covers all 20 probe kinds and checks protocol negotiation, catalog budgets, input validation,
structured results, parallel calls, pagination, bounded latency, repeated
calls, read-only workflows, and recovery after invalid input. It calls
only task capability discovery and rejected inputs; it does not run models or
change task state. A failed case or incomplete evaluation exits nonzero. CI
pins the evaluator and runs this gate in every test job, retaining JSON and
Markdown reports even when a probe fails.

It also checks optional cancellation, rejection of a 1 MB request, retryability
hints, compatibility with sampling and elicitation clients, and optional MCP surfaces.
Cancellation may finish the read-only call, but the session must remain usable.
Unadvertised subscriptions and argument completion produce no observations;
passing those capability checks does not claim those features are implemented.

`mlx_agent_capabilities` takes an empty argument object and returns task
capabilities without starting inference, accessing task state, or contacting
registries. Its read-only annotation allows discovery workflows and the
standard read-only battery. `mlx_agent_execute` includes actions that modify
files and start jobs, so it remains annotated as mutating and excluded from
read-only workflows. The readiness score measures discovery rather than model
execution; the manifest verdict is the regression gate. Invalid arguments
return JSON-RPC error `-32602` with `data.retryable: false`; retrying the same
input cannot correct it. The unit suite also
checks catalog annotations and that structured results preserve the text
response used by older clients.

Each newline-terminated stdio request is limited to 64 KiB, including its
newline. Oversized frames are discarded through the next newline before a
later request is read. Invalid JSON, non-finite numbers, and parser-limit
errors return a parse error without ending the session. Tool arguments retain
their separate 4096-byte UTF-8 limit.

## Check documentation artifacts

From the repository root, choose a temporary staging destination:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_docs.py --destination .tmp/docs-check
PYTHONPATH=src .venv/bin/python scripts/build_docs.py --check --destination .tmp/docs-check
PYTHONPATH=src .venv/bin/python -m unittest tests.contracts.test_docs tests.contracts.test_docs_artifact
```

The build copies source pages and navigation into an artifact with a content
digest. `--check` checks its file inventory, digest, and provenance shape; it
does not compare each page's bytes with the current source. Rebuild the staging
directory after editing pages. Release builds pass the tagged commit explicitly
with `--commit`; a local build is not evidence that a release has been published.

See [Version and support](../release/version-and-support.md) for distribution.
