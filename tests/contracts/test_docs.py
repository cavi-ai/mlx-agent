"""Documentation and compatibility claims must match the shipped provider contract."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
import mlx_agent
from mlx_agent.cli import build_parser
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = ROOT / "compatibility" / "providers.json"
RELEASE_EVIDENCE_PATH = ROOT / "compatibility" / "release-evidence.json"
README_PATH = ROOT / "README.md"
RENDERER_PATH = ROOT / "scripts" / "render_compatibility.py"
APPLE_SILICON_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "apple-silicon.yml"
TEST_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "test.yml"
TOOL_USE_DOC_PATHS = (
    ROOT / "docs" / "mlx-agent" / "source" / "pages" / "reference" / "evidence.md",
    ROOT / "docs" / "guides" / "scout.md",
    ROOT / "docs" / "guides" / "adopt.md",
    ROOT / "docs" / "security.md",
)
NATIVE_PROVIDERS = ("claude", "codex", "agy", "opencode", "openclaw", "hermes", "gemini", "pi")
PROVIDERS = NATIVE_PROVIDERS + ("agentskills",)
COMMANDS = ("mlx-scout", "mlx-adopt", "mlx-wire", "mlx-bench", "mlx-doctor", "mlx-watch", "mlx-fleet", "mlx-task")
EVIDENCE_FIELDS = ("schema", "install_round_trip", "native_discovery", "bundle_execution", "model_backed_invocation")
# Three dotted numbers inside a longer run, such as a loopback address, are not a version.
VERSION_PATTERN = re.compile(r"\b(?<!\d\.)\d+\.\d+\.\d+\b(?!\.\d)")


class DocumentationContractTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MATRIX_PATH.is_file(), "compatibility/providers.json must exist")
        self.matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        self.readme = README_PATH.read_text(encoding="utf-8")

    def test_matrix_records_complete_evidence_for_every_provider(self):
        self.assertEqual(mlx_agent.__version__, self.matrix["plugin_version"])
        self.assertEqual(set(PROVIDERS), set(self.matrix["providers"]))
        self.assertEqual(
            {"supported", "not-run", "blocked", "static", "fixture"},
            set(self.matrix["allowed_evidence_statuses"]),
        )
        for provider_id, entry in self.matrix["providers"].items():
            with self.subTest(provider=provider_id):
                self.assertEqual(provider_id, entry["id"])
                self.assertIsInstance(entry["minimum_version"], str)
                self.assertIsInstance(entry["last_tested_version"], str)
                self.assertEqual(["user", "project"], entry["scopes"])
                self.assertTrue(entry["config_paths"])
                if provider_id == "pi":
                    self.assertEqual("mlx-agent", entry["model_provider"])
                    self.assertEqual({}, entry["capabilities"])
                else:
                    self.assertEqual(set(COMMANDS), {item["command"] for item in entry["capabilities"].values()})
                    self.assertEqual({"scout", "adopt", "wire", "bench", "doctor", "watch", "fleet", "task"}, set(entry["capabilities"]))
                self.assertEqual({"status", "date", "summary"}, set(entry["last_smoke_test"]))
                self.assertEqual(
                    {"id", "status", "date", "environment", "cli_version", "scopes_tested", "native_discovery", "fixture_bundle", "uninstall"},
                    set(entry["release_evidence"]),
                )
                self.assertTrue(entry["release_evidence"]["id"])
                self.assertIn(entry["release_evidence"]["status"], self.matrix["allowed_evidence_statuses"])
                date.fromisoformat(entry["release_evidence"]["date"])
                self.assertTrue(entry["release_evidence"]["environment"])
                self.assertIsInstance(entry["release_evidence"]["scopes_tested"], list)
                self.assertIn(entry["last_smoke_test"]["status"], self.matrix["allowed_evidence_statuses"])
                date.fromisoformat(entry["last_smoke_test"]["date"])
                self.assertTrue(entry["last_smoke_test"]["summary"])
                self.assertEqual(set(EVIDENCE_FIELDS), set(entry["evidence"]))
                for evidence in EVIDENCE_FIELDS:
                    self.assertIn(entry["evidence"][evidence]["status"], self.matrix["allowed_evidence_statuses"])

    def test_release_evidence_is_redacted_and_covers_every_matrix_provider(self):
        self.assertTrue(RELEASE_EVIDENCE_PATH.is_file())
        evidence = json.loads(RELEASE_EVIDENCE_PATH.read_text(encoding="utf-8"))
        self.assertEqual("1.1", evidence["schema_version"])
        self.assertEqual(self.matrix["plugin_version"], evidence["plugin_version"])
        self.assertEqual(self.matrix["allowed_evidence_statuses"], evidence["allowed_evidence_statuses"])
        self.assertEqual(set(PROVIDERS), set(evidence["providers"]))
        for provider_id, matrix_entry in self.matrix["providers"].items():
            with self.subTest(provider=provider_id):
                self.assertEqual(matrix_entry["release_evidence"], evidence["providers"][provider_id])
        self.assertEqual(
            {"schema_version", "plugin_version", "allowed_evidence_statuses", "providers"},
            set(evidence),
        )
        serialized = json.dumps(evidence).lower()
        self.assertNotIn("auth.json", serialized)
        self.assertNotIn("secret-value", serialized)

    def test_native_provider_docs_cover_install_lifecycle_and_exact_invocation(self):
        for provider_id in NATIVE_PROVIDERS:
            with self.subTest(provider=provider_id):
                entry = self.matrix["providers"][provider_id]
                document = ROOT / entry["documentation"]
                self.assertTrue(document.is_file(), "native provider documentation is required")
                text = document.read_text(encoding="utf-8")
                for command in ("install", "update", "uninstall", "doctor"):
                    self.assertIn("mlx-agent {0}".format(command), text)
                for capability in entry["capabilities"].values():
                    self.assertIn(capability["invocation"], text)
                if provider_id == "pi":
                    self.assertIn("/model", text)
                    self.assertIn(entry["model_provider"], text)
                self.assertIn("--dry-run", text)
                self.assertIn("--preview-hash", text)

    def test_universal_docs_cover_workflows_and_safety_boundaries(self):
        for path in (
            "docs/install/index.md",
            "docs/guides/scout.md",
            "docs/guides/adopt.md",
            "docs/guides/wire.md",
            "docs/security.md",
            "docs/adding-a-provider.md",
            "docs/migrating-from-v0.1.md",
        ):
            self.assertTrue((ROOT / path).is_file(), path)
        for name in COMMANDS:
            self.assertIn(name, self.readme)
        self.assertIn("docs/install/index.md", self.readme)

    def test_each_canonical_tool_use_doc_states_its_required_contract(self):
        required_by_document = {
            "evidence.md": (
                r"\btool-use\b",
                r"primary role",
                r"metadata.+not verification",
                r"schema-valid synthetic (?:runtime )?tool call",
            ),
            "scout.md": (
                r"\btool-use\b",
                r"primary role",
                r"metadata.+not verification",
                r"metadata-only",
                r"heuristic-only",
                r"strength",
            ),
            "adopt.md": (
                r"\btool-use\b",
                r"schema-valid synthetic (?:runtime )?tool call",
                r"metadata-only",
                r"heuristic-only",
                r"install.+shortlisted candidate",
                r"start adoption again",
            ),
            "security.md": (
                r"does not pull, install, or download",
                r"no real user tool",
                r"synthetic tool definition",
                r"raw prompt.+response.+endpoint.+credentials.+not persisted",
                r"mlx-vlm",
                r"unsupported-runtime",
                r"live smoke.+only direct local.+Ollama.+LM Studio.+mlx_lm",
                r"excludes LiteLLM.+auto-selection.+remote or paid",
            ),
        }
        for path in TOOL_USE_DOC_PATHS:
            text = path.read_text(encoding="utf-8")
            patterns = required_by_document[path.name]
            for pattern in patterns:
                with self.subTest(document=str(path.relative_to(ROOT)), pattern=pattern):
                    self.assertRegex(text, re.compile(pattern, re.IGNORECASE | re.DOTALL))
        self.assertIn("docs/mlx-agent/source/pages/reference/evidence.md", self.readme)

    def test_readme_gives_native_setup_and_links_provider_guides(self):
        blocks = re.findall(r"```(?:bash|sh)\s*\n(.*?)\n```", self.readme, re.DOTALL)
        examples = 0
        for block in blocks:
            for line in re.sub(r"\\\s*\n", " ", block).splitlines():
                argv = shlex.split(line, comments=True)
                if "scripts/mlx-agent" not in argv:
                    continue
                examples += 1
                with self.subTest(command=line):
                    build_parser().parse_args(argv[argv.index("scripts/mlx-agent") + 1:])
        self.assertGreater(examples, 0, "README must include an mlx-agent CLI example")
        self.assertIn("docs/mlx-agent/source/pages/introduction/installation.md", self.readme)
        self.assertIn("docs/install/index.md", self.readme)
        for guide, provider in (("docs/install/index.md", "agentskills"), ("docs/install/openclaw.md", "openclaw")):
            with self.subTest(provider=provider):
                self.assertIn(guide, self.readme)
                self.assertIn("python3 scripts/mlx-agent install {0} --scope user --dry-run --json".format(provider), (ROOT / guide).read_text(encoding="utf-8"))

    def test_public_tree_excludes_internal_agent_work_artifacts(self):
        artifact_root = ROOT / "docs" / "superpowers"
        self.assertFalse(any(path.is_file() for path in artifact_root.rglob("*")))
        self.assertFalse((ROOT / "docs" / "release-checklist.md").exists())

    def test_user_facing_docs_exclude_internal_validation_narratives(self):
        user_docs = [README_PATH, ROOT / "docs" / "install" / "index.md"]
        user_docs.extend(sorted((ROOT / "docs" / "install").glob("*.md")))
        content = "\n".join(path.read_text(encoding="utf-8") for path in user_docs)
        for internal_phrase in (
            "Task 12",
            "user authorization",
            "DNS-blocked",
            "fixture-level",
            "Current evidence covers",
            "no model-backed slash-command response is claimed",
            "not supported by current evidence",
        ):
            self.assertNotIn(internal_phrase, content)

    def test_pull_requests_use_the_hosted_apple_silicon_runner(self):
        tests = TEST_WORKFLOW_PATH.read_text(encoding="utf-8")
        lifecycle = tests.split("\n  contracts-and-install-lifecycle:\n", 1)[1].split("\n  coverage:\n", 1)[0]
        runners = re.search(r"fromJSON\(github\.event_name == 'pull_request' && '([^']+)' \|\| '([^']+)'\)", lifecycle)
        self.assertIsNotNone(runners, "expected separate pull request and main runner selections")
        self.assertIn("macos-latest", json.loads(runners[1]))
        self.assertNotIn("macos-latest", json.loads(runners[2]))
        self.assertIn("runs-on: ${{ matrix.os }}", lifecycle)
        self.assertIn('test "$(uname -m)" = "arm64"', tests)
        self.assertIn("MLX_AGENT_FIXTURE=tests/fixtures/scout_responses.json", tests)
        self.assertNotIn("self-hosted", tests)
        workflow = APPLE_SILICON_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertNotIn("pull_request", workflow)
        release_job = workflow.split("  release-live-runtime-health:", 1)[1]
        self.assertIn("runs-on: [self-hosted, macOS, ARM64, apple-silicon]", release_job)
        self.assertIn("vars.MLX_AGENT_LIVE_TOOL_USE == '1'", release_job)
        self.assertIn("MLX_AGENT_LIVE_TOOL_USE: 1", release_job)
        self.assertIn("tests.integration.test_tool_use_live", release_job)
        health_index = release_job.index("Require a configured live supported-runtime endpoint")
        live_test_index = release_job.index("tests.integration.test_tool_use_live")
        self.assertGreater(live_test_index, health_index)

    def test_readme_claims_only_providers_in_compatibility_matrix(self):
        provider_docs = {
            path.stem for path in (ROOT / "docs" / "install").glob("*.md")
            if path.name != "index.md"
        }
        self.assertEqual(set(NATIVE_PROVIDERS), provider_docs)
        for entry in self.matrix["providers"].values():
            if entry["id"] != "agentskills":
                self.assertIn(entry["display_name"], self.readme)
        documented_versions = set(VERSION_PATTERN.findall(self.readme))
        documented_versions.update(
            version
            for path in (ROOT / "docs" / "install").glob("*.md")
            for version in VERSION_PATTERN.findall(path.read_text(encoding="utf-8"))
        )
        matrix_versions = {
            entry["last_tested_version"] for entry in self.matrix["providers"].values()
            if re.fullmatch(r"\d+\.\d+\.\d+", entry["last_tested_version"])
        }
        matrix_versions.add(self.matrix["plugin_version"])
        self.assertTrue(documented_versions.issubset(matrix_versions))

    def test_compatibility_block_is_rendered_from_the_matrix_and_current(self):
        self.assertTrue(RENDERER_PATH.is_file(), "compatibility renderer must exist")
        result = subprocess.run(
            ["python3", str(RENDERER_PATH), "--check"],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("<!-- compatibility:begin -->", self.readme)
        self.assertIn("<!-- compatibility:end -->", self.readme)
        block = self.readme.split("<!-- compatibility:begin -->", 1)[1].split("<!-- compatibility:end -->", 1)[0]
        self.assertIn("both user and project scopes", block)
        for entry in self.matrix["providers"].values():
            self.assertIn(entry["display_name"], self.readme)
            self.assertIn(entry["documentation"], block)
            for capability in entry["capabilities"].values():
                self.assertIn(capability["invocation"], block)
            self.assertNotIn(entry["last_smoke_test"]["summary"], block)
            for path in entry["config_paths"]:
                self.assertNotIn(path, block)
        for internal_label in (
            "Compatibility evidence",
            "Latest smoke",
            "Evidence",
            "not-run",
            "blocked",
            "not supported by current evidence",
        ):
            self.assertNotIn(internal_label, block)

    def test_compatibility_renderer_detects_readme_drift(self):
        self.assertTrue(RENDERER_PATH.is_file(), "compatibility renderer must exist")
        with tempfile.TemporaryDirectory() as directory:
            readme = Path(directory) / "README.md"
            shutil.copyfile(README_PATH, readme)
            readme.write_text(readme.read_text(encoding="utf-8").replace("<!-- compatibility:end -->", "<!-- compatibility:drift -->"), encoding="utf-8")
            result = subprocess.run(
                ["python3", str(RENDERER_PATH), "--check", "--readme", str(readme)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(0, result.returncode)
        self.assertIn("compatibility block", result.stderr)

    def test_compatibility_renderer_rejects_release_evidence_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            release_evidence = Path(directory) / "release-evidence.json"
            evidence = json.loads(RELEASE_EVIDENCE_PATH.read_text(encoding="utf-8"))
            current = evidence["providers"]["agy"]["status"]
            evidence["providers"]["agy"]["status"] = "verified" if current != "verified" else "fixture"
            release_evidence.write_text(json.dumps(evidence), encoding="utf-8")
            result = subprocess.run(
                ["python3", str(RENDERER_PATH), "--check", "--release-evidence", str(release_evidence)],
                cwd=ROOT,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(0, result.returncode)
        self.assertIn("release evidence", result.stderr)

    def test_compatibility_renderer_accepts_known_evidence_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "release-evidence.json"
            evidence = json.loads(RELEASE_EVIDENCE_PATH.read_text(encoding="utf-8"))
            for version in ("1.0", "1.1", "2.0"):
                with self.subTest(version=version):
                    evidence["schema_version"] = version
                    path.write_text(json.dumps(evidence), encoding="utf-8")
                    result = subprocess.run(
                        ["python3", str(RENDERER_PATH), "--check", "--release-evidence", str(path)],
                        cwd=ROOT, text=True, capture_output=True,
                    )
                    self.assertEqual(result.returncode == 0, version in ("1.0", "1.1"), result.stderr)

    def test_wire_docs_do_not_claim_model_download_or_pull_behavior(self):
        text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (README_PATH, ROOT / "docs" / "guides" / "wire.md", ROOT / "docs" / "security.md")
        )
        self.assertNotIn("Pull a chosen model", text)
        self.assertIn("does not pull, install, or download model weights", text)

    def test_security_docs_record_legacy_lock_migration_boundaries(self):
        security = (ROOT / "docs" / "security.md").read_text(encoding="utf-8")
        self.assertIn("all older mlx-agent processes stopped", security)
        self.assertIn("older binary is unsupported", security)
        self.assertIn("legacy_lock_recreated", security)


if __name__ == "__main__":
    unittest.main()
