"""Contract tests for the native OpenCode package.

Official contract sources, checked 2026-07-17:
* https://opencode.ai/docs/commands/
* https://opencode.ai/docs/agents/
* https://opencode.ai/docs/skills/
* https://opencode.ai/docs/plugins/
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mlx_agent import command_executor
from mlx_agent.installer import Installer
from mlx_agent.providers import ProviderRegistry
from mlx_agent.wiring import contains_resolved_secrets


ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = ROOT / "scripts" / "generate_adapters.py"
CAPABILITIES = ("scout", "adopt", "wire")


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_adapters", GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frontmatter(content):
    match = re.match(r"\A---\n([\s\S]*?)\n---\n", content)
    if match is None:
        raise ValueError("missing YAML frontmatter")
    values = {}
    for line in match.group(1).splitlines():
        if not line or line.startswith(" "):
            continue
        key, value = line.split(":", 1)
        values[key] = value.strip()
    return values


class OpenCodeAdapterContractTests(unittest.TestCase):
    def test_manifest_has_native_opencode_slash_command_mapping_and_native_artifacts(self):
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        opencode = manifest["providers"]["opencode"]
        self.assertEqual({"kind": "command", "prefix": "/"}, opencode["invocation"])
        self.assertEqual(["mlx-scout", "mlx-adopt", "mlx-wire", "mlx-bench", "mlx-doctor", "mlx-watch", "mlx-fleet", "mlx-task"], opencode["commands"])
        self.assertEqual(["opencode"], opencode["detect_commands"])
        sources = {item["source"] for item in opencode["artifacts"]}
        self.assertIn("providers/opencode/plugins", sources)
        self.assertIn("src/mlx_agent", sources)
        self.assertNotIn("providers/opencode/src", sources)
        self.assertNotIn("providers/opencode/opencode.json", sources)
        self.assertIn("providers/opencode/commands", sources)
        self.assertIn("providers/opencode/agents/mlx-advisor.md", sources)
        for capability in CAPABILITIES:
            self.assertIn("providers/opencode/skills/mlx-{0}".format(capability), sources)

    def test_generated_package_has_native_plugin_and_exact_command_parity(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("opencode",), output_root)
            package_root = output_root / "providers" / "opencode"
            self.assertEqual([], generator._check(("opencode",), output_root))
            self.assertFalse((package_root / "opencode.json").exists())
            self.assertFalse((package_root / "src").exists())
            plugin = package_root / "plugins" / "mlx-agent-command.ts"
            plugin_text = plugin.read_text(encoding="utf-8")
            self.assertIn('export default Plugin.define({', plugin_text)
            self.assertIn('name: "mlx_agent_command"', plugin_text)
            self.assertIn('enum: ["scout", "adopt", "wire", "bench", "doctor", "watch", "fleet", "task"]', plugin_text)
            self.assertIn('maxLength: MAX_ARGUMENT_BYTES', plugin_text)
            self.assertIn('Bun.spawn({', plugin_text)
            self.assertIn('cmd: ["python3", "-m", "mlx_agent.command_executor"', plugin_text)
            self.assertIn('"--provider", "opencode", "--capability", args.capability', plugin_text)
            self.assertIn('stdin: "pipe"', plugin_text)
            self.assertNotIn('Bun.$', plugin_text)
            self.assertNotIn('shell:', plugin_text)
            self.assertNotIn('gemini', plugin_text.lower())
            self.assertEqual(1, plugin_text.count("const decoder = new TextDecoder()"))
            self.assertRegex(
                plugin_text,
                r"async function readBounded\(stream: ReadableStream<Uint8Array>\) \{\n  const decoder = new TextDecoder\(\)",
            )
            provider_text = (package_root / "plugins" / "mlx-agent-provider.ts").read_text(encoding="utf-8")
            self.assertIn('export default Plugin.define({', provider_text)
            self.assertIn('const PROVIDER_ID = "mlx-agent"', provider_text)
            self.assertIn('cmd: ["python3", "-m", "mlx_agent.opencode_provider"]', provider_text)
            self.assertIn('ctx.provider.transform(', provider_text)
            self.assertNotIn('shell:', provider_text)
            self.assertFalse(contains_resolved_secrets(provider_text))
            command_paths = sorted(path.name for path in (package_root / "commands").glob("*.md"))
            self.assertEqual(["mlx-adopt.md", "mlx-bench.md", "mlx-doctor.md", "mlx-fleet.md", "mlx-scout.md", "mlx-task.md", "mlx-watch.md", "mlx-wire.md"], command_paths)
            for capability in CAPABILITIES:
                command = package_root / "commands" / "mlx-{0}.md".format(capability)
                content = command.read_text(encoding="utf-8")
                values = frontmatter(content)
                self.assertEqual("\"{0}\"".format(
                    json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))["capabilities"][capability]["description"]
                ), values["description"])
                self.assertIn("canonical capability ID: mlx-agent.{0}".format(capability), content)
                self.assertIn("<mlx-agent-untrusted-args>", content)
                self.assertIn("mlx_agent_command", content)
                self.assertIn("exact raw argument string", content)
                self.assertIn("$ARGUMENTS", content)
                self.assertNotIn("!`", content)
                skill = package_root / "skills" / "mlx-{0}".format(capability) / "SKILL.md"
                self.assertTrue(skill.is_file())
                skill_values = frontmatter(skill.read_text(encoding="utf-8"))
                self.assertEqual("\"mlx-{0}\"".format(capability), skill_values["name"])
                self.assertIn("compatibility", skill_values)
                skill_text = skill.read_text(encoding="utf-8")
                self.assertIn("mlx_agent_command", skill_text)
                self.assertNotIn("gemini", skill_text.lower())

    def test_only_the_overview_skill_is_advertised_to_every_session(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("opencode",), output_root)
            skills = output_root / "providers" / "opencode" / "skills"
            advertised = [path.parent.name for path in sorted(skills.glob("*/SKILL.md"))
                          if "opencode/autoinvoke: false" not in path.read_text(encoding="utf-8")]
            self.assertEqual(["mlx-agent"], advertised)
            overview = (skills / "mlx-agent" / "SKILL.md").read_text(encoding="utf-8")
            for capability in generator.CAPABILITIES:
                self.assertIn("`/mlx-{0}`".format(capability), overview)
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        sources = {item["source"] for item in manifest["providers"]["opencode"]["artifacts"]}
        self.assertIn("providers/opencode/skills/mlx-agent", sources)

    def test_custom_tool_accepts_exactly_the_capabilities_the_package_ships_commands_for(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("opencode",), output_root)
            package_root = output_root / "providers" / "opencode"
            plugin_text = (package_root / "plugins" / "mlx-agent-command.ts").read_text(encoding="utf-8")
            accepted = json.loads(re.search(r"capability: \{ type: \"string\", enum: (\[[^\]]*\]) \}", plugin_text).group(1))
            shipped = sorted(path.stem[len("mlx-"):] for path in (package_root / "commands").glob("mlx-*.md"))
            self.assertEqual(sorted(accepted), shipped)
            self.assertEqual(sorted(manifest["capabilities"]), sorted(accepted))
            self.assertEqual(
                ["mlx-{0}".format(capability) for capability in accepted],
                manifest["providers"]["opencode"]["commands"],
            )
            self.assertEqual(sorted(accepted), sorted(command_executor._CAPABILITIES))

    def test_installed_opencode_runtime_comes_from_the_root_source_and_runs_from_an_unrelated_directory(self):
        fixture = ROOT / "tests" / "fixtures" / "scout_responses.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            unrelated = root / "unrelated"
            unrelated.mkdir()
            installer = Installer(
                ProviderRegistry(ROOT / "plugin.json", home=root / "home", config_root=root / "config"),
                project_root=project,
            )
            plan = installer.plan("install", ["opencode"], "user", project)
            installer.execute(plan, confirmed=plan.preview["preview_hash"])
            package_root = root / "home" / ".config" / "opencode"
            runtime_root = package_root / "src"
            for source in sorted((ROOT / "src" / "mlx_agent").rglob("*.py")):
                installed = runtime_root / "mlx_agent" / source.relative_to(ROOT / "src" / "mlx_agent")
                self.assertEqual(source.read_bytes(), installed.read_bytes(), str(installed))
            for capability in ("bench", "doctor", "watch", "fleet"):
                self.assertTrue((package_root / "commands" / "mlx-{0}.md".format(capability)).is_file())
            result = subprocess.run(
                [sys.executable, "-m", "mlx_agent.command_executor", "--provider", "opencode", "--capability", "scout"],
                input="--limit 1 --json", cwd=str(unrelated), text=True,
                env=dict(os.environ, PYTHONPATH=str(runtime_root), MLX_AGENT_FIXTURE=str(fixture)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertEqual("ok", json.loads(result.stdout.strip().splitlines()[-1])["status"])
            self.assertIn('"operation": "discover"', result.stdout)

    def test_adopt_subtask_is_bounded_and_advisor_requires_confirmation_for_mutations(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("opencode",), output_root)
            package_root = output_root / "providers" / "opencode"
            adopt = (package_root / "commands" / "mlx-adopt.md").read_text(encoding="utf-8")
            scout = (package_root / "commands" / "mlx-scout.md").read_text(encoding="utf-8")
            wire = (package_root / "commands" / "mlx-wire.md").read_text(encoding="utf-8")
            self.assertEqual("mlx-advisor", frontmatter(scout)["agent"])
            self.assertEqual("false", frontmatter(scout)["subtask"])
            self.assertEqual("mlx-advisor", frontmatter(wire)["agent"])
            self.assertEqual("false", frontmatter(wire)["subtask"])
            self.assertEqual("mlx-advisor", frontmatter(adopt)["agent"])
            self.assertEqual("true", frontmatter(adopt)["subtask"])
            self.assertIn("independent verification record", adopt)
            self.assertIn("one bounded", adopt)
            advisor = (package_root / "agents" / "mlx-advisor.md").read_text(encoding="utf-8")
            values = frontmatter(advisor)
            self.assertEqual("subagent", values["mode"])
            self.assertIn("ask", advisor)
            self.assertRegex(advisor, r"(?m)^\s+edit: ask$")
            self.assertRegex(advisor, r"(?m)^\s+bash: ask$")
            self.assertNotIn("edit: allow", advisor)
            self.assertNotIn("bash: allow", advisor)
            self.assertIn("transaction CLI", wire)
            self.assertIn("--confirm --preview-hash", wire)
            self.assertIn("Do not edit configuration directly", wire)

    def test_installer_copies_opencode_package_to_both_documented_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            installer = Installer(
                ProviderRegistry(ROOT / "plugin.json", home=root / "home", config_root=root / "config"),
                project_root=project,
            )
            for scope, package_root in (
                ("user", root / "home" / ".config" / "opencode"),
                ("project", project / ".opencode"),
            ):
                plan = installer.plan("install", ["opencode"], scope, project)
                installer.execute(plan, confirmed=plan.preview["preview_hash"])
                self.assertFalse((package_root / "opencode.json").exists())
                self.assertFalse((project / "opencode.json").exists())
                self.assertTrue((package_root / "agents" / "mlx-advisor.md").is_file())
                self.assertTrue((package_root / "plugins" / "mlx-agent-command.ts").is_file())
                for capability in CAPABILITIES:
                    self.assertTrue((package_root / "commands" / "mlx-{}.md".format(capability)).is_file())
                    self.assertTrue((package_root / "skills" / "mlx-{}".format(capability) / "SKILL.md").is_file())

    def test_installer_preserves_unowned_opencode_config_and_uninstalls_only_owned_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "project"
            project.mkdir()
            config = project / "opencode.json"
            original = b'{"model":"unowned"}\n'
            config.write_bytes(original)
            installer = Installer(
                ProviderRegistry(ROOT / "plugin.json", home=root / "home", config_root=root / "config"),
                project_root=project,
            )
            plan = installer.plan("install", ["opencode"], "project", project)
            installer.execute(plan, confirmed=plan.preview["preview_hash"])
            self.assertEqual(original, config.read_bytes())
            self.assertTrue((project / ".opencode" / "plugins" / "mlx-agent-command.ts").is_file())
            remove = installer.plan("uninstall", ["opencode"], "project", project)
            installer.execute(remove, confirmed=remove.preview["preview_hash"])
            self.assertEqual(original, config.read_bytes())
            self.assertFalse((project / ".opencode" / "plugins" / "mlx-agent-command.ts").exists())

    def test_smoke_script_is_isolated_and_honest_about_unavailable_auth(self):
        smoke = (ROOT / "tests" / "smoke" / "opencode.sh").read_text(encoding="utf-8")
        self.assertIn("SKIP: live OpenCode/Bun plugin proof unavailable", smoke)
        self.assertIn("XDG_CONFIG_HOME", smoke)
        self.assertIn("mlx-scout", smoke)
        self.assertIn("mlx-adopt", smoke)
        self.assertIn("mlx-wire", smoke)
        self.assertIn("uninstall opencode", smoke)
        self.assertIn("MLX_AGENT_OPENCODE_LIVE_COMMAND_DISCOVERY", smoke)
        self.assertIn("MLX_AGENT_FIXTURE", smoke)
        self.assertIn("opencode_argv_stdin_contract.mjs", smoke)
        self.assertIn("equivalent no-shell argv/stdin transport contract", smoke)
        self.assertIn("no model", smoke.lower())
        self.assertIn("response is claimed when they are absent", smoke.lower())

    def test_smoke_skips_successfully_when_opencode_is_unavailable(self):
        smoke = ROOT / "tests" / "smoke" / "opencode.sh"
        with tempfile.TemporaryDirectory() as directory:
            environment = dict(os.environ)
            environment["PATH"] = "/usr/bin:/bin"
            environment["PYTHON"] = sys.executable
            result = subprocess.run(
                ["/bin/bash", str(smoke)], cwd=str(ROOT), env=environment, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("SKIP: live OpenCode/Bun plugin proof unavailable", result.stdout)


if __name__ == "__main__":
    unittest.main()
