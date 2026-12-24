import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from shutil import which
from pathlib import Path

from mlx_agent.installer import Installer
from mlx_agent.providers import ProviderRegistry


ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = ROOT / "scripts" / "generate_adapters.py"


def load_generator():
    spec = importlib.util.spec_from_file_location("generate_adapters", GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GeneratedAdapterTests(unittest.TestCase):
    def test_generated_agy_package_has_a_native_plugin_root_and_validates(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            package = output_root / "providers" / "agy"
            generator.package("agy", package)
            manifest = json.loads((package / "plugin.json").read_text(encoding="utf-8"))

            self.assertEqual("mlx-agent", manifest["name"])
            self.assertTrue((package / "skills" / "mlx-scout" / "SKILL.md").is_file())
            agy = which("agy")
            if agy is None:
                self.skipTest("agy is not installed")
            result = subprocess.run(
                [agy, "plugin", "validate", str(package)], text=True,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            self.assertEqual(0, result.returncode, result.stderr or result.stdout)

    def test_generated_metadata_projects_the_canonical_cavi_publisher(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        publisher = manifest["publisher"]

        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude", "codex"), output_root)

            claude_plugin = json.loads(
                (output_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
            )
            claude_marketplace = json.loads(
                (output_root / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
            )
            codex_marketplace = json.loads(
                (output_root / ".agents" / "plugins" / "marketplace.json").read_text(encoding="utf-8")
            )

        self.assertEqual(publisher, claude_plugin["author"])
        self.assertEqual(publisher, claude_marketplace["owner"])
        self.assertEqual(publisher, claude_marketplace["plugins"][0]["author"])
        self.assertEqual(publisher, codex_marketplace["owner"])

    def test_generation_matches_committed_adapters_byte_for_byte(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generated = generator.generate(generator.SUPPORTED_PROVIDERS, output_root)
            relative_paths = [path.relative_to(output_root) for path in generated]
            self.assertEqual(relative_paths, sorted(relative_paths, key=str))
            for relative_path in relative_paths:
                self.assertEqual(
                    (output_root / relative_path).read_bytes(),
                    (ROOT / relative_path).read_bytes(),
                    str(relative_path),
                )

    def test_wire_prompts_require_render_then_reviewed_apply_preview_then_confirmation(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            generated = generator.generate(("claude", "agentskills"), Path(directory))
            wire_prompts = [
                path for path in generated
                if path.name in {"mlx-wire.md", "mlx-advisor.md"}
                or (path.name == "SKILL.md" and "mlx-wire" in path.parts)
            ]
            self.assertEqual(3, len(wire_prompts))
            for prompt in wire_prompts:
                content = prompt.read_text(encoding="utf-8")
                render = content.index("wire render <model>")
                preview = content.index("wire apply <model> --target <target> --path <config-path> --json")
                confirmation = content.index("explicitly confirms that exact preview")
                apply = content.index("wire apply <model> --target <target> --path <config-path> --confirm --preview-hash <preview-hash> --json")
                self.assertLess(render, preview, str(prompt))
                self.assertLess(preview, confirmation, str(prompt))
                self.assertLess(confirmation, apply, str(prompt))

    def test_packaged_and_shared_launchers_run_from_an_unrelated_working_directory(self):
        generator = load_generator()
        fixture = ROOT / "tests" / "fixtures" / "scout_responses.json"
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "package"
            for provider in ("codex", "agy"):
                generator.package(provider, output_root / provider)
            unrelated = Path(directory) / "unrelated"
            unrelated.mkdir()
            environment = dict(os.environ, MLX_AGENT_FIXTURE=str(fixture))
            environment.pop("PYTHONPATH", None)
            config_root = Path(directory) / "config"
            project_root = Path(directory) / "project"
            project_root.mkdir()
            home_root = Path(directory) / "home"
            installer = Installer(ProviderRegistry(ROOT / "plugin.json", home=home_root, config_root=config_root), project_root=project_root)
            plan = installer.plan("install", ["agentskills"], "user", project_root)
            installer.execute(plan, confirmed=plan.preview["preview_hash"])
            shared = home_root / ".agents/skills/.mlx-agent/scripts/mlx-agent"
            executions = [
                (
                    ROOT / "scripts" / "mlx-agent",
                    ["discover", "--limit", "1", "--json"],
                    "discover",
                ),
                (
                    shared,
                    ["discover", "--limit", "1", "--json"],
                    "discover",
                ),
                (
                    shared,
                    [
                        "adopt", "start", "--state", str(unrelated / "adoption.json"),
                        "--shortlist-limit", "1", "--fast", "--no-network", "--json",
                    ],
                    "adopt-start",
                ),
                (
                    shared,
                    [
                        "wire", "render", "mlx-community/Test-4bit", "--target", "mlx_lm",
                        "--path", str(unrelated / "mlx-lm.json"), "--json",
                    ],
                    "wire-render",
                ),
                (
                    output_root / "agy" / "scripts" / "mlx-agent",
                    ["discover", "--limit", "1", "--json"],
                    "discover",
                ),
                (
                    output_root / "codex" / "scripts" / "mlx-agent",
                    ["discover", "--limit", "1", "--json"],
                    "discover",
                ),
            ]
            for executable, arguments, operation in executions:
                result = subprocess.run(
                    [sys.executable, str(executable)] + arguments,
                    cwd=str(unrelated), env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                self.assertEqual(operation, json.loads(result.stdout)["operation"])

    def test_generated_provider_mcp_transport_runs_from_an_isolated_bundle(self):
        generator = load_generator()
        fixture = ROOT / "tests" / "fixtures" / "scout_responses.json"
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "package"
            unrelated = Path(directory) / "unrelated"
            unrelated.mkdir()
            environment = dict(os.environ, MLX_AGENT_FIXTURE=str(fixture))
            environment.pop("PYTHONPATH", None)
            request = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mlx_agent_execute",
                    "arguments": {"capability": "scout", "arguments": "--limit 1 --json"},
                },
            }
            for provider in ("codex", "agy"):
                generator.package(provider, output_root / provider)
                executable = output_root / provider / "scripts" / "mlx-agent-mcp"
                result = subprocess.run(
                    [sys.executable, str(executable)], input=json.dumps(request) + "\n",
                    cwd=str(unrelated), env=environment, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self.assertEqual(0, result.returncode, result.stderr)
                response = json.loads(result.stdout)
                self.assertEqual(1, response["id"])
                self.assertFalse(response["result"]["isError"])
                payload = json.loads(response["result"]["content"][0]["text"])
                self.assertEqual("ok", payload["status"])
                self.assertEqual("discover", json.loads(payload["stdout"])["operation"])

    def test_inventory_ignores_file_content_so_edits_to_one_file_merge_cleanly(self):
        generator = load_generator()
        surface = Path("providers/agy")
        one = generator._inventory_content(surface, {Path("src/mlx_agent/cli.py"): b"one\n"})
        two = generator._inventory_content(surface, {Path("src/mlx_agent/cli.py"): b"two\n"})
        self.assertEqual(one, two)
        self.assertEqual(["src/mlx_agent/cli.py"], json.loads(one)["files"])

    def test_partial_generation_preserves_the_other_providers_root_files(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator.generate(("claude", "codex"), root)
            inventory = root / generator.INVENTORY_NAME
            before = inventory.read_bytes()
            for selected, other, path in (
                ("codex", "claude", Path("commands/mlx-scout.md")),
                ("claude", "codex", Path(".agents/plugins/marketplace.json")),
                ("claude", "codex", Path(".codex-plugin/plugin.json")),
            ):
                with self.subTest(provider=selected):
                    target = root / path
                    target.write_bytes(b"local edit\n")
                    generator.generate((selected,), root)
                    self.assertEqual(before, inventory.read_bytes())
                    self.assertEqual(b"local edit\n", target.read_bytes())
                    self.assertEqual([], generator._check((selected,), root))
                    self.assertIn(path, generator._check((other,), root))
                    generator.generate((other,), root)
            self.assertEqual([], generator._check(("claude", "codex"), root))

    def test_standalone_provider_leaves_the_root_inventory_alone(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator.generate(("pi",), root)
            self.assertEqual({"providers"}, {path.name for path in root.iterdir()})
            self.assertEqual([], generator._check(("pi",), root))

    def test_generation_removes_stale_inventoried_files_and_keeps_handwritten_ones(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude", "agentskills"), output_root)
            surface = output_root / "providers" / "agentskills"
            inventory_path = surface / ".mlx-agent-generated-files.json"
            inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
            stale = surface / "mlx-scout" / "SKILL.md"
            handwritten = surface / "handwritten.md"
            handwritten.write_text("preserve me\n", encoding="utf-8")
            rendered = generator._render(json.loads((ROOT / "plugin.json").read_text(encoding="utf-8")), ("claude", "agentskills"))
            del rendered[Path("providers/agentskills/mlx-scout/SKILL.md")]
            generator._remove_stale_inventoried_files(output_root, rendered, ("claude", "agentskills"))
            self.assertFalse(stale.exists())
            self.assertEqual("preserve me\n", handwritten.read_text(encoding="utf-8"))

    def test_stale_cleanup_fails_closed_for_a_stale_path_that_is_no_longer_a_file(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude", "agentskills"), output_root)
            stale = output_root / "providers" / "agentskills" / "mlx-scout" / "SKILL.md"
            stale.unlink()
            stale.mkdir()
            (stale / "notes.md").write_text("user notes\n", encoding="utf-8")
            rendered = generator._render(json.loads((ROOT / "plugin.json").read_text(encoding="utf-8")), ("claude", "agentskills"))
            del rendered[Path("providers/agentskills/mlx-scout/SKILL.md")]
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                generator._remove_stale_inventoried_files(output_root, rendered, ("claude", "agentskills"))
            self.assertEqual("user notes\n", (stale / "notes.md").read_text(encoding="utf-8"))

    def test_stale_cleanup_refuses_symlinked_surface_ancestor_without_touching_external_files(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "output"
            generator.generate(("claude", "agentskills"), output_root)
            providers = output_root / "providers"
            installed_surface = providers / "agentskills"
            external_surface = Path(directory) / "external-agentskills"
            installed_surface.replace(external_surface)
            os.symlink(str(external_surface), str(installed_surface))
            stale = external_surface / "mlx-scout" / "SKILL.md"
            original = stale.read_bytes()
            original_render = generator._render

            def render_without_stale_skill(manifest, provider_ids):
                rendered = original_render(manifest, provider_ids)
                del rendered[Path("providers/agentskills/mlx-scout/SKILL.md")]
                return rendered

            generator._render = render_without_stale_skill
            try:
                with self.assertRaisesRegex(ValueError, "symlink"):
                    generator.generate(("claude", "agentskills"), output_root)
            finally:
                generator._render = original_render
            self.assertEqual(original, stale.read_bytes())

    def test_generation_refuses_surface_swap_after_preflight_without_external_write_or_chmod(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "output"
            generator.generate(("claude", "agentskills"), output_root)
            surface = output_root / "providers" / "agentskills"
            moved_surface = Path(directory) / "moved-agentskills"
            external = Path(directory) / "external"
            external_skill = external / "mlx-scout" / "SKILL.md"
            external_skill.parent.mkdir(parents=True)
            external_skill.write_text("external sentinel\n", encoding="utf-8")
            external_skill.chmod(0o600)
            original = external_skill.read_bytes()
            original_mode = external_skill.stat().st_mode & 0o777

            def swap_surface(_parent_fd, component):
                if component == "agentskills":
                    surface.replace(moved_surface)
                    os.symlink(str(external), str(surface))

            with self.assertRaisesRegex(ValueError, "unsafe|symlink"):
                generator.generate(("claude", "agentskills"), output_root, path_race_hook=swap_surface)
            self.assertEqual(original, external_skill.read_bytes())
            self.assertEqual(original_mode, external_skill.stat().st_mode & 0o777)

    def test_check_refuses_leaf_and_ancestor_symlinks_even_when_external_bytes_match(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "output"
            generator.generate(("claude", "agentskills"), output_root)
            leaf_relative = Path("commands/mlx-scout.md")
            leaf = output_root / leaf_relative
            external_leaf = Path(directory) / "external-leaf.md"
            external_leaf.write_bytes(leaf.read_bytes())
            leaf.unlink()
            os.symlink(str(external_leaf), str(leaf))
            self.assertIn(leaf_relative, generator._check(("claude", "agentskills"), output_root))

        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "output"
            generator.generate(("claude", "agentskills"), output_root)
            provider = output_root / "providers" / "agentskills"
            external_provider = Path(directory) / "external-agentskills"
            provider.replace(external_provider)
            os.symlink(str(external_provider), str(provider))
            artifact = Path("providers/agentskills/mlx-scout/SKILL.md")
            self.assertIn(artifact, generator._check(("claude", "agentskills"), output_root))

    def test_check_refuses_surface_swap_during_descriptor_descent(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory) / "output"
            generator.generate(("claude", "agentskills"), output_root)
            provider = output_root / "providers" / "agentskills"
            external_provider = Path(directory) / "external-agentskills"
            swapped = [False]

            def swap_surface(_parent_fd, component):
                if component == "agentskills" and not swapped[0]:
                    provider.replace(external_provider)
                    os.symlink(str(external_provider), str(provider))
                    swapped[0] = True

            artifact = Path("providers/agentskills/mlx-scout/SKILL.md")
            drift = generator._check(("claude", "agentskills"), output_root, path_race_hook=swap_surface)
            self.assertTrue(swapped[0])
            self.assertIn(artifact, drift)

    def test_tampered_inventory_rejects_cross_surface_traversal_duplicates_and_root_files(self):
        generator = load_generator()
        cases = ("README.md", "../outside.md", "/absolute.md", "providers/codex/skills/mlx-scout/SKILL.md")
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude", "agentskills"), output_root)
            readme = output_root / "README.md"
            readme.write_text("handwritten\n", encoding="utf-8")
            inventory_path = output_root / ".mlx-agent-generated-files.json"
            original = json.loads(inventory_path.read_text(encoding="utf-8"))
            for bad_path in cases:
                with self.subTest(path=bad_path):
                    tampered = copy.deepcopy(original)
                    tampered["files"].append(bad_path)
                    inventory_path.write_text(json.dumps(tampered), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "invalid generated inventory"):
                        generator.generate(("claude", "agentskills"), output_root)
                    self.assertEqual("handwritten\n", readme.read_text(encoding="utf-8"))
            duplicate = copy.deepcopy(original)
            duplicate["files"].append(duplicate["files"][0])
            inventory_path.write_text(json.dumps(duplicate), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid generated inventory"):
                generator.generate(("claude", "agentskills"), output_root)
            malformed = copy.deepcopy(original)
            malformed["surface"] = "agentskills-package"
            malformed["files"].append({"path": "commands/mlx-scout.md"})
            inventory_path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid generated inventory"):
                generator.generate(("claude", "agentskills"), output_root)

    def test_packaging_refuses_to_mix_a_plugin_with_existing_files(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "plugin.json"
            sentinel.write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "empty directory"):
                generator.package("agy", root)
            self.assertEqual(b"unrelated", sentinel.read_bytes())
            self.assertEqual([sentinel], list(root.iterdir()))

    def test_check_rejects_reintroduced_runtime_copies(self):
        generator = load_generator()
        resource = ROOT / "src" / "mlx_agent" / "resources" / "adapter-runtime.json"
        self.assertTrue(resource.is_file())
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            providers = ("claude", "codex", "agy", "opencode", "agentskills")
            generator.generate(providers, output_root)
            relative = Path("src/mlx_agent/resources/adapter-runtime.json")
            copies = [Path("providers") / package / relative for package in ("agy", "codex")]
            for copy_path in copies:
                target = output_root / copy_path
                target.parent.mkdir(parents=True)
                target.write_bytes(resource.read_bytes())
            self.assertEqual(copies, generator._check(providers, output_root))

    def test_check_detects_uninventoried_stale_file_in_allowed_generated_surface(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("opencode",), output_root)
            stale_relative = Path("providers/opencode/opencode.json")
            stale = output_root / stale_relative
            inventory = json.loads(
                (
                    output_root
                    / "providers"
                    / "opencode"
                    / ".mlx-agent-generated-files.json"
                ).read_text(encoding="utf-8")
            )
            self.assertNotIn(
                "opencode.json",
                set(inventory["files"]),
            )
            stale.write_text('{"stale": true}\n', encoding="utf-8")
            self.assertIn(
                stale_relative,
                generator._check(("opencode",), output_root),
            )
            generator.generate(("opencode",), output_root)
            self.assertEqual('{"stale": true}\n', stale.read_text(encoding="utf-8"))
            self.assertIn(
                stale_relative,
                generator._check(("opencode",), output_root),
            )

    def test_portable_skills_share_one_installation_per_host(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        expected = [
            {"source": f"providers/agentskills/mlx-{name}/SKILL.md", "destination": f"skills/mlx-{name}/SKILL.md"}
            for name in generator.CAPABILITIES
        ] + [
            {"source": name, "destination": "skills/.mlx-agent/" + name}
            for name in ("scripts/mlx-agent", "scripts/mlx-agent-mcp", "src/mlx_agent")
        ]
        for provider in ("openclaw", "hermes", "agentskills"):
            self.assertCountEqual(expected, manifest["providers"][provider]["artifacts"], provider)

    def test_claude_installs_the_repository_root_and_no_generated_provider_copy(self):
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        sources = [item["source"] for item in manifest["providers"]["claude"]["artifacts"]]
        self.assertEqual(
            [".claude-plugin", "mcp.json", "commands", "agents", "scripts/mlx-agent", "scripts/mlx-agent-mcp",
             "scripts/mlx-adopt.workflow.mjs", "src/mlx_agent"],
            sources,
        )
        self.assertFalse((ROOT / "providers" / "claude").exists())
        self.assertFalse((ROOT / ".mcp.json").exists())

    def test_one_runtime_per_installed_package_and_none_elsewhere(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(generator.SUPPORTED_PROVIDERS, output_root)
            providers = output_root / "providers"
            self.assertEqual(["agentskills", "agy", "codex", "gemini", "opencode", "pi"], sorted(path.name for path in providers.iterdir()))
            gemini_files = sorted(path for path in (providers / "gemini").rglob("*") if path.is_file())
            self.assertEqual(10, len(gemini_files))
            self.assertFalse((providers / "gemini" / "src").exists())
            self.assertEqual(
                [".mlx-agent-generated-files.json", "index.ts", "src/mlx_agent/pi_provider.ts"],
                sorted(path.relative_to(providers / "pi").as_posix()
                       for path in (providers / "pi").rglob("*") if path.is_file()),
            )
            source_files = sorted(
                path.relative_to(ROOT / "src" / "mlx_agent")
                for path in (ROOT / "src" / "mlx_agent").rglob("*")
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
            )
            for package in ("codex", "agy"):
                self.assertFalse((providers / package / "src").exists())
                self.assertFalse((providers / package / "scripts").exists())
                packaged = output_root / package
                generated = generator.package(package, packaged)
                self.assertEqual(generated, sorted(generated))
                runtime = packaged / "src" / "mlx_agent"
                self.assertEqual(
                    source_files,
                    sorted(path.relative_to(runtime) for path in runtime.rglob("*") if path.is_file()),
                )
                for relative in source_files:
                    self.assertEqual((ROOT / "src" / "mlx_agent" / relative).read_bytes(), (runtime / relative).read_bytes(), str(relative))
                for launcher in ("mlx-agent", "mlx-agent-mcp"):
                    self.assertEqual((ROOT / "scripts" / launcher).read_bytes(), (packaged / "scripts" / launcher).read_bytes())
                for name in ("requirements-lab.txt", "requirements-lab-inference.txt"):
                    self.assertEqual((ROOT / name).read_bytes(), (packaged / name).read_bytes())
            self.assertEqual([], sorted(providers.glob("*/skills/*/src")) + sorted(providers.glob("*/skills/*/scripts")))
            self.assertEqual([], sorted(providers.glob("agentskills/*/src")) + sorted(providers.glob("agentskills/*/scripts")))
            self.assertFalse((providers / "opencode" / "src").exists())
            for provider_id, definition in manifest["providers"].items():
                for artifact in definition["artifacts"]:
                    source = artifact["source"]
                    self.assertTrue(
                        (ROOT / source).exists() or (output_root / source).exists(),
                        "{0}: {1}".format(provider_id, source),
                    )

    def test_check_refuses_a_retained_providers_claude_directory(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude", "agentskills"), output_root)
            self.assertEqual([], generator._check(("claude", "agentskills"), output_root))
            retired = output_root / "providers" / "claude"
            (retired / "__pycache__").mkdir(parents=True)
            (retired / "__pycache__" / "module.cpython-314.pyc").write_bytes(b"bytecode")
            self.assertEqual([], generator._check(("claude", "agentskills"), output_root))
            (retired / "commands").mkdir()
            (retired / "commands" / "mlx-scout.md").write_text("stale\n", encoding="utf-8")
            self.assertEqual([Path("providers/claude")], generator._check(("claude", "agentskills"), output_root))

    def test_generation_removes_inventoried_per_skill_runtime_copies_from_earlier_releases(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("codex", "agentskills"), output_root)
            for surface, former in (
                ("codex", Path("skills/mlx-scout")),
                ("agentskills", Path("mlx-scout")),
            ):
                package = output_root / "providers" / surface
                inventory_path = package / ".mlx-agent-generated-files.json"
                inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
                content = (ROOT / "scripts" / "mlx-agent").read_bytes()
                copy_path = package / former / "scripts" / "mlx-agent"
                copy_path.parent.mkdir(parents=True)
                copy_path.write_bytes(content)
                inventory["files"].append(str(former / "scripts" / "mlx-agent"))
                inventory_path.write_text(json.dumps(inventory), encoding="utf-8")
                self.assertIn(Path("providers") / surface / former / "scripts" / "mlx-agent", generator._check(("codex", "agentskills"), output_root))
                generator.generate(("codex", "agentskills"), output_root)
                self.assertFalse(copy_path.exists(), str(copy_path))
            self.assertEqual([], generator._check(("codex", "agentskills"), output_root))

    def test_plugin_package_skills_resolve_their_own_package_root(self):
        generator = load_generator()
        fixture = ROOT / "tests" / "fixtures" / "scout_responses.json"
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude",), output_root)
            for package, skill_dir, levels in (("codex", "providers/codex/skills", "four"), ("agy", "skills", "two")):
                plugin_root = output_root / package
                generator.package(package, plugin_root)
                for capability in generator.CAPABILITIES:
                    skill = plugin_root / skill_dir / "mlx-{0}".format(capability) / "SKILL.md"
                    content = skill.read_text(encoding="utf-8")
                    self.assertIn(f"{levels} levels above the directory containing this SKILL.md", content)
                    self.assertIn("`python3 <plugin-root>/scripts/mlx-agent ", content)
                    self.assertNotIn("<skill-dir>", content)
                    self.assertTrue((plugin_root / "scripts" / "mlx-agent").is_file())
                scout = plugin_root / skill_dir / "mlx-scout" / "SKILL.md"
                packs = scout.read_text(encoding="utf-8")
                for name in ("quantization.md", "model-families.md", "troubleshooting.md"):
                    self.assertIn("<plugin-root>/src/mlx_agent/resources/references/" + name, packs)
                    self.assertTrue((plugin_root / "src" / "mlx_agent" / "resources" / "references" / name).is_file())
                result = subprocess.run(
                    [sys.executable, str(plugin_root / "scripts" / "mlx-agent"), "discover", "--limit", "1", "--json"],
                    cwd=str(output_root), env=dict(os.environ, MLX_AGENT_FIXTURE=str(fixture)), text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self.assertEqual(0, result.returncode, result.stderr)
            claude_scout = (output_root / "commands" / "mlx-scout.md").read_text(encoding="utf-8")
            self.assertIn("<plugin-root>/src/mlx_agent/resources/references/quantization.md", claude_scout)
            self.assertNotIn("`src/mlx_agent/resources", claude_scout)

    def test_claude_reads_the_shared_mcp_registration(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude",), output_root)
            manifest = json.loads((output_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
            self.assertEqual("./mcp.json", manifest["mcpServers"])
            servers = json.loads((output_root / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]
        self.assertEqual(
            {"mlx-agent": {"type": "stdio", "command": "python3", "args": ["./scripts/mlx-agent-mcp"], "cwd": "./"}},
            servers,
        )
        self.assertTrue((ROOT / "scripts" / "mlx-agent-mcp").is_file())

    def test_manifest_descriptions_are_safe_yaml_scalars(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        adversarial = copy.deepcopy(manifest)
        adversarial["capabilities"]["scout"]["description"] = 'colon: "quoted" value'
        prompt = generator._command_markdown(adversarial, "scout", "<plugin-root>")
        self.assertIn('description: "colon: \\"quoted\\" value"', prompt)
        self.assertEqual(1, [line for line in prompt.splitlines() if line.startswith("description:")].__len__())
        adversarial["capabilities"]["scout"]["description"] = "safe\nfrontmatter: injected"
        with self.assertRaises(ValueError):
            generator._command_markdown(adversarial, "scout", "<plugin-root>")

    def test_unittest_discovery_enumerates_contract_tests(self):
        result = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_manifest.py", "-v"],
            cwd=str(ROOT), env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("Ran 6 tests", result.stderr)

    def test_prompts_are_capability_parity_wrappers_over_the_structured_cli(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generated = generator.generate(("claude", "agentskills"), output_root)
            prompts = [
                path for path in generated
                if path.suffix == ".md"
                and "resources" not in path.parts
                and ("commands" in path.parts or "agents" in path.parts or "agentskills" in path.parts)
            ]
            self.assertEqual(len(prompts), 17)
            for prompt in prompts:
                content = prompt.read_text(encoding="utf-8")
                self.assertTrue(content.endswith("\n"))
                self.assertNotIn("\r", content)
                self.assertNotRegex(content.lower(), r"edit (the )?(user )?config|insert .*config")
                self.assertNotIn("model-ranking", content.lower())
            for capability in manifest["capabilities"]:
                self.assertTrue(
                    any("canonical capability ID: {0}.{1}".format(manifest["identity"], capability) in prompt.read_text(encoding="utf-8") for prompt in prompts),
                    capability,
                )
            claude_commands = [path for path in prompts if "commands" in path.parts]
            for prompt in claude_commands:
                self.assertIn("beneath\nthe plugin root;", prompt.read_text(encoding="utf-8"))
            generic_skills = [path for path in prompts if "agentskills" in path.parts]
            self.assertEqual(len(generic_skills), 8)
            for skill in generic_skills:
                content = skill.read_text(encoding="utf-8")
                self.assertNotIn("CLAUDE_", content)
                self.assertIn("`../.mlx-agent` relative to the directory containing this SKILL.md", content)
                self.assertIn("<runtime-root>/scripts/mlx-agent", content)

    def test_claude_adopt_workflow_only_delegates_to_durable_adoption_state(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            output_root = Path(directory)
            generator.generate(("claude",), output_root)
            workflow = (output_root / "scripts" / "mlx-adopt.workflow.mjs").read_text(encoding="utf-8")
        self.assertIn("adopt start", workflow)
        self.assertIn("adopt resume", workflow)
        self.assertIn("--state", workflow)
        self.assertNotIn("reasoning-confirmed", workflow)
        self.assertNotIn("/api/tags", workflow)
        self.assertNotIn("model card", workflow.lower())
        self.assertIn("const shellQuote", workflow)
        self.assertIn("const allowedRoles", workflow)
        encoded_roles = workflow.split("const allowedRoles = new Set(", 1)[1].split(")", 1)[0]
        expected_roles = [role["id"] for role in manifest["roles"]]
        self.assertEqual(expected_roles, json.loads(encoded_roles))
        self.assertEqual(6, len(json.loads(encoded_roles)))
        self.assertIn("tool-use", json.loads(encoded_roles))
        self.assertNotIn(
            "new Set(['general', 'coding', 'reasoning', 'vision', 'embedding'])",
            workflow,
        )

    def test_claude_workflow_role_allowlist_is_derived_from_manifest(self):
        generator = load_generator()
        manifest = json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"))
        manifest["roles"] = [{"id": "manifest-role"}]
        workflow = generator._workflow(manifest)
        encoded_roles = workflow.split("const allowedRoles = new Set(", 1)[1].split(")", 1)[0]
        self.assertEqual(["manifest-role"], json.loads(encoded_roles))
