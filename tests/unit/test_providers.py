import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mlx_agent.providers import ProviderRegistry, _run_bounded_probe, detect_providers


ROOT = Path(__file__).resolve().parents[2]


class ProviderRegistryTests(unittest.TestCase):
    def test_manifest_definitions_resolve_user_and_project_roots_from_injected_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = ProviderRegistry(
                ROOT / "plugin.json", home=root / "home", config_root=root / "config"
            )
            definitions = registry.definitions()

            self.assertEqual(
                {"claude", "codex", "agy", "opencode", "openclaw", "hermes", "gemini", "pi", "agentskills"},
                set(definitions),
            )
            for provider_id, definition in definitions.items():
                with self.subTest(provider=provider_id):
                    if provider_id in {"claude", "codex", "agentskills"}:
                        expected_root = root / "home/plugins/mlx-agent"
                        if provider_id == "claude":
                            expected_root = root / "home/.claude/plugins/mlx-agent"
                        elif provider_id == "agentskills":
                            expected_root = root / "home/.agents"
                    elif provider_id == "openclaw":
                        expected_root = root / "home/.openclaw"
                    elif provider_id == "hermes":
                        expected_root = root / "home/.hermes"
                    elif provider_id in {"agy", "opencode", "gemini", "pi"}:
                        expected_root = root / "home"
                    else:
                        expected_root = root / "config"
                    self.assertTrue(str(definition.user_root).startswith(str(expected_root.resolve())))
                    self.assertEqual(
                        (root / "project" / definition.project_root).resolve(),
                        definition.destination("project", root / "project"),
                    )
                    self.assertTrue(definition.artifacts)
                    self.assertTrue(all(item.source.is_file() for item in definition.artifacts))

    def test_each_provider_installs_one_runtime_from_the_canonical_source(self):
        with tempfile.TemporaryDirectory() as directory:
            definitions = ProviderRegistry(ROOT / "plugin.json", home=directory).definitions()
            for provider, definition in definitions.items():
                for scope in ("user", "project"):
                    with self.subTest(provider=provider, scope=scope):
                        sources = [
                            item.source for item in definition.artifacts
                            if scope in item.scopes and item.destination.parts[-3:] == ("src", "mlx_agent", "cli.py")
                        ]
                        self.assertEqual([ROOT / "src/mlx_agent/cli.py"], sources)

    def test_detection_uses_injected_executable_lookup_without_installing_anything(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = ProviderRegistry(
                ROOT / "plugin.json",
                home=Path(directory) / "home",
                config_root=Path(directory) / "config",
            )
            detections = detect_providers(
                registry.definitions().values(),
                env={"PATH": "/fake/bin"},
                executable_lookup=lambda command, path=None: "/fake/bin/" + command
                if command in {"claude", "codex"}
                else None,
                probe_runner=lambda argv, **kwargs: subprocess.CompletedProcess(
                    argv, 0, b"2.1.198\n" if argv[0].endswith("claude") else b"codex-cli 0.137.0\n"
                ),
            )

        available = {item.id for item in detections if item.available}
        self.assertEqual({"claude", "codex", "agentskills"}, available)
        self.assertTrue(all(item.command_path is None or item.command_path.startswith("/fake/bin/") for item in detections))
        states = {item.id: item.state for item in detections}
        self.assertEqual("native-visible", states["claude"])
        self.assertEqual("portable", states["agentskills"])
        self.assertEqual("absent", states["agy"])

    def test_detection_refuses_old_versions_and_warns_on_untested_ones_with_a_bounded_no_shell_probe(self):
        calls = []

        def runner(argv, **kwargs):
            calls.append((argv, kwargs))
            return subprocess.CompletedProcess(argv, 0, "agy {0}\n".format(version).encode())

        with tempfile.TemporaryDirectory() as directory:
            registry = ProviderRegistry(
                ROOT / "plugin.json",
                home=Path(directory) / "home",
                config_root=Path(directory) / "config",
            )
            definition = registry.definitions()["agy"]
        detections = {}
        for version in ("0.1.0", definition.last_tested_version, "99.0.0"):
            detections[version] = detect_providers(
                [definition],
                env={"PATH": "/fake/bin"},
                executable_lookup=lambda command, path=None: "/fake/bin/agy",
                probe_runner=runner,
            )[0]
        old, tested, newer = detections["0.1.0"], detections[definition.last_tested_version], detections["99.0.0"]
        self.assertEqual((False, "unsupported", None), (old.available, old.state, old.warning))
        self.assertEqual((True, "native-visible", None), (tested.available, tested.state, tested.warning))
        self.assertEqual((True, "native-visible", None), (newer.available, newer.state, newer.error))
        self.assertEqual("99.0.0", newer.version)
        self.assertEqual("provider version 99.0.0 is newer than the last tested {0}".format(definition.last_tested_version),
                         newer.to_dict()["warning"])
        self.assertEqual(["/fake/bin/agy", "--version"], calls[0][0])
        self.assertFalse(calls[0][1]["shell"])
        self.assertLessEqual(calls[0][1]["timeout"], 5)

    def test_opencode_requires_qualified_v2_host(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = ProviderRegistry(ROOT / "plugin.json", home=Path(directory) / "home",
                                        config_root=Path(directory) / "config")
            definition = registry.definitions()["opencode"]
            for version, expected in (("1.18.9", "unsupported"), ("2.3.1", "unsupported"),
                                      ("2.3.2", "native-visible")):
                with self.subTest(version=version):
                    result = detect_providers(
                        [definition], env={"PATH": "/fake/bin"},
                        executable_lookup=lambda command, path=None: "/fake/bin/opencode",
                        probe_runner=lambda argv, **kwargs: subprocess.CompletedProcess(
                            argv, 0, (version + "\n").encode()),
                    )[0]
                    self.assertEqual(result.state, expected)

    def test_default_version_probe_caps_captured_output_before_process_exit(self):
        completed = _run_bounded_probe(
            [sys.executable, "-c", "print('provider 1.2.3')"],
            timeout=2,
            env=dict(os.environ),
        )
        self.assertEqual(0, completed.returncode)
        self.assertIn(b"1.2.3", completed.stdout)
        with self.assertRaisesRegex(ValueError, "output exceeded"):
            _run_bounded_probe(
                [sys.executable, "-c", "import sys; sys.stdout.write('x' * 9000)"],
                timeout=2,
                env=dict(os.environ),
            )

    def test_invalid_provider_root_template_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads((ROOT / "plugin.json").read_text())
            manifest["providers"]["claude"]["user_root"] = "{project}/escape"
            path = root / "plugin.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                ProviderRegistry(
                    path, home=root / "home", config_root=root / "config"
                ).definitions()

    def test_symlinked_provider_config_directory_resolves_to_its_target(self):
        """A dotfile checkout elsewhere is still the provider's own directory."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            (home / ".config").mkdir(parents=True)
            elsewhere = root / "volume" / "opencode"
            elsewhere.mkdir(parents=True)
            (home / ".config" / "opencode").symlink_to(elsewhere, target_is_directory=True)

            registry = ProviderRegistry(
                ROOT / "plugin.json", home=home, config_root=root / "config"
            )
            definitions = registry.definitions()

            self.assertEqual(
                {"claude", "codex", "agy", "opencode", "openclaw", "hermes", "gemini", "pi", "agentskills"},
                set(definitions),
            )
            self.assertEqual(elsewhere.resolve(), definitions["opencode"].user_root)

    def test_whitespace_only_roots_fall_back_to_home_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = ProviderRegistry(
                ROOT / "plugin.json",
                home=root / "home",
                config_root="   ",
                xdg_config_home="\t ",
                openclaw_state_dir="   ",
                hermes_home="",
            )
            self.assertEqual((root / "home" / ".local" / "state").resolve(), registry.config_root)
            self.assertEqual((root / "home" / ".config").resolve(), registry.xdg_config_home)
            self.assertEqual((root / "home" / ".openclaw").resolve(), registry.openclaw_state_dir)
            self.assertEqual((root / "home" / ".hermes").resolve(), registry.hermes_home)

    def test_shared_skill_runtimes_exclude_lab_while_plugin_roots_keep_lab(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            definitions = ProviderRegistry(
                ROOT / "plugin.json", home=root / "home", config_root=root / "config"
            ).definitions()
            for provider_id in ("openclaw", "hermes", "agentskills"):
                destinations = [str(item.destination) for item in definitions[provider_id].artifacts]
                self.assertFalse(any("/_lab/" in dest for dest in destinations), provider_id)
            for provider_id in ("claude", "codex", "agy", "opencode", "gemini"):
                destinations = [str(item.destination) for item in definitions[provider_id].artifacts]
                self.assertTrue(any("_lab/" in dest for dest in destinations), provider_id)

    def test_openclaw_and_hermes_skill_roots_follow_injected_state_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = ProviderRegistry(
                ROOT / "plugin.json", home=root / "home", config_root=root / "config",
                openclaw_state_dir=root / "volume" / ".openclaw",
                hermes_home=root / "volume" / ".hermes",
            )
            definitions = registry.definitions()

            self.assertEqual((root / "volume" / ".openclaw").resolve(), definitions["openclaw"].user_root)
            self.assertEqual((root / "volume" / ".hermes").resolve(), definitions["hermes"].user_root)
            self.assertEqual(Path("."), definitions["openclaw"].project_root)
            self.assertEqual(Path(".hermes"), definitions["hermes"].project_root)
            for provider_id in ("openclaw", "hermes", "agentskills"):
                destinations = [str(item.destination) for item in definitions[provider_id].artifacts]
                for suffix in ("scripts/mlx-agent", "scripts/mlx-agent-mcp", "src/mlx_agent/cli.py"):
                    self.assertEqual(["skills/.mlx-agent/" + suffix], [p for p in destinations if p.endswith(suffix)])
                for capability in ("scout", "adopt", "wire", "bench", "doctor", "watch", "fleet", "task"):
                    with self.subTest(provider=provider_id, capability=capability):
                        self.assertIn("skills/mlx-{0}/SKILL.md".format(capability), destinations)

    def test_openclaw_and_hermes_reject_roots_outside_their_native_skill_locations(self):
        cases = (
            ("openclaw", "user_root", "{home}/.openclaw-other", "OpenClaw state directory"),
            ("openclaw", "project_root", "{project}/.openclaw", "workspace root"),
            ("hermes", "user_root", "{home}/.config/hermes", "Hermes home directory"),
            ("hermes", "project_root", "{project}/.agents", "target .hermes"),
        )
        for provider_id, key, template, message in cases:
            with self.subTest(provider=provider_id, key=key), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "SKILL.md").write_text("fixture\n")
                (root / "mlx-agent").write_text("fixture\n")
                manifest = json.loads((ROOT / "plugin.json").read_text())
                manifest["providers"] = {provider_id: manifest["providers"][provider_id]}
                manifest["providers"][provider_id]["artifacts"] = [
                    {"source": "SKILL.md", "destination": "skills/mlx-scout/SKILL.md"},
                    {"source": "mlx-agent", "destination": "skills/.mlx-agent/scripts/mlx-agent"},
                ]
                manifest["providers"][provider_id][key] = template
                path = root / "plugin.json"
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, message):
                    ProviderRegistry(path, home=root / "home", config_root=root / "config").definitions()

    def test_user_root_still_rejects_escaping_an_approved_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads((ROOT / "plugin.json").read_text())
            manifest["providers"]["claude"]["user_root"] = "/etc/mlx-agent"
            path = root / "plugin.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "approved user configuration root"):
                ProviderRegistry(
                    path, home=root / "home", config_root=root / "config"
                ).definitions()

    def test_user_root_rejects_traversal_out_of_an_approved_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads((ROOT / "plugin.json").read_text())
            manifest["providers"]["claude"]["user_root"] = "{home}/../escape"
            path = root / "plugin.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "traversal"):
                ProviderRegistry(
                    path, home=root / "home", config_root=root / "config"
                ).definitions()

    def test_provider_artifact_sources_never_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside.md"
            outside.write_text("fixture\n")
            linked = root / "linked.md"
            linked.symlink_to(outside)
            manifest = json.loads((ROOT / "plugin.json").read_text())
            manifest["providers"] = {"agentskills": manifest["providers"]["agentskills"]}
            manifest["providers"]["agentskills"]["artifacts"] = [
                {"source": "linked.md", "destination": "skills/linked.md"}
            ]
            path = root / "plugin.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "symlink"):
                ProviderRegistry(path, home=root / "home", config_root=root / "config").definitions()
