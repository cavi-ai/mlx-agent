import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[2]


def _installed_copy(directory):
    """Lay the package out as a wheel install does, beside an unrelated package."""
    site = Path(directory) / "lib" / "site-packages"
    shutil.copytree(ROOT / "src/mlx_agent", site / "mlx_agent",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (site / "unrelated_package.py").write_text("", encoding="utf-8")
    return site


def _launcher_copy(directory):
    """Lay the plugin out as a provider install does: launchers beside the bundled sources."""
    plugin = Path(directory) / "plugin"
    shutil.copytree(ROOT / "src/mlx_agent", plugin / "src/mlx_agent",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (plugin / "scripts").mkdir()
    for name in ("mlx-agent", "mlx-agent-mcp"):
        shutil.copy2(ROOT / "scripts" / name, plugin / "scripts" / name)
    return plugin


class LauncherTests(unittest.TestCase):
    def test_launchers_cache_bytecode_outside_the_plugin(self):
        for name, args in (("mlx-agent", ["--help"]), ("mlx-agent-mcp", [])):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                plugin, cache = _launcher_copy(directory), Path(directory) / "cache"
                environment = dict(os.environ, XDG_CACHE_HOME=str(cache))
                for variable in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "PYTHONPATH"):
                    environment.pop(variable, None)
                result = subprocess.run([sys.executable, str(plugin / "scripts" / name), *args], env=environment,
                                        cwd=directory, input="", capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(list((cache / "mlx-agent/pycache").rglob("*.pyc")))
                self.assertEqual([], list(plugin.rglob("*.pyc")))

    def test_launchers_refuse_an_interpreter_below_the_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            plugin = _launcher_copy(directory)
            for launcher in (plugin / "scripts/mlx-agent", plugin / "scripts/mlx-agent-mcp",
                             ROOT / "skills/mlx-scout/scripts/scout.py"):
                with self.subTest(launcher=launcher.name):
                    probe = ("import runpy, sys; sys.version_info = (3, 10, 14, 'final', 0); "
                             f"sys.argv = [{str(launcher)!r}, '--help']; "
                             f"runpy.run_path({str(launcher)!r}, run_name='__main__')")
                    result = subprocess.run([sys.executable, "-c", probe], cwd=directory, input="",
                                            capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("mlx-agent requires Python 3.11 or later", result.stderr)

    def test_launchers_respect_disabled_bytecode(self):
        with tempfile.TemporaryDirectory() as directory:
            plugin, cache = _launcher_copy(directory), Path(directory) / "cache"
            environment = dict(os.environ, XDG_CACHE_HOME=str(cache), PYTHONDONTWRITEBYTECODE="1")
            environment.pop("PYTHONPYCACHEPREFIX", None)
            result = subprocess.run([sys.executable, str(plugin / "scripts/mlx-agent"), "--help"], env=environment,
                                    cwd=directory, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([], list(Path(directory).rglob("*.pyc")))

    def test_cli_import_loads_no_command_modules(self):
        probe = ("import json, sys, mlx_agent.cli; "
                 "print(json.dumps(sorted(m for m in sys.modules if m.startswith('mlx_agent'))))")
        environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, "-c", probe], env=environment, capture_output=True, text=True,
                                timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(["mlx_agent", "mlx_agent.cli", "mlx_agent.contracts"], json.loads(result.stdout))

    def test_serve_key_and_inventory_skip_unrelated_runtime_imports(self):
        # Check the cause of startup latency without a machine-dependent timing limit.
        probe = """import json, sys, mlx_agent.cli
try:
    sys.exit(mlx_agent.cli.main())
finally:
    print(json.dumps([m for m in sys.modules if m.startswith("mlx_agent.")]), file=sys.stderr)
"""
        environment = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as root:
            for args in (["key", "create", "--api-key-file", "router.key", "--json"],
                         ["status", "--receipts-dir", root, "--json"], ["discover", "--help"]):
                with self.subTest(command=args[0]):
                    result = subprocess.run([sys.executable, "-c", probe, "serve", *args], cwd=root,
                                            env=environment, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    loaded = set(json.loads(result.stderr.splitlines()[-1]))
                    excluded = {"mlx_agent.ssd_moe_cli", "mlx_agent.splash_runtime", "mlx_agent.inference_runner"}
                    if args[0] != "status":
                        excluded.add("mlx_agent.serve")
                    self.assertFalse(loaded & excluded, loaded & excluded)


class InstalledPackageTests(unittest.TestCase):
    def test_provider_commands_report_missing_plugin_files(self):
        with tempfile.TemporaryDirectory() as directory:
            site = _installed_copy(directory)
            environment = dict(os.environ, PYTHONPATH=str(site), PYTHONDONTWRITEBYTECODE="1")
            result = subprocess.run([sys.executable, "-m", "mlx_agent", "providers", "--json"],
                env=environment, cwd=directory, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout)["error"]["code"], "plugin_files_unavailable")

    def test_strata_runtime_exposes_only_its_package(self):
        with tempfile.TemporaryDirectory() as directory:
            site = _installed_copy(directory)
            environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            environment.pop("PYTHONPATH", None)
            probe = (
                "import importlib, importlib.util, json, runpy, sys\n"
                "sys.argv = ['strata_runtime', '--help']\n"
                "try:\n"
                "    runpy.run_path(" + repr(str(site / "mlx_agent/strata_runtime.py")) + ", run_name='__main__')\n"
                "except SystemExit:\n"
                "    pass\n"
                "print(json.dumps({'unrelated': importlib.util.find_spec('unrelated_package') is not None,\n"
                "                  'gguf': importlib.import_module('mlx_agent.gguf').__file__}))\n"
            )
            result = subprocess.run([sys.executable, "-c", probe], env=environment, cwd=directory,
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            observed = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertFalse(observed["unrelated"])
            self.assertEqual(Path(observed["gguf"]).resolve(), (site / "mlx_agent/gguf.py").resolve())

    def test_console_scripts_resolve_to_callables(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(set(project["scripts"]), {"mlx-agent", "mlx-agent-mcp"})
        for name, target in project["scripts"].items():
            module, _, attribute = target.partition(":")
            self.assertTrue(callable(getattr(importlib.import_module(module), attribute)), name)


if __name__ == "__main__":
    unittest.main()
