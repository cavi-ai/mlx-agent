"""Check the repository probe list against the installed MCP Eval contract."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest


class ProbeManifestTests(unittest.TestCase):
    def test_read_only_cancellation_contract(self):
        manifest = json.loads((Path(__file__).resolve().parents[2] / "mcp-eval.manifest.json").read_text())
        checks = [probe for probe in manifest["probes"] if probe["probe"] == "cancellation"]
        self.assertEqual(len(checks), 1)
        self.assertEqual(checks[0]["access"], "read_only")
        self.assertEqual(checks[0]["tool"], "mlx_agent_capabilities")
        self.assertGreater(checks[0]["grace_seconds"], 0)
        self.assertNotIn("require_honored", checks[0])
        if not shutil.which("mcpeval"):
            self.skipTest("Offline validation requires mcpeval")
        try:
            import jsonschema
        except ImportError:
            self.skipTest("Offline validation requires jsonschema")
        schema = subprocess.check_output(["mcpeval", "schema", "manifest"], timeout=10)
        jsonschema.validate(manifest, json.loads(schema))
