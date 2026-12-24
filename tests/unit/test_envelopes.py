import ast
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from mlx_agent.contracts import ResultEnvelope
from mlx_agent.envelopes import _emit_serve_result, _receipt_data

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = (
    ROOT / "src" / "mlx_agent" / "serve_cli.py",
    ROOT / "src" / "mlx_agent" / "convert_cli.py",
    ROOT / "src" / "mlx_agent" / "intake_cli.py",
)


class _Receipt:
    receipt_path = "/tmp/receipt.json"

    def to_dict(self):
        return {"status": "running"}


def _cli_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"cli", "mlx_agent.cli"}:
            found.append(node.module)
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if alias.name in {"cli", "mlx_agent.cli"})
    return found


class EnvelopePrinterTests(unittest.TestCase):
    def test_command_runners_do_not_import_cli(self):
        for path in RUNNERS:
            with self.subTest(path=path.name):
                self.assertEqual([], _cli_imports(path))

    def test_json_and_human_output_keep_the_existing_contract(self):
        ok = ResultEnvelope.ok("serve-status", {"jobs": []})
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(0, _emit_serve_result(ok, True))
        self.assertEqual(ok.to_dict(), json.loads(output.getvalue()))

        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(0, _emit_serve_result(ok, False, human="ready"))
        self.assertEqual("ready\n", output.getvalue())

        failed = ResultEnvelope.fail("serve-status", "serve_failed", "no endpoint", "Start serve.")
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(2, _emit_serve_result(failed, False))
        self.assertEqual(
            "serve-status failed [serve_failed]: no endpoint\nremediation: Start serve.\n",
            output.getvalue(),
        )

    def test_receipt_data_includes_the_receipt_path(self):
        self.assertEqual(
            {"status": "running", "receipt_path": "/tmp/receipt.json"},
            _receipt_data(_Receipt()),
        )


if __name__ == "__main__":
    unittest.main()
