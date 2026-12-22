import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts.validate_backend_audits import PILLOW_ADVISORY, validate


class BackendAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.reports = Path(temporary.name)
        self.source = self.reports / "renderer.py"
        self.source.write_text("from PIL import Image")
        self.locks = [Path("runtime.lock")]

    def check(self, *, name="pillow", version="13.0.0", advisory=PILLOW_ADVISORY, fixes=(), status=1):
        issues = [{"id": advisory, "fix_versions": list(fixes)}] if advisory else []
        report = {"dependencies": [{"name": name, "version": version, "vulns": issues}]}
        (self.reports / "runtime.lock.json").write_text(json.dumps(report))
        (self.reports / "runtime.lock.status").write_text(str(status))
        return validate(self.reports, self.locks, [self.source])

    def test_only_unfixed_pillow_without_imagemath_warns(self):
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.check(), [])
        self.assertIn("::warning::", output.getvalue())
        self.assertIn(PILLOW_ADVISORY, output.getvalue())
        for change in ({"name": "other"}, {"version": "12.0.0"}, {"advisory": "another"},
                       {"fixes": ["13.0.1"]}, {"status": 2}):
            with self.subTest(change=change):
                self.assertTrue(self.check(**change))
        for source in ("from PIL import ImageMath as math", "import PIL._imagingmath"):
            self.source.write_text(source)
            self.assertTrue(self.check())

    def test_clean_results_and_incomplete_audits(self):
        self.assertEqual(self.check(advisory=None, status=0), [])
        self.assertTrue(self.check(advisory=None, status=1))
        self.assertTrue(self.check(status=0))
        self.locks.append(Path("missing.lock"))
        self.assertTrue(self.check(advisory=None, status=0))
        (self.reports / "runtime.lock.json").write_text("{")
        self.assertEqual(len(validate(self.reports, self.locks, [self.source])), 2)

    def test_another_finding_in_the_same_report_still_blocks(self):
        self.check(advisory="unrelated")
        report = self.reports / "runtime.lock.json"
        data = json.loads(report.read_text())
        data["dependencies"][0]["vulns"].append({"id": PILLOW_ADVISORY, "fix_versions": []})
        report.write_text(json.dumps(data))
        errors = validate(self.reports, self.locks, [self.source])
        self.assertEqual(len(errors), 1)
        self.assertIn("unrelated", errors[0])
