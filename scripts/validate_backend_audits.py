"""Validate the per-lock pip-audit JSON reports and their exit statuses."""

import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
PILLOW_ADVISORY = "GHSA-rr9w-vmjp-9cg9"
IMAGE_MATH = re.compile(rb"\b(?:ImageMath|_imagingmath)\b", re.IGNORECASE)


def findings(report, status):
    """An audit error must never look like a successful empty report."""
    packages = report["dependencies"]
    if not isinstance(packages, list) or not packages:
        raise ValueError("missing dependency results")
    issues = []
    for package in packages:
        # pip-audit cannot look up a source archive by PyPI version.
        if (package.get("skip_reason") == "URL requirements cannot be pinned to a specific package version"
                and not package.get("vulns")):
            print(f"{package['name']} is a source URL outside PyPI version checks.")
            continue
        if package.get("skip_reason") or not isinstance(package["vulns"], list):
            raise ValueError(f"incomplete audit for {package['name']}")
        for issue in package["vulns"]:
            issues.append((package["name"], package["version"], issue["id"], issue["fix_versions"]))
    if status != int(bool(issues)):
        raise ValueError(f"pip-audit exited {status} with {len(issues)} findings")
    return issues


def validate(reports, locks, sources):
    errors = []
    affected = []
    if not locks:
        return ["No backend locks found"]
    for lock in locks:
        try:
            status = int((reports / f"{lock.name}.status").read_text())
            report = json.loads((reports / f"{lock.name}.json").read_text())
            for name, version, advisory, fixes in findings(report, status):
                if (name, version, advisory, fixes) == ("pillow", "13.0.0", PILLOW_ADVISORY, []):
                    affected.append(lock.name)
                else:
                    errors.append(f"{lock.name} {name}=={version} {advisory} fixes={fixes}")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors.append(f"{lock.name} audit failed ({error})")
    if affected:
        for path in sources:
            if IMAGE_MATH.search(path.read_bytes()):
                errors.append(f"{path} uses ImageMath while {PILLOW_ADVISORY} is unresolved")
        if not errors:
            print(f"::warning::Pillow 13.0.0 {PILLOW_ADVISORY} has no published fix. "
                  f"No ImageMath references in project sources. Affected locks: {', '.join(affected)}")
    return errors


def main(reports):
    locks = sorted((ROOT / "src/mlx_agent/resources/backends").glob("*.lock"))
    policy = {Path(__file__).resolve(), ROOT / "tests/contracts/test_backend_audits.py"}
    sources = (path for directory in ("src", "providers", "skills", "scripts", "tests", "port_tests", "lab_tests")
               for path in (ROOT / directory).rglob("*.py") if path not in policy)
    errors = validate(reports, locks, sources)
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
