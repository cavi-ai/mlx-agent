import json
import unittest
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from tests.unit.site_catalog_schema import SchemaValidationError, validate_site_catalog

ROOT = Path(__file__).resolve().parents[2]
CANONICAL_PRODUCT_SLUG = "mlx-agent"
CANONICAL_PRODUCT_NAME = "MLX Agent"
CANONICAL_REPOSITORY_URL = "https://git.cavi-ai.xyz/cavi-ai/mlx-agent"
# The published schema identifier is independent of the repository's current location.
CATALOG_SCHEMA_ID = "https://github.com/cavi-ai/mlx-agent/schemas/site-catalog.schema.json"


class SiteCatalogTests(unittest.TestCase):
    def test_catalog_can_omit_machine_specific_execution_evidence(self):
        catalog = json.loads((ROOT / "site/catalog.json").read_text())
        schema = json.loads((ROOT / "schemas/site-catalog.schema.json").read_text())
        self.assertEqual(catalog["schema_version"], "1.1")
        catalog["verification_evidence"].pop("core", None)
        validate_site_catalog(catalog, schema)
        Draft202012Validator(schema).validate(catalog)

    def test_legacy_catalog_requires_its_execution_evidence(self):
        catalog = json.loads((ROOT / "site/catalog.json").read_text())
        schema = json.loads((ROOT / "schemas/site-catalog.schema.json").read_text())
        catalog["schema_version"] = "1.0"
        catalog["verification_evidence"]["core"] = {
            "host": "test host", "ram_gb": 16, "live_discovery": "fixture",
            "fixture_adopt": "fixture", "reversible_wire": "fixture", "tested_at": "2026-01-01",
        }
        validate_site_catalog(catalog, schema)
        Draft202012Validator(schema).validate(catalog)
        del catalog["verification_evidence"]["core"]
        with self.assertRaises(SchemaValidationError):
            validate_site_catalog(catalog, schema)
        self.assertFalse(Draft202012Validator(schema).is_valid(catalog))

    def test_site_catalog_matches_plugin_and_provider_contracts(self):
        catalog = json.loads((ROOT / "site/catalog.json").read_text())
        plugin = json.loads((ROOT / "plugin.json").read_text())
        compatibility = json.loads((ROOT / "compatibility/providers.json").read_text())

        self.assertEqual(catalog["product"]["slug"], CANONICAL_PRODUCT_SLUG)
        self.assertEqual(plugin["identity"], CANONICAL_PRODUCT_SLUG)
        self.assertEqual(catalog["release"]["version"], plugin["version"])
        self.assertEqual(catalog["release"]["version"], compatibility["plugin_version"])
        self.assertEqual(set(catalog["providers"]), set(compatibility["providers"]))
        self.assertEqual(catalog["scopes"], plugin["scopes"])
        catalog_capabilities = catalog["capabilities"]
        catalog_slugs = [capability["slug"] for capability in catalog_capabilities]
        self.assertEqual(len(catalog_slugs), len(set(catalog_slugs)))
        self.assertEqual(
            sorted((capability["slug"], capability["command"]) for capability in catalog_capabilities),
            sorted((slug, detail["command"]) for slug, detail in plugin["capabilities"].items()),
        )
        for provider, details in compatibility["providers"].items():
            self.assertEqual(catalog["providers"][provider]["minimum_version"], details["minimum_version"])
            self.assertEqual(catalog["providers"][provider]["last_tested_version"], details["last_tested_version"])
            self.assertEqual(catalog["providers"][provider]["scopes"], details["scopes"])
            self.assertEqual(catalog["providers"][provider]["commands"], plugin["providers"][provider]["commands"])
            self.assertEqual(
                catalog["verification_evidence"]["provider_contracts"][provider],
                {
                    "schema_validation": details["evidence"]["schema"]["status"],
                    "cli_smoke": details["release_evidence"]["status"],
                    "last_tested": details["release_evidence"]["date"],
                },
            )
            self.assertEqual(catalog["providers"][provider]["install_guide"], details["documentation"])
            self.assertTrue((ROOT / details["documentation"]).is_file())

    def test_site_catalog_schema_is_canonical_and_lifecycle_commands_are_documented(self):
        catalog = json.loads((ROOT / "site/catalog.json").read_text())
        schema = json.loads((ROOT / "schemas/site-catalog.schema.json").read_text())

        self.assertEqual(catalog["$schema"], "../schemas/site-catalog.schema.json")
        self.assertEqual(schema["$id"], CATALOG_SCHEMA_ID)
        self.assertEqual(schema["properties"]["product"]["properties"]["slug"]["const"], CANONICAL_PRODUCT_SLUG)
        self.assertEqual(schema["properties"]["product"]["properties"]["name"]["const"], CANONICAL_PRODUCT_NAME)
        self.assertEqual(
            schema["properties"]["release"]["properties"]["version"]["pattern"],
            r"^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$",
        )
        self.assertEqual(schema["properties"]["links"]["properties"]["repository"]["const"], CANONICAL_REPOSITORY_URL)
        self.assertEqual(catalog["links"]["repository"], CANONICAL_REPOSITORY_URL)

        expected_lifecycle_keys = {"install", "verify", "update", "uninstall"}
        self.assertEqual(set(catalog["lifecycle_commands"]), expected_lifecycle_keys)
        install_docs = (ROOT / "docs/install/index.md").read_text()
        for command in catalog["lifecycle_commands"].values():
            self.assertIn(command, install_docs)

    def test_site_catalog_schema_validation_rejects_invalid_semantics(self):
        catalog = json.loads((ROOT / "site/catalog.json").read_text())
        schema = json.loads((ROOT / "schemas/site-catalog.schema.json").read_text())

        validate_site_catalog(catalog, schema)

        invalid_catalogs = {
            "invalid type": self.with_value(catalog, ("product", "description"), 42),
            "invalid enum": self.with_value(catalog, ("scopes", 0), "workspace"),
            "invalid const": self.with_value(catalog, ("release", "channel"), "stable"),
            "additional property": self.with_value(catalog, ("unexpected",), True),
        }
        for name, invalid_catalog in invalid_catalogs.items():
            with self.subTest(name=name):
                with self.assertRaises(SchemaValidationError):
                    validate_site_catalog(invalid_catalog, schema)

    def test_site_catalog_schema_rejects_duplicate_capability_slugs(self):
        catalog = json.loads((ROOT / "site/catalog.json").read_text())
        schema = json.loads((ROOT / "schemas/site-catalog.schema.json").read_text())
        duplicate_catalog = self.with_value(catalog, ("capabilities", 2, "slug"), "scout")

        slugs = [capability["slug"] for capability in duplicate_catalog["capabilities"]]
        self.assertNotEqual(len(slugs), len(set(slugs)))
        with self.assertRaises(SchemaValidationError):
            validate_site_catalog(duplicate_catalog, schema)

    def with_value(self, catalog, path, value):
        result = deepcopy(catalog)
        target = result
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value
        return result
