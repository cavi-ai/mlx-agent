from __future__ import annotations

# ruff: noqa: E501
import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Literal

from video_lab.domain import utc_now

from video_lab.database_common import (
    _canonical_json_digest,
    _canonical_json_is_exact,
    _sha256_digest_is_valid,
)
from video_lab.database_schema import (
    _MIGRATIONS,
    _migration_statements,
)
from video_lab.database_experiments import (
    _adaptive_manifest_json_is_valid,
    _adaptive_observation_digest,
    _adaptive_optimizer_config_json_is_valid,
    _backfill_validation_experiment_bindings,
    _character_benchmark_provenance_is_valid,
    _rekey_character_pack_drafts_for_duplicate_provenance,
    _repair_validation_repeat_review_bindings,
    _validation_session_reviewer_sql,
    character_benchmark_experiment_id,
    character_benchmark_reviewer_id,
)
from video_lab.database_datasets import (
    _training_confirmation_identity_is_valid,
    _training_dataset_identity_is_valid,
    _training_draft_identity_is_valid,
    _training_draft_manifest_is_valid,
    _training_import_identity_is_valid,
    _training_ledger_snapshot_is_complete,
    _training_ledger_transition_is_valid,
    _validate_training_snapshot_lineage_history,
    _validate_v27_training_snapshot_bindings,
    _validate_v29_training_curation_ledgers,
)
from video_lab.database_training import (
    _apply_migration_44,
    _training_checkpoint_json_is_exact,
    _training_checkpoint_step,
    _training_operation_completion_is_derived,
    _training_operation_completion_target_is_valid,
    _training_operation_evidence_digest,
    _training_operation_evidence_link_is_valid,
    _training_operation_json_is_exact,
    _training_operation_lifecycle_is_valid,
    _training_operation_receipt_links_are_exact,
    _training_operation_request_identity_is_valid,
    _training_recipe_identity_is_valid,
    _validate_v31_training_recipe_materials,
    _validate_v32_training_recipe_materials,
    _validate_v33_training_recipe_materials,
    _validate_v34_training_runs,
    _validate_v35_legacy_run_mapping,
    _validate_v36_checkpoint_publication,
    _validate_v40_checkpoint_artifact_bindings,
)


class _ClosingConnection(sqlite3.Connection):
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        try:
            super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()
        return False


def open_connection(path: Path, *, read_only: bool) -> sqlite3.Connection:
    target = f"file:{path}?mode=ro" if read_only else path
    connection = sqlite3.connect(
        target,
        isolation_level=None,
        uri=read_only,
        factory=_ClosingConnection,
    )
    connection.row_factory = sqlite3.Row
    connection.create_function(
        "adaptive_manifest_json_is_valid",
        1,
        _adaptive_manifest_json_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "training_operation_request_identity_is_valid",
        3,
        lambda kind, run_id, payload: _training_operation_request_identity_is_valid(
            connection, kind, run_id, payload
        ),
    )
    connection.create_function(
        "training_operation_completion_is_derived",
        1,
        lambda operation_id: _training_operation_completion_is_derived(
            connection, operation_id
        ),
    )
    connection.create_function(
        "training_operation_evidence_digest",
        3,
        lambda operation_id, kind, evidence_id: _training_operation_evidence_digest(
            connection, operation_id, kind, evidence_id
        ),
    )
    connection.create_function(
        "training_operation_evidence_link_is_valid",
        6,
        lambda operation_id, attempt, claim_token, kind, evidence_id, digest: (
            _training_operation_evidence_link_is_valid(
                connection, operation_id, attempt, claim_token, kind, evidence_id, digest
            )
        ),
    )
    connection.create_function(
        "training_operation_receipt_links_are_exact",
        2,
        lambda operation_id, receipt: _training_operation_receipt_links_are_exact(
            connection, operation_id, receipt
        ),
    )
    connection.create_function(
        "adaptive_optimizer_config_json_is_valid",
        1,
        _adaptive_optimizer_config_json_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "adaptive_observation_provenance_digest",
        10,
        lambda *arguments: _adaptive_observation_digest(connection, *arguments),
    )
    connection.create_function(
        "validation_session_reviewer",
        4,
        _validation_session_reviewer_sql,
        deterministic=True,
    )
    connection.create_function(
        "character_benchmark_reviewer_id",
        3,
        character_benchmark_reviewer_id,
        deterministic=True,
    )
    connection.create_function(
        "character_benchmark_experiment_id",
        2,
        character_benchmark_experiment_id,
        deterministic=True,
    )
    connection.create_function(
        "training_dataset_identity_is_valid",
        3,
        lambda storage_id, digest, manifest: _training_dataset_identity_is_valid(
            connection, storage_id, digest, manifest
        ),
    )
    connection.create_function(
        "training_recipe_identity_is_valid",
        3,
        lambda dataset_storage_id, recipe_id, recipe_json: _training_recipe_identity_is_valid(
            connection, dataset_storage_id, recipe_id, recipe_json
        ),
    )
    connection.create_function(
        "training_draft_identity_is_valid",
        3,
        lambda storage_id, identity, manifest: _training_draft_identity_is_valid(
            connection, storage_id, identity, manifest
        ),
    )
    connection.create_function(
        "training_draft_manifest_is_valid",
        7,
        _training_draft_manifest_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "canonical_json_digest", 1, _canonical_json_digest, deterministic=True
    )
    connection.create_function(
        "canonical_json_is_exact", 1, _canonical_json_is_exact, deterministic=True
    )
    connection.create_function(
        "training_operation_json_is_exact",
        3,
        _training_operation_json_is_exact,
        deterministic=True,
    )
    connection.create_function(
        "training_operation_lifecycle_is_valid",
        2,
        _training_operation_lifecycle_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "training_operation_completion_target_is_valid",
        2,
        _training_operation_completion_target_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "training_import_identity_is_valid",
        2,
        _training_import_identity_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "training_confirmation_identity_is_valid",
        2,
        _training_confirmation_identity_is_valid,
        deterministic=True,
    )
    connection.create_function(
        "training_ledger_snapshot_is_complete",
        4,
        lambda manifest, lineage, reviewer, character: _training_ledger_snapshot_is_complete(
            connection, manifest, lineage, reviewer, character
        ),
    )
    connection.create_function(
        "training_ledger_transition_is_valid",
        3,
        lambda old_storage, new_storage, state: _training_ledger_transition_is_valid(
            connection, old_storage, new_storage, state
        ),
    )
    connection.create_function(
        "training_checkpoint_step", 2, _training_checkpoint_step, deterministic=True
    )
    connection.create_function(
        "training_checkpoint_json_is_exact",
        2,
        _training_checkpoint_json_is_exact,
        deterministic=True,
    )
    connection.create_function(
        "sha256_digest_is_valid",
        1,
        lambda value: int(_sha256_digest_is_valid(value)),
        deterministic=True,
    )
    connection.create_function(
        "character_benchmark_provenance_is_valid",
        1,
        lambda campaign_id: _character_benchmark_provenance_is_valid(connection, campaign_id),
    )
    connection.execute("PRAGMA foreign_keys=ON")
    if not read_only:
        connection.execute("PRAGMA journal_mode=WAL")
    return connection


def apply_migrations(
    connection: sqlite3.Connection, migrations: dict[int, str] | None = None
) -> None:
    if migrations is None:
        migrations = _MIGRATIONS
    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations("
            "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        applied = {
            int(row["version"])
            for row in connection.execute("SELECT version FROM schema_migrations")
        }
        for version, migration in migrations.items():
            if version in applied:
                continue
            if version == 13:
                _repair_validation_repeat_review_bindings(connection)
            if version == 26:
                _validate_training_snapshot_lineage_history(
                    connection, "training_dataset_head_events"
                )
            if version == 27:
                _validate_training_snapshot_lineage_history(
                    connection, "training_dataset_snapshots"
                )
            if version == 28:
                _validate_v27_training_snapshot_bindings(connection)
            if version == 30:
                _validate_v29_training_curation_ledgers(connection)
            if version == 32:
                _validate_v31_training_recipe_materials(connection)
            if version == 33:
                _validate_v32_training_recipe_materials(connection)
            if version == 34:
                _validate_v33_training_recipe_materials(connection)
            if version == 35:
                _validate_v34_training_runs(connection)
            if version == 36:
                _validate_v35_legacy_run_mapping(connection)
            if version == 37:
                _validate_v36_checkpoint_publication(connection)
            if version == 41:
                _validate_v40_checkpoint_artifact_bindings(connection)
            if version == 44:
                _apply_migration_44(connection)
            else:
                for statement in _migration_statements(migration):
                    if statement.strip() and not statement.lstrip().startswith(
                        "CREATE TABLE schema_migrations"
                    ):
                        connection.execute(statement)
            if version == 12:
                _backfill_validation_experiment_bindings(connection)
            if version == 21:
                _rekey_character_pack_drafts_for_duplicate_provenance(connection)
            connection.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (version, utc_now().isoformat()),
            )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
