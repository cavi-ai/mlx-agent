from __future__ import annotations

import sqlite3
from pathlib import Path

from video_lab.database_common import (
    _canonical_json_digest,
    _canonical_json_is_exact,
    _pydantic_json_datetime,
    _sha256_digest_is_valid,
)
from video_lab.database_connection import apply_migrations, open_connection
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
from video_lab.database_experiments import (
    _adaptive_manifest_json_is_valid,
    _adaptive_observation_digest,
    _adaptive_optimizer_config_json_is_valid,
    _backfill_validation_experiment_bindings,
    _character_benchmark_provenance_is_valid,
    _display_provenance,
    _manifest_matches_study,
    _rekey_character_pack_drafts_for_duplicate_provenance,
    _repair_validation_repeat_review_bindings,
    _review_outcome,
    _validation_evidence_digest,
    _validation_session_reviewer_sql,
    character_benchmark_experiment_id,
    character_benchmark_reviewer_id,
    validation_experiment_id,
)
from video_lab.database_schema import (
    SCHEMA_VERSION,
    _MIGRATIONS,
    _MIGRATION_1,
    _MIGRATION_2,
    _MIGRATION_3,
    _MIGRATION_4,
    _MIGRATION_5,
    _MIGRATION_6,
    _MIGRATION_7,
    _MIGRATION_8,
    _MIGRATION_9,
    _MIGRATION_10,
    _MIGRATION_11,
    _MIGRATION_12,
    _MIGRATION_13,
    _MIGRATION_14,
    _MIGRATION_15,
    _MIGRATION_16,
    _MIGRATION_17,
    _MIGRATION_18,
    _MIGRATION_19,
    _MIGRATION_20,
    _MIGRATION_21,
    _MIGRATION_22,
    _MIGRATION_23,
    _MIGRATION_24,
    _MIGRATION_25,
    _MIGRATION_26,
    _MIGRATION_27,
    _MIGRATION_28,
    _MIGRATION_29,
    _MIGRATION_30,
    _MIGRATION_31,
    _MIGRATION_32,
    _MIGRATION_33,
    _MIGRATION_34,
    _MIGRATION_35,
    _MIGRATION_36,
    _MIGRATION_37,
    _MIGRATION_38,
    _MIGRATION_39,
    _MIGRATION_40,
    _MIGRATION_41,
    _MIGRATION_42,
    _MIGRATION_43,
    _MIGRATION_44,
    _MIGRATION_45,
    _MIGRATION_46,
    _MIGRATION_47,
    _MIGRATION_48,
    _MIGRATION_49,
    _migration_statements,
)
from video_lab.database_training import (
    _CHECKPOINT_EVIDENCE_KEYS,
    _CHECKPOINT_INVENTORY_KEYS,
    _CHECKPOINT_MANIFEST_KEYS,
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
    _training_resume_evidence_matches_operation_request,
    _v43_training_operation_results,
    _validate_v31_training_recipe_materials,
    _validate_v32_training_recipe_materials,
    _validate_v33_training_recipe_materials,
    _validate_v34_training_runs,
    _validate_v35_legacy_run_mapping,
    _validate_v36_checkpoint_publication,
    _validate_v40_checkpoint_artifact_bindings,
)


class Database:
    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = path
        self.read_only = read_only

    def connect(self) -> sqlite3.Connection:
        return open_connection(self.path, read_only=self.read_only)

    def migrate(self) -> None:
        if self.read_only:
            raise RuntimeError("read-only database cannot be migrated")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            apply_migrations(connection, _MIGRATIONS)
