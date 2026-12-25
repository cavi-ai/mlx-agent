from __future__ import annotations

# ruff: noqa: E501
import json
import sqlite3
from typing import Literal

from video_lab.domain import canonical_json
from video_lab.training_models import (
    FrozenTrainingDataset,
    ImportedTrainingSample,
    TrainingCurationConfirmation,
    TrainingDatasetDraft,
    TrainingSample,
    imported_training_sample_id,
    training_confirmation_id,
    training_dataset_id,
)


def _training_dataset_identity_is_valid(
    connection: sqlite3.Connection, storage_id: object, digest: object, manifest_json: object
) -> int:
    try:
        frozen = FrozenTrainingDataset.model_validate_json(str(manifest_json))
        row = connection.execute(
            "SELECT character_id,character_pack_digest,canonical_outfit_id,reserved_token,"
            "source_tier_weights_json FROM training_datasets WHERE storage_id=?",
            (storage_id,),
        ).fetchone()
        sample_rows = connection.execute(
            "SELECT sample.*,annotation.annotation_json FROM training_samples sample "
            "JOIN training_sample_annotations annotation USING(dataset_storage_id,sample_id) "
            "WHERE sample.dataset_storage_id=? ORDER BY sample.ordinal",
            (storage_id,),
        ).fetchall()
        samples = tuple(
            TrainingSample.model_validate(
                {
                    "sample_id": item["sample_id"],
                    "source_tier": item["source_tier"],
                    "sample_digest": item["sample_digest"],
                    "source_lineage": item["source_lineage"],
                    "caption": item["caption"],
                    "split": item["split"],
                    "media": json.loads(str(item["media_json"])),
                    "annotation": json.loads(str(item["annotation_json"])),
                    "accepted": bool(item["accepted"]),
                }
            )
            for item in sample_rows
        )
        if row is None:
            return 0
        draft = TrainingDatasetDraft(
            character_id=str(row["character_id"]),
            character_pack_digest=str(row["character_pack_digest"]),
            canonical_outfit_id=str(row["canonical_outfit_id"]),
            reserved_token=str(row["reserved_token"]),
            source_tier_weights=json.loads(str(row["source_tier_weights_json"])),
            samples=samples,
            imported_sample_ids=frozen.imported_sample_ids,
            curation_confirmation_ids=frozen.curation_confirmation_ids,
        )
        expected = training_dataset_id(draft)
        return int(
            str(digest) == expected
            and frozen.dataset_digest == expected
            and TrainingDatasetDraft.model_validate(
                frozen.model_dump(mode="python", exclude={"coverage", "dataset_digest"})
            )
            == draft
        )
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return 0


def _training_import_identity_is_valid(identity: object, payload: object) -> int:
    try:
        model = ImportedTrainingSample.model_validate_json(str(payload))
        return int(str(identity) == model.import_id == imported_training_sample_id(model))
    except (TypeError, ValueError):
        return 0


def _training_confirmation_identity_is_valid(identity: object, payload: object) -> int:
    try:
        model = TrainingCurationConfirmation.model_validate_json(str(payload))
        return int(str(identity) == model.confirmation_id == training_confirmation_id(model))
    except (TypeError, ValueError):
        return 0


def _training_ledger_snapshot_is_complete(
    connection: sqlite3.Connection,
    manifest_json: object,
    lineage_id: object,
    reviewer_id: object,
    character_id: object,
) -> int:
    try:
        payload = json.loads(str(manifest_json))
        draft = TrainingDatasetDraft.model_validate(
            {
                key: value
                for key, value in payload.items()
                if key not in {"coverage", "dataset_digest"}
            }
        )
        imports = tuple(
            str(row[0])
            for row in connection.execute(
                "SELECT id FROM training_imported_samples WHERE lineage_id=? "
                "AND reviewer_id=? AND character_id=? ORDER BY id",
                (lineage_id, reviewer_id, character_id),
            )
        )
        confirmations = tuple(
            str(row[0])
            for row in connection.execute(
                "SELECT confirmation.id FROM training_curation_confirmations confirmation "
                "JOIN training_imported_samples imported ON imported.id=confirmation.import_id "
                "WHERE imported.lineage_id=? AND confirmation.reviewer_id=? "
                "AND imported.character_id=? ORDER BY confirmation.id",
                (lineage_id, reviewer_id, character_id),
            )
        )
        if draft.imported_sample_ids != imports or draft.curation_confirmation_ids != confirmations:
            return 0
        samples = [canonical_json(sample.model_dump(mode="json")) for sample in draft.samples]
        for confirmation_id in confirmations:
            row = connection.execute(
                "SELECT confirmation.payload_json confirmation_json,imported.payload_json import_json "
                "FROM training_curation_confirmations confirmation "
                "JOIN training_imported_samples imported ON imported.id=confirmation.import_id "
                "WHERE confirmation.id=?",
                (confirmation_id,),
            ).fetchone()
            if row is None:
                return 0
            confirmation = TrainingCurationConfirmation.model_validate_json(
                str(row["confirmation_json"])
            )
            imported = ImportedTrainingSample.model_validate_json(str(row["import_json"]))
            if confirmation.decision.value == "reject":
                if any(
                    sample.sample_digest == imported.artifact_digest for sample in draft.samples
                ):
                    return 0
            elif (
                canonical_json(confirmation.accepted_sample(imported).model_dump(mode="json"))
                not in samples
            ):
                return 0
        return 1
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return 0


def _training_ledger_transition_is_valid(
    connection: sqlite3.Connection,
    old_storage_id: object,
    new_storage_id: object,
    new_state: object,
) -> int:
    try:
        rows = connection.execute(
            "SELECT storage_id,manifest_json FROM training_datasets WHERE storage_id IN (?,?)",
            (old_storage_id, new_storage_id),
        ).fetchall()
        manifests = {str(row["storage_id"]): str(row["manifest_json"]) for row in rows}
        old_payload = json.loads(manifests[str(old_storage_id)])
        old = TrainingDatasetDraft.model_validate(
            {
                key: value
                for key, value in old_payload.items()
                if key not in {"coverage", "dataset_digest"}
            }
        )
        new_payload = json.loads(manifests[str(new_storage_id)])
        new = TrainingDatasetDraft.model_validate(
            {
                key: value
                for key, value in new_payload.items()
                if key not in {"coverage", "dataset_digest"}
            }
        )
        old_samples = sorted(canonical_json(item.model_dump(mode="json")) for item in old.samples)
        new_samples = sorted(canonical_json(item.model_dump(mode="json")) for item in new.samples)
        old_imports, new_imports = set(old.imported_sample_ids), set(new.imported_sample_ids)
        old_confirmations = set(old.curation_confirmation_ids)
        new_confirmations = set(new.curation_confirmation_ids)
        if not old_imports and not new_imports and not old_confirmations and not new_confirmations:
            return 1
        if str(new_state) == "sealed":
            return int(
                str(old_storage_id) == str(new_storage_id)
                and old_imports == new_imports
                and old_confirmations == new_confirmations
                and old_samples == new_samples
            )
        added_imports = new_imports - old_imports
        added_confirmations = new_confirmations - old_confirmations
        if added_imports and not added_confirmations:
            return int(
                old_imports < new_imports
                and old_confirmations == new_confirmations
                and old_samples == new_samples
            )
        if len(added_confirmations) != 1 or old_imports != new_imports:
            return 0
        confirmation_row = connection.execute(
            "SELECT payload_json FROM training_curation_confirmations WHERE id=?",
            (next(iter(added_confirmations)),),
        ).fetchone()
        if confirmation_row is None:
            return 0
        confirmation = TrainingCurationConfirmation.model_validate_json(
            str(confirmation_row["payload_json"])
        )
        imported_row = connection.execute(
            "SELECT payload_json FROM training_imported_samples WHERE id=?",
            (confirmation.import_id,),
        ).fetchone()
        if imported_row is None:
            return 0
        if confirmation.decision.value == "reject":
            return int(old_samples == new_samples)
        imported = ImportedTrainingSample.model_validate_json(str(imported_row["payload_json"]))
        expected = sorted(
            old_samples
            + [canonical_json(confirmation.accepted_sample(imported).model_dump(mode="json"))]
        )
        return int(new_samples == expected)
    except (KeyError, sqlite3.DatabaseError, TypeError, ValueError):
        return 0


def _training_draft_identity_is_valid(
    connection: sqlite3.Connection, storage_id: object, identity: object, manifest_json: object
) -> int:
    try:
        draft = TrainingDatasetDraft.model_validate_json(str(manifest_json))
        rows = connection.execute(
            "SELECT sample.*,annotation.annotation_json FROM training_samples sample "
            "JOIN training_sample_annotations annotation USING(dataset_storage_id,sample_id) "
            "WHERE sample.dataset_storage_id=? ORDER BY sample.ordinal",
            (storage_id,),
        ).fetchall()
        persisted = tuple(
            TrainingSample.model_validate(
                {
                    "sample_id": row["sample_id"],
                    "source_tier": row["source_tier"],
                    "sample_digest": row["sample_digest"],
                    "source_lineage": row["source_lineage"],
                    "caption": row["caption"],
                    "split": row["split"],
                    "media": json.loads(str(row["media_json"])),
                    "annotation": json.loads(str(row["annotation_json"])),
                    "accepted": bool(row["accepted"]),
                }
            )
            for row in rows
        )
        return int(draft.samples == persisted and training_dataset_id(draft) == str(identity))
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return 0


def _training_draft_manifest_is_valid(
    identity: object,
    character_id: object,
    character_pack_digest: object,
    canonical_outfit_id: object,
    reserved_token: object,
    source_tier_weights_json: object,
    manifest_json: object,
) -> int:
    """Validate every duplicated dataset column against one canonical draft manifest."""
    try:
        draft = TrainingDatasetDraft.model_validate_json(str(manifest_json))
        weights = json.loads(str(source_tier_weights_json))
        expected_weights = {
            tier.value: weight for tier, weight in draft.source_tier_weights.items()
        }
        return int(
            str(identity) == training_dataset_id(draft)
            and str(character_id) == draft.character_id
            and str(character_pack_digest) == draft.character_pack_digest
            and str(canonical_outfit_id) == draft.canonical_outfit_id
            and str(reserved_token) == draft.reserved_token
            and weights == expected_weights
        )
    except (TypeError, ValueError):
        return 0


def _validate_training_snapshot_lineage_history(
    connection: sqlite3.Connection,
    table: Literal["training_dataset_head_events", "training_dataset_snapshots"],
) -> None:
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name=? AND type IN ('table','view')", (table,)
    ).fetchone()
    if exists is None:
        return
    conflict = connection.execute(
        f"SELECT dataset_storage_id FROM {table} GROUP BY dataset_storage_id "
        "HAVING count(DISTINCT lineage_id)>1 ORDER BY dataset_storage_id LIMIT 1"
    ).fetchone()
    if conflict is not None:
        raise sqlite3.IntegrityError("training snapshot appears in multiple dataset lineages")


def _validate_v27_training_snapshot_bindings(connection: sqlite3.Connection) -> None:
    contradiction = connection.execute(
        "SELECT history.dataset_storage_id FROM training_dataset_snapshots history "
        "LEFT JOIN training_dataset_snapshot_lineages binding "
        "ON binding.dataset_storage_id=history.dataset_storage_id "
        "GROUP BY history.dataset_storage_id HAVING binding.dataset_storage_id IS NULL "
        "OR count(DISTINCT history.lineage_id)!=1 "
        "OR min(history.lineage_id)!=min(binding.lineage_id) LIMIT 1"
    ).fetchone()
    orphan = connection.execute(
        "SELECT binding.dataset_storage_id FROM training_dataset_snapshot_lineages binding "
        "LEFT JOIN training_dataset_snapshots history "
        "ON history.dataset_storage_id=binding.dataset_storage_id "
        "WHERE history.dataset_storage_id IS NULL LIMIT 1"
    ).fetchone()
    if contradiction is not None or orphan is not None:
        raise sqlite3.IntegrityError("training snapshot lineage history is inconsistent")


def _validate_v29_training_curation_ledgers(connection: sqlite3.Connection) -> None:
    conflict = connection.execute(
        "SELECT import_id FROM training_curation_confirmations GROUP BY import_id "
        "HAVING count(*)>1 OR min(version)!=1 OR max(version)!=1 LIMIT 1"
    ).fetchone()
    if conflict is not None:
        raise sqlite3.IntegrityError("v29 training confirmation ledger is incompatible")
    heads = connection.execute(
        "SELECT lineage.id,lineage.reviewer_id,lineage.character_id,dataset.manifest_json "
        "FROM training_dataset_lineages lineage JOIN training_datasets dataset "
        "ON dataset.storage_id=lineage.current_dataset_storage_id"
    ).fetchall()
    for head in heads:
        if (
            _training_ledger_snapshot_is_complete(
                connection,
                head["manifest_json"],
                head["id"],
                head["reviewer_id"],
                head["character_id"],
            )
            != 1
        ):
            raise sqlite3.IntegrityError("v29 training dataset ledger is incompatible")
