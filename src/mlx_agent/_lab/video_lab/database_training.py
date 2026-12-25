from __future__ import annotations

# ruff: noqa: E501
import hashlib
import json
import sqlite3
from typing import Any, cast

from video_lab.domain import canonical_json
from video_lab.training_dataset import validate_training_recipe_dataset
from video_lab.training_models import (
    CalibrationOperationRequest,
    CancelOperationReceipt,
    CancelOperationRequest,
    EvidenceOperationReceipt,
    FrozenTrainingDataset,
    ProbeOperationRequest,
    ResumeOperationReceipt,
    ResumeOperationRequest,
    StartOperationReceipt,
    StartOperationRequest,
    TrainingCheckpointEvidence,
    TrainingRecipe,
    checkpoint_steps,
    training_recipe_id,
)

from video_lab.database_common import (
    _canonical_json_digest,
    _sha256_digest_is_valid,
)
from video_lab.database_schema import (
    _MIGRATION_44,
    _migration_statements,
)
from video_lab.database_experiments import _character_benchmark_provenance_is_valid


_CHECKPOINT_MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "reviewer_id",
    "recipe_id",
    "dataset_digest",
    "character_id",
    "step",
    "fraction",
    "parent_checkpoint_id",
    "artifact_digest",
    "safetensors_size_bytes",
    "backend_digest",
    "runtime_digest",
    "material_digest",
    "source_digest",
    "optimizer_state_digest",
    "trainer_state_digest",
    "telemetry_digest",
    "telemetry_sequence_start",
    "telemetry_sequence_end",
    "trainable_targets_digest",
    "frozen_parameters_digest",
    "finite_gradient_proof_digest",
    "cancellation_boundary",
    "inventory",
}


_CHECKPOINT_EVIDENCE_KEYS = {
    "schema_version",
    "run_id",
    "recipe_digest",
    "dataset_digest",
    "backend_digest",
    "runtime_digest",
    "material_digest",
    "source_digest",
    "step",
    "fraction",
    "parent_checkpoint_digest",
    "safetensors_digest",
    "safetensors_size_bytes",
    "optimizer_state_digest",
    "trainer_state_digest",
    "telemetry_digest",
    "telemetry_sequence_start",
    "telemetry_sequence_end",
    "trainable_targets_digest",
    "frozen_parameters_digest",
    "finite_gradient_proof_digest",
    "cancellation_boundary",
    "inventory",
}


_CHECKPOINT_INVENTORY_KEYS = {"relative_path", "digest", "size_bytes", "role"}


def _training_checkpoint_json_is_exact(manifest_json: object, evidence_json: object) -> int:
    try:
        manifest = json.loads(str(manifest_json))
        evidence = json.loads(str(evidence_json))
        if not isinstance(manifest, dict) or not isinstance(evidence, dict):
            return 0
        if set(manifest) != _CHECKPOINT_MANIFEST_KEYS or set(evidence) != _CHECKPOINT_EVIDENCE_KEYS:
            return 0
        if manifest["schema_version"] != "character-training-checkpoint.v1":
            return 0
        manifest_inventory = manifest["inventory"]
        evidence_inventory = evidence["inventory"]
        if manifest_inventory != evidence_inventory or not isinstance(evidence_inventory, list):
            return 0
        if len(evidence_inventory) != 7:
            return 0
        if any(
            not isinstance(item, dict) or set(item) != _CHECKPOINT_INVENTORY_KEYS
            for item in evidence_inventory
        ):
            return 0
        TrainingCheckpointEvidence.model_validate(evidence)
        digest_values = [
            value
            for document in (manifest, evidence)
            for key, value in document.items()
            if key.endswith("digest") and value is not None
        ] + [item["digest"] for item in evidence_inventory]
        return int(all(_sha256_digest_is_valid(value) for value in digest_values))
    except (TypeError, ValueError, json.JSONDecodeError):
        return 0


def _training_recipe_identity_is_valid(
    connection: sqlite3.Connection,
    dataset_storage_id: object,
    recipe_id: object,
    recipe_json: object,
) -> int:
    try:
        recipe = TrainingRecipe.model_validate_json(str(recipe_json))
        row = connection.execute(
            "SELECT state,dataset_digest,manifest_json FROM training_datasets WHERE storage_id=?",
            (dataset_storage_id,),
        ).fetchone()
        if row is None or str(row["state"]) != "sealed":
            return 0
        dataset = FrozenTrainingDataset.model_validate_json(str(row["manifest_json"]))
        validate_training_recipe_dataset(recipe, dataset)
        return int(
            str(recipe_id) == training_recipe_id(recipe)
            and recipe.dataset_digest == str(row["dataset_digest"])
        )
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return 0


def _training_operation_json_is_exact(kind: object, phase: object, value: object) -> int:
    request_models = {
        "probe": ProbeOperationRequest,
        "calibration": CalibrationOperationRequest,
        "start": StartOperationRequest,
        "resume": ResumeOperationRequest,
        "cancel": CancelOperationRequest,
    }
    receipt_models = {
        "probe": EvidenceOperationReceipt,
        "calibration": EvidenceOperationReceipt,
        "start": StartOperationReceipt,
        "resume": ResumeOperationReceipt,
        "cancel": CancelOperationReceipt,
    }
    try:
        models = (
            request_models if phase == "request" else receipt_models if phase == "receipt" else {}
        )
        model = cast(Any, models[str(kind)])
        parsed = model.model_validate_json(str(value))
        return int(canonical_json(parsed.model_dump(mode="json")) == value)
    except (KeyError, TypeError, ValueError):
        return 0


def _training_operation_lifecycle_is_valid(kind: object, state: object) -> int:
    if str(kind) == "resume":
        return int(str(state) in {"training", "cancelled"})
    return int(
        str(state)
        == {
            "probe": "draft",
            "calibration": "probed",
            "start": "preregistered",
            "cancel": "training",
        }.get(str(kind))
    )


def _training_operation_completion_target_is_valid(kind: object, state: object) -> int:
    return int(
        str(state)
        == {
            "probe": "probed",
            "calibration": "calibrated",
            "start": "evaluating",
            "resume": "evaluating",
            "cancel": "cancelled",
        }.get(str(kind))
    )


def _training_operation_receipt_links_are_exact(
    connection: sqlite3.Connection, operation_id: object, receipt_json: object
) -> int:
    try:
        operation = connection.execute(
            "SELECT operation_kind FROM training_orchestration_operations WHERE id=?",
            (str(operation_id),),
        ).fetchone()
        if operation is None:
            return 0
        kind = str(operation[0])
        payload = json.loads(str(receipt_json))
        if kind in {"start", "resume"}:
            expected: set[tuple[str, str, str]] = set()
            for field, link_kind in (
                ("events", "event"),
                ("telemetry", "telemetry"),
                ("checkpoints", "checkpoint"),
                ("artifacts", "artifact"),
                ("inventory", "inventory"),
            ):
                expected.update(
                    (link_kind, entry["evidence_id"], entry["digest"]) for entry in payload[field]
                )
            if kind == "resume":
                expected.add(
                    ("resume", payload["resume"]["evidence_id"], payload["resume"]["digest"])
                )
            if payload["evaluation"] is not None:
                expected.add(
                    (
                        "evaluation",
                        payload["evaluation"]["evidence_id"],
                        payload["evaluation"]["digest"],
                    )
                )
        elif kind == "cancel":
            expected = {
                (
                    "cancel",
                    payload["cancellation"]["evidence_id"],
                    payload["cancellation"]["digest"],
                ),
                (
                    "event",
                    payload["terminal_event"]["evidence_id"],
                    payload["terminal_event"]["digest"],
                ),
                (
                    "checkpoint",
                    payload["boundary_checkpoint"]["evidence_id"],
                    payload["boundary_checkpoint"]["digest"],
                ),
            }
        else:
            expected = {(kind, payload["evidence_id"], payload["evidence_digest"])}
        actual = {
            (str(row[0]), str(row[1]), str(row[2]))
            for row in connection.execute(
                "SELECT evidence_kind,evidence_id,evidence_digest "
                "FROM training_operation_evidence_links WHERE operation_id=?",
                (str(operation_id),),
            )
        }
        return int(actual == expected)
    except (KeyError, TypeError, ValueError, sqlite3.DatabaseError):
        return 0


def _training_operation_request_identity_is_valid(
    connection: sqlite3.Connection, kind: object, run_id: object, payload_json: object
) -> int:
    try:
        payload = json.loads(str(payload_json))
        row = connection.execute(
            "SELECT recipe.id recipe_digest,recipe.dataset_digest,recipe.recipe_json,"
            "material.runtime_digest,material.stage_3_campaign_id,material.stage_3_result_id,"
            "material.base_model_artifact_id,material.lightning_adapter_artifact_ids_json,"
            "material.source_snapshot_artifact_id,source.sha256 source_sha256 "
            "FROM training_runs run JOIN training_recipes recipe "
            "ON recipe.storage_id=run.recipe_storage_id JOIN training_recipe_materials material "
            "ON material.recipe_storage_id=recipe.storage_id JOIN artifacts source "
            "ON source.id=material.source_snapshot_artifact_id WHERE run.id=?",
            (str(run_id),),
        ).fetchone()
        if row is None:
            return 0
        material_payload = {
            "stage_3_campaign_id": row["stage_3_campaign_id"],
            "stage_3_result_id": row["stage_3_result_id"],
            "base_model_artifact_id": row["base_model_artifact_id"],
            "lightning_adapter_artifact_ids": json.loads(
                row["lightning_adapter_artifact_ids_json"]
            ),
            "source_snapshot_artifact_id": row["source_snapshot_artifact_id"],
            "runtime_digest": row["runtime_digest"],
        }
        common = (
            payload["recipe_digest"] == row["recipe_digest"]
            and payload["dataset_digest"] == row["dataset_digest"]
            and payload["backend_digest"]
            == _canonical_json_digest(json.dumps(json.loads(row["recipe_json"])["backend_config"]))
            and payload["runtime_digest"] == row["runtime_digest"]
            and payload["source_digest"] == "sha256:" + row["source_sha256"]
            and payload["material_digest"] == _canonical_json_digest(json.dumps(material_payload))
        )
        if not common:
            return 0
        if kind == "calibration":
            recipe_payload = json.loads(row["recipe_json"])
            legacy_keys = {
                "request_id",
                "run_id",
                "recipe_digest",
                "dataset_digest",
                "backend_digest",
                "runtime_digest",
                "material_digest",
                "source_digest",
                "probe_operation_id",
                "capability_digest",
                "steps",
                "trainable_targets",
                "seed",
            }
            current_keys = legacy_keys | {"lora"}
            if set(payload) not in (legacy_keys, current_keys):
                return 0
            expected_lora = {
                "rank": recipe_payload["lora_rank"],
                "alpha": recipe_payload["lora_alpha"],
                "dropout": recipe_payload["lora_dropout"],
            }
            lora_is_valid = "lora" not in payload or payload["lora"] == expected_lora
            return int(
                payload["steps"] == recipe_payload["calibration_steps"]
                and payload["trainable_targets"] == recipe_payload["trainable_targets"]
                and lora_is_valid
                and payload["seed"] == recipe_payload["seed"]
                and connection.execute(
                    "SELECT 1 FROM training_orchestration_operations operation "
                    "JOIN training_probe_evidence evidence "
                    "ON evidence.id=json_extract(operation.receipt_payload_json,'$.evidence_id') "
                    "WHERE operation.id=? AND operation.run_id=? "
                    "AND operation.operation_kind='probe' AND operation.status='completed' "
                    "AND evidence.capability_digest=? AND evidence.succeeded=1",
                    (payload["probe_operation_id"], str(run_id), payload["capability_digest"]),
                ).fetchone()
                is not None
            )
        if kind == "start":
            preregistered = connection.execute(
                "SELECT 1 FROM training_run_idempotency WHERE run_id=? "
                "AND idempotency_key=? AND request_digest=?",
                (
                    str(run_id),
                    payload["preregistration_id"],
                    payload["preregistration_request_digest"],
                ),
            ).fetchone()
            recipe_payload = json.loads(row["recipe_json"])
            fractions = recipe_payload["checkpoint_plan"]["fractions"]
            steps = [
                _training_checkpoint_step(recipe_payload["total_steps"], fraction)
                for fraction in fractions
            ]
            exact_materials = {
                "base_model": row["base_model_artifact_id"],
                "source_snapshot": row["source_snapshot_artifact_id"],
                **{
                    f"lightning:{name}": artifact_id
                    for name, artifact_id in sorted(
                        json.loads(row["lightning_adapter_artifact_ids_json"]).items()
                    )
                },
            }
            return int(
                preregistered is not None
                and payload["checkpoint_fractions"] == fractions
                and payload["checkpoint_steps"] == steps
                and payload["material_artifact_ids"] == exact_materials
            )
        if kind == "resume":
            checkpoint = connection.execute(
                "SELECT evidence_digest FROM training_checkpoints WHERE id=? AND run_id=? "
                "AND publication_state='finalized'",
                (payload["parent_checkpoint_id"], str(run_id)),
            ).fetchone()
            if checkpoint is None or checkpoint[0] != payload["parent_checkpoint_digest"]:
                return 0
            persisted = {
                (
                    str(item["role"]),
                    str(item["artifact_id"]),
                    str(item["artifact_digest"]),
                    int(item["size_bytes"]),
                )
                for item in connection.execute(
                    "SELECT role,artifact_id,artifact_digest,size_bytes "
                    "FROM training_checkpoint_inventory_artifacts WHERE checkpoint_id=?",
                    (payload["parent_checkpoint_id"],),
                )
            }
            requested = {
                (
                    item["role"],
                    item["artifact_id"],
                    item["digest"],
                    int(item["size_bytes"]),
                )
                for item in payload["parent_inventory"]
            }
            return int(persisted == requested and len(persisted) == 7)
        if kind == "cancel":
            request = connection.execute(
                "SELECT requested_step,request_digest FROM training_cancellation_requests "
                "WHERE id=? AND run_id=? AND reviewer_id=(SELECT reviewer_id FROM training_runs WHERE id=?)",
                (payload["cancellation_request_id"], str(run_id), str(run_id)),
            ).fetchone()
            return int(
                request is not None
                and int(request[0]) == payload["requested_step"]
                and str(request[1]) == payload["request_digest"]
            )
        return 1
    except (KeyError, TypeError, ValueError, sqlite3.DatabaseError):
        return 0


def _training_operation_completion_is_derived(
    connection: sqlite3.Connection, operation_id: object
) -> int:
    try:
        operation = connection.execute(
            "SELECT operation_kind,run_id,updated_at FROM training_orchestration_operations "
            "WHERE id=? AND status='running'",
            (str(operation_id),),
        ).fetchone()
        if operation is None:
            return 0
        kind, run_id, started_at = map(str, operation)
        state = connection.execute(
            "SELECT lifecycle_state FROM training_runs WHERE id=?", (run_id,)
        ).fetchone()[0]
        if _training_operation_completion_target_is_valid(kind, state) != 1:
            return 0
        links: dict[str, set[str]] = {}
        for row in connection.execute(
            "SELECT evidence_kind,evidence_id FROM training_operation_evidence_links "
            "WHERE operation_id=?",
            (str(operation_id),),
        ):
            links.setdefault(str(row[0]), set()).add(str(row[1]))
        if kind in {"probe", "calibration"}:
            return int(len(links.get(kind, set())) == 1 and sum(map(len, links.values())) == 1)
        events = {
            str(row[0])
            for row in connection.execute(
                "SELECT sequence FROM training_run_events WHERE run_id=? "
                "AND julianday(created_at)>=julianday(?)",
                (run_id, started_at),
            )
        }
        if links.get("event", set()) != events or not events:
            return 0
        if kind == "cancel":
            if set(links) != {"cancel", "event", "checkpoint"} or any(
                len(links[item]) != 1 for item in ("cancel", "event", "checkpoint")
            ):
                return 0
            cancellation_id = next(iter(links["cancel"]))
            event_id = next(iter(links["event"]))
            checkpoint_id = next(iter(links["checkpoint"]))
            exact = connection.execute(
                "SELECT 1 FROM training_cancellation_evidence cancellation "
                "JOIN training_checkpoints checkpoint ON checkpoint.id=? "
                "JOIN training_run_events event ON event.run_id=cancellation.run_id "
                "AND CAST(event.sequence AS TEXT)=? "
                "WHERE cancellation.id=? AND cancellation.run_id=? "
                "AND checkpoint.run_id=cancellation.run_id "
                "AND checkpoint.step=cancellation.boundary_step "
                "AND checkpoint.artifact_digest=cancellation.checkpoint_digest "
                "AND event.previous_state='training' AND event.new_state='cancelled' "
                "AND json_extract(event.payload_json,'$.cancellation_id')=cancellation.id "
                "AND json_extract(event.payload_json,'$.cancellation_request_id')="
                "cancellation.cancellation_request_id "
                "AND json_extract(event.payload_json,'$.request_digest')=cancellation.request_digest "
                "AND json_extract(event.payload_json,'$.checkpoint_digest')=checkpoint.artifact_digest "
                "AND json_extract(event.payload_json,'$.boundary_step')=checkpoint.step",
                (checkpoint_id, event_id, cancellation_id, run_id),
            ).fetchone()
            return int(exact is not None)
        telemetry = {
            str(row[0])
            for row in connection.execute(
                "SELECT sequence FROM training_telemetry WHERE run_id=? "
                "AND julianday(created_at)>=julianday(?)",
                (run_id, started_at),
            )
        }
        checkpoints = {
            str(row[0])
            for row in connection.execute(
                "SELECT id FROM training_checkpoints WHERE run_id=? "
                "AND julianday(created_at)>=julianday(?) AND publication_state='finalized'",
                (run_id, started_at),
            )
        }
        inventory = {
            f"{row[0]}:{row[1]}"
            for row in connection.execute(
                "SELECT binding.checkpoint_id,binding.role "
                "FROM training_checkpoint_inventory_artifacts binding "
                "JOIN training_checkpoints checkpoint ON checkpoint.id=binding.checkpoint_id "
                "WHERE checkpoint.run_id=? AND julianday(checkpoint.created_at)>=julianday(?)",
                (run_id, started_at),
            )
        }
        artifacts = {
            str(row[0])
            for row in connection.execute(
                "SELECT binding.artifact_id FROM training_checkpoint_inventory_artifacts binding "
                "JOIN training_checkpoints checkpoint ON checkpoint.id=binding.checkpoint_id "
                "WHERE checkpoint.run_id=? AND julianday(checkpoint.created_at)>=julianday(?)",
                (run_id, started_at),
            )
        }
        required_kinds = {"event", "telemetry", "checkpoint", "inventory", "artifact"}
        if kind == "resume":
            required_kinds.add("resume")
        if "evaluation" in links:
            required_kinds.add("evaluation")
        return int(
            bool(telemetry and checkpoints and inventory and artifacts)
            and set(links) == required_kinds
            and (kind != "resume" or len(links["resume"]) == 1)
            and links.get("telemetry", set()) == telemetry
            and links.get("checkpoint", set()) == checkpoints
            and links.get("inventory", set()) == inventory
            and links.get("artifact", set()) == artifacts
        )
    except (KeyError, TypeError, sqlite3.DatabaseError):
        return 0


def _training_operation_evidence_digest(
    connection: sqlite3.Connection, operation_id: object, kind: object, evidence_id: object
) -> str | None:
    try:
        operation = connection.execute(
            "SELECT run_id FROM training_orchestration_operations WHERE id=?",
            (str(operation_id),),
        ).fetchone()
        if operation is None:
            return None
        run_id = str(operation[0])
        table_specs = {
            "probe": ("training_probe_evidence", "id"),
            "calibration": ("training_calibration_evidence", "id"),
            "resume": ("training_resume_evidence", "id"),
            "cancel": ("training_cancellation_evidence", "id"),
            "evaluation": ("training_evaluation_evidence", "id"),
        }
        if str(kind) in table_specs:
            table, key = table_specs[str(kind)]
            row = connection.execute(
                f"SELECT * FROM {table} WHERE {key}=? AND run_id=?",  # noqa: S608
                (str(evidence_id), run_id),
            ).fetchone()
            if row is None:
                return None
            payload = {name: row[name] for name in row.keys() if name != "created_at"}
            return "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()
        if str(kind) in {"event", "telemetry"}:
            table = "training_run_events" if str(kind) == "event" else "training_telemetry"
            row = connection.execute(
                f"SELECT * FROM {table} WHERE run_id=? AND sequence=?",  # noqa: S608
                (run_id, int(str(evidence_id))),
            ).fetchone()
            if row is None:
                return None
            payload = {
                name: (json.loads(str(row[name])) if name == "payload_json" else row[name])
                for name in row.keys()
                if name != "created_at"
            }
            return "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()
        if str(kind) == "checkpoint":
            row = connection.execute(
                "SELECT evidence_digest FROM training_checkpoints WHERE id=? AND run_id=?",
                (str(evidence_id), run_id),
            ).fetchone()
            return None if row is None else str(row[0])
        if str(kind) == "artifact":
            row = connection.execute(
                "SELECT sha256 FROM artifacts WHERE id=?", (str(evidence_id),)
            ).fetchone()
            return None if row is None else "sha256:" + str(row[0])
        if str(kind) == "inventory":
            checkpoint_id, role = str(evidence_id).rsplit(":", 1)
            row = connection.execute(
                "SELECT * FROM training_checkpoint_inventory_artifacts "
                "WHERE checkpoint_id=? AND role=?",
                (checkpoint_id, role),
            ).fetchone()
            if row is None:
                return None
            payload = {name: row[name] for name in row.keys()}
            return "sha256:" + hashlib.sha256(canonical_json(payload).encode()).hexdigest()
        return None
    except (TypeError, ValueError, sqlite3.DatabaseError):
        return None


def _v43_training_operation_results(
    connection: sqlite3.Connection,
) -> dict[str, dict[str, object]]:
    """Derive public results or reject before any v44 schema mutation."""
    derived: dict[str, dict[str, object]] = {}
    for row in connection.execute(
        "SELECT id,operation_kind,run_id,request_payload_json,receipt_payload_json "
        "FROM training_orchestration_operations WHERE status='completed'"
    ):
        kind = str(row["operation_kind"])
        if kind in {"probe", "calibration"}:
            raise sqlite3.IntegrityError(
                "training operation typed result is not derivable from v43 receipt"
            )
        receipt = json.loads(str(row["receipt_payload_json"]))
        if kind == "cancel":
            derived[str(row["id"])] = receipt
            continue
        if kind not in {"start", "resume"}:
            raise sqlite3.IntegrityError(
                "training operation typed result is not derivable from v43 receipt"
            )
        request = json.loads(str(row["request_payload_json"]))
        checkpoints = receipt.get("checkpoints")
        if not isinstance(checkpoints, list) or not checkpoints:
            raise sqlite3.IntegrityError(
                "training operation typed result is not derivable from v43 receipt"
            )
        checkpoint_ids = [item.get("evidence_id") for item in checkpoints]
        if any(not isinstance(item, str) for item in checkpoint_ids):
            raise sqlite3.IntegrityError(
                "training operation typed result is not derivable from v43 receipt"
            )
        final = connection.execute(
            "SELECT json_extract(evidence_json,'$.telemetry_digest') "
            "FROM training_checkpoints WHERE id=? AND run_id=? AND publication_state='finalized'",
            (checkpoint_ids[-1], str(row["run_id"])),
        ).fetchone()
        if final is None or not isinstance(final[0], str):
            raise sqlite3.IntegrityError(
                "training operation typed result is not derivable from v43 receipt"
            )
        derived[str(row["id"])] = {
            "schema_version": "character-training-publication-receipt.v1",
            "request_id": request["request_id"],
            "run_id": str(row["run_id"]),
            "lifecycle_state": receipt["lifecycle_state"],
            "checkpoint_ids": checkpoint_ids,
            "telemetry_digest": str(final[0]),
        }
    return derived


def _apply_migration_44(connection: sqlite3.Connection) -> None:
    results = _v43_training_operation_results(connection)
    statements = _migration_statements(_MIGRATION_44)
    connection.execute(statements[0])
    connection.execute(statements[1])
    trigger = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type='trigger' "
        "AND name='validate_training_operation_update_v42'"
    ).fetchone()
    if trigger is None or not isinstance(trigger[0], str):
        raise sqlite3.IntegrityError("v43 training operation update trigger is missing")
    connection.execute("DROP TRIGGER validate_training_operation_update_v42")
    try:
        for operation_id, payload in results.items():
            payload_json = canonical_json(payload)
            connection.execute(
                "UPDATE training_orchestration_operations SET result_digest=?,"
                "result_payload_json=? WHERE id=? AND status='completed'",
                (
                    "sha256:" + hashlib.sha256(payload_json.encode()).hexdigest(),
                    payload_json,
                    operation_id,
                ),
            )
    finally:
        connection.execute(str(trigger[0]))
    for statement in statements[3:]:
        connection.execute(statement)


def _training_resume_evidence_matches_operation_request(
    connection: sqlite3.Connection, operation_id: object, evidence_id: object
) -> int:
    """Bind resume evidence to the exact requested parent and seven artifact handles."""
    try:
        operation = connection.execute(
            "SELECT run_id,request_payload_json FROM training_orchestration_operations "
            "WHERE id=? AND operation_kind='resume'",
            (str(operation_id),),
        ).fetchone()
        evidence = connection.execute(
            "SELECT * FROM training_resume_evidence WHERE id=?",
            (str(evidence_id),),
        ).fetchone()
        if operation is None or evidence is None:
            return 0
        request = json.loads(str(operation["request_payload_json"]))
        if not (
            evidence["run_id"] == operation["run_id"] == request["run_id"]
            and evidence["parent_checkpoint_id"] == request["parent_checkpoint_id"]
            and evidence["parent_checkpoint_digest"] == request["parent_checkpoint_digest"]
            and all(
                evidence[field] == request[field]
                for field in (
                    "recipe_digest",
                    "dataset_digest",
                    "backend_digest",
                    "runtime_digest",
                    "material_digest",
                    "source_digest",
                )
            )
        ):
            return 0
        requested = {
            (
                item["role"],
                item["artifact_id"],
                item["digest"],
                int(item["size_bytes"]),
            )
            for item in request["parent_inventory"]
        }
        persisted = {
            (
                str(row["role"]),
                str(row["artifact_id"]),
                str(row["artifact_digest"]),
                int(row["size_bytes"]),
            )
            for row in connection.execute(
                "SELECT role,artifact_id,artifact_digest,size_bytes "
                "FROM training_checkpoint_inventory_artifacts WHERE checkpoint_id=?",
                (evidence["parent_checkpoint_id"],),
            )
        }
        if len(requested) != 7 or persisted != requested:
            return 0
        by_role = {role: digest for role, _, digest, _ in persisted}
        checkpoint = connection.execute(
            "SELECT artifact_digest,evidence_json,evidence_digest FROM training_checkpoints "
            "WHERE id=? AND run_id=? AND publication_state='finalized'",
            (evidence["parent_checkpoint_id"], operation["run_id"]),
        ).fetchone()
        if checkpoint is None:
            return 0
        checkpoint_evidence = json.loads(str(checkpoint["evidence_json"]))
        role_fields = {
            "weights": "safetensors_digest",
            "optimizer": "optimizer_state_digest",
            "trainer_state": "trainer_state_digest",
            "telemetry": "telemetry_digest",
            "trainable_targets": "trainable_targets_digest",
            "frozen_parameters": "frozen_parameters_digest",
            "finite_gradient_proof": "finite_gradient_proof_digest",
        }
        return int(
            checkpoint["evidence_digest"] == request["parent_checkpoint_digest"]
            and checkpoint["artifact_digest"] == by_role["weights"]
            and evidence["parent_artifact_digest"] == by_role["weights"]
            and evidence["optimizer_state_digest"] == by_role["optimizer"]
            and all(
                checkpoint_evidence[field] == by_role[role] for role, field in role_fields.items()
            )
            and all(
                checkpoint_evidence[field] == request[field]
                for field in (
                    "recipe_digest",
                    "dataset_digest",
                    "backend_digest",
                    "runtime_digest",
                    "material_digest",
                    "source_digest",
                )
            )
        )
    except (KeyError, TypeError, ValueError, sqlite3.DatabaseError):
        return 0


def _training_operation_evidence_link_is_valid(
    connection: sqlite3.Connection,
    operation_id: object,
    attempt: object,
    claim_token: object,
    kind: object,
    evidence_id: object,
    digest: object,
) -> int:
    """Validate one link against the exact live attempt and operation-specific vocabulary."""
    try:
        operation = connection.execute(
            "SELECT operation_kind,run_id,updated_at FROM training_orchestration_operations "
            "WHERE id=? AND status='running' AND attempt=? AND claim_token=?",
            (str(operation_id), int(str(attempt)), str(claim_token)),
        ).fetchone()
        if operation is None:
            return 0
        permitted = {
            "probe": {"probe"},
            "calibration": {"calibration"},
            "start": {"event", "telemetry", "checkpoint", "inventory", "artifact", "evaluation"},
            "resume": {
                "resume",
                "event",
                "telemetry",
                "checkpoint",
                "inventory",
                "artifact",
                "evaluation",
            },
            "cancel": {"cancel", "event", "checkpoint", "inventory", "artifact"},
        }
        evidence_kind = str(kind)
        if evidence_kind not in permitted[str(operation[0])]:
            return 0
        canonical_digest = _training_operation_evidence_digest(
            connection, operation_id, evidence_kind, evidence_id
        )
        if canonical_digest != str(digest):
            return 0
        if (
            evidence_kind == "resume"
            and _training_resume_evidence_matches_operation_request(
                connection, operation_id, evidence_id
            )
            != 1
        ):
            return 0
        if (
            evidence_kind == "calibration"
            and connection.execute(
                "SELECT 1 FROM training_calibration_operation_bindings WHERE evidence_id=? "
                "AND operation_id=? AND attempt=? AND claim_token=?",
                (str(evidence_id), str(operation_id), int(str(attempt)), str(claim_token)),
            ).fetchone()
            is None
        ):
            return 0
        if (
            evidence_kind == "cancel"
            and connection.execute(
                "SELECT 1 FROM training_cancellation_operation_claims claim "
                "JOIN training_cancellation_evidence evidence "
                "ON evidence.cancellation_request_id=claim.cancellation_request_id "
                "WHERE claim.operation_id=? AND claim.attempt=? AND claim.claim_token=? "
                "AND evidence.id=? AND evidence.request_digest=claim.request_digest "
                "AND evidence.requested_step=claim.requested_step",
                (str(operation_id), int(str(attempt)), str(claim_token), str(evidence_id)),
            ).fetchone()
            is None
        ):
            return 0
        run_id, started_at = str(operation[1]), str(operation[2])
        if evidence_kind in {"probe", "calibration", "resume", "cancel", "evaluation"}:
            table = {
                "probe": "training_probe_evidence",
                "calibration": "training_calibration_evidence",
                "resume": "training_resume_evidence",
                "cancel": "training_cancellation_evidence",
                "evaluation": "training_evaluation_evidence",
            }[evidence_kind]
            row = connection.execute(
                f"SELECT created_at FROM {table} WHERE id=? AND run_id=?",  # noqa: S608
                (str(evidence_id), run_id),
            ).fetchone()
        elif evidence_kind in {"event", "telemetry"}:
            table = "training_run_events" if evidence_kind == "event" else "training_telemetry"
            row = connection.execute(
                f"SELECT created_at FROM {table} WHERE run_id=? AND sequence=?",  # noqa: S608
                (run_id, int(str(evidence_id))),
            ).fetchone()
        else:
            checkpoint_id = (
                str(evidence_id).rsplit(":", 1)[0]
                if evidence_kind == "inventory"
                else str(evidence_id)
            )
            if evidence_kind == "artifact":
                row = connection.execute(
                    "SELECT checkpoint.created_at FROM training_checkpoint_inventory_artifacts binding "
                    "JOIN training_checkpoints checkpoint ON checkpoint.id=binding.checkpoint_id "
                    "WHERE binding.artifact_id=? AND checkpoint.run_id=? "
                    "ORDER BY julianday(checkpoint.created_at) DESC LIMIT 1",
                    (checkpoint_id, run_id),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT created_at FROM training_checkpoints WHERE id=? AND run_id=?",
                    (checkpoint_id, run_id),
                ).fetchone()
        return int(
            row is not None
            and connection.execute(
                "SELECT julianday(?)>=julianday(?)", (row[0], started_at)
            ).fetchone()[0]
            == 1
        )
    except (KeyError, TypeError, ValueError, sqlite3.DatabaseError):
        return 0


def _training_checkpoint_step(total_steps: object, fraction: object) -> int | None:
    try:
        fractions = (0.25, 0.5, 0.75, 1.0)
        return checkpoint_steps(int(str(total_steps)))[fractions.index(float(str(fraction)))]
    except (TypeError, ValueError):
        return None


def _validate_v31_training_recipe_materials(connection: sqlite3.Connection) -> None:
    """Version 31 has no canonical artifact handles from which exact bindings can be derived."""
    if connection.execute("SELECT 1 FROM training_recipes LIMIT 1").fetchone() is not None:
        raise sqlite3.IntegrityError("v31 training recipes require explicit material migration")


def _validate_v32_training_recipe_materials(connection: sqlite3.Connection) -> None:
    rows = connection.execute(
        "SELECT recipe.recipe_json,recipe.reviewer_id AS recipe_reviewer,"
        "recipe.dataset_storage_id,"
        "material.* FROM training_recipes recipe JOIN training_recipe_materials material "
        "ON material.recipe_storage_id=recipe.storage_id"
    ).fetchall()
    recipe_count = connection.execute("SELECT count(*) FROM training_recipes").fetchone()[0]
    material_count = connection.execute(
        "SELECT count(*) FROM training_recipe_materials"
    ).fetchone()[0]
    if len(rows) != recipe_count or material_count != recipe_count:
        raise sqlite3.IntegrityError("v32 training recipe materials are incomplete")
    for row in rows:
        try:
            recipe = TrainingRecipe.model_validate_json(str(row["recipe_json"]))
            adapters = json.loads(str(row["lightning_adapter_artifact_ids_json"]))
            if not isinstance(adapters, dict) or set(adapters) != set(
                recipe.lightning_adapter_digests
            ):
                raise ValueError
            dataset = connection.execute(
                "SELECT * FROM training_datasets WHERE storage_id=? AND reviewer_id=? "
                "AND state='sealed'",
                (row["dataset_storage_id"], row["reviewer_id"]),
            ).fetchone()
            campaign = connection.execute(
                "SELECT campaign.*,result.content_digest AS result_digest,result.result_json "
                "FROM character_benchmark_campaigns campaign JOIN character_benchmark_results result "
                "ON result.campaign_id=campaign.id WHERE campaign.id=? AND campaign.reviewer_id=?",
                (row["stage_3_campaign_id"], row["reviewer_id"]),
            ).fetchone()
            base = connection.execute(
                "SELECT sha256 FROM artifacts WHERE id=?", (row["base_model_artifact_id"],)
            ).fetchone()
            source = connection.execute(
                "SELECT sha256 FROM artifacts WHERE id=?", (row["source_snapshot_artifact_id"],)
            ).fetchone()
            if dataset is None or campaign is None or base is None or source is None:
                raise ValueError
            definition = json.loads(str(campaign["definition_json"]))
            valid = (
                str(row["recipe_reviewer"]) == str(row["reviewer_id"])
                and str(dataset["dataset_digest"]) == recipe.dataset_digest
                and str(dataset["character_pack_digest"]) == recipe.character_pack_digest
                and str(campaign["character_pack_storage_id"])
                == str(dataset["character_pack_storage_id"])
                and str(campaign["result_digest"])
                == str(row["stage_3_result_id"])
                == recipe.stage_3_evidence_digest
                and json.loads(str(campaign["result_json"])).get("baseline_disposition")
                == "baseline_established"
                and definition.get("character_pack_digest") == recipe.character_pack_digest
                and definition.get("stage_2_manifest_digest") == recipe.stage_2_manifest_digest
                and definition.get("stage_2_evidence_digest") == recipe.stage_2_evidence_digest
                and str(base["sha256"]) == recipe.base_model_digest[7:]
                and str(source["sha256"]) == recipe.source_code_digest[7:]
                and str(row["runtime_digest"])
                == _canonical_json_digest(canonical_json(dict(recipe.runtime_identity)))
                and _character_benchmark_provenance_is_valid(connection, row["stage_3_campaign_id"])
                == 1
                and connection.execute(
                    "SELECT new_state FROM character_benchmark_events WHERE campaign_id=? "
                    "ORDER BY sequence DESC LIMIT 1",
                    (row["stage_3_campaign_id"],),
                ).fetchone()[0]
                == "completed"
            )
            for name, artifact_id in adapters.items():
                artifact = connection.execute(
                    "SELECT sha256 FROM artifacts WHERE id=?", (artifact_id,)
                ).fetchone()
                valid = (
                    valid
                    and artifact is not None
                    and (
                        "sha256:" + str(artifact["sha256"])
                        == recipe.lightning_adapter_digests[name]
                    )
                )
            if not valid:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError):
            raise sqlite3.IntegrityError("v32 training recipe materials are invalid") from None


def _validate_v33_training_recipe_materials(connection: sqlite3.Connection) -> None:
    """Audit every populated v33 material against the complete v34 contract."""
    try:
        _validate_v32_training_recipe_materials(connection)
    except sqlite3.IntegrityError:
        raise sqlite3.IntegrityError("v33 training recipe materials are invalid") from None
    rows = connection.execute(
        "SELECT recipe.storage_id,recipe.reviewer_id AS recipe_reviewer,recipe.recipe_json,"
        "material.reviewer_id AS material_reviewer,"
        "material.lightning_adapter_artifact_ids_json "
        "FROM training_recipes recipe JOIN training_recipe_materials material "
        "ON material.recipe_storage_id=recipe.storage_id"
    ).fetchall()
    try:
        expected_child_count = 0
        for row in rows:
            recipe = TrainingRecipe.model_validate_json(str(row["recipe_json"]))
            bindings = json.loads(str(row["lightning_adapter_artifact_ids_json"]))
            if (
                row["recipe_reviewer"] != row["material_reviewer"]
                or not isinstance(bindings, dict)
                or canonical_json(bindings) != str(row["lightning_adapter_artifact_ids_json"])
                or set(bindings) != set(recipe.lightning_adapter_digests)
            ):
                raise ValueError
            expected_child_count += len(bindings)
            children = connection.execute(
                "SELECT material_name,artifact_id,reviewer_id "
                "FROM training_recipe_lightning_materials WHERE recipe_storage_id=?",
                (row["storage_id"],),
            ).fetchall()
            child_bindings = {
                str(child["material_name"]): str(child["artifact_id"]) for child in children
            }
            if (
                len(child_bindings) != len(children)
                or child_bindings != bindings
                or any(child["reviewer_id"] != row["recipe_reviewer"] for child in children)
            ):
                raise ValueError
            for name, artifact_id in child_bindings.items():
                artifact = connection.execute(
                    "SELECT sha256 FROM artifacts WHERE id=?", (artifact_id,)
                ).fetchone()
                if (
                    artifact is None
                    or "sha256:" + str(artifact["sha256"]) != recipe.lightning_adapter_digests[name]
                ):
                    raise ValueError
        actual_child_count = connection.execute(
            "SELECT count(*) FROM training_recipe_lightning_materials"
        ).fetchone()[0]
        if actual_child_count != expected_child_count:
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError):
        raise sqlite3.IntegrityError("v33 training recipe materials are invalid") from None


def _validate_v34_training_runs(connection: sqlite3.Connection) -> None:
    """Fail a v34 upgrade before DDL when persisted run identities are not exact."""
    invalid = connection.execute(
        "SELECT 1 FROM training_runs run LEFT JOIN training_recipes recipe "
        "ON recipe.storage_id=run.recipe_storage_id LEFT JOIN training_datasets dataset "
        "ON dataset.storage_id=run.dataset_storage_id WHERE recipe.storage_id IS NULL "
        "OR dataset.storage_id IS NULL OR recipe.reviewer_id!=run.reviewer_id "
        "OR recipe.dataset_storage_id!=run.dataset_storage_id "
        "OR run.total_steps!=json_extract(recipe.recipe_json,'$.total_steps') LIMIT 1"
    ).fetchone()
    if invalid is not None:
        raise sqlite3.IntegrityError("v34 training runs require exact scientific migration")


def _validate_v35_legacy_run_mapping(connection: sqlite3.Connection) -> None:
    invented_terminal = connection.execute(
        "SELECT 1 FROM training_runs WHERE lifecycle_version=0 AND state!='created' LIMIT 1"
    ).fetchone()
    if invented_terminal is not None:
        raise sqlite3.IntegrityError("legacy non-created training runs are non-runnable")
    if connection.execute("SELECT 1 FROM training_checkpoints LIMIT 1").fetchone() is not None:
        raise sqlite3.IntegrityError("v35 checkpoints require explicit scientific re-publication")


def _validate_v36_checkpoint_publication(connection: sqlite3.Connection) -> None:
    building = connection.execute(
        "SELECT count(*) FROM training_checkpoints WHERE publication_state!='finalized'"
    ).fetchone()[0]
    unmatched_cancellations = connection.execute(
        "SELECT count(*) FROM training_cancellation_evidence evidence WHERE NOT EXISTS("
        "SELECT 1 FROM training_cancellation_requests request WHERE request.run_id=evidence.run_id "
        "AND request.reviewer_id=evidence.reviewer_id "
        "AND request.requested_step=evidence.requested_step)"
    ).fetchone()[0]
    if building:
        raise sqlite3.IntegrityError("v36 building checkpoints cannot migrate")
    if unmatched_cancellations:
        raise sqlite3.IntegrityError("v36 cancellation evidence lacks an exact request")
    rows = connection.execute(
        "SELECT checkpoint.*,run.total_steps,run.reviewer_id AS run_reviewer,"
        "run.recipe_storage_id AS run_recipe_storage,"
        "run.dataset_storage_id AS run_dataset_storage,recipe.id AS recipe_id,"
        "recipe.dataset_digest,recipe.character_id,recipe.recipe_json "
        "FROM training_checkpoints checkpoint JOIN training_runs run ON run.id=checkpoint.run_id "
        "JOIN training_recipes recipe ON recipe.storage_id=run.recipe_storage_id "
        "WHERE checkpoint.publication_state='finalized' ORDER BY checkpoint.run_id,checkpoint.step"
    ).fetchall()
    previous_by_run: dict[str, sqlite3.Row] = {}
    finalized_count_by_run: dict[str, int] = {}
    try:
        for row in rows:
            manifest_json = str(row["manifest_json"])
            evidence_json = str(row["evidence_json"])
            manifest = json.loads(manifest_json)
            evidence = json.loads(evidence_json)
            if _training_checkpoint_json_is_exact(manifest_json, evidence_json) != 1:
                raise ValueError
            if _canonical_json_digest(manifest_json) != row["manifest_digest"]:
                raise ValueError
            if _canonical_json_digest(evidence_json) != row["evidence_digest"]:
                raise ValueError
            fractions = json.loads(str(row["recipe_json"]))["checkpoint_plan"]["fractions"]
            ordinal = fractions.index(row["fraction"])
            expected_step = checkpoint_steps(int(row["total_steps"]))[ordinal]
            run_id = str(row["run_id"])
            finalized_count = finalized_count_by_run.get(run_id, 0)
            previous = previous_by_run.get(run_id)
            expected_parent = None if ordinal == 0 else str(previous["id"]) if previous else None
            expected_parent_digest = None if previous is None else str(previous["evidence_digest"])
            identity = (
                ordinal == finalized_count
                and (previous is None) == (ordinal == 0)
                and row["reviewer_id"] == row["run_reviewer"]
                and row["recipe_storage_id"] == row["run_recipe_storage"]
                and row["dataset_storage_id"] == row["run_dataset_storage"]
                and row["step"] == expected_step
                and row["parent_checkpoint_id"] == expected_parent
                and manifest["run_id"] == row["run_id"]
                and manifest["reviewer_id"] == row["reviewer_id"]
                and manifest["recipe_id"] == row["recipe_id"]
                and manifest["dataset_digest"] == row["dataset_digest"]
                and manifest["character_id"] == row["character_id"]
                and manifest["step"] == row["step"]
                and manifest["fraction"] == row["fraction"]
                and manifest["parent_checkpoint_id"] == expected_parent
                and manifest["artifact_digest"] == row["artifact_digest"]
                and evidence["run_id"] == row["run_id"]
                and evidence["recipe_digest"] == row["recipe_id"]
                and evidence["dataset_digest"] == row["dataset_digest"]
                and evidence["step"] == row["step"]
                and evidence["fraction"] == row["fraction"]
                and evidence["parent_checkpoint_digest"] == expected_parent_digest
                and evidence["safetensors_digest"] == row["artifact_digest"]
            )
            shared_fields = (
                "backend_digest",
                "runtime_digest",
                "material_digest",
                "source_digest",
                "optimizer_state_digest",
                "trainer_state_digest",
                "telemetry_digest",
                "telemetry_sequence_start",
                "telemetry_sequence_end",
                "trainable_targets_digest",
                "frozen_parameters_digest",
                "finite_gradient_proof_digest",
                "cancellation_boundary",
                "inventory",
                "safetensors_size_bytes",
            )
            identity = identity and all(
                manifest[field] == evidence[field] for field in shared_fields
            )
            calibration = connection.execute(
                "SELECT 1 FROM training_calibration_evidence WHERE run_id=? AND succeeded=1 "
                "AND backend_digest=? AND runtime_digest=? AND material_digest=? AND source_digest=?",
                (
                    row["run_id"],
                    evidence["backend_digest"],
                    evidence["runtime_digest"],
                    evidence["material_digest"],
                    evidence["source_digest"],
                ),
            ).fetchone()
            telemetry_rows = connection.execute(
                "SELECT sequence,step,payload_json FROM training_telemetry WHERE run_id=? "
                "AND sequence BETWEEN ? AND ? ORDER BY sequence",
                (
                    row["run_id"],
                    evidence["telemetry_sequence_start"],
                    evidence["telemetry_sequence_end"],
                ),
            ).fetchall()
            telemetry_payload = [
                {
                    "sequence": item["sequence"],
                    "step": item["step"],
                    "payload": json.loads(str(item["payload_json"])),
                }
                for item in telemetry_rows
            ]
            expected_telemetry_digest = (
                "sha256:"
                + hashlib.sha256(canonical_json(cast(Any, telemetry_payload)).encode()).hexdigest()
            )
            identity = (
                identity
                and calibration is not None
                and len(telemetry_rows)
                == evidence["telemetry_sequence_end"] - evidence["telemetry_sequence_start"] + 1
                and evidence["telemetry_digest"] == expected_telemetry_digest
            )
            if not identity or (ordinal > 0 and previous is None):
                raise ValueError
            inventory = connection.execute(
                "SELECT relative_path,artifact_digest,size_bytes,role "
                "FROM training_checkpoint_inventory WHERE checkpoint_id=? ORDER BY ordinal",
                (row["id"],),
            ).fetchall()
            actual_inventory = [
                {
                    "relative_path": item["relative_path"],
                    "digest": item["artifact_digest"],
                    "size_bytes": item["size_bytes"],
                    "role": item["role"],
                }
                for item in inventory
            ]
            if actual_inventory != evidence["inventory"] or len(actual_inventory) != 7:
                raise ValueError
            previous_by_run[run_id] = row
            finalized_count_by_run[run_id] = finalized_count + 1
    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        raise sqlite3.IntegrityError("v36 finalized checkpoints are not canonical") from None


def _validate_v40_checkpoint_artifact_bindings(connection: sqlite3.Connection) -> None:
    rows = connection.execute(
        "SELECT inventory.checkpoint_id,inventory.ordinal,count(artifact.id) candidates "
        "FROM training_checkpoint_inventory inventory LEFT JOIN artifacts artifact "
        "ON 'sha256:'||artifact.sha256=inventory.artifact_digest "
        "AND artifact.byte_size=inventory.size_bytes "
        "GROUP BY inventory.checkpoint_id,inventory.ordinal HAVING candidates!=1"
    ).fetchall()
    if rows:
        raise sqlite3.IntegrityError(
            "v40 checkpoint inventory artifact identities are not uniquely derivable"
        )
