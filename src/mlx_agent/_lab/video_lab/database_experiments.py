from __future__ import annotations

# ruff: noqa: E501
import hashlib
import json
import sqlite3
from datetime import datetime

from video_lab.adaptive_study_models import adaptive_observation_provenance_digest
from video_lab.character_models import CharacterPackDraft
from video_lab.character_pack import character_pack_id
from video_lab.domain import Manifest, canonical_json
from video_lab.preference_optimizer import CandidatePair, OptimizerConfig, PreferenceOutcome

from video_lab.database_common import (
    _canonical_json_digest,
    _pydantic_json_datetime,
)


def validation_experiment_id(campaign_id: str, trial_id: str) -> str:
    if not campaign_id or not trial_id:
        raise ValueError("validation campaign and trial ids must not be empty")
    payload = canonical_json(
        {
            "schema_version": "validation-experiment-identity.v1",
            "domain": "video-lab.validation.exp",
            "campaign_id": campaign_id,
            "trial_id": trial_id,
            "role": "experiment",
        }
    )
    return f"validation_exp_{hashlib.sha256(payload.encode()).hexdigest()}"


def character_benchmark_reviewer_id(campaign_id: str, trial_id: str, reviewer_id: str) -> str:
    payload = f"character-benchmark-review.v1\x00{campaign_id}\x00{trial_id}\x00{reviewer_id}"
    return "character_reviewer_" + hashlib.sha256(payload.encode()).hexdigest()


def character_benchmark_experiment_id(campaign_id: str, trial_id: str) -> str:
    payload = canonical_json(
        {
            "domain": "video-lab.character-benchmark.exp",
            "campaign_id": campaign_id,
            "identity": trial_id,
        }
    )
    return "character_exp_" + hashlib.sha256(payload.encode()).hexdigest()


def _character_benchmark_provenance_is_valid(
    connection: sqlite3.Connection, campaign_id: object
) -> int:
    try:
        row = connection.execute(
            "SELECT campaign.*,result.result_json,result.content_digest AS result_digest "
            "FROM character_benchmark_campaigns campaign "
            "JOIN character_benchmark_results result ON result.campaign_id=campaign.id "
            "WHERE campaign.id=?",
            (campaign_id,),
        ).fetchone()
        if row is None:
            return 0
        campaign_payload = {
            "definition": json.loads(str(row["definition_json"])),
            "character_pack_id": str(row["character_pack_id"]),
            "character_pack_storage_id": str(row["character_pack_storage_id"]),
            "stage_2_campaign_id": str(row["stage_2_campaign_id"]),
            "stage_2_manifest": json.loads(str(row["stage_2_manifest_json"])),
            "identity_prompt": str(row["identity_prompt"]),
        }
        campaign_digest = (
            "sha256:" + hashlib.sha256(canonical_json(campaign_payload).encode()).hexdigest()
        )
        result_digest = (
            "sha256:"
            + hashlib.sha256(
                canonical_json(json.loads(str(row["result_json"]))).encode()
            ).hexdigest()
        )
        stage_2_manifest_digest = _canonical_json_digest(row["stage_2_manifest_json"])
        stage_2_evidence_digest = _validation_evidence_digest(
            connection, str(row["stage_2_campaign_id"]), str(row["reviewer_id"])
        )
        definition = json.loads(str(row["definition_json"]))
        return int(
            campaign_digest == str(row["content_digest"])
            and result_digest == str(row["result_digest"])
            and definition.get("stage_2_manifest_digest") == stage_2_manifest_digest
            and definition.get("stage_2_evidence_digest") == stage_2_evidence_digest
        )
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return 0


def _validation_evidence_digest(
    connection: sqlite3.Connection, campaign_id: str, reviewer_id: str
) -> str | None:
    """Rebuild the canonical Stage-2 export from its owned persisted graph."""
    try:
        campaign = connection.execute(
            "SELECT * FROM validation_campaigns WHERE id=? AND reviewer_id=?",
            (campaign_id, reviewer_id),
        ).fetchone()
        result = connection.execute(
            "SELECT * FROM validation_results WHERE campaign_id=?", (campaign_id,)
        ).fetchone()
        state = connection.execute(
            "SELECT new_state FROM validation_events WHERE campaign_id=? "
            "ORDER BY sequence DESC LIMIT 1",
            (campaign_id,),
        ).fetchone()
        if campaign is None or result is None or state is None or state[0] != "qualified":
            return None
        trials = connection.execute(
            "SELECT * FROM validation_trials WHERE campaign_id=? ORDER BY ordinal", (campaign_id,)
        ).fetchall()
        events = connection.execute(
            "SELECT * FROM validation_events WHERE campaign_id=? ORDER BY sequence", (campaign_id,)
        ).fetchall()
        judgments = connection.execute(
            "SELECT * FROM validation_judgments WHERE campaign_id=? ORDER BY ordinal",
            (campaign_id,),
        ).fetchall()
        experiment_bindings = [
            dict(item)
            for item in connection.execute(
                "SELECT binding.campaign_id,binding.trial_id,binding.experiment_id "
                "FROM validation_experiment_bindings binding JOIN validation_trials trial "
                "ON trial.campaign_id=binding.campaign_id AND trial.trial_id=binding.trial_id "
                "WHERE binding.campaign_id=? ORDER BY trial.ordinal",
                (campaign_id,),
            )
        ]
        review_rows = connection.execute(
            "SELECT binding.campaign_id,binding.trial_id,binding.experiment_id,binding.review_id,"
            "binding.reused_from_trial_id,trial.ordinal,trial.winner_display_position,"
            "judgment.choice,review.session_id,review.revision,review.display_preference,"
            "review.preferred_variant_id,session.left_variant_id,session.left_job_id,"
            "session.left_artifact_id,session.left_artifact_sha256,session.right_variant_id,"
            "session.right_job_id,session.right_artifact_id,session.right_artifact_sha256,"
            "baseline.id AS baseline_id FROM validation_trial_bindings binding "
            "JOIN validation_trials trial ON trial.campaign_id=binding.campaign_id "
            "AND trial.trial_id=binding.trial_id JOIN validation_judgments judgment "
            "ON judgment.campaign_id=binding.campaign_id AND judgment.trial_id=binding.trial_id "
            "JOIN review_revisions review ON review.id=binding.review_id "
            "JOIN review_sessions session ON session.id=review.session_id "
            "JOIN variants baseline ON baseline.experiment_id=binding.experiment_id "
            "AND baseline.label='A' WHERE binding.campaign_id=? ORDER BY trial.ordinal",
            (campaign_id,),
        ).fetchall()
        if (
            len(trials) != 40
            or sum(not bool(item["hidden_repeat"]) for item in trials) != 36
            or len(events) != 6
            or len(judgments) != 40
            or len(experiment_bindings) != 36
            or len(review_rows) != 40
        ):
            return None
        trial_payloads = [
            {
                "id": item["trial_id"],
                "ordinal": item["ordinal"],
                "archetype": item["archetype"],
                "prompt": item["prompt"],
                "negative_prompt": item["negative_prompt"] or None,
                "seed": item["seed"],
                "challenger": item["challenger"],
                "hidden_repeat": bool(item["hidden_repeat"]),
                "reuses_trial_id": item["reuses_trial_id"],
                "winner_display_position": item["winner_display_position"],
            }
            for item in trials
        ]
        binding_payloads: list[dict[str, object]] = []
        review_payloads: list[dict[str, object]] = []
        for item in review_rows:
            binding_payloads.append(
                {
                    "campaign_id": item["campaign_id"],
                    "trial_id": item["trial_id"],
                    "experiment_id": item["experiment_id"],
                    "review_id": item["review_id"],
                    "reused_from_trial_id": item["reused_from_trial_id"],
                }
            )
            winner = "left" if item["left_variant_id"] == item["baseline_id"] else "right"
            swap = winner != item["winner_display_position"]
            mapping: dict[str, dict[str, str]] = {}
            for position in ("left", "right"):
                underlying = ("right" if position == "left" else "left") if swap else position
                mapping[position] = {
                    "variant_id": str(item[f"{underlying}_variant_id"]),
                    "job_id": str(item[f"{underlying}_job_id"]),
                    "artifact_id": str(item[f"{underlying}_artifact_id"]),
                    "artifact_sha256": str(item[f"{underlying}_artifact_sha256"]),
                }
            review_payloads.append(
                {
                    "trial_id": item["trial_id"],
                    "review_id": item["review_id"],
                    "session_id": item["session_id"],
                    "revision": item["revision"],
                    "choice": item["choice"],
                    "persisted_display_preference": item["display_preference"],
                    "preferred_variant_id": item["preferred_variant_id"],
                    "display_mapping": mapping,
                }
            )
        provenance = {
            "experiment_bindings": experiment_bindings,
            "trial_bindings": binding_payloads,
            "reviews": review_payloads,
        }
        campaign_payload = {
            "id": campaign["id"],
            "schema_version": campaign["schema_version"],
            "stage_1_study_id": campaign["stage_1_study_id"],
            "stage_1_evidence_digest": campaign["stage_1_evidence_digest"],
            "base_manifest": json.loads(str(campaign["base_manifest_json"])),
            "candidates": json.loads(str(campaign["candidates_json"])),
            "panel_input": json.loads(str(campaign["panel_input_json"])),
            "protocol_version": campaign["protocol_version"],
            "analysis_version": campaign["analysis_version"],
            "created_at": _pydantic_json_datetime(campaign["created_at"]),
        }
        evidence = {
            "schema_version": "balanced-validation-evidence.v2",
            "campaign": campaign_payload,
            "panel": {
                "campaign_id": campaign_id,
                "schema_version": "validation-panel.v1",
                "trials": trial_payloads,
                "content_digest": trials[0]["panel_digest"],
            },
            "events": [
                {
                    "campaign_id": item["campaign_id"],
                    "sequence": item["sequence"],
                    "previous_state": item["previous_state"],
                    "new_state": item["new_state"],
                    "created_at": _pydantic_json_datetime(item["created_at"]),
                }
                for item in events
            ],
            "judgments": [
                {
                    "campaign_id": item["campaign_id"],
                    "trial_id": item["trial_id"],
                    "ordinal": item["ordinal"],
                    "archetype": item["archetype"],
                    "challenger": item["challenger"],
                    "seed": item["seed"],
                    "hidden_repeat": bool(item["hidden_repeat"]),
                    "winner_display_position": item["winner_display_position"],
                    "choice": item["choice"],
                    "created_at": _pydantic_json_datetime(item["created_at"]),
                }
                for item in judgments
            ],
            **provenance,
            "provenance_digest": "sha256:"
            + hashlib.sha256(canonical_json(provenance).encode()).hexdigest(),
            "result": {
                "campaign_id": result["campaign_id"],
                "disposition": result["disposition"],
                "reason": result["reason"],
                "challengers": json.loads(str(result["challengers_json"])),
                "archetype_reversals": json.loads(str(result["archetype_reversals_json"])),
                "repeat_agreements": result["repeat_agreements"],
            },
        }
        return "sha256:" + hashlib.sha256(canonical_json(evidence).encode()).hexdigest()
    except (sqlite3.DatabaseError, TypeError, ValueError, KeyError):
        return None


def _rekey_character_pack_drafts_for_duplicate_provenance(
    connection: sqlite3.Connection,
) -> None:
    rows = connection.execute(
        "SELECT pack.storage_id, pack.id, pack.character_id, "
        "pack.supersedes_storage_id, predecessor.id AS supersedes_pack_id "
        "FROM character_packs AS pack "
        "LEFT JOIN character_packs AS predecessor "
        "ON predecessor.storage_id=pack.supersedes_storage_id "
        "WHERE pack.state='draft' ORDER BY pack.storage_id"
    ).fetchall()
    drafts: dict[str, tuple[str, CharacterPackDraft, str | None]] = {}
    for row in rows:
        storage_id = str(row["storage_id"])
        old_id = str(row["id"])
        reference_rows = connection.execute(
            "SELECT reference.*, annotation.* FROM character_references AS reference "
            "JOIN character_annotations AS annotation USING(pack_id, reference_id) "
            "WHERE reference.pack_id=? ORDER BY reference.ordinal",
            (storage_id,),
        ).fetchall()
        warning_rows = connection.execute(
            "SELECT * FROM character_pack_warnings WHERE pack_id=? "
            "ORDER BY left_reference_id, right_reference_id",
            (storage_id,),
        ).fetchall()
        draft = CharacterPackDraft.model_validate(
            {
                "character_id": str(row["character_id"]),
                "references": [
                    {
                        "reference_id": str(reference["reference_id"]),
                        "image_sha256": str(reference["image_sha256"]),
                        "media_type": str(reference["media_type"]),
                        "dhash_hex": str(reference["dhash_hex"]),
                        "disposition": str(reference["disposition"]),
                        "annotation": {
                            "framing": str(reference["framing"]),
                            "head_angle": str(reference["head_angle"]),
                            "body_visibility": str(reference["body_visibility"]),
                            "expression": str(reference["expression"]),
                            "lighting": str(reference["lighting"]),
                            "occlusion": str(reference["occlusion"]),
                            "identity_confirmed": bool(reference["identity_confirmed"]),
                        },
                    }
                    for reference in reference_rows
                ],
                "duplicate_warnings": [
                    {
                        "left_reference_id": str(warning["left_reference_id"]),
                        "right_reference_id": str(warning["right_reference_id"]),
                        "distance": int(warning["distance"]),
                        "resolution": str(warning["resolution"]),
                    }
                    for warning in warning_rows
                ],
                "supersedes_pack_id": (
                    None if row["supersedes_pack_id"] is None else str(row["supersedes_pack_id"])
                ),
            }
        )
        predecessor_storage_id = (
            None if row["supersedes_storage_id"] is None else str(row["supersedes_storage_id"])
        )
        drafts[storage_id] = (old_id, draft, predecessor_storage_id)

    resolved: dict[str, str] = {}
    visiting: set[str] = set()

    def resolve_identity(storage_id: str) -> str:
        if storage_id in resolved:
            return resolved[storage_id]
        if storage_id in visiting:
            raise RuntimeError("character pack identity migration lineage cycle")
        visiting.add(storage_id)
        _, draft, predecessor_storage_id = drafts[storage_id]
        if predecessor_storage_id in drafts:
            draft = draft.model_copy(
                update={"supersedes_pack_id": resolve_identity(predecessor_storage_id)}
            )
        new_id = character_pack_id(draft)
        visiting.remove(storage_id)
        resolved[storage_id] = new_id
        return new_id

    proposals = [
        (storage_id, old_id, resolve_identity(storage_id))
        for storage_id, (old_id, _, _) in drafts.items()
    ]
    destinations: dict[str, str] = {}
    for storage_id, _, new_id in proposals:
        destination = destinations.setdefault(new_id, storage_id)
        if destination != storage_id:
            raise RuntimeError("character pack identity migration destination collision")

    for storage_id, old_id, new_id in proposals:
        pack_collision = connection.execute(
            "SELECT storage_id FROM character_packs WHERE id=? AND storage_id!=?",
            (new_id, storage_id),
        ).fetchone()
        if pack_collision is not None:
            raise RuntimeError("character pack identity migration pack collision")
        for handle in {old_id, new_id}:
            alias_collision = connection.execute(
                "SELECT pack_storage_id FROM character_pack_aliases "
                "WHERE alias_id=? AND pack_storage_id!=?",
                (handle, storage_id),
            ).fetchone()
            if alias_collision is not None:
                raise RuntimeError("character pack identity migration alias collision")

    for storage_id, old_id, new_id in proposals:
        if new_id == old_id:
            continue
        updated = connection.execute(
            "UPDATE character_packs SET id=? WHERE storage_id=? AND id=? AND state='draft'",
            (new_id, storage_id, old_id),
        )
        if updated.rowcount != 1:
            raise RuntimeError("character pack identity migration lost draft")
        alias = connection.execute(
            "SELECT pack_storage_id FROM character_pack_aliases WHERE alias_id=?",
            (old_id,),
        ).fetchone()
        if alias is None:
            connection.execute(
                "INSERT INTO character_pack_aliases(alias_id, pack_storage_id) VALUES (?, ?)",
                (old_id, storage_id),
            )


def _backfill_validation_experiment_bindings(connection: sqlite3.Connection) -> None:
    rows = connection.execute(
        "SELECT trial.campaign_id, trial.trial_id, "
        "COALESCE((SELECT event.new_state FROM validation_events AS event "
        "WHERE event.campaign_id = trial.campaign_id "
        "ORDER BY event.sequence DESC LIMIT 1), 'draft') AS campaign_state "
        "FROM validation_trials AS trial WHERE trial.hidden_repeat = 0 "
        "ORDER BY trial.campaign_id, trial.ordinal"
    ).fetchall()
    completed_states = {
        "ready",
        "judging",
        "analyzing",
        "qualified",
        "not_qualified",
        "inconclusive",
    }
    for row in rows:
        campaign_id = str(row["campaign_id"])
        trial_id = str(row["trial_id"])
        experiment_id = validation_experiment_id(campaign_id, trial_id)
        experiment = connection.execute(
            "SELECT schema_version FROM experiments WHERE id = ?", (experiment_id,)
        ).fetchone()
        if experiment is None:
            if str(row["campaign_state"]) in completed_states:
                raise sqlite3.IntegrityError(
                    "completed validation trial does not match a deterministic experiment"
                )
            continue
        if str(experiment["schema_version"]) != "validation-controlled.v1":
            raise sqlite3.IntegrityError(
                "validation experiment identity does not match controlled evidence"
            )
        connection.execute(
            "INSERT INTO validation_experiment_bindings(campaign_id, trial_id, experiment_id) "
            "VALUES (?, ?, ?)",
            (campaign_id, trial_id, experiment_id),
        )


def _repair_validation_repeat_review_bindings(connection: sqlite3.Connection) -> None:
    connection.execute("DROP TRIGGER IF EXISTS guard_validation_trial_bindings_update")
    connection.execute(
        "UPDATE validation_trial_bindings AS binding SET review_id=("
        "SELECT review.id FROM validation_trials AS trial "
        "JOIN validation_campaigns AS campaign ON campaign.id=trial.campaign_id "
        "JOIN review_sessions AS session ON session.experiment_id=binding.experiment_id "
        "AND session.reviewer_id=validation_session_reviewer("
        "binding.campaign_id, binding.trial_id, campaign.reviewer_id, 1) "
        "JOIN review_revisions AS review ON review.session_id=session.id "
        "WHERE trial.campaign_id=binding.campaign_id AND trial.trial_id=binding.trial_id "
        "AND trial.hidden_repeat=1 ORDER BY review.revision DESC LIMIT 1) "
        "WHERE binding.reused_from_trial_id IS NOT NULL"
    )
    missing = connection.execute(
        "SELECT 1 FROM validation_trial_bindings WHERE reused_from_trial_id IS NOT NULL "
        "AND review_id IS NULL LIMIT 1"
    ).fetchone()
    if missing is not None:
        raise sqlite3.IntegrityError("validation repeat review binding cannot be repaired")
    connection.execute(
        "CREATE TRIGGER guard_validation_trial_bindings_update "
        "BEFORE UPDATE ON validation_trial_bindings BEGIN "
        "SELECT RAISE(ABORT, 'validation evidence is append-only'); END"
    )


def _validation_session_reviewer_sql(
    campaign_id: object, trial_id: object, reviewer_id: object, hidden_repeat: object
) -> str:
    if not all(isinstance(value, str) for value in (campaign_id, trial_id, reviewer_id)):
        raise ValueError("validation session identity requires text inputs")
    if not bool(hidden_repeat):
        return str(reviewer_id)
    payload = f"validation-review-session.v1\x00{campaign_id}\x00{trial_id}\x00{reviewer_id}"
    return "validation_reviewer_" + hashlib.sha256(payload.encode()).hexdigest()


def _adaptive_manifest_json_is_valid(value: object) -> int:
    if not isinstance(value, str):
        return 0
    try:
        manifest = Manifest.model_validate_json(value)
    except (TypeError, ValueError):
        return 0
    return int(
        manifest.schema_version == "manifest.v1"
        and manifest.protocol_version == "ab.v1"
        and value == canonical_json(manifest)
    )


def _adaptive_optimizer_config_json_is_valid(value: object) -> int:
    if not isinstance(value, str):
        return 0
    try:
        config = OptimizerConfig.model_validate_json(value)
    except (TypeError, ValueError):
        return 0
    return int(value == canonical_json(config))


def _adaptive_observation_digest(
    connection: sqlite3.Connection,
    study_id: object,
    schema_version: object,
    ordinal: object,
    optimizer_step_ordinal: object,
    value_a: object,
    value_b: object,
    experiment_id: object,
    review_id: object,
    outcome: object,
    created_at: object,
) -> str | None:
    try:
        if (
            not isinstance(study_id, str)
            or schema_version != "adaptive-observation.v1"
            or type(ordinal) is not int
            or type(optimizer_step_ordinal) is not int
            or not isinstance(value_a, (int, float))
            or not isinstance(value_b, (int, float))
            or not isinstance(experiment_id, str)
            or not isinstance(review_id, str)
            or not isinstance(outcome, str)
            or not isinstance(created_at, str)
            or ordinal <= 0
            or optimizer_step_ordinal != ordinal
        ):
            return None
        observation_created_at = datetime.fromisoformat(created_at)
        if observation_created_at.utcoffset() is None or not created_at.endswith("+00:00"):
            return None
        pair = CandidatePair(value_a=float(value_a), value_b=float(value_b))
        if pair.value_a >= pair.value_b:
            return None
        preference_outcome = PreferenceOutcome(outcome)
        row = connection.execute(
            "SELECT "
            "study.base_manifest_json, "
            "optimizer.output_digest AS optimizer_output_digest, "
            "optimizer.selected_pair_json AS optimizer_selected_pair_json, "
            "optimizer.stop_reason AS optimizer_stop_reason, "
            "optimizer.comparison_count AS optimizer_comparison_count, "
            "review.id AS review_id, review.session_id, review.preferred_variant_id, "
            "review.display_preference, review.notes, "
            "review.created_at AS review_created_at, review.revision, "
            "review.supersedes_review_id, "
            "session.experiment_id, session.reviewer_id, "
            "session.created_at AS session_created_at, "
            "session.left_variant_id, session.right_variant_id, "
            "session.left_job_id, session.right_job_id, "
            "session.left_artifact_id, session.right_artifact_id, "
            "session.left_artifact_sha256, session.right_artifact_sha256, "
            "experiment.schema_version AS experiment_schema_version, "
            "experiment.variable_path, experiment.changed_paths_json, "
            "left_variant.experiment_id AS left_variant_experiment_id, "
            "left_variant.label AS left_label, "
            "left_variant.manifest_json AS left_manifest_json, "
            "right_variant.experiment_id AS right_variant_experiment_id, "
            "right_variant.label AS right_label, "
            "right_variant.manifest_json AS right_manifest_json, "
            "left_job.variant_id AS left_job_variant_id, "
            "left_job.state AS left_job_state, "
            "right_job.variant_id AS right_job_variant_id, "
            "right_job.state AS right_job_state, "
            "left_artifact.sha256 AS left_persisted_sha256, "
            "right_artifact.sha256 AS right_persisted_sha256 "
            "FROM adaptive_studies AS study "
            "JOIN adaptive_optimizer_steps AS optimizer "
            "ON optimizer.study_id = study.id AND optimizer.ordinal = ? "
            "JOIN review_revisions AS review ON review.id = ? "
            "JOIN review_sessions AS session ON session.id = review.session_id "
            "JOIN experiments AS experiment ON experiment.id = session.experiment_id "
            "JOIN variants AS left_variant ON left_variant.id = session.left_variant_id "
            "JOIN variants AS right_variant ON right_variant.id = session.right_variant_id "
            "JOIN jobs AS left_job ON left_job.id = session.left_job_id "
            "JOIN jobs AS right_job ON right_job.id = session.right_job_id "
            "JOIN artifacts AS left_artifact ON left_artifact.id = session.left_artifact_id "
            "JOIN artifacts AS right_artifact ON right_artifact.id = session.right_artifact_id "
            "JOIN job_artifacts AS left_link ON left_link.job_id = session.left_job_id "
            "AND left_link.artifact_id = session.left_artifact_id "
            "JOIN job_artifacts AS right_link ON right_link.job_id = session.right_job_id "
            "AND right_link.artifact_id = session.right_artifact_id "
            "WHERE study.id = ? AND session.experiment_id = ? "
            "AND review.id = ("
            "SELECT latest.id FROM review_revisions AS latest "
            "WHERE latest.session_id = session.id ORDER BY latest.revision DESC LIMIT 1"
            ")",
            (optimizer_step_ordinal, review_id, study_id, experiment_id),
        ).fetchone()
        if row is None:
            return None
        base_manifest = Manifest.model_validate_json(str(row["base_manifest_json"]))
        left_manifest = Manifest.model_validate_json(str(row["left_manifest_json"]))
        right_manifest = Manifest.model_validate_json(str(row["right_manifest_json"]))
        selected_pair = CandidatePair.model_validate_json(str(row["optimizer_selected_pair_json"]))
        if (
            str(row["optimizer_stop_reason"]) != "continue"
            or int(row["optimizer_comparison_count"]) != ordinal - 1
            or selected_pair != pair
            or str(row["experiment_schema_version"]) != "manifest.v1"
            or str(row["variable_path"]) != "guidance_scale"
            or str(row["changed_paths_json"]) != '["guidance_scale"]'
            or str(row["left_variant_experiment_id"]) != experiment_id
            or str(row["right_variant_experiment_id"]) != experiment_id
            or str(row["left_job_variant_id"]) != str(row["left_variant_id"])
            or str(row["right_job_variant_id"]) != str(row["right_variant_id"])
            or str(row["left_job_state"]) != "completed"
            or str(row["right_job_state"]) != "completed"
            or str(row["left_persisted_sha256"]) != str(row["left_artifact_sha256"])
            or str(row["right_persisted_sha256"]) != str(row["right_artifact_sha256"])
            or not _manifest_matches_study(left_manifest, base_manifest)
            or not _manifest_matches_study(right_manifest, base_manifest)
            or min(left_manifest.guidance_scale, right_manifest.guidance_scale) != pair.value_a
            or max(left_manifest.guidance_scale, right_manifest.guidance_scale) != pair.value_b
            or _review_outcome(row, left_manifest, right_manifest, pair) is not preference_outcome
        ):
            return None
        return adaptive_observation_provenance_digest(
            observation={
                "study_id": study_id,
                "schema_version": schema_version,
                "ordinal": ordinal,
                "optimizer_step_ordinal": optimizer_step_ordinal,
                "pair": pair.model_dump(mode="json"),
                "experiment_id": experiment_id,
                "review_id": review_id,
                "outcome": outcome,
                "created_at": created_at,
            },
            optimizer_output_digest=str(row["optimizer_output_digest"]),
            experiment={
                "id": str(row["experiment_id"]),
                "schema_version": str(row["experiment_schema_version"]),
                "variable_path": str(row["variable_path"]),
                "changed_paths": ["guidance_scale"],
            },
            review={
                "id": str(row["review_id"]),
                "session_id": str(row["session_id"]),
                "reviewer_id": str(row["reviewer_id"]),
                "revision": int(row["revision"]),
                "supersedes_review_id": row["supersedes_review_id"],
                "display_preference": str(row["display_preference"]),
                "preferred_variant_id": row["preferred_variant_id"],
                "notes": row["notes"],
                "session_created_at": str(row["session_created_at"]),
                "review_created_at": str(row["review_created_at"]),
            },
            display_mapping={
                "left": _display_provenance(row, left_manifest, "left"),
                "right": _display_provenance(row, right_manifest, "right"),
            },
        )
    except (sqlite3.DatabaseError, TypeError, ValueError):
        return None


def _manifest_matches_study(candidate: Manifest, base: Manifest) -> bool:
    payload = candidate.model_dump(mode="json")
    payload["guidance_scale"] = base.guidance_scale
    return payload == base.model_dump(mode="json")


def _review_outcome(
    row: sqlite3.Row,
    left_manifest: Manifest,
    right_manifest: Manifest,
    pair: CandidatePair,
) -> PreferenceOutcome | None:
    preference = str(row["display_preference"])
    preferred_variant_id = row["preferred_variant_id"]
    if preference == "tie":
        return PreferenceOutcome.TIE if preferred_variant_id is None else None
    position = "left" if preference == "left" else "right" if preference == "right" else None
    if position is None or str(preferred_variant_id) != str(row[f"{position}_variant_id"]):
        return None
    preferred_value = (
        left_manifest.guidance_scale if position == "left" else right_manifest.guidance_scale
    )
    return PreferenceOutcome.A if preferred_value == pair.value_a else PreferenceOutcome.B


def _display_provenance(row: sqlite3.Row, manifest: Manifest, position: str) -> dict[str, object]:
    return {
        "variant_id": str(row[f"{position}_variant_id"]),
        "variant_label": str(row[f"{position}_label"]),
        "manifest": manifest.model_dump(mode="json"),
        "job_id": str(row[f"{position}_job_id"]),
        "artifact_id": str(row[f"{position}_artifact_id"]),
        "artifact_sha256": str(row[f"{position}_artifact_sha256"]),
    }
