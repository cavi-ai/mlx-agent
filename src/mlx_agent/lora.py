"""Confirmation-gated LoRA training jobs on the convert machinery."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .convert import (
    _read_receipt,
    _write_receipt,
    receipts_root,
)
from .serve import _argv_matches, _pid_alive, _pid_command
from .wiring import _MODEL


LORA_RECEIPT_SCHEMA_VERSION = "1.0"
LORA_RECEIPT_KIND = "lora"
EXECUTABLE = "mlx_lm.lora"
ITERS_MIN, ITERS_MAX, ITERS_DEFAULT = 1, 100000, 1000
BATCH_MIN, BATCH_MAX, BATCH_DEFAULT = 1, 64, 4
LR_MIN, LR_MAX, LR_DEFAULT = 1e-6, 1e-2, 1e-5
LAYERS_MIN, LAYERS_MAX, LAYERS_DEFAULT = -1, 128, 16
LORA_RANK_MIN, LORA_RANK_MAX = 1, 256
LORA_ALPHA_DEFAULT_RANK = 8
MAX_SEQ_LENGTH_MIN, MAX_SEQ_LENGTH_MAX = 64, 131072
ALLOWED_LORA_KEYS = frozenset({
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "self_attn.qkv_proj",
    "self_attn.q_a_proj",
    "self_attn.q_b_proj",
    "self_attn.kv_a_proj_with_mqa",
    "self_attn.kv_b_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "mlp.gate_up_proj",
    "mlp.fc1",
    "mlp.fc2",
    "mlp.w1",
    "mlp.w2",
    "mlp.w3",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
})
MAX_DATASET_LINES = 10000
MAX_DATASET_BYTES = 64 * 1024 * 1024
MAX_RECORD_BYTES = 1024 * 1024


class LoraError(RuntimeError):
    """Classified lora failure safe to surface in a result envelope."""

    def __init__(self, code, message, remediation):
        super().__init__(message)
        self.code = code
        self.remediation = remediation


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def inspect_lora(repo=None, data=None, batch_size=BATCH_DEFAULT, hf_cache=None, *, mask_prompt=False):
    """Read independent prerequisites without a plan, receipt, download or model load."""
    from .convert import cached_snapshot
    from .serve import _default_which

    _validate_hyperparameters(ITERS_DEFAULT, batch_size, LR_DEFAULT, LAYERS_DEFAULT)
    checks = []

    def check(identity, inspect):
        item = {"id": identity}
        try:
            item.update(inspect())
            item.setdefault("status", "ready")
        except LoraError as error:
            item.update(status="blocked", code=error.code, message=str(error), remediation=error.remediation)
        except (OSError, UnicodeError, ValueError) as error:
            item.update(status="blocked", code="input_unreadable", message=str(error),
                        remediation="Choose readable local inputs, then check setup again.")
        checks.append(item)

    def runtime():
        executable = _default_which(EXECUTABLE)
        if executable is None:
            raise LoraError("runtime_not_installed", "The mlx_lm.lora executable is not installed.",
                            "Install the training runtime with make install, then check setup again.")
        return {"message": "Training executable found.", "path": str(executable)}

    def base():
        if not repo:
            raise LoraError("repo_required", "Choose a base model.", "Select a cached language-model base or enter its repo id.")
        if not isinstance(repo, str) or not _MODEL.fullmatch(repo):
            raise LoraError("invalid_repo", "The base needs a publisher/model repo id.", "Enter the exact cached repo id.")
        snapshot = cached_snapshot(repo, hf_cache)
        if snapshot is None:
            raise LoraError("model_not_local", "The base model is not in the local Hugging Face cache.",
                            "Cache the base model before training; checking setup never downloads it.")
        identity = _training_base_identity(snapshot)
        return {"message": "Cached architecture is supported by MLX-LM.", "path": str(snapshot), "identity": identity}

    def split(filename):
        if not data:
            raise LoraError("dataset_required", "Choose a dataset directory.", "Choose a directory with train.jsonl and valid.jsonl.")
        path = Path(data) / filename
        if not path.exists():
            code = "validation_required" if filename == "valid.jsonl" else "dataset_invalid"
            raise LoraError(code, filename + " is missing.", "Provide separate training and validation examples.")
        result = _inspect_split(path, mask_prompt)
        count = result["examples"]
        if count < batch_size:
            result.update(status="blocked", code="dataset_too_small",
                          message="{0} has {1} examples; batch size is {2}.".format(filename, count, batch_size),
                          remediation="Reduce batch size or add examples to this split, then check setup again.")
        else:
            result["message"] = "{0} examples; enough for batch size {1}.".format(count, batch_size)
        return result

    check("runtime", runtime)
    check("base", base)
    for name, filename in (("train", "train.jsonl"), ("valid", "valid.jsonl")):
        check(name, lambda filename=filename: split(filename))
    return {"schema_version": 1, "ready": all(item["status"] == "ready" for item in checks),
            "repo": repo, "data": data, "batch_size": batch_size, "checks": checks}


def validate_dataset(data_dir, *, mask_prompt=False):
    """Validate an mlx_lm training dataset directory; bounded and read-only."""
    root = Path(data_dir)
    train = root / "train.jsonl"
    if not root.is_dir() or not train.is_file():
        raise LoraError(
            "dataset_invalid",
            "The dataset directory must contain train.jsonl: {0}".format(data_dir),
            "Provide train.jsonl with text, messages, or prompt and completion rows.",
        )
    summary = {"train_lines": 0, "valid_lines": 0, "sha256": {}, "formats": {}}
    for name in ("train", "valid"):
        path = root / (name + ".jsonl")
        if path.exists():
            split = _inspect_split(path, mask_prompt)
            summary[name + "_lines"] = split["examples"]
            summary["sha256"][path.name] = split["sha256"]
            summary["formats"][path.name] = split["format"]
    return summary


@contextmanager
def _open_split(path):
    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_DATASET_BYTES:
        raise LoraError("dataset_invalid", "Dataset files must be bounded regular files.", "Use a local dataset without links.")
    with path.open("rb") as stream:
        def check():
            if (identity(os.fstat(stream.fileno())) != identity(before)
                    or identity(path.lstat()) != identity(before)):
                raise LoraError("dataset_changed", path.name + " changed during validation.",
                                "Finish editing the dataset, then check it again.")
        check()
        yield stream
        check()


def _snapshot_splits(plan, destination):
    destination.mkdir(mode=0o700)
    try:
        for filename, expected in plan["dataset"]["sha256"].items():
            digest = hashlib.sha256()
            target = destination / filename
            with _open_split(Path(plan["data"]) / filename) as source, target.open("xb") as output:
                target.chmod(0o600)
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    if source.tell() > MAX_DATASET_BYTES:
                        raise LoraError("preview_stale", "Dataset grew during snapshot.", "Review a fresh plan.")
                    digest.update(chunk)
                    output.write(chunk)
            if digest.hexdigest() != expected:
                raise LoraError("preview_stale", "Dataset changed during snapshot.", "Review a fresh training plan.")
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def _inspect_split(path, mask_prompt):
    digest = hashlib.sha256()
    count = 0
    split_format = None
    try:
        with _open_split(path) as handle:
            for line in iter(lambda: handle.readline(MAX_RECORD_BYTES + 1), b""):
                if handle.tell() > MAX_DATASET_BYTES:
                    raise LoraError("dataset_invalid", "Dataset exceeds byte limit.", "Use a smaller local split.")
                digest.update(line)
                count += 1
                if count > MAX_DATASET_LINES:
                    raise LoraError(
                        "dataset_invalid",
                        "{0} exceeds {1} lines.".format(path.name, MAX_DATASET_LINES),
                        "Split the dataset; lora validates bounded datasets only.",
                    )
                if len(line) > MAX_RECORD_BYTES:
                    raise LoraError("dataset_invalid", "{0} line {1} exceeds the record size limit.".format(path.name, count), "Split oversized examples.")
                stripped = line.decode("utf-8").strip()
                if not stripped:
                    raise LoraError("dataset_invalid", "{0} line {1} is an empty record.".format(path.name, count), "Remove blank lines.")
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError:
                    raise LoraError(
                        "dataset_invalid",
                        "{0} line {1} is not valid JSON.".format(path.name, count),
                        "Fix the dataset line; every line must be one JSON object.",
                    )
                row_format = _validate_record(record, path.name, count, mask_prompt)
                if split_format is None:
                    split_format = row_format
                elif split_format != row_format:
                    raise LoraError(
                        "dataset_invalid",
                        "{0} line {1} uses {2} format, but the split starts with {3}.".format(
                            path.name, count, row_format, split_format),
                        "Use one format per split. MLX-LM chooses the format from the first row.",
                    )
    except (OSError, UnicodeError) as error:
        raise LoraError(
            "dataset_invalid",
            "The dataset could not be read: {0}".format(error),
            "Pass a readable dataset directory.",
        )
    if count == 0:
        raise LoraError(
            "dataset_invalid",
            "{0} is empty.".format(path.name),
            "Provide at least one training example.",
        )
    return {"examples": count, "sha256": digest.hexdigest(), "path": str(path), "format": split_format}


def _validate_record(record, name, line, mask_prompt):
    location = "{0} line {1}".format(name, line)
    formats = 'Use {"text": ...}, {"messages": [...]}, or {"prompt": ..., "completion": ...}.'
    if not isinstance(record, dict):
        raise LoraError("dataset_invalid", location + " must be a JSON object.", formats)
    # Match MLX-LM's format precedence when a row contains multiple field names.
    if "prompt" in record and "completion" in record:
        if all(isinstance(record[key], str) and record[key].strip() for key in ("prompt", "completion")):
            return "completion"
        raise LoraError("dataset_invalid", location + " needs nonempty prompt and completion strings.", formats)
    if "messages" in record:
        messages = record["messages"]
        if not isinstance(messages, list) or not messages:
            raise LoraError("dataset_invalid", location + " needs a nonempty messages array.", formats)
        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)
            ):
                raise LoraError(
                    "dataset_invalid",
                    "{0} line {1} has a malformed message.".format(name, line),
                    "Each message needs string role and content fields.",
                )
        if mask_prompt and (len(messages) < 2 or messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip()):
            raise LoraError("dataset_invalid", location + " needs a prompt and a final assistant answer for prompt masking.",
                            "End each conversation with the answer or label to train on.")
        return "messages"
    text = record.get("text")
    if ("prompt" in record) != ("completion" in record) and "text" not in record:
        raise LoraError("dataset_invalid", location + " needs both prompt and completion fields.", formats)
    if isinstance(text, str) and text.strip():
        if mask_prompt:
            raise LoraError("dataset_invalid", location + " uses raw text, which cannot be prompt-masked.",
                            "Use prompt and completion pairs or messages ending in an assistant answer.")
        return "text"
    raise LoraError("dataset_invalid", location + " needs a supported training format.", formats)


def _normalize_lora_keys(lora_keys):
    if lora_keys is None:
        return None
    if isinstance(lora_keys, str):
        raw_keys = [item.strip() for item in lora_keys.split(",")]
    elif isinstance(lora_keys, (list, tuple)):
        if any(not isinstance(item, str) for item in lora_keys):
            raise LoraError(
                "invalid_arguments",
                "lora-keys entries must be module name strings.",
                "Pass allowlisted module names via --lora-keys.",
            )
        raw_keys = [item.strip() for item in lora_keys]
    else:
        raise LoraError(
            "invalid_arguments",
            "lora-keys must be a comma-separated string or list of module names.",
            "Pass allowlisted module names via --lora-keys.",
        )
    if not raw_keys or any(not item for item in raw_keys):
        raise LoraError(
            "invalid_arguments",
            "lora-keys must contain at least one non-empty module name.",
            "Pass allowlisted module names via --lora-keys.",
        )
    normalized = []
    seen = set()
    for item in raw_keys:
        if item not in ALLOWED_LORA_KEYS:
            raise LoraError(
                "invalid_arguments",
                "lora-keys contains an unsupported module name: {0}".format(item),
                "Choose module names from the supported LoRA target allowlist.",
            )
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    return normalized


def _validate_hyperparameters(
    iters,
    batch_size,
    learning_rate,
    num_layers,
    *,
    lora_rank=None,
    lora_alpha=None,
    lora_keys=None,
    grad_checkpoint=False,
    max_seq_length=None,
):
    if not isinstance(iters, int) or isinstance(iters, bool) or not ITERS_MIN <= iters <= ITERS_MAX:
        raise LoraError(
            "invalid_arguments",
            "iters must be between {0} and {1}.".format(ITERS_MIN, ITERS_MAX),
            "Pass a bounded --iters value.",
        )
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not BATCH_MIN <= batch_size <= BATCH_MAX:
        raise LoraError(
            "invalid_arguments",
            "batch-size must be between {0} and {1}.".format(BATCH_MIN, BATCH_MAX),
            "Pass a bounded --batch-size value.",
        )
    if (
        not isinstance(learning_rate, (int, float))
        or isinstance(learning_rate, bool)
        or not LR_MIN <= float(learning_rate) <= LR_MAX
    ):
        raise LoraError(
            "invalid_arguments",
            "learning-rate must be between {0} and {1}.".format(LR_MIN, LR_MAX),
            "Pass a bounded --learning-rate value.",
        )
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or not LAYERS_MIN <= num_layers <= LAYERS_MAX:
        raise LoraError(
            "invalid_arguments",
            "num-layers must be between {0} and {1}.".format(LAYERS_MIN, LAYERS_MAX),
            "Pass a bounded --num-layers value (-1 trains all layers).",
        )
    if lora_rank is not None:
        if type(lora_rank) is not int or not LORA_RANK_MIN <= lora_rank <= LORA_RANK_MAX:
            raise LoraError(
                "invalid_arguments",
                "lora-rank must be between {0} and {1}.".format(LORA_RANK_MIN, LORA_RANK_MAX),
                "Pass a bounded --lora-rank integer.",
            )
    if lora_alpha is not None:
        if (
            not isinstance(lora_alpha, (int, float))
            or isinstance(lora_alpha, bool)
            or not math.isfinite(float(lora_alpha))
            or float(lora_alpha) <= 0
        ):
            raise LoraError(
                "invalid_arguments",
                "lora-alpha must be a finite number greater than 0.",
                "Pass a positive --lora-alpha value.",
            )
    if type(grad_checkpoint) is not bool:
        raise LoraError(
            "invalid_arguments",
            "grad-checkpoint must be a boolean flag.",
            "Pass --grad-checkpoint as a flag.",
        )
    if max_seq_length is not None:
        if type(max_seq_length) is not int or not MAX_SEQ_LENGTH_MIN <= max_seq_length <= MAX_SEQ_LENGTH_MAX:
            raise LoraError(
                "invalid_arguments",
                "max-seq-length must be between {0} and {1}.".format(MAX_SEQ_LENGTH_MIN, MAX_SEQ_LENGTH_MAX),
                "Pass a bounded --max-seq-length integer.",
            )
    return _normalize_lora_keys(lora_keys)


def _training_base_identity(snapshot):
    from .backends import BackendError, load_manifests, load_registries, lookup
    from .jit_serve import model_fingerprint
    from .taxonomy import classify, read_config_type

    model_type, keys = read_config_type(snapshot)
    if not model_type:
        raise LoraError("model_config_unavailable", "Training needs a readable local config.json with model_type.",
                        "Choose a complete cached base model, then preview again.")
    if classify("", model_type=model_type, config_keys=keys, local=True)["type"] == "speculative_draft":
        raise LoraError("unsupported_training_model", "A speculative drafter is not a standalone training base.",
                        "Choose the complete target language model instead.")
    try:
        manifests = {"mlx-lm": load_manifests()["mlx-lm"]}
        registries = load_registries(manifests)
        hits = lookup(model_type, manifests, registries)
    except (BackendError, OSError, ValueError, KeyError) as error:
        raise LoraError("training_backend_unavailable", "The MLX-LM model registry could not be read.",
                        "Restore the declared MLX-LM backend before previewing training.") from error
    if not hits:
        raise LoraError("unsupported_training_model", "MLX-LM does not declare the {0} model architecture.".format(model_type),
                        "Choose a cached language-model base recognized by MLX-LM; other backends are not used for text LoRA.")
    return {"path": str(snapshot), "revision": snapshot.name, "fingerprint": model_fingerprint(snapshot),
            "model_type": model_type, "loader": hits[0]["module"], "registry_source": registries["mlx-lm"]["source"]}


def plan_lora(repo, data, iters=ITERS_DEFAULT, batch_size=BATCH_DEFAULT,
              learning_rate=LR_DEFAULT, num_layers=LAYERS_DEFAULT, out=None, hf_cache=None, *,
              mask_prompt=False, lora_rank=None, lora_alpha=None, lora_keys=None,
              grad_checkpoint=False, max_seq_length=None):
    """Validate inputs and render the exact training plan; side-effect free."""
    if not isinstance(repo, str) or not _MODEL.fullmatch(repo):
        raise LoraError(
            "invalid_repo",
            "lora requires a safe publisher/model base identifier.",
            "Pass --repo as publisher/model exactly as it appears in the Hugging Face cache.",
        )
    normalized_keys = _validate_hyperparameters(
        iters,
        batch_size,
        learning_rate,
        num_layers,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_keys=lora_keys,
        grad_checkpoint=grad_checkpoint,
        max_seq_length=max_seq_length,
    )
    dataset = validate_dataset(data, mask_prompt=mask_prompt)
    if not dataset["valid_lines"]:
        raise LoraError(
            "validation_required", "Training requires a nonempty valid.jsonl validation set.",
            "Provide separate training and validation examples; the MLX-LM trainer requires both splits.",
        )
    for filename, key in (("train.jsonl", "train_lines"), ("valid.jsonl", "valid_lines")):
        if dataset[key] < batch_size:
            raise LoraError(
                "dataset_too_small",
                "{0} has {1} examples, fewer than batch-size {2}.".format(filename, dataset[key], batch_size),
                "Reduce --batch-size or add examples to this split, then preview again.",
            )
    from .convert import cached_snapshot
    snapshot = cached_snapshot(repo, hf_cache)
    base = _training_base_identity(snapshot) if snapshot else None
    if out is None:
        out = "{0}-lora".format(repo.split("/", 1)[1])
    out = str(Path(out).expanduser().absolute())
    lora_parameters = {}
    if lora_rank is not None:
        lora_parameters["rank"] = lora_rank
    if lora_alpha is not None:
        rank_for_scale = lora_rank if lora_rank is not None else LORA_ALPHA_DEFAULT_RANK
        lora_parameters["scale"] = float(lora_alpha) / float(rank_for_scale)
    if normalized_keys is not None:
        lora_parameters["keys"] = list(normalized_keys)
    plan = {
        "repo": repo,
        "base_identity": base,
        "data": str(data),
        "iters": iters,
        "batch_size": batch_size,
        "learning_rate": float(learning_rate),
        "num_layers": num_layers,
        "mask_prompt": mask_prompt,
        "grad_checkpoint": grad_checkpoint,
        "out": str(out),
        "dataset": dataset,
        "argv": [
            EXECUTABLE,
            "--model", repo,
            "--train",
            "--data", str(data),
            "--iters", str(iters),
            "--batch-size", str(batch_size),
            "--learning-rate", repr(float(learning_rate)),
            "--num-layers", str(num_layers),
            "--adapter-path", str(out),
        ],
    }
    if lora_rank is not None:
        plan["lora_rank"] = lora_rank
    if lora_alpha is not None:
        plan["lora_alpha"] = float(lora_alpha)
    if normalized_keys is not None:
        plan["lora_keys"] = list(normalized_keys)
    if max_seq_length is not None:
        plan["max_seq_length"] = max_seq_length
    if lora_parameters:
        plan["lora_config"] = {"lora_parameters": lora_parameters}
    if mask_prompt:
        plan["argv"].append("--mask-prompt")
    if grad_checkpoint:
        plan["argv"].append("--grad-checkpoint")
    if max_seq_length is not None:
        plan["argv"].extend(["--max-seq-length", str(max_seq_length)])
    canonical = json.dumps(
        {key: plan[key] for key in sorted(plan) if key != "preview_hash"},
        sort_keys=True, separators=(",", ":"),
    )
    plan["preview_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return plan


def _receipt_filename(plan):
    return "{0}-lora.json".format(plan["repo"].split("/", 1)[1])


def require_preview_hash(plan, preview_hash):
    if not preview_hash:
        raise LoraError(
            "preview_hash_required",
            "--confirm requires the hash from a reviewed lora preview.",
            "Run lora start without --confirm, inspect the plan, then pass --preview-hash.",
        )
    if preview_hash != plan["preview_hash"]:
        raise LoraError(
            "preview_stale",
            "The supplied preview hash does not match this lora plan.",
            "Re-run lora start without --confirm and review the fresh plan.",
        )


def start_lora(plan, receipts_dir=None, confirm=False, preview_hash=None,
               which=None, model_present=None, spawn=None, now=_utc_now,
               pid_alive=None, pid_command=None, *, compute_lease=None):
    """Execute a reviewed training plan; the only mutating entry point."""
    from .serve import _default_which
    from .training_runner import launch_training

    which = which or _default_which
    use_default_alive = pid_alive is None or pid_alive is _pid_alive
    pid_alive = pid_alive or _pid_alive
    command_probe = pid_command or (_pid_command if use_default_alive else None)
    root = receipts_root(receipts_dir, LORA_RECEIPT_KIND)

    if not confirm:
        return {"status": "preview", "plan": plan, "requires_confirmation": True}
    require_preview_hash(plan, preview_hash)
    if which(EXECUTABLE) is None:
        raise LoraError(
            "runtime_not_installed",
            "The {0} executable is not installed.".format(EXECUTABLE),
            "Install mlx-lm yourself (pip install mlx-lm); lora never installs runtimes.",
        )
    if model_present is not None and not model_present(plan["repo"]):
        raise LoraError(
            "model_not_local",
            "The base model is not present in the local Hugging Face cache.",
            "Download it with the runtime's own pull command first; lora never downloads.",
        )
    if Path(plan["out"]).exists():
        raise LoraError(
            "output_exists",
            "The adapter output path already exists: {0}".format(plan["out"]),
            "Pick a fresh --out path; lora never overwrites.",
        )
    for receipt_path in sorted(root.glob("*.json")) if root.is_dir() else []:
        existing = _read_receipt(receipt_path, LORA_RECEIPT_KIND)
        if existing is None or existing.get("completed_at"):
            continue
        if pid_alive(existing["pid"]):
            if command_probe is not None:
                command = command_probe(existing["pid"])
                model_token = (
                    existing["base_identity"]["path"]
                    if isinstance(existing.get("base_identity"), dict) and existing["base_identity"].get("path")
                    else existing["repo"]
                )
                if not _argv_matches(
                    {"argv": existing["argv"], "port": None, "repo": None, "path": model_token},
                    command,
                    require_port=False,
                ):
                    continue
            raise LoraError(
                "job_in_progress",
                "A lora job is still running (pid {0}).".format(existing["pid"]),
                "Wait for it to finish (lora status) before starting another.",
            )

    root.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    name = "{0}-{1}-lora".format(plan["repo"].split("/", 1)[1], run_id)
    log_path = root / (name + ".log")
    result_path = root / (name + ".result")
    if validate_dataset(plan["data"], mask_prompt=plan["mask_prompt"]) != plan["dataset"]:
        raise LoraError("preview_stale", "Dataset changed after preview.", "Review a fresh training plan.")
    if plan.get("base_identity"):
        from .jit_serve import model_fingerprint
        if model_fingerprint(plan["base_identity"]["path"]) != plan["base_identity"]["fingerprint"]:
            raise LoraError("preview_stale", "Base model changed after preview.", "Review a fresh training plan.")
    dataset_root = root / (name + ".dataset")
    _snapshot_splits(plan, dataset_root)
    argv = list(plan["argv"])
    argv[argv.index("--data") + 1] = str(dataset_root)
    if plan.get("base_identity"):
        argv[argv.index("--model") + 1] = plan["base_identity"]["path"]
    lora_config_path = None
    if plan.get("lora_config"):
        lora_config_path = root / (name + ".lora-config.json")
        lora_config_path.write_text(json.dumps(plan["lora_config"], sort_keys=True, indent=2), encoding="utf-8")
        lora_config_path.chmod(0o600)
        argv.extend(["-c", str(lora_config_path)])
    receipt = {
        "schema_version": LORA_RECEIPT_SCHEMA_VERSION,
        "kind": LORA_RECEIPT_KIND,
        "run_id": run_id,
        "runner": "training_runner" if spawn is None else "custom",
        "dataset": plan["dataset"],
        "dataset_snapshot": str(dataset_root),
        "base_identity": plan.get("base_identity"),
        "result_path": str(result_path),
        **({"lora_config_path": str(lora_config_path)} if lora_config_path is not None else {}),
        "repo": plan["repo"],
        "data": plan["data"],
        "iters": plan["iters"],
        "out": plan["out"],
        "argv": argv,
        "log_path": str(log_path),
        "started_at": now(),
        "preview_hash": plan["preview_hash"],
        "completed_at": None,
        "exit_status": None,
    }
    return launch_training(receipt, root, name + ".json", spawn, _write_receipt, compute_lease)


def _reconcile_cancellation(path, receipt, now):
    from .compute import group_members
    try:
        if group_members(receipt["pid"]):
            return "cancelling"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "cancelling"
    final = dict(receipt, completed_at=now(), exit_status="cancelled")
    if not _write_receipt(path.parent, final, path.name, expected=receipt):
        return "unknown"
    receipt.update(final)
    return "cancelled"


def status_lora(receipts_dir=None, pid_alive=_pid_alive, pid_command=_pid_command,
                now=_utc_now):
    """Cross-check lora receipts against live processes; marks exits once."""
    root = receipts_root(receipts_dir, LORA_RECEIPT_KIND)
    entries = []
    if not root.is_dir():
        return entries
    for path in sorted(root.glob("*.json")):
        receipt = _read_receipt(path, LORA_RECEIPT_KIND)
        if receipt is None:
            continue
        entry = {
            "receipt": str(path),
            "run_id": receipt.get("run_id"),
            "preview_hash": receipt.get("preview_hash"),
            "repo": receipt["repo"],
            "data": receipt.get("data"),
            "out": receipt["out"],
            "pid": receipt["pid"],
            "log_path": receipt.get("log_path"),
            "started_at": receipt.get("started_at"),
            "completed_at": receipt.get("completed_at"),
        }
        if receipt.get("completed_at"):
            entry["adapter_identity"] = receipt.get("adapter_identity")
            entry["state"] = receipt.get("exit_status") or "done"
            entries.append(entry)
            continue
        if receipt.get("cancel_requested_at"):
            entry["state"] = _reconcile_cancellation(path, receipt, now)
            entry["completed_at"] = receipt.get("completed_at")
            entries.append(entry)
            continue
        if pid_alive(receipt["pid"]):
            command = pid_command(receipt["pid"])
            entry["state"] = "running" if _argv_matches(
                {"argv": receipt["argv"], "port": None, "repo": None, "path": receipt.get("base_identity", {}).get("path") if receipt.get("base_identity") else receipt["repo"]},
                command,
                require_port=False,
            ) else "unknown"
            entries.append(entry)
            continue
        result = None
        if receipt.get("result_path"):
            try:
                candidate = Path(receipt["result_path"])
                if not candidate.is_symlink() and candidate.stat().st_size <= 4096:
                    result = json.loads(candidate.read_text())
            except (OSError, ValueError):
                pass
        if not isinstance(result, dict) or type(result.get("exit_code")) is not int:
            entry["state"] = "unknown"
            entries.append(entry)
            continue
        adapter = adapter_identity(receipt["out"]) if result["exit_code"] == 0 else None
        exit_status = "done" if result["exit_code"] == 0 and adapter else "failed"
        original = receipt.copy()
        receipt["adapter_identity"] = adapter
        receipt["process_exit_code"] = result["exit_code"]
        entry["adapter_identity"] = adapter
        receipt["completed_at"] = now()
        receipt["exit_status"] = exit_status
        if not _write_receipt(root, receipt, path.name, expected=original):
            entry.pop("adapter_identity", None)
            entry["state"] = "unknown"
            entries.append(entry)
            continue
        entry["state"] = exit_status
        entry["completed_at"] = receipt["completed_at"]
        entries.append(entry)
    return entries


def adapter_identity(output):
    """Verify adapter tensor structure and return immutable content identities."""
    root = Path(output)
    tensor = root / "adapters.safetensors"
    config = root / "adapter_config.json"
    try:
        if root.is_symlink() or tensor.is_symlink() or config.is_symlink():
            return None
        if not tensor.is_file() or not config.is_file() or config.stat().st_size > 1024 * 1024:
            return None
        from .training_artifacts import valid_tensor_file
        if not isinstance(json.loads(config.read_text()), dict) or not valid_tensor_file(tensor):
            return None
        identities = {}
        for path in (tensor, config):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            identities[path.name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
        return identities
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def stop_lora(pid, receipts_dir=None, pid_alive=_pid_alive, pid_command=_pid_command, terminate=os.killpg):
    root = receipts_root(receipts_dir, LORA_RECEIPT_KIND)
    for path in sorted(root.glob("*.json")) if root.is_dir() else []:
        receipt = _read_receipt(path, LORA_RECEIPT_KIND)
        if receipt is None or receipt["pid"] != pid or receipt.get("completed_at"):
            continue
        if receipt.get("cancel_requested_at"):
            return {"status": _reconcile_cancellation(path, receipt, _utc_now), "receipt": str(path)}
        if not pid_alive(pid):
            raise LoraError("job_not_running", "Training is no longer running.", "Refresh training status.")
        command = pid_command(pid)
        if receipt.get("runner") == "training_runner" and (
            not command or not receipt.get("result_path") or receipt["result_path"] not in command
        ):
            raise LoraError("process_mismatch", "The training run identity changed.", "Refresh training status.")
        if not _argv_matches({"argv": receipt["argv"], "port": None, "repo": None, "path": receipt.get("base_identity", {}).get("path") if receipt.get("base_identity") else receipt["repo"]},
                             command, require_port=False) or os.getpgid(pid) != pid:
            raise LoraError("process_mismatch", "The training process identity changed.", "Inspect the retained receipt before stopping it.")
        pending = dict(receipt, cancel_requested_at=_utc_now())
        if not _write_receipt(root, pending, path.name, expected=receipt):
            raise LoraError("receipt_changed", "The receipt changed during cancellation.", "Refresh training status.")
        try:
            terminate(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError:
            _write_receipt(root, receipt, path.name, expected=pending)
            raise
        return {"status": _reconcile_cancellation(path, pending, _utc_now), "receipt": str(path)}
    raise LoraError("receipt_not_found", "No active training receipt matches this PID.", "Refresh training status.")
