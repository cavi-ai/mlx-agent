"""Read a completed training receipt and recheck its local artifacts."""
import hashlib
import json
from pathlib import Path


def _unique_fields(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError("Duplicate tensor metadata field.")
    return fields


def valid_tensor_file(path):
    """Validate all byte spans using the same shape rules as expert loading."""
    from .ssd_moe_index import SAFETENSORS_DTYPE_NBYTES, SsdMoeIndexError, _parse_tensor_entry
    try:
        if path.is_symlink() or not path.is_file():
            return False
        size = path.stat().st_size
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= min(16 * 1024 * 1024, size - 8):
                return False
            raw = stream.read(length)
        if len(raw) != length or not raw.startswith(b"{"):
            return False
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        # MLX writes JSON null when the optional metadata map is absent.
        metadata = header.pop("__metadata__", None)
        if metadata is not None and (
            not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values())
        ):
            return False
        spans = []
        for key, value in header.items():
            dtype, _, offset, count = _parse_tensor_entry(
                key, value, data_base=8 + length, file_size=size, real_path=str(path))
            if dtype not in SAFETENSORS_DTYPE_NBYTES:
                return False
            spans.append((offset, count))
        end = 0
        for offset, count in sorted(spans):
            if offset != end:
                return False
            end += count
        return bool(spans) and end == size - length - 8
    except (OSError, ValueError, RecursionError, SsdMoeIndexError):
        return False


def read_trained_adapter(receipt_path):
    from .jit_serve import model_fingerprint
    from .lora import adapter_identity
    from .wiring import _MODEL

    path = Path(receipt_path).expanduser()
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("Choose a bounded local training receipt.")
    with path.open("rb") as stream:
        payload = stream.read(65537)
    if len(payload) > 65536 or path.is_symlink():
        raise ValueError("Choose a bounded local training receipt.")
    receipt = json.loads(payload)
    if (not isinstance(receipt, dict) or receipt.get("kind") != "lora"
            or receipt.get("exit_status") != "done" or type(receipt.get("pid")) is not int
            or not isinstance(receipt.get("argv"), list)):
        raise ValueError("A completed training receipt with verified adapter output is required.")
    repo = receipt.get("repo")
    if not isinstance(repo, str) or not _MODEL.fullmatch(repo):
        raise ValueError("The training receipt has no valid base model identifier.")
    output = receipt.get("out")
    if not isinstance(output, str) or not output:
        raise ValueError("The training receipt has no adapter output path.")
    adapter = Path(output).expanduser().absolute()
    identity = adapter_identity(adapter)
    if not identity or identity != receipt.get("adapter_identity"):
        raise ValueError("Adapter content no longer matches the completed training receipt.")
    base = receipt.get("base_identity")
    if not isinstance(base, dict) or not isinstance(base.get("path"), str) or not base["path"]:
        raise ValueError("This historical receipt has no pinned base identity; run a newly reviewed training job.")
    model = Path(base["path"]).expanduser().absolute()
    if not model.is_dir() or model_fingerprint(model) != base.get("fingerprint"):
        raise ValueError("The trained base-model file identity changed.")
    binding = {"training_receipt": str(path), "training_receipt_sha256": hashlib.sha256(payload).hexdigest(),
        "training_run_id": receipt.get("run_id"), "base_repo": repo, "base_path": str(model),
        "base_fingerprint": base["fingerprint"], "adapter_path": str(adapter), "adapter_identity": identity}
    return receipt, binding
