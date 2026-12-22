"""Read-only GGUF inventory: header parsing, duplicate grouping, conversion pairing.

Nothing here downloads, deletes, moves, or converts. It reads bounded GGUF
headers, groups files that describe the same model, and reports which of them
already have an MLX output. Mutating conversion lives in :mod:`mlx_agent.convert`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from pathlib import Path
from stat import S_ISREG

from .backends import QUANTIZED_BITS, CONVERSION_BITS


MAX_SCAN_FILES = 4000
MAX_METADATA_PAIRS = 512
MAX_STRING_BYTES = 8192
MAX_ARRAY_ITEMS = 1024
MAX_CONFIG_BYTES = 1024 * 1024
SIGNATURE_CHUNK_BYTES = 1024 * 1024
PROVENANCE_NAME = "mlx-converter.json"
GGUF_MAGIC = b"GGUF"
GGUF_SUFFIX = ".gguf"
SUPPORTED_GGUF_VERSIONS = (2, 3)

_SKIP_DIRECTORIES = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".tox", ".mypy_cache", ".pytest_cache", ".quarantine", ".Trash",
}
_SHARD = re.compile(r"^(?P<stem>.+?)-(?P<index>\d{5})-of-(?P<total>\d{5})$")
_QUANT_IN_NAME = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(IQ[1-4](?:_[A-Z]+)*|Q[2-8](?:_[0-9KMSL]+)*|MXFP4|TQ[12]_0|BF16|F16|F32)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Vision projectors and other companion files ship beside a base model, carry
# its general.name, and are never converted on their own.
_COMPANION_NAMES = ("mmproj", "projector")
_COMPANION_ARCHITECTURES = ("clip", "mmproj")
# llama.cpp speculative-decoding drafters: they borrow the target's embeddings
# and head, share its general.name, and run only beside it.
DRAFT_ARCHITECTURES = ("dflash", "eagle3")
_DRAFT_SUFFIXES = (".block_size", ".hyper_connection.count", ".nextn_predict_layers")
# Drafter families a bundled port converts, keyed by what marks them in the header.
_DRAFT_PORTS = (("deepseek_v4_dspark", "dflash", "dflash.hyper_connection.count"),)
# Model architectures transformers cannot load from GGUF, converted by a bundled port of the same name.
ARCHITECTURE_PORTS = {"qwen35": "qwen35"}
# The llama.cpp vision projector type each port attaches from the model's folder.
PORT_PROJECTORS = {"qwen35": "qwen3vl_merger"}
# Port-specific output widths; DSpark retains MXFP4 experts and cannot offer floating output.
GGUF_PORT_BITS = {"qwen35": CONVERSION_BITS, "deepseek_v4_dspark": QUANTIZED_BITS}
_MIN_NAME_MATCH = 6
# Trailing MLX quantization labels in folder names: Foo-MLX-4bit, Foo-4.4bpw, Foo-bf16, Foo-mxfp8.
_MLX_QUANT_SUFFIX = re.compile(
    r"[-_.](?:mlx|vq|\d+(?:\.\d+)?-?bits?|\d+(?:\.\d+)?bpw|bf16|fp16|f16|fp32|f32|mxfp[48]|nvfp4|q[2-8](?:_[0-9a-z]+)*)$",
    re.IGNORECASE,
)
# A trailing parameter count (Foo-27B, foo:27b); the architecture check tells sizes apart.
_SIZE_SUFFIX = re.compile(r"[-_.]\d+(?:\.\d+)?[bm]$", re.IGNORECASE)
# Ollama model stores: manifests (current and v2 trees) naming content-addressed blobs.
_OLLAMA_MANIFEST_TREES = ("manifests-v2", "manifests")
_OLLAMA_MEDIA = "application/vnd.ollama.image."
_OLLAMA_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MLX_STRUCTURE_KEYS = (
    "model_type", "hidden_size", "num_hidden_layers", "intermediate_size",
    "num_attention_heads", "num_key_value_heads", "vocab_size",
)
# Task types that never stand in for a generator of the same architecture.
_SEPARATE_TASKS = ("embedding", "classification")
# Dimensions GGUF headers and config.json files both record: layers, hidden width, attention heads.
_SHAPE_GGUF_SUFFIXES = (".block_count", ".embedding_length", ".attention.head_count")
_SHAPE_CONFIG_KEYS = ("num_hidden_layers", "hidden_size", "num_attention_heads")
_INTERESTING_KEYS = (
    "general.architecture",
    "general.type",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "general.name",
    "general.basename",
    "general.size_label",
    "general.file_type",
    "general.quantization_version",
    "general.parameter_count",
    "clip.projector_type",
    "clip.vision.projection_dim",
    "qwen4exp.expert_count",
    "qwen4exp.expert_feed_forward_length",
)
_STRUCTURE_SUFFIXES = (
    ".block_count",
    ".embedding_length",
    ".feed_forward_length",
    ".attention.head_count",
    ".context_length",
)

# llama.cpp LLAMA_FTYPE values that appear as general.file_type in the header.
_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0",
}

# Metadata value type tags, GGUF spec v2/v3.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = 0, 1, 2, 3, 4, 5
_FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = 6, 7, 8, 9, 10, 11, 12
_SCALARS = {
    _UINT8: ("<B", 1), _INT8: ("<b", 1), _UINT16: ("<H", 2), _INT16: ("<h", 2),
    _UINT32: ("<I", 4), _INT32: ("<i", 4), _FLOAT32: ("<f", 4), _BOOL: ("<?", 1),
    _UINT64: ("<Q", 8), _INT64: ("<q", 8), _FLOAT64: ("<d", 8),
}


_DEFAULT_ROOTS = (
    "~/.cache/huggingface/hub",
    "~/.cache/lm-studio/models",
    "~/.lmstudio/models",
    "~/models",
    "~/Models",
)


_LMSTUDIO_DEFAULT_ROOTS = ("~/.cache/lm-studio/models", "~/.lmstudio/models")
_LMSTUDIO_SETTINGS = "~/.lmstudio/settings.json"


def lmstudio_roots():
    """LM Studio model folders: its default locations and the downloads folder set in its settings."""
    candidates = list(_LMSTUDIO_DEFAULT_ROOTS)
    settings = _read_json_object(Path(_LMSTUDIO_SETTINGS).expanduser(), MAX_CONFIG_BYTES)
    if settings and isinstance(settings.get("downloadsFolder"), str) and settings["downloadsFolder"]:
        candidates.append(settings["downloadsFolder"])
    return list(dict.fromkeys(str(Path(candidate).expanduser()) for candidate in candidates))


def default_gguf_roots():
    """Well-known local weight directories that exist on this host, LM Studio's downloads folder included."""
    roots = []
    for candidate in list(_DEFAULT_ROOTS) + lmstudio_roots():
        expanded = Path(candidate).expanduser()
        if expanded.is_dir() and str(expanded) not in roots:
            roots.append(str(expanded))
    return roots


class GGUFError(RuntimeError):
    """Classified GGUF inventory failure safe to surface in a result envelope."""

    def __init__(self, code, message, remediation):
        super().__init__(message)
        self.code = code
        self.remediation = remediation


class _Truncated(ValueError):
    """The header ended before a declared field was complete."""


def _read_exactly(handle, count):
    if count < 0 or count > MAX_STRING_BYTES * MAX_ARRAY_ITEMS:
        raise _Truncated("declared length is out of bounds")
    chunk = handle.read(count)
    if len(chunk) != count:
        raise _Truncated("header ended early")
    return chunk


def _read_scalar(handle, value_type):
    layout, size = _SCALARS[value_type]
    return struct.unpack(layout, _read_exactly(handle, size))[0]


def _read_string(handle):
    length = struct.unpack("<Q", _read_exactly(handle, 8))[0]
    if length > MAX_STRING_BYTES:
        raise _Truncated("string exceeds the bounded header budget")
    return _read_exactly(handle, length).decode("utf-8", "replace")


def _read_value(handle, value_type, depth=0):
    if value_type in _SCALARS:
        return _read_scalar(handle, value_type)
    if value_type == _STRING:
        return _read_string(handle)
    if value_type == _ARRAY and depth == 0:
        item_type = struct.unpack("<I", _read_exactly(handle, 4))[0]
        count = struct.unpack("<Q", _read_exactly(handle, 8))[0]
        if item_type == _STRING:
            # Tokenizer vocabularies are huge and never inventory-relevant.
            return {"array": "string", "count": count, "skipped": True}
        if item_type not in _SCALARS:
            raise _Truncated("unsupported nested array element")
        _layout, size = _SCALARS[item_type]
        if count > MAX_ARRAY_ITEMS:
            handle.seek(count * size, os.SEEK_CUR)
            return {"array": item_type, "count": count, "skipped": True}
        return [_read_scalar(handle, item_type) for _ in range(count)]
    raise _Truncated("unsupported metadata value type")


def _skip_value(handle, value_type):
    """Consume a value we do not keep, without materializing it."""
    if value_type in _SCALARS:
        handle.seek(_SCALARS[value_type][1], os.SEEK_CUR)
        return
    if value_type == _STRING:
        length = struct.unpack("<Q", _read_exactly(handle, 8))[0]
        if length > MAX_STRING_BYTES * MAX_ARRAY_ITEMS:
            raise _Truncated("string exceeds the bounded header budget")
        handle.seek(length, os.SEEK_CUR)
        return
    if value_type != _ARRAY:
        raise _Truncated("unsupported metadata value type")
    item_type = struct.unpack("<I", _read_exactly(handle, 4))[0]
    count = struct.unpack("<Q", _read_exactly(handle, 8))[0]
    if item_type in _SCALARS:
        handle.seek(_SCALARS[item_type][1] * count, os.SEEK_CUR)
        return
    if item_type != _STRING:
        raise _Truncated("unsupported nested array element")
    # Tokenizer metadata can contain millions of strings. Advance across
    # complete length fields in the existing file buffer before seeking.
    unpack_length = struct.Struct("<Q").unpack_from
    while count:
        buffer = handle.peek(8)
        last_prefix = len(buffer) - 8
        offset = 0
        while count and offset <= last_prefix:
            offset += 8 + unpack_length(buffer, offset)[0]
            count -= 1
        if not offset:
            offset = unpack_length(_read_exactly(handle, 8))[0]
            count -= 1
        handle.seek(offset, os.SEEK_CUR)


def _keep(key):
    if key in _INTERESTING_KEYS:
        return True
    return any(key.endswith(suffix) for suffix in _STRUCTURE_SUFFIXES + _DRAFT_SUFFIXES)


def read_gguf_header(path, include_tensors=False):
    """Parse the bounded metadata header of one GGUF file.

    With include_tensors, also read bounded tensor descriptors and their data
    offset without reading tensor payloads.

    Returns a dict with ``version``, ``tensor_count`` and the inventory-relevant
    ``metadata`` subset, or raises :class:`GGUFError` for anything unreadable.
    """
    location = Path(path)
    try:
        with location.open("rb") as handle:
            if _read_exactly(handle, 4) != GGUF_MAGIC:
                raise GGUFError(
                    "not_gguf",
                    "{0} does not start with the GGUF magic bytes.".format(location.name),
                    "Point the scan at real GGUF weights; the file may be a partial download.",
                )
            version = struct.unpack("<I", _read_exactly(handle, 4))[0]
            if version not in SUPPORTED_GGUF_VERSIONS:
                raise GGUFError(
                    "unsupported_gguf_version",
                    "GGUF version {0} is not supported.".format(version),
                    "Only GGUF v2 and v3 headers are parsed; re-export the model with a current llama.cpp.",
                )
            tensor_count = struct.unpack("<Q", _read_exactly(handle, 8))[0]
            pair_count = struct.unpack("<Q", _read_exactly(handle, 8))[0]
            metadata = {}
            for _ in range(min(pair_count, MAX_METADATA_PAIRS)):
                key = _read_string(handle)
                value_type = struct.unpack("<I", _read_exactly(handle, 4))[0]
                if _keep(key) or (include_tensors and key == "general.alignment"):
                    metadata[key] = _read_value(handle, value_type)
                else:
                    _skip_value(handle, value_type)
            tensors = []
            if include_tensors:
                if pair_count > MAX_METADATA_PAIRS or not 0 < tensor_count <= 100000:
                    raise _Truncated("unbounded tensor header")
                for _ in range(tensor_count):
                    name = _read_string(handle)
                    rank = struct.unpack("<I", _read_exactly(handle, 4))[0]
                    if not 1 <= rank <= 4:
                        raise _Truncated("invalid tensor rank")
                    shape = [struct.unpack("<Q", _read_exactly(handle, 8))[0] for _ in range(rank)]
                    if any(not 0 < dimension <= 2**31 for dimension in shape):
                        raise _Truncated("invalid tensor dimensions")
                    kind, offset = struct.unpack("<IQ", _read_exactly(handle, 12))
                    tensors.append({"name": name, "shape": shape, "type": kind, "offset": offset})
                    if handle.tell() > 64 * 1024 * 1024:
                        raise _Truncated("oversized tensor header")
                alignment = metadata.get("general.alignment", 32)
                if type(alignment) is not int or not 0 < alignment <= 4096 or alignment & (alignment - 1):
                    raise _Truncated("invalid tensor alignment")
                tensor_data_offset = (handle.tell() + alignment - 1) // alignment * alignment
    except (_Truncated, struct.error) as error:
        raise GGUFError(
            "gguf_header_unreadable",
            "{0} has a truncated or malformed GGUF header.".format(location.name),
            "Re-download the file; a truncated shard cannot be converted.",
        ) from error
    except OSError as error:
        raise GGUFError(
            "gguf_unreadable",
            "{0} could not be read.".format(location.name),
            "Check the path and its permissions, then rerun the scan.",
        ) from error
    result = {
        "version": version,
        "tensor_count": tensor_count,
        "metadata_pairs": pair_count,
        "metadata": metadata,
    }
    if include_tensors:
        result.update(tensors=tensors, tensor_data_offset=tensor_data_offset)
    return result


def file_signature(path, chunk_bytes=SIGNATURE_CHUNK_BYTES):
    """Cheap content signature: size plus the head and tail of the file.

    Full digests of multi-gigabyte weights are not worth their I/O. Two files
    that agree on size, head and tail are treated as the same bytes.
    """
    location = Path(path)
    size = location.stat().st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))
    with location.open("rb") as handle:
        digest.update(handle.read(chunk_bytes))
        if size > chunk_bytes * 2:
            handle.seek(-chunk_bytes, os.SEEK_END)
            digest.update(handle.read(chunk_bytes))
    return digest.hexdigest()


def _normalize_stem(stem):
    shard = _SHARD.match(stem)
    if shard:
        stem = shard.group("stem")
    without_quant = _QUANT_IN_NAME.sub("", stem)
    cleaned = re.sub(r"[^a-z0-9]+", "-", without_quant.lower()).strip("-")
    return cleaned or stem.lower()


def _quantization(metadata, stem):
    file_type = metadata.get("general.file_type")
    if isinstance(file_type, int) and file_type in _FILE_TYPES:
        return _FILE_TYPES[file_type]
    match = _QUANT_IN_NAME.search(stem)
    if match:
        return match.group(1).upper()
    return "unknown"


def _structure(metadata, tensor_count):
    architecture = metadata.get("general.architecture")
    fields = [str(architecture), str(tensor_count)]
    for suffix in _STRUCTURE_SUFFIXES:
        key = "{0}{1}".format(architecture, suffix)
        fields.append(str(metadata.get(key)))
    return hashlib.sha256("|".join(fields).encode("utf-8")).hexdigest()[:16]


def _shape(architecture, layers, width, heads):
    """A fingerprint of a model's architecture and size that is the same in every format, else None."""
    if not isinstance(architecture, str) or not architecture:
        return None
    if not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in (layers, width, heads)):
        return None
    family = re.sub(r"[^a-z0-9]", "", architecture.lower())
    return hashlib.sha256("{0}|{1}|{2}|{3}".format(family, layers, width, heads).encode("utf-8")).hexdigest()[:16]


def _gguf_shape(metadata):
    architecture = metadata.get("general.architecture")
    layers, width, heads = (metadata.get("{0}{1}".format(architecture, suffix)) for suffix in _SHAPE_GGUF_SUFFIXES)
    predicted = metadata.get("{0}.nextn_predict_layers".format(architecture))
    if isinstance(layers, int) and isinstance(predicted, int) and 0 < predicted < layers:
        # block_count includes the multi-token-prediction blocks; config.json counts them apart.
        layers -= predicted
    return _shape(architecture, layers, width, heads)


def _config_shape(value):
    """The :func:`_shape` of a config.json object, read from its text_config when it has one."""
    if not isinstance(value, dict):
        return None
    nested = value.get("text_config") if isinstance(value.get("text_config"), dict) else {}
    layers, width, heads = (value.get(key, nested.get(key)) for key in _SHAPE_CONFIG_KEYS)
    return _shape(value.get("model_type", nested.get("model_type")), layers, width, heads)


def _prediction_only(metadata, architecture, tensor_count):
    """A multi-token-prediction export: llama.cpp's nextn block without the layers it predicts from."""
    layers = metadata.get("{0}.nextn_predict_layers".format(architecture))
    blocks = metadata.get("{0}.block_count".format(architecture))
    counts = [value for value in (layers, blocks) if isinstance(value, int) and not isinstance(value, bool)]
    return len(counts) == 2 and layers > 0 and tensor_count < blocks


def _draft(metadata, architecture, tensor_count):
    """Drafter facts for a speculative-decoding GGUF, else None; ``port`` is set when one converts it."""
    if str(architecture).lower() not in DRAFT_ARCHITECTURES and not _prediction_only(metadata, architecture, tensor_count):
        return None
    port = next((name for name, arch, key in _DRAFT_PORTS if arch == str(architecture).lower() and key in metadata), None)
    block_size = metadata.get("{0}.block_size".format(architecture))
    return {
        "port": port,
        "target": metadata.get("general.name") or metadata.get("general.basename"),
        "block_size": block_size if isinstance(block_size, int) and not isinstance(block_size, bool) else None,
    }


def conversion_bits(entry):
    """The bit widths a GGUF entry converts at; none for companions and drafters no port converts."""
    draft = entry.get("draft")
    port = draft.get("port") if draft is not None else entry.get("port")
    if port is not None:
        return list(GGUF_PORT_BITS.get(port, ()))
    if draft is not None or entry.get("companion") or not entry.get("readable"):
        return []
    return list(CONVERSION_BITS)


def describe_gguf(path, signature=True):
    """Build one inventory entry for a GGUF file. Never raises for bad headers."""
    location = Path(path)
    try:
        stat = location.stat()
    except OSError as error:
        raise GGUFError(
            "gguf_unreadable",
            "{0} could not be read.".format(location.name),
            "Check the path and its permissions, then rerun the scan.",
        ) from error
    stem = location.stem
    shard = _SHARD.match(stem)
    entry = {
        "path": str(location),
        "name": location.name,
        "bytes": stat.st_size,
        "modified_at": int(stat.st_mtime),
        "shard": None if shard is None else {
            "index": int(shard.group("index")),
            "total": int(shard.group("total")),
        },
        "model_key": _normalize_stem(stem),
        "architecture": None,
        "quantization": "unknown",
        "parameters": None,
        "structure": None,
        "shape": None,
        "signature": None,
        "companion": any(token in stem.lower() for token in _COMPANION_NAMES),
        "draft": None,
        "port": None,
        "q_bits": [],
        "readable": True,
        "error": None,
    }
    try:
        header = read_gguf_header(location)
    except GGUFError as error:
        entry["readable"] = False
        entry["error"] = {"code": error.code, "message": str(error)}
        return entry
    metadata = header["metadata"]
    name = metadata.get("general.name") or metadata.get("general.basename")
    entry["architecture"] = metadata.get("general.architecture")
    entry["companion"] = (
        any(token in stem.lower() for token in _COMPANION_NAMES)
        or str(metadata.get("general.type") or "").lower() == "mmproj"
        or str(entry["architecture"]).lower() in _COMPANION_ARCHITECTURES
    )
    identity = {
        "artifact_kind": metadata.get("general.type"),
        "declared_size": metadata.get("general.size_label"),
        "base_model_name": metadata.get("general.base_model.0.name"),
        "base_model_repo": metadata.get("general.base_model.0.repo_url"),
        "projector_type": metadata.get("clip.projector_type"),
        "projector_width": metadata.get("clip.vision.projection_dim"),
    }
    entry["identity"] = {key: value for key, value in identity.items() if value is not None}
    entry["quantization"] = _quantization(metadata, stem)
    entry["structure"] = _structure(metadata, header["tensor_count"])
    entry["shape"] = _gguf_shape(metadata)
    entry["tensor_count"] = header["tensor_count"]
    parameters = metadata.get("general.parameter_count")
    if isinstance(parameters, int) and not isinstance(parameters, bool):
        entry["parameters"] = parameters
    if isinstance(name, str) and name:
        entry["model_key"] = _normalize_stem(name)
    entry["draft"] = _draft(metadata, entry["architecture"], header["tensor_count"])
    if entry["draft"] is not None:
        # A drafter carries its target's name; keep it out of the target's duplicate group.
        entry["model_key"] += "-draft"
    elif not entry["companion"]:
        entry["port"] = ARCHITECTURE_PORTS.get(str(entry["architecture"]).lower())
    entry["q_bits"] = conversion_bits(entry)
    if signature:
        try:
            entry["signature"] = file_signature(location)
        except OSError:
            entry["signature"] = None
    return entry


def find_projector(path, port):
    """The single vision projector beside ``path`` that ``port`` attaches, else None.

    It must be the projector type the port reads and project to the model's
    embedding width; none or several candidates leave the model text-only.
    """
    projector_type = PORT_PROJECTORS.get(port)
    location = Path(path)
    if projector_type is None:
        return None
    try:
        metadata = read_gguf_header(location)["metadata"]
        siblings = sorted(location.parent.iterdir())
    except (GGUFError, OSError):
        return None
    width = metadata.get("{0}.embedding_length".format(metadata.get("general.architecture")))
    matches = []
    for sibling in siblings:
        if sibling == location or sibling.suffix.lower() != GGUF_SUFFIX or not sibling.is_file():
            continue
        try:
            candidate = read_gguf_header(sibling)["metadata"]
        except (GGUFError, OSError):
            continue
        if (candidate.get("general.architecture") == "clip" and candidate.get("clip.projector_type") == projector_type
                and candidate.get("clip.vision.projection_dim") == width):
            matches.append(sibling)
    if len(matches) != 1:
        return None
    return {"path": str(matches[0]), "name": matches[0].name, "bytes": matches[0].stat().st_size}


def _scan_error(error, errors):
    if errors is not None:
        item = {"path": str(error.filename or ""), "message": str(error)}
        if item not in errors:
            errors.append(item)


def _readable_root(base, errors):
    try:
        with os.scandir(base):
            pass
        return True
    except OSError as error:
        _scan_error(error, errors)
        return False


def _iter_files(roots, suffix, limit=MAX_SCAN_FILES, errors=None):
    seen = set()
    for root in roots:
        base = Path(root).expanduser()
        if not _readable_root(base, errors):
            continue
        boundary = base.resolve()
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False, onerror=lambda error: _scan_error(error, errors)):
            if suffix == ".gguf" and "strata-model.json" in filenames:
                from .strata_runtime import StrataError, read_model
                try:
                    read_model(Path(dirpath))
                except StrataError:
                    pass
                else:
                    dirnames[:] = []
                    continue
            dirnames[:] = sorted(
                name for name in dirnames
                if name not in _SKIP_DIRECTORIES and not name.startswith(".")
            )
            for filename in sorted(filenames):
                if not filename.lower().endswith(suffix):
                    continue
                location = Path(dirpath) / filename
                try:
                    resolved = location.resolve()
                    if not resolved.is_relative_to(boundary):
                        continue
                except OSError:
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                yield location
                if len(seen) >= limit:
                    return


def scan_gguf(roots, signature=True, limit=MAX_SCAN_FILES, errors=None):
    """Inventory every GGUF file beneath the configured roots."""
    entries = []
    for location in _iter_files(roots, GGUF_SUFFIX, limit, errors=errors):
        try:
            entries.append(describe_gguf(location, signature=signature))
        except GGUFError:
            continue
    entries.sort(key=lambda entry: entry["path"])
    return entries


def read_provenance(directory):
    """Read an MLX output's converter provenance marker, if it has one."""
    location = Path(directory) / PROVENANCE_NAME
    try:
        value = json.loads(location.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("source"), dict):
        return None
    return value


def _mlx_config(directory):
    """Return the MLX marker for a model directory, or None if it is not one.

    A directory only counts as an MLX output when its ``config.json`` carries a
    ``quantization`` block (what ``mlx_lm.convert -q`` writes) or when this tool
    left a provenance marker. Plain PyTorch checkpoints in the Hugging Face
    cache also hold ``config.json`` and safetensors, and must not be mistaken
    for conversions.
    """
    location = Path(directory) / "config.json"
    try:
        if location.stat().st_size > MAX_CONFIG_BYTES:
            return None
        value = json.loads(location.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict):
        return None
    quantization = value.get("quantization")
    if not isinstance(quantization, dict):
        return None
    return {
        "bits": quantization.get("bits"),
        "group_size": quantization.get("group_size"),
        "model_type": value.get("model_type"),
    }


def _mlx_community_snapshot(directory):
    """A Hugging Face cache snapshot of an mlx-community repository: MLX weights even when unquantized (bf16)."""
    parts = Path(directory).parts
    return len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--mlx-community--")


def _component_weights(directory):
    """A converter that saves per-component folders (mflux) lists them in config.json ``components``."""
    try:
        value = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    names = value.get("components") if isinstance(value, dict) else None
    if not isinstance(names, list) or not names or not all(
        isinstance(name, str) and name and "/" not in name and name not in (".", "..") for name in names
    ):
        return False
    if value.get("model_type") == "qwen_image_21" and value.get("max_references") and "processor" in names:
        # Earlier reference-enabled conversions listed the weightless image processor here.
        if not Path(directory, "processor", "preprocessor_config.json").is_file():
            return False
        names = [name for name in names if name != "processor"]
        if not names:
            return False
    return all(any(Path(directory, name).glob("*.safetensors")) for name in names)


def _mlx_output_markers(directory, filenames):
    # Cache weight symlinks must still point to files.
    if not any(name.endswith(".safetensors") and (directory / name).is_file() for name in filenames) \
            and not _component_weights(directory):
        return None
    provenance = read_provenance(directory)
    marker = _mlx_config(directory)
    if provenance is None and marker is None and not _mlx_community_snapshot(directory):
        return None
    return provenance, marker


def scan_mlx_outputs(roots, limit=MAX_SCAN_FILES, errors=None):
    """Inventory MLX model directories beneath the configured roots."""
    outputs = []
    seen = set()
    for root in roots:
        base = Path(root).expanduser()
        if not _readable_root(base, errors):
            continue
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False, onerror=lambda error: _scan_error(error, errors)):
            dirnames[:] = sorted(
                name for name in dirnames
                if name not in _SKIP_DIRECTORIES and not name.startswith(".")
            )
            if "config.json" not in filenames:
                continue
            directory = Path(dirpath)
            if "strata-model.json" in filenames:
                from .strata_runtime import StrataError, read_model
                try:
                    profile = read_model(directory)
                except StrataError:
                    continue
                resolved = directory.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    try:
                        shape = _gguf_shape(read_gguf_header(profile["gguf"])["metadata"])
                    except GGUFError:
                        shape = None
                    outputs.append({"path": str(directory), "name": directory.name,
                                    "model_key": _normalize_stem(directory.name), "quantization": None,
                                    "provenance": None, "runtime": "strata", "format": "gguf",
                                    "weight_bytes": profile["weight_bytes"], "shape": shape, "repo": None})
                dirnames[:] = []
                if len(seen) >= limit:
                    return sorted(outputs, key=lambda item: item["path"])
                continue
            markers = _mlx_output_markers(directory, filenames)
            if markers is None:
                continue
            provenance, marker = markers
            try:
                resolved = directory.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            dirnames[:] = []
            precision = None
            if provenance and provenance.get("q_bits") in (16, 32) and marker is None:
                bits = provenance["q_bits"]
                source = provenance.get("source") or {}
                explicit_float = source.get("kind") == "gguf" or (provenance.get("tool") == "mlx-agent.convert" and provenance.get("backend") == "mlx-lm")
                precision = "FP%d" % bits if explicit_float else "Unquantized"
            outputs.append({
                "precision": precision,
                "path": str(directory),
                "name": directory.name,
                "model_key": _normalize_stem(directory.name),
                "quantization": marker,
                "provenance": provenance,
                "shape": _config_shape(_read_json_object(directory / "config.json", MAX_CONFIG_BYTES)),
                "repo": _hf_repo(directory),
            })
            if len(seen) >= limit:
                return sorted(outputs, key=lambda item: item["path"])
    return sorted(outputs, key=lambda item: item["path"])


def _output_matches(entry, output):
    provenance = output.get("provenance") or {}
    source = provenance.get("source") or {}
    if entry.get("signature") and source.get("signature") == entry["signature"]:
        return "provenance"
    if source.get("path") == entry["path"]:
        return "provenance"
    key = entry["model_key"]
    if len(key) < _MIN_NAME_MATCH:
        return None
    candidate = output["model_key"]
    if candidate == key or candidate.startswith(key + "-"):
        return "name"
    return None


def _attached_projector(output):
    provenance = output.get("provenance") or {}
    projector = (provenance.get("source") or {}).get("projector")
    return projector if isinstance(projector, dict) else provenance.get("projector")


def _projector_identity(projector):
    signature = projector.get("signature")
    if not isinstance(signature, str) or not signature:
        signature = None
    path = projector.get("path")
    if isinstance(path, str) and path:
        try:
            return signature, Path(path).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            pass
    return signature, None


def _projector_matches(current, recorded):
    signature, path = current
    recorded_signature, recorded_path = recorded
    if signature is not None and recorded_signature is not None:
        return signature == recorded_signature
    return path is not None and path == recorded_path


def _receipt_has_output(receipt, directory):
    try:
        if receipt.get("require_completion"):
            if not receipt.get("completed_at") or receipt.get("exit_status") != "done":
                return False
            from .convert import _check_completed_output
            _check_completed_output(receipt)
            return True
        return (receipt.get("exit_status") != "failed" and (directory / "config.json").is_file()
                and _mlx_output_markers(directory, os.listdir(directory)) is not None)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False


def _pair_companion(entry, projector_outputs, projector_receipts):
    """A projector is converted once its base model's conversion attached it to an output."""
    identity = _projector_identity(entry)
    matches = [out for projector, out in projector_outputs if _projector_matches(identity, projector)]
    receipts = [out for projector, out in projector_receipts if _projector_matches(identity, projector)]
    evidence = "provenance" if matches else "receipt" if receipts else "companion"
    matches.extend(receipts)
    return dict(entry, status="converted" if matches else "companion", outputs=sorted(set(matches)), evidence=evidence)


def pair_conversions(entries, outputs, receipts=()):
    """Mark each GGUF as converted or pending, by provenance then by name.

    Projectors pair with the output their base model's conversion attached them to; drafters no
    port converts stay companions of their target instead of pending conversions.
    """
    receipt_signatures = {}
    receipt_paths = {}
    projector_receipts = []
    monitored_outputs = {}
    completed_receipts = []
    for receipt in receipts:
        out = receipt.get("out")
        if not isinstance(out, str) or not out:
            continue
        directory = Path(os.path.expanduser(out))
        try:
            location = os.path.realpath(directory)
        except (OSError, ValueError):
            continue
        valid = _receipt_has_output(receipt, directory)
        if receipt.get("require_completion"):
            monitored_outputs[location] = monitored_outputs.get(location, False) or valid
        if valid:
            completed_receipts.append((receipt, location))

    scanned_paths = {os.path.realpath(output["path"]): output["path"] for output in outputs}
    for receipt, location in completed_receipts:
        if location in monitored_outputs and not receipt.get("require_completion"):
            continue
        out = scanned_paths.get(location, receipt["out"])
        source = receipt.get("source") or {}
        projector = source.get("projector")
        if isinstance(projector, dict):
            projector_receipts.append((_projector_identity(projector), out))
        signature, path = source.get("signature"), source.get("path")
        if isinstance(signature, str) and signature:
            receipt_signatures.setdefault(signature, set()).add(out)
        if isinstance(path, str) and path:
            receipt_paths.setdefault(path, []).append((signature, out))
    outputs = [output for output in outputs if monitored_outputs.get(os.path.realpath(output["path"]), True)]
    projector_outputs = []
    for output in outputs:
        projector = _attached_projector(output)
        if isinstance(projector, dict):
            projector_outputs.append((_projector_identity(projector), output["path"]))
    paired = []
    for entry in entries:
        shard = entry.get("shard")
        if shard is not None and shard["index"] != 1:
            paired.append(dict(entry, status="shard", outputs=[], evidence="shard"))
            continue
        if entry.get("companion"):
            paired.append(_pair_companion(entry, projector_outputs, projector_receipts))
            continue
        matches = []
        evidence = None
        for output in outputs:
            match = _output_matches(entry, output)
            if match is None:
                continue
            matches.append(output["path"])
            evidence = "provenance" if match == "provenance" else evidence or "name"
        signature = entry.get("signature")
        by_path = [out for recorded, out in receipt_paths.get(entry["path"], ())
                   if not signature or not recorded or signature == recorded]
        by_signature = receipt_signatures.get(signature, ())
        if by_path or by_signature:
            matches.extend(by_path)
            matches.extend(by_signature)
            evidence = evidence or "receipt"
        status = "converted" if matches else "pending"
        draft = entry.get("draft")
        if not matches and draft is not None and draft.get("port") is None:
            status, evidence = "companion", "drafter"
        paired.append(dict(
            entry,
            status=status,
            outputs=sorted(set(matches)),
            evidence=evidence,
        ))
    return paired


def group_duplicates(entries):
    """Group GGUFs that describe the same model.

    ``exact`` groups are byte-identical or same-structure-same-quantization
    files: every member but the keeper is redundant. ``variant`` groups are the
    same model at different quantization levels — reported, never recommended
    for removal, because the choice between them is the user's.
    """
    exact = {}
    variant = {}
    for entry in entries:
        if entry.get("shard") is not None and entry["shard"]["index"] != 1:
            continue
        if not entry.get("readable") or entry.get("companion"):
            continue
        structure = entry.get("structure")
        identity = entry.get("signature") or (
            "{0}:{1}:{2}".format(entry["model_key"], structure, entry["quantization"])
        )
        exact.setdefault(identity, []).append(entry)
        if structure:
            variant.setdefault("{0}:{1}".format(entry["model_key"], structure), []).append(entry)

    def _keeper(members):
        # Keep the already-converted copy, then an Ollama copy (only Ollama removes its blobs), else the oldest path.
        converted = [item for item in members if item.get("status") == "converted"]
        pool = converted or [item for item in members if item.get("status") == "ollama"] or members
        return sorted(pool, key=lambda item: (item["modified_at"], item["path"]))[0]

    groups = []
    for identity, members in sorted(exact.items()):
        if len(members) < 2:
            continue
        keep = _keeper(members)
        groups.append({
            "kind": "exact",
            "identity": identity,
            "model_key": keep["model_key"],
            "quantization": keep["quantization"],
            "keep": keep["path"],
            "redundant": sorted(item["path"] for item in members if item["path"] != keep["path"]),
            "reclaimable_bytes": sum(
                item["bytes"] for item in members if item["path"] != keep["path"]
            ),
        })
    for identity, members in sorted(variant.items()):
        quantizations = {item["quantization"] for item in members}
        if len(members) < 2 or len(quantizations) < 2:
            continue
        groups.append({
            "kind": "variant",
            "identity": identity,
            "model_key": members[0]["model_key"],
            "quantizations": sorted(quantizations),
            "members": sorted(item["path"] for item in members),
            "redundant": [],
            "reclaimable_bytes": 0,
        })
    return groups


def _hf_snapshot(directory):
    parts = Path(directory).parts
    return len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--")


def _hf_repo(directory):
    """The ``owner/name`` repository of a Hugging Face cache snapshot, else None."""
    return Path(directory).parts[-3][len("models--"):].replace("--", "/", 1) if _hf_snapshot(directory) else None


def _mlx_name(directory):
    """Folder name of an MLX model; a cache snapshot uses its repository name."""
    return Path(directory).parts[-3].split("--")[-1] if _hf_snapshot(directory) else Path(directory).name


def _mlx_name_key(name, sizes=False):
    """A model name without trailing MLX quantization labels, and without its parameter count when ``sizes``."""
    stem = name
    while True:
        trimmed = _MLX_QUANT_SUFFIX.sub("", stem)
        if sizes:
            trimmed = _SIZE_SUFFIX.sub("", trimmed)
        if trimmed == stem or not trimmed:
            break
        stem = trimmed
    return _normalize_stem(stem)


def _mlx_model_key(directory):
    return _mlx_name_key(_mlx_name(directory))


def name_key(repo):
    """The model key a repository shares with its local copies: format and quantization labels removed."""
    return _mlx_name_key(str(repo).rsplit("/", 1)[-1])


def _read_json_object(location, limit):
    try:
        if Path(location).stat().st_size > limit:
            return None
        value = json.loads(Path(location).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _mlx_structure(directory):
    return _config_structure(_read_json_object(Path(directory) / "config.json", MAX_CONFIG_BYTES))


def _config_structure(value):
    """Architecture dimensions from a config.json object (or its text_config), or None when it names none."""
    if not isinstance(value, dict):
        return None
    nested = value.get("text_config") if isinstance(value.get("text_config"), dict) else {}
    fields = [str(value.get(key, nested.get(key))) for key in _MLX_STRUCTURE_KEYS]
    if all(field == "None" for field in fields[1:]):
        return None
    return hashlib.sha256("|".join(fields).encode("utf-8")).hexdigest()[:16]


def _model_files(directory, *, storage, compare):
    """Read each file identity once. Storage includes hidden trees. Duplicate
    review ignores those trees and requires every included file to be readable.
    """
    stored, comparable = [], []
    base = str(Path(directory))
    for folder, dirs, names in os.walk(base, followlinks=False):
        if not storage:
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRECTORIES and not d.startswith(".")]
        dirs.sort()
        relative = "" if folder == base else os.path.relpath(folder, base)
        include = compare and not any(
            part.startswith(".") or part in _SKIP_DIRECTORIES for part in relative.split(os.sep)
        )
        for name in sorted(names):
            # A parent component after a symlink must be resolved by the filesystem.
            path = name if folder == "." else os.path.join(folder, name)
            try:
                info = os.stat(path)
            except OSError:
                if include:
                    comparable = None
                continue
            if storage:
                stored.append(_file_record(path, info))
            if include and comparable is not None:
                key = relative.replace(os.sep, "/") + "/" + name if relative else name
                comparable.append((key, info.st_size, (info.st_dev, info.st_ino)))
    if comparable:
        comparable.sort()
    return stored, comparable


def _mlx_quantization(output):
    marker = output.get("quantization")
    bits = marker.get("bits") if isinstance(marker, dict) else None
    return "{0}-bit".format(bits) if isinstance(bits, int) and not isinstance(bits, bool) else output.get("precision") or "unknown"


def _ollama_stores(roots):
    """Ollama model stores at or below the roots: folders holding ``blobs`` beside a manifests tree."""
    stores = []
    seen = set()
    for root in roots:
        base = Path(root).expanduser()
        if not base.is_dir():
            continue
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=False):
            if "blobs" in dirnames and any(tree in dirnames for tree in _OLLAMA_MANIFEST_TREES):
                resolved = Path(dirpath).resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    stores.append(Path(dirpath))
                dirnames[:] = []
                continue
            dirnames[:] = sorted(
                name for name in dirnames
                if name not in _SKIP_DIRECTORIES and not name.startswith(".")
            )
    return stores


def _ollama_blob(store, digest):
    if not isinstance(digest, str) or not _OLLAMA_DIGEST.match(digest):
        return None
    location = store / "blobs" / digest.replace(":", "-")
    return location if location.is_file() else None


def _describe_ollama(store, tree, manifest, signature):
    """One Ollama model and the set of its layer digests, or None when it is not a local model."""
    parts = manifest.relative_to(tree).parts
    value = _read_json_object(manifest, MAX_MANIFEST_BYTES)
    layers = value.get("layers") if value else None
    if len(parts) < 3 or not isinstance(layers, list) or not layers:
        return None
    config = value.get("config") if isinstance(value.get("config"), dict) else {}
    config_blob = _ollama_blob(store, config.get("digest"))
    config = (_read_json_object(config_blob, MAX_CONFIG_BYTES) if config_blob else None) or {}
    if any(isinstance(config.get(key), str) and config[key].strip() for key in ("remote_host", "remote_model")):
        return None
    described = []
    for layer in layers:
        media = layer.get("mediaType") if isinstance(layer, dict) else None
        blob = _ollama_blob(store, layer.get("digest")) if isinstance(media, str) else None
        if blob is None:
            return None
        described.append((media[len(_OLLAMA_MEDIA):] if media.startswith(_OLLAMA_MEDIA) else media, layer, blob))
    model, tag = parts[-2], parts[-1]
    name = "{0}:{1}".format(model if parts[1:-2] == ("library",) else "/".join(parts[:-1]), tag)
    sizes = {layer["digest"]: layer.get("size") for _kind, layer, _blob in described}
    record = {
        "name": name,
        "path": str(manifest),
        "blob": None,
        "blobs": sorted({str(blob) for _kind, _layer, blob in described} | ({str(config_blob)} if config_blob else set())),
        "bytes": sum(size for size in sizes.values() if isinstance(size, int) and not isinstance(size, bool)),
        "modified_at": int(manifest.stat().st_mtime),
    }
    gguf = next((blob for kind, _layer, blob in described if kind == "model"), None)
    if gguf is not None:
        try:
            entry = describe_gguf(gguf, signature=signature)
        except GGUFError:
            return None
        record.update(
            format="gguf", blob=str(gguf), architecture=entry["architecture"], model_key=entry["model_key"],
            quantization=entry["quantization"], structure=entry["structure"], signature=entry["signature"],
            readable=entry["readable"], draft=entry["draft"], shape=entry["shape"],
        )
    elif any(kind == "tensor" for kind, _layer, _blob in described):
        settings = next((_read_json_object(blob, MAX_CONFIG_BYTES) for kind, layer, blob in described
                         if kind == "json" and layer.get("name") == "config.json"), None) or {}
        marker = settings.get("quantization") if isinstance(settings.get("quantization"), dict) else {}
        label = _mlx_quantization({"quantization": marker})
        if isinstance(config.get("file_type"), str) and config["file_type"]:
            label = config["file_type"]
        record.update(
            format="safetensors", architecture=settings.get("model_type"),
            model_key=_mlx_name_key("{0}-{1}".format(model, tag)), quantization=label,
            structure=_config_structure(settings), signature=None, readable=True, draft=None,
            shape=_config_shape(settings),
        )
    else:
        return None
    return record, frozenset(layer["digest"] for _kind, layer, _blob in described)


def scan_ollama(roots, signature=True, limit=MAX_SCAN_FILES):
    """Inventory the models in Ollama stores at or below the roots. Read-only.

    A GGUF model is described from its model blob, a safetensors (MLX) model
    from its ``config.json`` layer. A manifest naming a missing blob is skipped.
    A model listed in both manifest trees, by name or by identical layers,
    counts once, from the current (v2) tree.
    """
    models = []
    seen = set()
    for store in _ollama_stores(roots):
        for name in _OLLAMA_MANIFEST_TREES:
            tree = store / name
            for dirpath, dirnames, filenames in os.walk(tree, followlinks=False):
                dirnames[:] = sorted(item for item in dirnames if not item.startswith("."))
                for filename in sorted(item for item in filenames if not item.startswith(".")):
                    found = _describe_ollama(store, tree, Path(dirpath) / filename, signature)
                    if found is None:
                        continue
                    keys = {(store, found[0]["name"]), (store, found[1])}
                    if keys & seen:
                        continue
                    seen.update(keys)
                    models.append(found[0])
                    if len(models) >= limit:
                        return sorted(models, key=lambda item: item["name"])
    return sorted(models, key=lambda item: item["name"])


def _ollama_gguf_entries(models):
    """Ollama GGUF models as duplicate-grouping entries; models sharing one blob count once."""
    entries = {}
    for model in models:
        if model["format"] != "gguf" or model["blob"] in entries:
            continue
        try:
            size = Path(model["blob"]).stat().st_size
        except OSError:
            continue
        entries[model["blob"]] = dict(model, bytes=size, shard=None, companion=False, status="ollama")
    return list(entries.values())


def group_mlx_duplicates(outputs, signature=True, ollama=()):
    """Group MLX folders that hold the same model, with the same rules as :func:`group_duplicates`.

    ``exact`` folders hold identical weights: the same weight files at the same
    sizes, and with ``signature`` the same head and tail bytes; without it, the
    same model name and bit width too. Folders whose weights are the same files
    on disk (cache revisions sharing blobs) count once. ``variant`` folders and
    Ollama safetensors models share a model name (without its parameter count)
    and architecture at different bit widths.
    """
    return _group_mlx_duplicates(outputs, signature, ollama, files_by_path=None)


def _group_mlx_duplicates(outputs, signature, ollama, files_by_path):
    described = []
    for output in outputs:
        if output.get("runtime") == "strata":
            continue
        if files_by_path is None:
            _, files = _model_files(output["path"], storage=False, compare=True)
        else:
            files = files_by_path[output["path"]]
        if files is None:
            continue
        weights = [item for item in files if item[0].endswith(".safetensors")]
        if not weights:
            continue
        try:
            modified = (Path(output["path"]) / "config.json").stat().st_mtime
        except OSError:
            continue
        described.append(dict(
            output,
            model_key=_mlx_model_key(output["path"]),
            variant_key=_mlx_name_key(_mlx_name(output["path"]), sizes=True),
            label=_mlx_quantization(output),
            structure=_mlx_structure(output["path"]),
            weights=tuple((name, size) for name, size, _identity in weights),
            identities=frozenset(identity for _name, _size, identity in weights),
            bytes=sum(size for _name, size, _identity in files),
            modified_at=modified,
        ))

    candidates = {}
    for item in described:
        key = item["weights"] if signature else (item["model_key"], item["label"], item["weights"])
        candidates.setdefault(key, {}).setdefault(item["identities"], item)
    exact = {}
    for key, distinct in candidates.items():
        if len(distinct) < 2:
            continue
        for item in distinct.values():
            if not signature:
                exact.setdefault(hashlib.sha256(repr(key).encode("utf-8")).hexdigest(), []).append(item)
                continue
            try:
                digest = hashlib.sha256("|".join(
                    "{0}:{1}".format(name, file_signature(Path(item["path"]) / name))
                    for name, _size in item["weights"]
                ).encode("utf-8")).hexdigest()
            except OSError:
                continue
            exact.setdefault(digest, []).append(item)

    def _keeper(members):
        # Keep a converter output, then a shared Hugging Face cache snapshot, then the oldest copy.
        return sorted(members, key=lambda item: (
            item.get("provenance") is None, not _hf_snapshot(item["path"]), item["modified_at"], item["path"],
        ))[0]

    groups = []
    for identity, members in sorted(exact.items(), key=lambda pair: sorted(item["path"] for item in pair[1])):
        if len(members) < 2:
            continue
        keep = _keeper(members)
        groups.append({
            "kind": "exact",
            "format": "mlx",
            "identity": "mlx:" + identity,
            "model_key": keep["model_key"],
            "quantization": keep["label"],
            "keep": keep["path"],
            "redundant": sorted(item["path"] for item in members if item["path"] != keep["path"]),
            "reclaimable_bytes": sum(item["bytes"] for item in members if item["path"] != keep["path"]),
        })
    stored = [
        dict(model, label=model["quantization"], status="ollama",
             variant_key=_mlx_name_key(model["name"].rsplit("/", 1)[-1].replace(":", "-"), sizes=True))
        for model in ollama if model["format"] == "safetensors"
    ]
    variant = {}
    for item in described + stored:
        if item["structure"] and len(item["variant_key"]) >= _MIN_NAME_MATCH:
            variant.setdefault("{0}:{1}".format(item["variant_key"], item["structure"]), []).append(item)
    for identity, members in sorted(variant.items()):
        labels = {item["label"] for item in members}
        if len(members) < 2 or len(labels) < 2:
            continue
        named = sorted(members, key=lambda item: (item.get("status") == "ollama", item["path"]))[0]
        groups.append({
            "kind": "variant",
            "format": "mlx",
            "identity": "mlx:" + identity,
            "model_key": named["model_key"],
            "quantizations": sorted(labels),
            "members": sorted(item["path"] for item in members),
            "redundant": [],
            "reclaimable_bytes": 0,
        })
    return groups


def _stored_file(location):
    """A file's identity on disk (links followed), path and size; None when it cannot be read."""
    try:
        stat = Path(location).stat()
    except OSError:
        return None
    return _file_record(location, stat)


def _file_record(location, stat):
    return {"id": "{0}:{1}".format(stat.st_dev, stat.st_ino), "path": str(location), "bytes": stat.st_size}


def _gguf_items(entries):
    """GGUF models as storage items: a split model is one item, and the only model in a folder holds its projectors."""
    sets = {}
    for entry in entries:
        location = Path(entry["path"])
        shard = _SHARD.match(location.stem) if entry.get("shard") else None
        key = (str(location.parent), shard.group("stem"), shard.group("total")) if shard else (entry["path"],)
        sets.setdefault(key, []).append(entry)
    models, companions = [], {}
    for members in sets.values():
        members.sort(key=lambda item: (item.get("shard") or {}).get("index", 1))
        folder = str(Path(members[0]["path"]).parent)
        if members[0].get("companion"):
            companions.setdefault(folder, []).extend(members)
        else:
            models.append(members)
    bases = {}
    for members in models:
        if members[0].get("draft") is None:
            bases.setdefault(str(Path(members[0]["path"]).parent), []).append(members)
    for folder, members in bases.items():
        if len(members) == 1 and folder in companions:
            members[0].extend(companions.pop(folder))
    models.extend([item] for members in companions.values() for item in members)
    items = []
    for members in models:
        first = members[0]
        items.append({
            "path": first["path"], "kind": "gguf", "format": "gguf", "name": first["name"],
            "model_key": first["model_key"], "shape": first.get("shape") if first.get("draft") is None else None,
            "files": [item for item in (_stored_file(member["path"]) for member in members) if item],
        })
    return items


def _storage_items(entries, outputs, ollama, *, files_by_path=None):
    items = _gguf_items(entries)
    for output in outputs:
        compare = files_by_path is not None and output.get("runtime") != "strata"
        stored, comparable = _model_files(output["path"], storage=True, compare=compare)
        if compare:
            files_by_path[output["path"]] = comparable
        items.append({
            "path": output["path"], "kind": "folder", "format": output.get("format", "mlx"),
            "name": _mlx_name(output["path"]), "model_key": _mlx_model_key(output["path"]),
            "shape": output.get("shape"), "files": stored,
        })
    for model in ollama:
        files = [_stored_file(location) for location in [model["path"]] + model.get("blobs", [])]
        items.append({
            "path": model["path"], "kind": "ollama", "format": model["format"], "name": model["name"],
            "model_key": model["model_key"], "shape": model.get("shape") if model.get("draft") is None else None,
            "files": [item for item in files if item],
        })
    return sorted(items, key=lambda item: item["path"])


def _scan_root(path, roots):
    """The deepest scan root holding ``path``."""
    matches = [root for root in roots if Path(path).is_relative_to(root)]
    return max(matches, key=lambda root: len(Path(root).parts)) if matches else str(Path(path).parent)


def _store(item):
    if item["kind"] == "ollama":
        return "ollama"
    parts = Path(item["path"]).parts
    cached = any(parts[index] == "snapshots" and parts[index - 1].startswith("models--") for index in range(1, len(parts)))
    return "huggingface" if cached else "folder"


def _unique_bytes(items):
    files = {}
    for item in items:
        for stored in item["files"]:
            files.setdefault(stored["id"], stored["bytes"])
    return sum(files.values())


def _root_usage(root, claimed, counted, occupied):
    """Bytes of every file under a scan root not yet ``counted``, and the bytes that belong to no model.

    Those are grouped by the outermost folder (or file) on their path that holds
    no model, given the ``occupied`` paths: every model and its parent folders.
    """
    base = Path(root)
    total = 0
    other = {}
    groups = {}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        group = groups.pop(dirpath, None)
        # os.walk yields parents first. Resolve a folder's group once and
        # carry it to descendants instead of walking every file's path.
        directory = str(Path(dirpath))
        prefix = "" if directory == "." else os.path.join(directory, "")
        for dirname in dirnames:
            child = os.path.join(dirpath, dirname)
            location = prefix + dirname
            if group is not None or location not in occupied:
                groups[child] = location if group is None else group
        for name in filenames:
            location = prefix + name
            try:
                stat = os.lstat(location)
            except OSError:
                continue
            key = "{0}:{1}".format(stat.st_dev, stat.st_ino)
            if not S_ISREG(stat.st_mode) or key in counted:
                continue
            counted.add(key)
            total += stat.st_size
            if key in claimed:
                continue
            bucket = location if group is None else group
            other[bucket] = other.get(bucket, 0) + stat.st_size
    return total, other


def storage(entries, outputs, ollama, roots, assets=()):
    """What every model occupies on disk, each file counted once however many models or links reach it.

    An item is a GGUF model (all its shards, plus the projectors beside it when it
    is the only model in its folder), a model folder, or an Ollama model (its
    manifest and blobs). ``files`` lists each file's disk identity, so the bytes a
    removal frees are the files no remaining item still uses. Each file counts once
    toward ``disk_bytes``, under the first root and store that hold it. Each root
    also reports ``total_bytes``, every file beneath it, and ``other``: where the
    bytes that belong to no recognized model sit.
    """
    return _storage_report(_storage_items(entries, outputs, ollama), roots, assets)


def _storage_report(models, roots, assets):
    items = sorted(models + list(assets), key=lambda item: item["path"])
    claimed = set()
    by_root = {root: 0 for root in roots}
    by_store = {}
    for item in items:
        item["root"] = _scan_root(item["path"], roots)
        item["store"] = _store(item)
        own = {stored["id"]: stored["bytes"] for stored in item["files"]}
        item["bytes"] = sum(own.values())
        fresh = sum(size for key, size in own.items() if key not in claimed)
        claimed.update(own)
        by_root[item["root"]] = by_root.get(item["root"], 0) + fresh
        by_store[item["store"]] = by_store.get(item["store"], 0) + fresh
    occupied = {str(parent) for item in items for parent in [Path(item["path"]), *Path(item["path"]).parents]}
    counted = set()
    usage = []
    for root, size in by_root.items():
        total, other = _root_usage(root, claimed, counted, occupied)
        usage.append({
            "root": root, "bytes": size, "total_bytes": total,
            "other": [{"path": path, "bytes": value} for path, value in sorted(other.items(), key=lambda pair: (-pair[1], pair[0]))],
        })
    return {
        "disk_bytes": sum(by_root.values()),
        "roots": usage,
        "stores": [{"store": store, "bytes": size} for store, size in sorted(by_store.items())],
        "items": items,
    }


def _display_stem(name):
    """A model name without its file extension and trailing quantization labels."""
    stem = name[:-len(GGUF_SUFFIX)] if name.lower().endswith(GGUF_SUFFIX) else name
    while True:
        trimmed = _MLX_QUANT_SUFFIX.sub("", stem)
        if trimmed == stem or not trimmed:
            return stem
        stem = trimmed


def families(items, task_types=None):
    """Copies of one model across formats and stores.

    Items share a family when their architecture and size match (:func:`_shape`:
    fine-tunes and quantizations of one base model), else when their names match
    without quantization labels. ``task_types`` maps an item path to its task type;
    embedding and classification models stay apart from generators of the same
    architecture. ``bytes`` counts each file once.
    """
    groups = {}
    for item in items:
        task = (task_types or {}).get(item["path"])
        if item["shape"]:
            key = "shape:" + item["shape"] + (":" + task if task in _SEPARATE_TASKS else "")
        else:
            key = "name:" + item["model_key"]
        groups.setdefault(key, []).append(item)
    found = []
    for key, members in groups.items():
        name = min((item["kind"] == "ollama", len(_normalize_stem(_display_stem(item["name"]))), _display_stem(item["name"]))
                   for item in members)[2]
        found.append({
            "family_id": key, "name": name, "copies": len(members),
            "members": sorted(item["path"] for item in members), "bytes": _unique_bytes(members),
        })
    return sorted(found, key=lambda family: (-family["bytes"], family["family_id"]))


def inventory(gguf_roots, mlx_roots=(), receipts=(), signature=True, limit=MAX_SCAN_FILES, compare_assets=False, asset_exclude_roots=()):
    """One read-only pass: what exists, what is converted, what is redundant."""
    errors = []
    entries = scan_gguf(gguf_roots, signature=signature, limit=limit, errors=errors)
    outputs = scan_mlx_outputs(mlx_roots or gguf_roots, limit=limit, errors=errors)
    ollama = scan_ollama(list(gguf_roots) + list(mlx_roots), signature=signature, limit=limit)
    paired = pair_conversions(entries, outputs, receipts)
    # Keep this snapshot local to one inventory. A subsequent scan must see edits
    # even when the containing directory's modification time is unchanged.
    files_by_path = {}
    models = _storage_items(paired, outputs, ollama, files_by_path=files_by_path)
    duplicates = group_duplicates(paired + _ollama_gguf_entries(ollama)) + _group_mlx_duplicates(
        outputs, signature, ollama, files_by_path)
    del files_by_path
    from .standalone_assets import scan as scan_assets
    all_roots = list(dict.fromkeys([str(Path(root).expanduser()) for root in list(gguf_roots) + list(mlx_roots or gguf_roots)]))
    assets, asset_duplicates, asset_scan = scan_assets(all_roots, models, limit, compare_assets, asset_exclude_roots)
    duplicates.extend(asset_duplicates)
    for group in duplicates:
        group["group_id"] = "{0}:{1}".format(group["kind"], group["identity"])
    pending = [item for item in paired if item["status"] == "pending"]
    roots = {
        "gguf": [str(Path(root).expanduser()) for root in gguf_roots],
        "mlx": [str(Path(root).expanduser()) for root in (mlx_roots or gguf_roots)],
    }
    stored = _storage_report(models, all_roots, assets)
    sizes = {item["path"]: item["bytes"] for item in stored["items"]}
    for output in outputs:
        output["bytes"] = sizes.get(output["path"], 0)
    return {
        "roots": roots,
        "storage": stored,
        "asset_scan": asset_scan,
        "models": paired,
        "root_errors": errors,
        "outputs": outputs,
        "ollama": ollama,
        "pending": [item["path"] for item in pending],
        "duplicates": duplicates,
        "totals": {
            "gguf": len(paired),
            "pending": len(pending),
            "converted": len([item for item in paired if item["status"] == "converted"]),
            "unreadable": len([item for item in paired if not item["readable"]]),
            "bytes": sum(item["bytes"] for item in paired),
            "reclaimable_bytes": sum(group["reclaimable_bytes"] for group in duplicates),
        },
    }
