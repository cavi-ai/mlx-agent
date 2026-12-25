from __future__ import annotations

# ruff: noqa: E501
import hashlib
import json

from video_lab.domain import canonical_json


def _sha256_digest_is_valid(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(character in "0123456789abcdef" for character in value[7:])
    )


def _canonical_json_digest(value: object) -> str | None:
    try:
        parsed = json.loads(str(value))
        return "sha256:" + hashlib.sha256(canonical_json(parsed).encode()).hexdigest()
    except (TypeError, ValueError):
        return None


def _canonical_json_is_exact(value: object) -> int:
    if not isinstance(value, str):
        return 0
    try:
        return int(canonical_json(json.loads(value)) == value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return 0


def _pydantic_json_datetime(value: object) -> str:
    text = str(value)
    return text[:-6] + "Z" if text.endswith("+00:00") else text
