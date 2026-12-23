# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV helpers for identities and schemas: canonical JSON, digests, file checksums, atomic JSON writes and the
self-contained JSON Schema of a pydantic model (references inlined, or kept local for agent / tool contracts).

Every CV package computes identities (plan digests, operation keys, request digests) with these, so the same
value always has the same digest. ``check_json`` checks a value, as the JSON it travels as, against a JSON
Schema. Pure Python; only ``atomic_json`` and ``file_sha256`` touch files.
"""

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, TypeAdapter

from khai.core.errors import ValidationError
from khai.core.validation import validate_json, validate_schema

PENDING_PREFIX = ".pending-"  # temporary files an atomic write replaces
READ_CHUNK_BYTES = 1024 * 1024  # file hashing reads 1 MiB at a time


def schema_documents(documents: Mapping[str, Any], origin: str) -> dict[str, dict[str, Any]]:
    """Validate named, local JSON Schemas before publishing them or using names as filenames."""
    checked = {}
    for name, schema in documents.items():
        if not isinstance(name, str) or re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name) is None:
            raise ValueError(f"{origin}: invalid schema name {name!r}")
        if not isinstance(schema, dict):
            raise ValueError(f"{origin}: schema {name!r} must be an object")
        try:
            validate_schema(schema)
        except ValidationError as error:
            raise ValueError(f"{origin}: schema {name!r}: {error}") from None
        checked[name] = schema
    return checked


def canonical_json(value: Any) -> str:
    """Sorted keys, no whitespace, finite numbers only: the text every digest is taken over."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    """SHA-256 of the canonical JSON of ``value``; ``ValueError`` for non-finite numbers or non-string
    keys.
    """
    _require_json(value)
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def check_json(value: Any, schema: Mapping[str, Any], name: str) -> None:
    """``value`` (as the JSON it travels as) against ``schema``; a ``ValidationError`` naming ``name``
    otherwise.
    """
    try:
        validate_json(json.loads(canonical_json(value)), schema)
    except ValidationError as error:
        raise ValidationError(error.code, f"Invalid {name}: {error.message}", error.detail) from error


def content_id(prefix: str, value: Any) -> str:
    """``<prefix>_<digest of value>``: the same content always gets the same id."""
    return f"{prefix}_{digest(value)}"


def _require_json(value: Any) -> None:
    """Raise ``ValueError`` for a non-finite number or a non-string object key anywhere in ``value``."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("JSON values must be finite numbers")
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("JSON object keys must be strings")
            _require_json(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _require_json(child)


def file_sha256(path: str | os.PathLike[str]) -> str:
    """SHA-256 of a file's bytes, read in ``READ_CHUNK_BYTES`` chunks."""
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(READ_CHUNK_BYTES), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def atomic_json(path: str | os.PathLike[str], value: Any) -> Path:
    """Write canonical JSON to ``path`` atomically (temporary file, fsync, replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=PENDING_PREFIX)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(canonical_json(value).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target


def inline_refs(schema: Any, definitions: Mapping[str, Any] | None = None) -> Any:
    """``schema`` with every local ``#/$defs/...`` reference replaced by its definition, so the schema (or
    any of its parts) can be embedded in another document. For the non-recursive schemas the CV models
    produce.
    """
    definitions = schema.get("$defs", {}) if definitions is None else definitions
    if isinstance(schema, dict):
        if "$ref" in schema and schema["$ref"].startswith("#/$defs/"):
            target = inline_refs(definitions[schema["$ref"].split("/")[-1]], definitions)
            return {**target, **{k: inline_refs(v, definitions) for k, v in schema.items() if k != "$ref"}}
        return {k: inline_refs(v, definitions) for k, v in schema.items() if k != "$defs"}
    if isinstance(schema, list):
        return [inline_refs(item, definitions) for item in schema]
    return schema


def schema_at(schema: Mapping[str, Any], path: str) -> dict[str, Any] | None:
    """The subschema at a dot path through ``properties``, ``#/$defs/`` references inlined."""
    node = inline_refs(schema)
    for part in path.split("."):
        if not isinstance(node, Mapping):
            return None
        node = (node.get("properties") or {}).get(part)
    return node if isinstance(node, dict) else None


def json_schema(model: Any) -> dict[str, Any]:
    """The self-contained JSON Schema of a pydantic model or type: references inlined, titles dropped, and an
    optional field (default ``None``) written as "may be omitted" rather than "may be null".
    """
    is_model = isinstance(model, type) and issubclass(model, BaseModel)
    schema = model.model_json_schema() if is_model else TypeAdapter(model).json_schema()
    return _tidy(inline_refs(schema))


def _tidy(schema: Any) -> Any:
    """``schema`` without titles and OpenAPI discriminators, each optional property made omittable
    (``_omittable``).
    """
    if isinstance(schema, list):
        return [_tidy(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    value = {k: _tidy(v) for k, v in schema.items() if not _annotation(k, v)}
    if isinstance(value.get("properties"), dict):
        required = set(value.get("required", []))
        value["properties"] = {
            name: spec if name in required else _omittable(spec) for name, spec in value["properties"].items()
        }
    return value


def _annotation(key: str, value: Any) -> bool:
    """A schema title or an OpenAPI discriminator: not JSON Schema validation keywords."""
    return (key == "title" and isinstance(value, str)) or (
        key == "discriminator" and isinstance(value, dict) and "propertyName" in value
    )


def _omittable(spec: Any) -> Any:
    """``anyOf: [X, null]`` with ``default: null`` becomes ``X`` (the field is simply left out)."""
    options = spec.get("anyOf") if isinstance(spec, dict) else None
    if not (options and {"type": "null"} in options and "default" in spec and spec["default"] is None):
        return spec
    rest = [option for option in options if option != {"type": "null"}]
    return {
        **{k: v for k, v in spec.items() if k not in {"anyOf", "default"}},
        **(rest[0] if len(rest) == 1 else {"anyOf": rest}),
    }
