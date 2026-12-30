# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON-schema helpers shared by task and gears validation."""

import hashlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from khai.core.errors import ValidationError

TEXT_SCHEMA = {"type": "string", "minLength": 1}


def schema_issues(schema: Mapping[str, Any], value: Any) -> list[str]:
    """Every violation of ``schema`` as ``"<path>: <message>"``, in path order."""
    errors = sorted(Draft202012Validator(schema).iter_errors(value), key=lambda error: list(error.path))
    return [
        f"{'/'.join(str(part) for part in error.path) or '<root>'}: {error.message}" for error in errors
    ]


def read_json(path: Path, name: str) -> Any:
    """A JSON config file's content; unreadable or malformed files are ``invalid_config``."""
    try:
        return json.loads(path.read_text())
    except OSError as error:
        raise ValidationError(
            "invalid_config", f"Cannot read the {name} at {path}", {"path": str(path)}
        ) from error
    except ValueError as error:
        raise ValidationError(
            "invalid_config", f"The {name} at {path} is not valid JSON: {error}", {"path": str(path)}
        ) from error


def require_schema(schema: Mapping[str, Any], value: Any, code: str, message: str) -> None:
    """Raise ``ValidationError(code, message)`` listing every violation of ``schema``, if any."""
    issues = schema_issues(schema, value)
    if issues:
        raise ValidationError(code, message, {"issues": issues})


def digest(value: Any) -> str:
    """Stable SHA-256 of a JSON value, independent of key order."""
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def by_path(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Every value inside nested mappings, by its dotted path: ``model.preset``."""
    if not isinstance(value, Mapping):
        yield path, value
        return
    for name, child in value.items():
        yield from by_path(child, f"{path}.{name}" if path else str(name))


def merged(defaults: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """``override`` deep-merged over ``defaults``, the way packs resolve their config."""
    result = dict(defaults)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merged(result[key], value)
        else:
            result[key] = value
    return result
