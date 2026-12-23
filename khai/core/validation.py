# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure validation for shared values and local JSON Schemas."""

import json
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Mapping

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import NoSuchResource, Unresolvable

from khai.core._json import freeze_json, thaw_json
from khai.core.errors import ValidationError


def require_non_empty(field: str, value: str) -> None:
    """Reject blank identifiers without copying their values into errors."""
    if type(value) is not str or not value.strip():
        raise ValidationError("invalid_value", "Expected non-empty text", {"field": field})


def require_utc(field: str, value: str) -> None:
    """Validate an explicit UTC ISO-8601 timestamp; never generate one implicitly."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, AttributeError) as error:
        raise ValidationError("invalid_time", "Expected a UTC timestamp", {"field": field}) from error
    if parsed.utcoffset() != timedelta(0):
        raise ValidationError("invalid_time", "Expected a UTC timestamp", {"field": field})


def validate_timestamps(created_at: str | None, updated_at: str | None) -> None:
    """Validate a pair of provider-supplied UTC timestamps without generating values."""
    if created_at is None and updated_at is None:
        return
    if created_at is None or updated_at is None:
        raise ValidationError(
            "invalid_session_time", "Creation and update timestamps must be supplied together"
        )
    require_utc("created_at", created_at)
    require_utc("updated_at", updated_at)
    created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    updated = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    if updated < created:
        raise ValidationError("invalid_session_time", "Update timestamp precedes creation")


_SCHEMA_MAPS = ("$defs", "properties", "patternProperties", "dependentSchemas")
_SCHEMA_ARRAYS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SCHEMA_VALUES = (
    "not",
    "if",
    "then",
    "else",
    "items",
    "contains",
    "additionalProperties",
    "unevaluatedProperties",
    "unevaluatedItems",
    "propertyNames",
    "contentSchema",
)


def _check_local_references(schema: Any) -> None:
    if not isinstance(schema, dict):
        return
    for name in ("$ref", "$dynamicRef"):
        if name in schema and (type(schema[name]) is not str or not schema[name].startswith("#")):
            raise ValidationError(
                "external_schema_reference", "Only document-local schema references are supported"
            )
    for name in _SCHEMA_MAPS:
        children = schema.get(name, {})
        if isinstance(children, dict):
            for child in children.values():
                _check_local_references(child)
    for name in _SCHEMA_ARRAYS:
        children = schema.get(name, [])
        if isinstance(children, list):
            for child in children:
                _check_local_references(child)
    for name in _SCHEMA_VALUES:
        _check_local_references(schema.get(name))


def _deny_schema_lookup(uri: str) -> None:
    raise NoSuchResource(ref=uri)


def validate_schema(schema: Mapping[str, Any]) -> None:
    """Validate Draft 2020-12 metadata without retrieving external schema documents."""
    try:
        document = thaw_json(freeze_json(schema))
        if not isinstance(document, dict):
            raise ValueError("Schema must be an object")
        key = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        _checked_schema(key)
    except (ValueError, SchemaError) as error:
        if isinstance(error, ValidationError):
            raise
        raise ValidationError("invalid_schema", "Invalid JSON Schema") from error


@lru_cache(maxsize=4096)
def _checked_schema(key: str) -> None:
    """The metadata checks of ``validate_schema`` on the schema whose canonical JSON text is
    ``key``, once per schema. Errors are not cached: an invalid schema raises identically on
    every call."""
    document = json.loads(key)
    dialect = document.get("$schema", Draft202012Validator.META_SCHEMA["$id"])
    if type(dialect) is not str or dialect.rstrip("#") != Draft202012Validator.META_SCHEMA["$id"]:
        raise ValidationError(
            "unsupported_schema_dialect", "Only JSON Schema Draft 2020-12 is supported"
        )
    _check_local_references(document)
    Draft202012Validator.check_schema(document)


def validate_json(value: Any, schema: Mapping[str, Any]) -> None:
    """Validate finite JSON without exposing rejected values in errors."""
    validate_schema(schema)
    try:
        document = thaw_json(freeze_json(value))
    except ValueError as error:
        raise ValidationError("invalid_json", "Expected finite JSON") from error
    validator = Draft202012Validator(
        thaw_json(freeze_json(schema)),
        registry=Registry(retrieve=_deny_schema_lookup),
    )
    try:
        error = next(validator.iter_errors(document), None)
    except (Unresolvable, RecursionError) as failure:
        raise ValidationError("invalid_schema_reference", "Schema reference cannot be resolved") from failure
    if error is not None:
        raise ValidationError(
            "schema_violation",
            "Value does not match the schema",
            {"path": list(error.path), "validator": error.validator},
        )
