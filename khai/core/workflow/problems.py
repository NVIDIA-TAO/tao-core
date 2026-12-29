# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every mistake in a document at once, in words that say what to change.

A step card and a workflow file are written by hand (or by an AI), so a check lists all it finds instead of
stopping at the first. ``problems`` gives one line per mistake, starting with the place it is at.
"""

import json
from collections.abc import Iterable, Mapping
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as SchemaMistake

from khai.core.errors import ValidationError

_TYPES = {
    "object": "a mapping",
    "array": "a list",
    "string": "text",
    "integer": "a whole number",
    "number": "a number",
    "boolean": "true or false",
    "null": "empty",
}


def problems(value: Any, schema: Mapping[str, Any], where: str = "") -> list[str]:
    """Each place in ``value`` that ``schema`` refuses, as ``<where>.<place>: <what is wrong>``. A
    ``description`` in the schema, which starts with "must", says what the place takes."""
    found = sorted(
        Draft202012Validator(schema).iter_errors(value),
        key=lambda mistake: [str(part) for part in mistake.path],
    )
    return [_line(place(where, mistake.path), text) for mistake in found for text in _texts(mistake)]


def closed(properties: Mapping[str, Any], *required: str) -> dict[str, Any]:
    """The JSON Schema of a mapping that has these fields and no others."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": dict(properties),
        **({"required": list(required)} if required else {}),
    }


def place(where: str, path: Iterable[Any]) -> str:
    """``where`` and the names of ``path``, joined by dots."""
    return ".".join(part for part in (where, *(str(name) for name in path)) if part)


def refuse(code: str, message: str, found: list[str]) -> None:
    """Raise one ``ValidationError`` that names every problem in ``found``; nothing when there is none.
    ``details["problems"]`` holds the lines."""
    if found:
        lines = "\n".join(f"{number}. {text}" for number, text in enumerate(found, 1))
        raise ValidationError(code, f"{message}\n{lines}", {"problems": list(found)})


def _line(where: str, text: str) -> str:
    return f"{where}: {text}" if where else text


def _texts(mistake: SchemaMistake) -> list[str]:
    value, rule = mistake.instance, mistake.validator_value
    wanted = mistake.schema.get("description") if isinstance(mistake.schema, Mapping) else None
    if mistake.validator in ("type", "pattern", "anyOf") and wanted:
        return [f"{wanted}, not {_shown(value)}"]
    if mistake.validator == "required":
        return [f'"{name}" is missing' for name in rule if name not in value]
    if mistake.validator == "additionalProperties" and isinstance(value, Mapping):
        known = set(mistake.schema.get("properties", ()))
        extra = [name for name in value if name not in known]
        listed = ", ".join(sorted(known))
        return [f'there is no field "{name}" here (the fields are: {listed})' for name in extra]
    if mistake.validator == "type":
        kinds = [rule] if isinstance(rule, str) else rule
        return [f"must be {' or '.join(_TYPES[kind] for kind in kinds)}, not {_shown(value)}"]
    if mistake.validator == "enum":
        return [f"must be one of {', '.join(map(str, rule))}, not {_shown(value)}"]
    if mistake.validator == "const":
        return [f"must be {rule}, not {_shown(value)}"]
    if mistake.validator in ("minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"):
        side = "at least" if mistake.validator.endswith("inimum") else "at most"
        return [f"must be {side} {rule}, not {_shown(value)}"]
    if mistake.validator in ("minItems", "minLength", "minProperties"):
        return ["must not be empty"]
    if mistake.validator == "pattern":
        return [f"{_shown(value)} is not a valid name or value here"]
    if mistake.validator == "anyOf":
        return [f"{_shown(value)} is not allowed here"]
    return [mistake.message[:200]]


def _shown(value: Any, limit: int = 60) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = ["closed", "place", "problems", "refuse"]
