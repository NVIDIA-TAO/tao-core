# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checking a value against the rule on a card: a setting before a step starts, an output after it ended."""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.validation import canonical_json
from khai.core.workflow.names import Cause
from khai.harness.workflow.steps import StepFailed

_KINDS = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (Mapping,),
    "array": (list, tuple),
}
_WORDS = {
    "string": "text",
    "integer": "a whole number",
    "number": "a number",
    "boolean": "true or false",
    "object": "a mapping",
    "array": "a list",
}


def value_problem(value: Any, rule: Mapping[str, Any]) -> str | None:
    """What is wrong with ``value`` under ``rule`` (``type``, ``enum``, ``min``, ``max``); None when it fits.
    A rule with a ``format`` instead of a type accepts any value: its form is the business of its reader."""
    kind = rule.get("type")
    if kind in _KINDS:
        right = isinstance(value, _KINDS[kind]) and (kind == "boolean" or not isinstance(value, bool))
        if not right:
            return f"must be {_WORDS[kind]}, not {_shown(value)}"
    if "enum" in rule and value not in rule["enum"]:
        return f"must be one of {', '.join(map(str, rule['enum']))}, not {_shown(value)}"
    if "min" in rule and value < rule["min"]:
        return f"must be at least {rule['min']}, not {_shown(value)}"
    if "max" in rule and value > rule["max"]:
        return f"must be at most {rule['max']}, not {_shown(value)}"
    return None


def check_settings(settings: Mapping[str, Any], rules: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """``settings`` with the defaults of ``rules`` for the empty ones. ``StepFailed`` (``bad_request``) names
    every setting that breaks its rule: a value that an earlier step gave is known only now."""
    values, found = {name: value for name, value in settings.items() if value is not None}, []
    for name, rule in rules.items():
        if name not in values:
            if rule.get("default") is not None:
                values[name] = rule["default"]
            elif rule.get("required", True):
                found.append(f"{name} is empty")
            continue
        problem = value_problem(values[name], rule)
        if problem:
            found.append(f"{name} {problem}")
    if found:
        raise StepFailed(
            Cause.BAD_REQUEST, f"The settings do not fit: {'; '.join(found)}", {"problems": found}
        )
    return values


def check_outputs(outputs: Mapping[str, Any], rules: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The outputs a card lists, every one of them there (None for an optional one that is empty).
    ``StepFailed`` (``bad_output``) names each one that is missing or has the wrong type."""
    values, found = {}, []
    for name, rule in rules.items():
        value = values[name] = outputs.get(name)
        if value is None:
            if rule.get("required", True):
                found.append(f"{name} is missing")
            continue
        problem = value_problem(value, rule) or _not_json(value)
        if problem:
            found.append(f"{name} {problem}")
    if found:
        raise StepFailed(Cause.BAD_OUTPUT, f"The outputs do not fit: {'; '.join(found)}", {"problems": found})
    return values


def _not_json(value: Any) -> str | None:
    """Why an output cannot be saved: a number that is not finite (a loss that became NaN), or no JSON."""
    try:
        canonical_json(value)
    except ValueError:
        return "holds a number that is not finite (NaN or infinity)"
    except TypeError:
        return "is not plain JSON"
    return None


def _shown(value: Any, limit: int = 60) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = ["check_outputs", "check_settings", "value_problem"]
