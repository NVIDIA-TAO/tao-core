# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain values: whether one fits its rule on a card, whether two are the same, and how a message shows
one."""

from collections.abc import Mapping
from typing import Any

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
            return f"must be {_WORDS[kind]}, not {shown(value)}"
    if "enum" in rule and value not in rule["enum"]:
        return f"must be one of {', '.join(map(str, rule['enum']))}, not {shown(value)}"
    if "min" in rule and value < rule["min"]:
        return f"must be at least {rule['min']}, not {shown(value)}"
    if "max" in rule and value > rule["max"]:
        return f"must be at most {rule['max']}, not {shown(value)}"
    return None


def same(one: Any, other: Any) -> bool:
    """Equal as JSON: ``1`` and ``1.0`` are the same number, ``true`` is none."""
    if isinstance(one, bool) or isinstance(other, bool):
        return one is other
    if isinstance(one, Mapping) and isinstance(other, Mapping):
        return one.keys() == other.keys() and all(same(one[name], other[name]) for name in one)
    if isinstance(one, (list, tuple)) and isinstance(other, (list, tuple)):
        return len(one) == len(other) and all(same(a, b) for a, b in zip(one, other))
    return one == other


def shown(value: Any, limit: int = 80) -> str:
    """``value`` in a message, cut off when it is long."""
    text = str(value).lower() if isinstance(value, bool) else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = ["same", "shown", "value_problem"]
