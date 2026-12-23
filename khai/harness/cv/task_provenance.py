# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which fields of a completed task the user provided, the defaults filled and the service
inferred — the ``fields`` report of a task draft and its carry-forward into the proposal of the
same task.
"""

import re
from collections.abc import Mapping
from typing import Any

# Request fields whose canonical form renames them (``model.id`` normalizes to
# ``model.candidates``): the provided path the requester lists maps to the field it became.
_ALIASES = {"model.id": "model.candidates"}


def provenance(
    task: Mapping[str, Any],
    applied: list[str],
    provided: Any,
    defaults: Mapping[str, Any] | None = None,
    texts: Any = None,
    title_of: Any = None,
) -> dict[str, list[str]]:
    """Which fields the user provided, the defaults filled and the service inferred. ``provided`` is
    the agent's list of the field paths the user stated (covering the fields they normalize into),
    unioned with the fields ``detected_provided`` finds stated literally in ``texts`` (the user's
    messages; ``title_of`` maps a task id to its profile title); ``defaulted`` parses ``applied``'s
    ``path = value (why)`` lines and adds every field whose value equals its configured default
    (``defaults``: ``{path: value}`` — the requester restated the default, nothing was inferred);
    ``inferred`` is every other field the completed request carries."""
    defaulted = {
        line.split(" = ", 1)[0] for line in applied if " = " in line
    }
    targets = [_ALIASES.get(path, path) for path in (provided or [])]
    declared = {p for p, t in zip(provided or [], targets) if _field_set(task, t)}
    detected = {
        path for path in detected_provided(task, texts, title_of) if _field_set(task, path)
    }
    # One marker per field: detected in the user's messages > filled or resolved by the
    # service (``defaulted``) > declared ``provided`` by the agent > ``inferred``. A value the
    # user stated is ``provided`` even when it equals the default; a default the agent merely
    # declares is ``defaulted``, and a filled block (``budget = ...``) defaults every field
    # under it.
    given = detected | (
        declared
        - {
            field
            for field in declared
            if any(
                field == filled
                or field.startswith(filled + ".")
                or field.startswith(filled + "[")
                for filled in defaulted
            )
        }
    )
    covered_targets = [_ALIASES.get(path, path) for path in given]
    skip = set(defaulted) | {"schema_version", "workflow_version"}
    table = defaults or {}

    def covered(field: str) -> bool:
        return any(
            field == t or field.startswith(t + ".") or field.startswith(t + "[")
            for t in covered_targets
        )

    inferred = []
    for field in _fields(task):
        if field in skip or covered(field):
            continue
        if field in table and _field_value(task, field) == table[field]:
            defaulted.add(field)
        else:
            inferred.append(field)
    defaulted -= detected
    return {
        "provided": sorted(given),
        "inferred": sorted(inferred),
        "defaulted": sorted(defaulted),
    }


_NUMBER_WORDS = {
    word: number
    for number, word in enumerate(
        "zero one two three four five six seven eight nine ten".split()
    )
}


def detected_provided(
    task: Mapping[str, Any],
    texts: Any,
    title_of: Any = None,
) -> list[str]:
    """The field paths of ``task`` whose values the user stated literally in ``texts`` (their
    messages): path strings and model/metric ids verbatim, task types by id or profile title,
    thresholds and guard limits in their usual written forms (``0.05``, ``.05``, ``5%`` for a
    fraction metric), GPU hours and loop rounds as a number — digits or a number word — next to
    its word. Everything else the request carries is the service's, not the user's."""
    joined = "\n".join(str(text) for text in texts or () if text)
    if not joined.strip():
        return []
    given = []
    for field, value in _leaves(task):
        stated = _stated(field, value, joined, title_of)
        if stated is not None:
            given.append(stated)
    return given


def _leaves(value: Any, path: str = ""):
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    elif value is not None:
        yield path, value


def _stated(field: str, value: Any, text: str, title_of: Any) -> str | None:
    """The provided field path ``field`` reports, when its value is written in the user's text."""
    if field == "task" or field.startswith("task[") or field.endswith(".task"):
        title = title_of(value) if title_of is not None else None
        stated = value in text or (bool(title) and title in text)
        if not stated:
            return None
        return "task" if field == "task" or field.startswith("task[") else field
    if isinstance(value, str):
        if field.startswith("data."):
            if value not in text:
                return None
            return field.rpartition(".")[0] if field.endswith((".uri", ".path")) else field
        if (
            field in ("model", "model.id", "binding")
            or field.startswith("model.candidates")
            or field.endswith(".metric")
        ):
            return field if value in text else None
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if field.endswith((".target", ".max", ".min")) and field.startswith("kpi"):
        written = any(
            re.search(rf"(?<![\w.]){re.escape(form)}(?![\w.])", text)
            for form in _written_forms(value)
        )
        return field if written else None
    if field == "budget.gpu_hours":
        return field if _number_next_to(value, text, r"gpu[- ]?hours?|hours?") else None
    if field.endswith((".iterations", ".rounds", ".loops", ".max_rounds")):
        stated = _number_next_to(value, text, r"deft|loops?|rounds?|iterations?")
        return field if stated else None
    return None


def _written_forms(value: float) -> tuple[str, ...]:
    """The ways a request number is written in prose: its own form, the leading-zero-free
    fraction and the percent for a fraction metric."""
    compact = f"{value:g}"
    forms = [compact]
    if 0 < value < 1:
        point = compact.lstrip("0")
        forms.append(point if point.startswith(".") else f".{point.lstrip('.')}")
        forms.append(f"{value * 100:g}%")
    return tuple(forms)


def _number_next_to(value: float, text: str, words: str) -> bool:
    """``value`` written as digits or a number word within a short span of ``words``."""
    numbers = re.compile(
        r"\d+(?:\.\d+)?%?|\b(?:" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE
    )
    keywords = [match.start() for match in re.finditer(words, text, re.IGNORECASE)]
    for match in numbers.finditer(text):
        written = match.group(0).lower()
        seen = _NUMBER_WORDS.get(written)
        if seen is None:
            seen = float(written.rstrip("%"))
            if written.endswith("%"):
                seen /= 100
        if seen != value:
            continue
        if any(abs(match.start() - key) <= 40 for key in keywords):
            return True
    return False


def _fields(value: Any, path: str = "") -> set[str]:
    found = {path} if path else set()
    if isinstance(value, Mapping):
        for key, item in value.items():
            found |= _fields(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found |= _fields(item, f"{path}[{index}]")
    return found


def _field_set(task: Mapping[str, Any], path: str) -> bool:
    return _field_value(task, path) is not None


def _field_value(task: Mapping[str, Any], path: str) -> Any:
    value: Any = task
    for key in path.split("."):
        name, _, index = key.partition("[")
        if isinstance(value, Mapping):
            value = value.get(name)
        else:
            return None
        if index:
            if not isinstance(value, list) or not index[:-1].isdigit():
                return None
            position = int(index[:-1])
            if position >= len(value):
                return None
            value = value[position]
        if value is None:
            return None
    return value

def carried_fields(
    fields: Mapping[str, Any],
    kept_fields: Mapping[str, Any],
    detected: Any,
) -> dict[str, list[str]]:
    """The field classification a stored draft's carries into a new draft of the same task: a
    field the service filled or resolved (a default, a resolved worker device) stays ``defaulted``
    though the requester echoed it back or declared it ``provided`` — unless the user's messages
    state the value: ``detected`` provided wins. One marker per field, precedence detected
    ``provided`` > ``defaulted`` > declared ``provided`` > ``inferred``.
    """
    settled = (set(fields["defaulted"]) | set(kept_fields.get("defaulted") or [])) - set(detected)
    return {
        "provided": sorted(set(fields["provided"]) - settled),
        "inferred": sorted(set(fields["inferred"]) - settled),
        "defaulted": sorted(settled),
    }
