# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""References: ``${steps.gap.outputs.gaps}`` and the like, the only way a workflow file or a step card names
a value that is written somewhere else.

A reference is a path of plain names. There are no formulas, so everything a file does can be read from it.
The first name says where the value comes from (``SOURCES``). ``fill`` puts the values in:

- a string that is one reference becomes the value itself, whatever its type
- a reference inside a longer string becomes text
- ``{value: <reference>, or: <value>}`` takes the second when the first is empty
- a line of a mapping, or an item of a list, whose value is empty is left out
"""

import json
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from khai.core.errors import ValidationError

# Where a reference can point, and what its next names mean.
SOURCES = {
    "plan": "a value of the approved plan",
    "steps": "an output of a step: ${steps.<id>.outputs.<name>}",
    "vars": "a value that the loop carries: ${vars.<name>}",
    "gears": "a value that an earlier gear handed on: ${gears.<gear>.<name>}",
    "loop": "the round: ${loop.round}",
    "inputs": "an input of the step (on a step card only)",
    "with": "a setting of the step (on a step card only)",
    "outputs": "an output of the step (on a step card only)",
    "skill": "the skill's folder: ${skill.dir} (on a step card only)",
    "step": "the step's own folders: ${step.inputs}, ${step.outputs} (on a step card only)",
}
CARD_SOURCES = frozenset({"plan", "loop", "inputs", "with", "outputs", "skill", "step"})
FILE_SOURCES = frozenset({"plan", "steps", "vars", "gears", "loop"})

_MARK = re.compile(r"\$\{([^{}]*)\}")
_PATH = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*")
_FALLBACK = frozenset({"value", "or"})


@dataclass(frozen=True)
class Reference:
    """One reference: ``source`` (its first name) and the names after it."""

    source: str
    path: tuple[str, ...]

    def __str__(self) -> str:
        """The reference as it is written."""
        return "${" + ".".join((self.source, *self.path)) + "}"


Given = Callable[[Reference, Any], Any]


def references(value: Any) -> Iterator[Reference]:
    """Every reference in ``value``, in order, repeats included. ``ValidationError`` (``invalid_reference``)
    for one that is not a path of plain names (a formula, a space, an empty name) or has an unknown source."""
    if isinstance(value, str):
        for text in _MARK.findall(value):
            yield _parse(text)
        if "${" in _MARK.sub("", value):
            raise ValidationError(
                "invalid_reference", f"{_short(value)} has a ${{ with no closing }}", {"text": _short(value)}
            )
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from references(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from references(child)


def reference_problems(value: Any) -> list[str]:
    """What is wrong with the references in ``value``, one line for each string that has a wrong one."""
    if isinstance(value, str):
        try:
            for _ in references(value):
                pass
        except ValidationError as error:
            return [error.message]
        return []
    children = (
        value.values() if isinstance(value, Mapping) else value if isinstance(value, (list, tuple)) else ()
    )
    return [problem for child in children for problem in reference_problems(child)]


def whole(value: Any) -> Reference | None:
    """The reference a string consists of (``"${vars.best}"``), or None for anything else."""
    match = _MARK.fullmatch(value) if isinstance(value, str) else None
    return _parse(match[1]) if match else None


def has_reference(value: Any) -> bool:
    """Whether ``value`` holds a reference."""
    return next(references(value), None) is not None


def look_up(value: Any, path: tuple[str, ...]) -> Any:
    """The value at ``path`` inside ``value``: mapping keys, and positions of a list. None when a part of the
    way is missing or empty."""
    for name in path:
        if isinstance(value, Mapping):
            value = value.get(name)
        elif isinstance(value, (list, tuple)) and name.isdigit() and int(name) < len(value):
            value = value[int(name)]
        else:
            return None
    return value


def fill(template: Any, scope: Mapping[str, Any], *, given: Given | None = None) -> Any:
    """``template`` with its references replaced by their values in ``scope`` (by source). ``given`` makes
    of each value that a reference has what is put in its place, for example the path of a file.
    ``ValidationError`` (``empty_reference``) when a reference inside a longer string has no value, because
    the text around it would not mean anything."""
    if isinstance(template, str):
        reference = whole(template)
        if reference is not None:
            return _value(reference, scope, given)
        return _MARK.sub(lambda match: _text(match[1], template, scope, given), template)
    if isinstance(template, Mapping):
        if set(template) == _FALLBACK:
            value = fill(template["value"], scope, given=given)
            return fill(template["or"], scope, given=given) if value is None else value
        filled = {name: fill(value, scope, given=given) for name, value in template.items()}
        return {name: value for name, value in filled.items() if value is not None}
    if isinstance(template, (list, tuple)):
        items = (fill(item, scope, given=given) for item in template)
        return [item for item in items if item is not None]
    return template


def fill_known(template: Any, scope: Mapping[str, Any]) -> Any:
    """``template`` with only the references to the sources of ``scope`` replaced; every other reference
    stays as it is written. The compile step uses it for the values that are known before a run. An empty
    value stays as ``None``, so the reader of the result still sees the line."""
    if isinstance(template, str):
        reference = whole(template)
        if reference is not None:
            return look_up(scope[reference.source], reference.path) if reference.source in scope else template
        return _MARK.sub(
            lambda match: _text(match[1], template, scope) if _parse(match[1]).source in scope else match[0],
            template,
        )
    if isinstance(template, Mapping):
        return {name: fill_known(value, scope) for name, value in template.items()}
    if isinstance(template, (list, tuple)):
        return [fill_known(item, scope) for item in template]
    return template


def _value(reference: Reference, scope: Mapping[str, Any], given: Given | None) -> Any:
    value = look_up(scope.get(reference.source), reference.path)
    return value if value is None or given is None else given(reference, value)


def _text(path: str, template: str, scope: Mapping[str, Any], given: Given | None = None) -> str:
    reference = _parse(path)
    value = _value(reference, scope, given)
    if value is None:
        raise ValidationError(
            "empty_reference",
            f"{reference} is empty, but {_short(template)} needs it",
            {"text": str(reference)},
        )
    return value if isinstance(value, str) else json.dumps(value)


def _parse(text: str) -> Reference:
    if not _PATH.fullmatch(text):
        raise ValidationError(
            "invalid_reference",
            f"${{{_short(text)}}} is not a plain name like ${{plan.rounds}}: there are no formulas",
            {"text": _short(text)},
        )
    source, *path = text.split(".")
    if source not in SOURCES or not path:
        raise ValidationError(
            "invalid_reference",
            f"${{{text}}} points nowhere: a reference starts with one of {', '.join(SOURCES)}, then names a"
            " value",
            {"text": _short(text)},
        )
    return Reference(source, tuple(path))


def _short(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


__all__ = [
    "CARD_SOURCES",
    "FILE_SOURCES",
    "Reference",
    "SOURCES",
    "fill",
    "fill_known",
    "has_reference",
    "look_up",
    "reference_problems",
    "references",
    "whole",
]
