# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A workflow file that the user has approved as it is, and the one that the supervisor has written after it.

The steps of a site's own pipeline are fixed: the user has seen them and has approved them. The checks of the
compile step alone cannot see whether somebody has changed them. Two files of the same format, for example,
could change places, and the file would still be a right one. So both files are compared line by line.
"""

from collections.abc import Iterator, Mapping
from typing import Any

from khai.core.workflow.files import FileLoop, FileStep, WorkflowFile
from khai.core.workflow.values import same, shown

Agreed = Mapping[str, Mapping[str, Any]]


def differences(file: WorkflowFile, approved: WorkflowFile, agreed: Agreed) -> list[str]:
    """Each place where ``file`` is not ``approved``, and what belongs there. The lines under ``metadata`` do
    not count, and neither does what the file says of ``agreed``: the settings of single steps that the user
    has agreed to since, by step card. The compile step checks those."""
    order, right_order = _order(file), _order(approved)
    if order != right_order:
        return [f"the steps are {', '.join(order)}, but the user has approved {', '.join(right_order)}"]
    now, right = dict(_lines(file, agreed)), dict(_lines(approved, agreed))
    found = []
    for place in {**right, **now}:
        if place not in now:
            found.append(f"{place} is missing. The user has approved {shown(right[place])}")
        elif place not in right:
            found.append(f"{place} is {shown(now[place])}, but the approved file has no such line")
        elif not same(now[place], right[place]):
            text = f"{place} is {shown(now[place])}, but the user has approved {shown(right[place])}"
            found.append(text)
    return found


def _order(file: WorkflowFile) -> list[str]:
    """Every step by its full name, in the order of the file; a loop has its name too."""
    names = []
    for item in file.steps:
        names.append(item.id)
        if isinstance(item, FileLoop):
            names += [f"{item.id}.{step.id}" for step in item.steps]
    return [*names, *(f"final.{step.id}" for step in file.final)]


def _lines(file: WorkflowFile, agreed: Agreed) -> Iterator[tuple[str, Any]]:
    """Everything that a file says, each value with its place."""
    for item in file.steps:
        if isinstance(item, FileStep):
            yield from _step(item, item.id, agreed)
            continue
        for name in ("max_rounds", "at_once", "allow_failed"):
            yield f"{item.id}.{name}", getattr(item, name)
        for name, rule in item.variables.items():
            yield from ((f"{item.id}.vars.{name}.{side}", rule[side]) for side in ("start", "next"))
        for step in item.steps:
            yield from _step(step, f"{item.id}.{step.id}", agreed)
    for step in file.final:
        yield from _step(step, f"final.{step.id}", agreed)
    yield from ((f"deliver.{name}", value) for name, value in file.deliver.items())


def _step(step: FileStep, place: str, agreed: Agreed) -> Iterator[tuple[str, Any]]:
    yield f"{place}.uses", step.uses
    yield from ((f"{place}.inputs.{name}", value) for name, value in step.inputs.items())
    for name, value in step.settings.items():
        if name not in agreed.get(step.uses, {}):
            yield f"{place}.with.{name}", value


__all__ = ["differences"]
