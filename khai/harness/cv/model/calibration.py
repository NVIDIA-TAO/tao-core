# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data that an INT8 copy of a model needs.

An INT8 copy has only 256 values for each number inside the model. A look at some usual images shows which
range these values have to cover. An FP16 copy needs no data, and the program that makes it takes none.

So a file gives the data to the step that picks the precision, and that step hands it on only to a copy that
needs it. This module says what is missing there before anything runs.
"""

from collections.abc import Iterable, Iterator

from khai.core.cv.schema.export import CALIBRATED_PRECISIONS
from khai.core.cv.vocab import Operation
from khai.core.workflow.references import Reference, whole
from khai.harness.cv.model.ladder import NEXT_PRECISION
from khai.harness.cv.roles import CALIBRATES, DATA, frozen_data
from khai.harness.workflow.compile import Approved, Draft, DraftStep

_DATA = "calibration"  # the input of the rule and the field of the request that hold the data


def calibration_problems(draft: Draft, approved: Approved) -> Iterator[str]:
    """Every step that can make an INT8 copy and has no data for it, and every one that gives data to a copy
    that takes none."""
    for step in draft.steps:
        if step.task.get("function") == NEXT_PRECISION:
            if _calibrated(step.task["request"]["allowed"]) and _DATA not in step.inputs:
                yield f"{step.name}: {_missing(_plan_data(draft, approved))}"
        elif step.operation == Operation.QUANTIZE:
            yield from _copy_problems(step, draft, approved)


def _copy_problems(step: DraftStep, draft: Draft, approved: Approved) -> Iterator[str]:
    request = step.task["job"].get("request") or {}
    asked, data = whole(request.get("precision")), step.connected(request.get(_DATA))
    given = step.settings.get(asked.path[0]) if asked else request.get("precision")
    chooser = whole(given)
    if chooser is None:  # the file says the precision
        if given in CALIBRATED_PRECISIONS and data is None:
            yield f"{step.name}: {_missing(_plan_data(draft, approved))}"
        elif given is not None and given not in CALIBRATED_PRECISIONS and data is not None:
            yield f"{step.name}: a copy at {given} takes no {_DATA} data. Leave the line {_DATA} out"
        return
    if not _calibrated(step.checks[asked.path[0]].get("enum") or ()):
        return
    line = str(Reference("steps", (chooser.path[0], "outputs", _DATA)))
    if data is None:
        yield f"{step.name}: {_missing(line)}"
    elif data != line:
        yield (
            f"{step.name}: only an INT8 copy takes {_DATA} data, and the step that picks the precision knows"
            f" when. Use this line:  {_DATA}: {line}"
        )


def _calibrated(precisions: Iterable[str]) -> bool:
    return not CALIBRATED_PRECISIONS.isdisjoint(precisions)


def _missing(line: str | None) -> str:
    hint = f" Add this line:  {_DATA}: {line}" if line else ""
    return f"an INT8 copy needs {_DATA} data.{hint}"


def _plan_data(draft: Draft, approved: Approved) -> str | None:
    """The plan's data for it, as a step of the file has frozen it."""
    has = approved.values.get(DATA) or {}
    return next((frozen_data(draft, role) for role in CALIBRATES if role in has), None)


__all__ = ["calibration_problems"]
