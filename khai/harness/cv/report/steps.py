# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the steps of a workflow run gave, found by what they do.

The names of the steps are chosen by whoever wrote the workflow file. So a report never looks for a name. It
asks for the step that mines, or the one that trains.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from khai.core.workflow.files import LockedStep, parse_lock
from khai.core.workflow.names import StepType
from khai.core.workflow.references import references
from khai.harness.workflow.store import RunRecord, TryRecord, WorkflowStore

SHORT = 1000  # how many characters of an output, as JSON, a report shows at most
_LARGE = 1000  # the digits after the point of such a number say nothing to a reader


def run_steps(store: WorkflowStore, run: RunRecord) -> dict[str, LockedStep]:
    """Every step of the run by its full name, also the ones that only an earlier version of the workflow
    had."""
    versions = range(1, run.version + 1)
    files = [parse_lock(store.lock_document(run.run_id, version)) for version in versions]
    return {step.name: step for file in files for step in file.every_step}


def gears_read(store: WorkflowStore, run: RunRecord) -> set[str]:
    """The earlier gears of the plan whose results the workflow file of the run reads."""
    document = store.lock_document(run.run_id, run.version)
    return {one.path[0] for one in references(document) if one.source == "gears"}


def work_of(step: LockedStep) -> str | None:
    """What a step does: the rule that its card says it is (``khai.harness.cv.rules``), the operation of its
    Job, or the step card of an agent and of a rule without a name."""
    if step.type is StepType.AGENT:
        return step.uses
    if step.type is StepType.CODE:
        # a workflow from before the rules moved into the skills has the name of the rule as its function
        function = step.task["function"]
        return step.task.get("rule") or (step.uses if ":" in function else function)
    return (step.task.get("job") or {}).get("operation")


def settings_of(record: TryRecord | None) -> Mapping[str, Any]:
    """The settings that a try ran with."""
    return {} if record is None else (record.request or {}).get("with") or {}


def in_short(step: LockedStep, outputs: Mapping[str, Any]) -> dict[str, Any]:
    """What a report shows of the ``outputs`` of a step that KHAI knows nothing about: a value with a type as
    it is, and of rows only how many (``{"rows": 6}``). Files and long values stay in the folder of the
    step."""
    found = {}
    for name, value in outputs.items():
        if "format" in step.outputs.get(name, {}):
            count = value.get("count") if isinstance(value, Mapping) else None
            value = None if count is None else {"rows": count}
        if value is not None and len(json.dumps(value)) <= SHORT:
            found[name] = value
    return found


def gave_text(outputs: Mapping[str, Any]) -> str:
    """What ``in_short`` has made of the outputs of a step, in one line: ``selection: rows 6; report: rows 8,
    removed 2``."""
    said = []
    for name, value in outputs.items():
        parts = [f"{key} {plain(one)}" for key, one in value.items()] if isinstance(value, Mapping) else []
        said.append(f"{name}: {', '.join(parts) or plain(value)}")
    return "; ".join(said) or "done"


def plain(value: Any) -> str:
    """A value as text in one line: a fraction with three digits, a list or a mapping as JSON."""
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < _LARGE else f"{value:,.0f}"
    return " ".join((value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)).split())


class Tries:
    """Some tries of a run, such as those of one round. ``steps``: every step of the run (``run_steps``)."""

    def __init__(self, tries: Sequence[TryRecord], steps: Mapping[str, LockedStep]) -> None:
        self.tries, self._steps = tries, steps

    def all(self, work: str) -> list[TryRecord]:
        """Every try of a step that does ``work``."""
        return [one for one in self.tries if work_of(self._steps[one.key.step]) == work]

    def last(self, work: str) -> TryRecord | None:
        """The newest of them that has a result."""
        return next((one for one in reversed(self.all(work)) if one.outputs is not None), None)

    def output(self, work: str, name: str) -> Any:
        """What that one gave as ``name``."""
        record = self.last(work)
        return None if record is None else record.outputs.get(name)

    def given(self, work: str, name: str) -> Any:
        """What that one got as its input ``name``."""
        record = self.last(work)
        return None if record is None else (record.request or {}).get("inputs", {}).get(name)


__all__ = [
    "SHORT",
    "Tries",
    "gave_text",
    "gears_read",
    "in_short",
    "plain",
    "run_steps",
    "settings_of",
    "work_of",
]
