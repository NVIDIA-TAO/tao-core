# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``code`` steps: fixed rules that run inside KHAI's own process, such as "keep the better model".

A rule is a plain Python function in the folder of a skill. The step card names it by its file and its name
(``function: scripts/keep_best.py:keep_best``). It gets the step's inputs, settings and request, and returns
the outputs. The same values always give the same answer, and it changes nothing outside itself, so a step
that a restart cut off simply runs again. It should take seconds: nothing can stop it while it runs. Longer
work belongs into a program of its own (``command:``).
"""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.errors import KhaiError, ValidationError
from khai.core.workflow.files import LockedStep
from khai.core.workflow.names import Cause, StepState
from khai.core.workflow.references import fill
from khai.harness.workflow.objects import ObjectStore
from khai.harness.workflow.skill_code import SkillCode
from khai.harness.workflow.steps import StepCall, StepFailed, StepStatus
from khai.harness.workflow.store import StepKey


@dataclass(frozen=True)
class RuleCall:
    """What a rule gets: every input of its card by name (None for one that is empty, or that the workflow
    file leaves out), ``settings`` (the step's ``with``), ``request`` (what the card gives it, which no
    workflow file can change), the round (0 outside a loop) and a ``folder`` for files it writes. ``objects``
    has the files that the values name, and ``models`` the models that the site knows, by their id."""

    inputs: Mapping[str, Any]
    settings: Mapping[str, Any]
    request: Mapping[str, Any]
    round: int
    folder: Path
    objects: ObjectStore | None = None
    models: Any = None


Rule = Callable[[RuleCall], Mapping[str, Any]]


FindRule = Callable[[LockedStep], Rule]


def skill_rules(code: SkillCode) -> FindRule:
    """The rules of ``CodeSteps`` from the folders of the skills, with the files that the workflow was
    compiled with."""

    def find(step: LockedStep) -> Rule:
        skill = code.folders.skill_of(step.uses)
        return code.function(skill, step.task["function"], step.skill["fingerprint"])

    return find


class CodeSteps:
    """Runs ``code`` steps in the step's own thread. ``find``: the function of a step; a ``ValidationError``
    says why there is none. ``objects`` and ``models``: what every rule gets of the site (``RuleCall``)."""

    def __init__(self, find: FindRule, objects: ObjectStore | None = None, models: Any = None) -> None:
        self.find, self.objects, self.models = find, objects, models
        self._done: dict[StepKey, Mapping[str, Any]] = {}
        self._lock = threading.Lock()

    def start(self, call: StepCall) -> None:
        """Run the rule."""
        try:
            rule = self.find(call.step)
        except ValidationError as error:
            raise StepFailed(Cause.BAD_REQUEST, error.message) from error
        scope = {**call.scope, "inputs": call.inputs, "with": call.settings}
        try:
            outputs = rule(
                RuleCall(
                    inputs=call.every_input,
                    settings=call.settings,
                    request=fill(call.step.task.get("request", {}), scope),
                    round=call.key.round,
                    folder=call.folder,
                    objects=self.objects,
                    models=self.models,
                )
            )
        except (KhaiError, ValueError) as error:
            raise StepFailed(Cause.PROGRAM_ERROR, f"{call.step.uses}: {error}") from error
        with self._lock:
            self._done[call.key] = outputs

    def poll(self, call: StepCall) -> StepStatus:
        """Done as soon as ``start`` has returned; unknown after a restart."""
        with self._lock:
            return StepStatus(StepState.SUCCEEDED if call.key in self._done else StepState.WAITING)

    def cancel(self, call: StepCall) -> StepStatus:
        """Forget the answer: nothing runs that could be stopped."""
        with self._lock:
            self._done.pop(call.key, None)
        return StepStatus(StepState.CANCELLED)

    def outputs(self, call: StepCall) -> Mapping[str, Any]:
        """The rule's answer."""
        with self._lock:
            return self._done.pop(call.key)


__all__ = ["CodeSteps", "FindRule", "Rule", "RuleCall", "skill_rules"]
