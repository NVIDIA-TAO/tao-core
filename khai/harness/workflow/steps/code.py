# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``code`` steps: fixed rules inside KHAI, such as "keep the better model".

A rule is a plain Python function that the site registers under the name a card gives (``deft.keep_best``). It
gets the step's inputs, settings and request, and returns the outputs. The same values always give the same
answer, and it changes nothing outside itself, so a step that a restart cut off simply runs again.
"""

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.errors import KhaiError
from khai.core.workflow.names import Cause, StepState
from khai.core.workflow.references import fill
from khai.harness.workflow.steps import StepCall, StepFailed, StepStatus
from khai.harness.workflow.store import StepKey


@dataclass(frozen=True)
class RuleCall:
    """What a rule gets: every input of its card by name (None for one that is empty, or that the workflow
    file leaves out), ``settings`` (the step's ``with``), ``request`` (what the card gives it, which no
    workflow file can change), the round (0 outside a loop) and a folder for files it writes."""

    inputs: Mapping[str, Any]
    settings: Mapping[str, Any]
    request: Mapping[str, Any]
    round: int
    folder: Path


Rule = Callable[[RuleCall], Mapping[str, Any]]


class CodeSteps:
    """Runs ``code`` steps in the step's own thread. ``rules``: the functions by the name a card uses."""

    def __init__(self, rules: Mapping[str, Rule]) -> None:
        self.rules = dict(rules)
        self._done: dict[StepKey, Mapping[str, Any]] = {}
        self._lock = threading.Lock()

    def start(self, call: StepCall) -> None:
        """Run the rule."""
        name = call.step.task["function"]
        rule = self.rules.get(name)
        if rule is None:
            raise StepFailed(Cause.BAD_REQUEST, f"This KHAI has no rule {name}")
        scope = {**call.scope, "inputs": call.inputs, "with": call.settings}
        try:
            outputs = rule(
                RuleCall(
                    inputs={name: call.inputs.get(name) for name in {**call.step.inputs, **call.inputs}},
                    settings=call.settings,
                    request=fill(call.step.task.get("request", {}), scope),
                    round=call.key.round,
                    folder=call.folder,
                )
            )
        except (KhaiError, ValueError) as error:
            raise StepFailed(Cause.PROGRAM_ERROR, f"{name}: {error}") from error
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


__all__ = ["CodeSteps", "Rule", "RuleCall"]
