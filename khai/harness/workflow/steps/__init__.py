# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the engine asks of a step type.

Each type is one class with four calls: ``start``, ``poll``, ``cancel`` and ``outputs`` (``StepRunner``). The
engine calls them from a thread of the step, so they may block; it decides everything else (order, limits,
retries, what is saved).

- ``docker``: a program in a container on a worker (``steps.docker``)
- ``code``: a fixed rule inside KHAI (``steps.code``)
- ``agent``: a small agent loop (``steps.agent``)

While a program runs, its runner keeps two files in the try's folder up to date, for whoever wants to know how
it goes: its log, and how far it is (``progress_of``).
"""

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from khai.core.interfaces.sandbox import INTAKE_SCRIPTS
from khai.core.workflow.files import LockedStep
from khai.core.workflow.names import Cause, StepState
from khai.harness.workflow.store import StepKey
from khai.harness.workflow.workers import Placement

LOG_FILE = "log.txt"  # in a try's folder: what its program printed
PROGRESS_FILE = "progress.json"  # and what it said last about how far it is


def progress_of(folder: Path) -> dict[str, Any] | None:
    """What the program of the try with this ``folder`` said last about how far it is; None when it said
    nothing. It is in a ``phase``, at ``step`` of ``of`` there, in an ``epoch``, with ``metrics``, or it has a
    ``message``: each one only when the program gave it. ``t``: when it said so."""
    file = folder / PROGRESS_FILE
    return json.loads(file.read_text()) if file.is_file() else None


@dataclass(frozen=True)
class ScriptCall:
    """One standalone project in a reserved scope. There is no saved workflow to resume."""

    key: StepKey
    placement: Placement
    image: str
    limit_seconds: float
    stopping: threading.Event = field(default_factory=threading.Event, compare=False)

    plan_id = INTAKE_SCRIPTS

    def say(self, waiting_for: str) -> None:
        """There is no plan progress to update."""


@dataclass(frozen=True)
class StepCall:
    """One try of one step, with all it needs.

    ``inputs`` and ``settings``: the values, references already followed. ``scope``: what else the step's own
    references read (``loop``). ``folder``: the try's folder in the plan's folder, for its request, its log
    and its result. ``placement``: its worker and its GPUs, for a step that runs on one. ``limit_seconds``:
    how long its program may run. ``used_seconds``: how long programs of this try have run before the gateway
    started again, for a runner that then begins from the start. ``stopping`` is set when the step has to
    stop: a call that waits (for an image, for a rate limit) looks at it, and tells the user with ``say`` what
    it waits for.
    """

    key: StepKey
    plan_id: str
    step: LockedStep
    inputs: Mapping[str, Any]
    settings: Mapping[str, Any]
    runtime: Mapping[str, Any]
    scope: Mapping[str, Any]
    folder: Path
    limit_seconds: float
    placement: Placement | None = None
    used_seconds: float = 0.0
    stopping: threading.Event = field(default_factory=threading.Event, compare=False)
    say: Callable[[str], None] = field(default=lambda waiting_for: None, compare=False)

    @property
    def every_input(self) -> dict[str, Any]:
        """The inputs with those that are empty, as None. ``inputs`` leaves them out."""
        return {name: self.inputs.get(name) for name in {**self.step.inputs, **self.inputs}}


@dataclass(frozen=True)
class StepStatus:
    """Where a try is, as its runner sees it. ``state``: ``RUNNING``, ``SUCCEEDED``, ``FAILED`` or
    ``CANCELLED``; ``WAITING`` means that nothing of the try was ever started, so it can start now.
    ``program_seconds``: how long its program has run (0 for a step whose time does not count).
    ``uncertain``: the time is a lower bound. ``waiting_for``: what a running try waits for before its
    program can work."""

    state: StepState
    program_seconds: float = 0.0
    uncertain: bool = False
    error: "StepFailed | None" = None
    waiting_for: str | None = None


class StepFailed(Exception):
    """A try failed. ``cause`` decides what happens next, ``message`` tells the user and the supervisor what
    went wrong, ``details`` holds what helps to repair it."""

    def __init__(self, cause: Cause, message: str, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.cause, self.message, self.details = cause, message, dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        """The failure as it is saved with the try."""
        return {"cause": self.cause.value, "message": self.message, "details": self.details}


class StepDeferred(Exception):
    """The step cannot start on this worker now, though nothing is wrong with it: a GPU is in use by
    another program, or the worker is full. It waits and is tried again, and no try is used up.
    ``waiting_for`` says for what, in words for the user."""

    def __init__(self, waiting_for: str) -> None:
        super().__init__(waiting_for)
        self.waiting_for = waiting_for


class StepRunner(Protocol):
    """One step type."""

    def start(self, call: StepCall) -> None:
        """Start the try. Calling it again for a try that has started changes nothing. ``StepFailed`` when it
        cannot run, ``StepDeferred`` when it cannot run now."""
        ...

    def poll(self, call: StepCall) -> StepStatus:
        """Where the try is. It also finds a try again that was started before the gateway restarted."""
        ...

    def cancel(self, call: StepCall) -> StepStatus:
        """Stop what still runs and release what the try holds (its container). It returns once nothing of
        the try runs any more; after an end of its own it only releases. ``StepFailed`` when the worker does
        not confirm the stop."""
        ...

    def outputs(self, call: StepCall) -> Mapping[str, Any]:
        """The outputs of a try that succeeded, by the names on its card, and release what it holds.
        ``StepFailed`` (``bad_output``) when one is missing or has the wrong form."""
        ...


__all__ = [
    "LOG_FILE",
    "PROGRESS_FILE",
    "ScriptCall",
    "StepCall",
    "StepDeferred",
    "StepFailed",
    "StepRunner",
    "StepStatus",
    "progress_of",
]
