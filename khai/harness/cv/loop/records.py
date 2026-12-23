# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loop records and their states.

A plan waits in the queue (``queued``) until the plan executor starts it, then runs attempts one
at a time. An attempt is one model run with the gears of one plan revision. It is a list of
stages: the first is the gear and workflow of the plan's request, and each later one is a gear the
plan supervisor chose for what the stage before it left unmet (``next-stage``). A stage is one
gear's workflow; the loop knows its gear only as text. Each stage runs steps. A plan fails
(``failed``) when the worker fails its preflight check as a stage starts there.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from khai.core.cv.container import ExecutionPort
from khai.harness.cv.recipes import Step

SECONDS_PER_HOUR = 3600


class LoopStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_DECISION = "awaiting_decision"
    # ``idle``: a task plan whose stage ended; not terminal — it waits for a follow-up or closes.
    IDLE = "idle"
    STOPPING = "stopping"
    CANDIDATE_FOUND = "candidate_found"
    EXHAUSTED = "exhausted"
    # ``completed``: a task plan closed (by the user, or by its idle timeout).
    COMPLETED = "completed"
    STOPPED = "stopped"
    # the plan cannot run (``reason``: why): its worker failed the preflight check, a site input
    # could not be read, its gap analysis was rate-limited, or a step of a plan that judges no
    # candidate failed (that one does not resume)
    FAILED = "failed"

    @property
    def terminal(self) -> bool:
        return self in (
            LoopStatus.CANDIDATE_FOUND,
            LoopStatus.EXHAUSTED,
            LoopStatus.COMPLETED,
            LoopStatus.STOPPED,
            LoopStatus.FAILED,
        )


class StageStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(str, Enum):
    PENDING = "pending"
    SUBMITTING = "submitting"
    SUBMITTED = "submitted"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (StepStatus.SUCCEEDED, StepStatus.FAILED, StepStatus.CANCELLED)


DEFAULT_OWNER = "local"


@dataclass(frozen=True)
class Plan:
    plan_id: str
    spec: Mapping[str, Any]
    status: LoopStatus
    reason: str
    created_at: float
    owner: str = DEFAULT_OWNER
    parent_plan_id: str | None = None  # the plan this one replaced (``replan``)
    started_at: float | None = None  # when the plan executor started it; None while queued
    executor_id: str | None = None  # the plan executor driving it, while its lease lasts
    lease_until: float | None = None
    submitted_reported_at: float | None = None  # when the user was told it was submitted
    ended_reported_at: float | None = None  # when the user was told it ended
    # A failed plan the plan scheduler resumes by itself at this time (its gap analysis was
    # rate-limited by its VLM endpoint), and how many times it was resumed so since the user
    # last did.
    auto_resume_at: float | None = None
    auto_resumes: int = 0

    @property
    def revision(self) -> int:
        """The PlanSpec revision this record holds (1 for the original plan)."""
        return self.spec.get("revision", 1)

    @property
    def deadline(self) -> float | None:
        """The wall-time limit, counted from the start (a queued plan has none yet)."""
        wall_time = self.spec["budget"].get("wall_clock_s")
        if wall_time is None or self.started_at is None:
            return None
        return self.started_at + wall_time

    @property
    def gpu_seconds(self) -> float:
        return self.spec["budget"]["gpu_hours"] * SECONDS_PER_HOUR

    @property
    def max_teachers(self) -> int:
        return self.spec["scope"]["max_teachers"]


@dataclass(frozen=True)
class Attempt:
    """One model's run of the plan: the revision whose gears it runs (``gears`` is read from that
    revision, not stored with the attempt)."""

    plan_id: str
    number: int
    revision: int
    gears: Mapping[str, Any]
    reason: str

    @property
    def model_id(self) -> str | None:
        """The attempt's bound model; ``None`` for a plan whose request names none."""
        return (self.gears.get("model") or {}).get("model_id")

    @property
    def gpu_seconds(self) -> float:
        return self.gears["budget"]["gpu_hours"] * SECONDS_PER_HOUR


@dataclass(frozen=True)
class Stage:
    """One stage of one attempt: the ``gear`` it is a session of (its name, as the gear's
    declaration gives it; an optimize attempt runs a gear once — a task plan's follow-ups may run
    one again) and the ``workflow`` it runs, with the extracted outcome and the agent's judgment
    of it. ``position`` is its place in its attempt (1: the stage the plan's request starts);
    the store keys the stage by it.
    """

    plan_id: str
    attempt: int
    gear: str
    workflow: str
    status: StageStatus
    outcome: Mapping[str, Any] | None = None
    judgment: Mapping[str, Any] | None = None
    ended_at: float | None = None  # when it ended and its outcome was extracted
    progress_reported_at: float | None = None  # when the user was told it ended
    decision_overdue_reported_at: float | None = None  # when told its decision is overdue
    position: int = 1

    @property
    def ref(self) -> str:
        """The stage's id within its plan, ``<attempt>/<gear>``."""
        return f"{self.attempt}/{self.gear}"


@dataclass(frozen=True)
class StagePort:
    """How the stages at one place of an attempt run: the steps of their recipe and the backend
    their jobs go to, which a stage gets by its name (``backends``: the gear sessions keep one
    backend per stage name, its sessions filed under that name).
    """

    steps: tuple[Step, ...]
    backends: Callable[[str], ExecutionPort]

    @classmethod
    def shared(cls, steps: tuple[Step, ...], backend: ExecutionPort) -> "StagePort":
        """A port whose stages all go to ``backend``, whatever their name."""
        return cls(steps, lambda name: backend)


@dataclass(frozen=True)
class StagePorts:
    """The stages a plan can run, by their place in an attempt: ``first`` runs the stage the
    plan's request starts, ``following`` every stage a ``next-stage`` decision adds. No port is
    chosen by a gear's name; a stage's name only picks its backend within its port.
    """

    first: StagePort
    following: StagePort

    def at(self, position: int) -> StagePort:
        """The port of the stage at ``position`` of its attempt."""
        return self.first if position == 1 else self.following


@dataclass(frozen=True)
class AgentReport:
    """What an agent reported after acting on a plan (its private history is stored elsewhere)."""

    plan_id: str
    revision: int
    agent: str
    report: str
    created_at: float


class CommandKind(str, Enum):
    """What the user commanded for an existing plan, through Intake."""

    CHANGE = "change"
    STOP = "stop"


@dataclass(frozen=True)
class PlanCommand:
    """The user's command about an existing plan, waiting for the plan supervisor.

    ``text`` is the command in Intake's words. ``handled_at`` and ``report`` are set when the plan
    supervisor has acted on it; ``reported_at`` when the user was told. ``origin`` is what it came
    from: the user's ``request`` of the turn that posted it (``{message_id, text}``; None when not known).
    """

    command_id: str
    plan_id: str
    kind: CommandKind
    text: str
    created_at: float
    handled_at: float | None = None
    report: str | None = None
    reported_at: float | None = None
    origin: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class StepRecord:
    """One step of a stage (``gear``: the stage's; ``position``: the stage's place in its attempt).
    ``job_id``: the id its job is submitted under, fixed when the step is stored
    (``<plan>.<attempt>.<stage>.<step>``; a step stored before stages were named after their gears
    keeps the id of that time), so the backend finds the same job again after a restart or an
    upgrade.
    """

    plan_id: str
    attempt: int
    gear: str
    index: int
    name: str
    status: StepStatus
    job_id: str
    job: Mapping[str, Any] | None = None
    result: Mapping[str, Any] | None = None
    error: str | None = None
    gpu_seconds: float = 0.0
    error_code: str | None = None  # a failed job's error code, when its backend gave one
    error_details: Mapping[str, Any] | None = None  # that error's JSON details (evidence, remediation)
    position: int = 1
