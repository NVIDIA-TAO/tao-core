# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loop records and their states.

A plan waits in the queue (``queued``) until the plan executor starts it, then runs attempts one
at a time. An attempt is one teacher run with the gears of one plan
revision. It has a Data Gear stage and, when the agent asks for it, a Model Gear stage. Each
stage runs steps. A plan fails (``failed``) when the worker fails its preflight check as a stage
starts there. Once the plan supervisor finished a plan whose request gave a benchmark, the plan scores
its final checkpoint on it once (a ``benchmark`` stage of the delivered attempt; the plan stays
``running`` while it runs, as with any running stage) before it ends as decided.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from khai.harness.cv.targets import Gear

SECONDS_PER_HOUR = 3600


class LoopStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_DECISION = "awaiting_decision"
    STOPPING = "stopping"
    CANDIDATE_FOUND = "candidate_found"
    EXHAUSTED = "exhausted"
    COMPLETED = "completed"  # a workflow that judges no candidate (``Workflow.profile``) ran its steps
    STOPPED = "stopped"
    # the plan cannot run on (``reason``: why): its worker failed the preflight check, its host killed a
    # step's Job, its gap analysis was rate-limited, or a step of a workflow that judges no candidate
    # failed (that one does not resume)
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
    """One teacher run of the plan: the revision whose gears it runs (``gears`` is read from that
    revision, not stored with the attempt)."""

    plan_id: str
    number: int
    revision: int
    gears: Mapping[str, Any]
    reason: str

    @property
    def model_id(self) -> str:
        return self.gears["model"]["model_id"]

    @property
    def gpu_seconds(self) -> float:
        return self.gears["budget"]["gpu_hours"] * SECONDS_PER_HOUR


@dataclass(frozen=True)
class Stage:
    """One gear of one attempt, with the extracted outcome and the agent's judgment of it."""

    plan_id: str
    attempt: int
    gear: Gear
    status: StageStatus
    outcome: Mapping[str, Any] | None = None
    judgment: Mapping[str, Any] | None = None
    ended_at: float | None = None  # when it ended and its outcome was extracted
    progress_reported_at: float | None = None  # when the user was told it ended
    decision_overdue_reported_at: float | None = None  # when told its decision is overdue

    @property
    def ref(self) -> str:
        """The stage's id within its plan, ``<attempt>/<gear>``."""
        return f"{self.attempt}/{self.gear.value}"


@dataclass(frozen=True)
class Segment:
    """One workflow segment the plan supervisor ran in an attempt (``cv/segments.py``): ``index`` orders
    the plan's segments, ``job`` is its session request (``cv/segment_session.py``) and ``job_id`` its
    session. ``digest`` is the supervisor's wake message once it ended. ``gpu_seconds`` is the attempt's
    GPU time when the segment was last read: its segments share the attempt's compute Projects, so it
    counts every segment of the attempt so far."""

    plan_id: str
    attempt: int
    index: int
    name: str
    status: StepStatus
    job: Mapping[str, Any]
    job_id: str
    created_at: float
    digest: str | None = None
    error_code: str | None = None
    gpu_seconds: float = 0.0
    ended_at: float | None = None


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
    plan_id: str
    attempt: int
    gear: Gear
    index: int
    name: str
    status: StepStatus
    job: Mapping[str, Any] | None = None
    result: Mapping[str, Any] | None = None
    error: str | None = None
    gpu_seconds: float = 0.0
    error_code: str | None = None  # a failed job's error code, when its backend gave one
    error_details: Mapping[str, Any] | None = None  # that error's JSON details (evidence, remediation)

    @property
    def job_id(self) -> str:
        return f"{self.plan_id}.{self.attempt}.{self.gear.value}.{self.name}"
