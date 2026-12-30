# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What is saved of a plan: the plan itself, its proposal, the files that the supervisor wrote for it, what
the user said about it and what the agents reported."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from khai.core.workflow.names import CommandKind, PlanStatus, Reason

SECONDS_PER_HOUR = 3600.0
CODE, SUPERVISOR, USER = "code", "supervisor", "user"  # who ended a plan


def timestamp(seconds: float) -> str:
    """A time as people and files see it."""
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class PlanLimits:
    """What the user approved. ``gpu_seconds``: the GPU time of all gears together. ``wall_seconds``: how long
    the plan may take from its start. ``final_gpu_seconds``: for the score of the test set, on top of the
    budget. ``gpus``: how many GPUs its steps may have at the same time. None: no limit.

    ``gpu_seconds_before`` and ``wall_seconds_before``: what was used of these limits before the plan began.
    A plan that takes the place of another one without a new approval has to do with what that one left.
    """

    gpu_seconds: float | None = None
    wall_seconds: float | None = None
    final_gpu_seconds: float | None = None
    gpus: int | None = None
    gpu_seconds_before: float = 0.0
    wall_seconds_before: float = 0.0


@dataclass(frozen=True)
class Decision:
    """That a plan is to end. It is saved before anything is done about it, so a restart goes on with it.

    ``by``: who ended it (``code``, ``supervisor``, ``user``), and ``reason`` why. ``status``: what the plan
    will be then; None: what its results say. ``score``: whether the test set may be scored. ``note``: the
    supervisor's words for the report. ``limit``: the budget or the time, when only that kept the plan from
    going on.
    """

    by: str
    reason: str
    status: PlanStatus | None = None
    score: bool = True
    note: str = ""
    limit: Reason | None = None


@dataclass(frozen=True)
class Plan:
    """One approved plan.

    ``spec``: what was approved, as its domain writes it. ``servers``: the site's servers that it was approved
    with, also as its domain writes them; its steps call these, whatever the site has now. ``settings``: the
    settings of single steps that the user agreed to, by step card, in this plan or in one that it builds on.
    ``prepared``: what KHAI got for the gears that may run next, such as where the files of a model are.
    ``since``: when it got its status. ``retry_at``: when KHAI tries again what failed for a reason outside
    KHAI. ``lost_seconds``: how long the plan stood still as a failed one, which its time limit does not
    count.

    A plan can build on two others, and what they have finished is not done again: ``parent_plan_id`` is the
    plan whose place it took, and ``continues`` the ended one that it goes on from.
    """

    plan_id: str
    owner: str
    status: PlanStatus
    reason: str
    spec: Mapping[str, Any]
    limits: PlanLimits
    created_at: float
    since: float
    servers: Mapping[str, Any] = field(default_factory=dict)
    settings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    prepared: Mapping[str, Any] = field(default_factory=dict)
    parent_plan_id: str | None = None
    continues: str | None = None
    decision: Decision | None = None
    delivery: Mapping[str, Any] | None = None
    executor_id: str | None = None
    lease_until: float | None = None
    retry_at: float | None = None
    lost_seconds: float = 0.0
    started_at: float | None = None
    ended_at: float | None = None

    @property
    def deadline(self) -> float | None:
        """When its time is up; None before it starts, and for a plan without a limit."""
        limits = self.limits
        if self.started_at is None or limits.wall_seconds is None:
            return None
        return self.started_at + limits.wall_seconds - limits.wall_seconds_before + self.lost_seconds


@dataclass(frozen=True)
class Proposal:
    """What waits for the user's approval; each conversation has one at most.

    ``task``: the request as the agent wrote it. ``draft``: the same, complete and checked, with what the user
    is shown (``summary``). ``digest``: the one of the request itself. ``origin``: the user's request and the
    intent that it came from. ``replaces``: for a change of a plan, its ``plan_id``, the ``reason`` and the
    ``command_id`` of the user's wish. ``continues``: the ended plan that the new one goes on from.
    """

    owner: str
    task: Any
    digest: str
    draft: Mapping[str, Any]
    created_at: float
    origin: Mapping[str, Any] | None = None
    replaces: Mapping[str, str] | None = None
    continues: str | None = None


@dataclass(frozen=True)
class WrittenFile:
    """One workflow file that the supervisor gave to the compile step. ``version``: the number it gets when it
    runs. ``lock``: the compiled file, None when it had ``problems``."""

    seq: int
    plan_id: str
    gear: str
    number: int
    version: int
    source: str
    lock: Mapping[str, Any] | None
    problems: tuple[str, ...]
    notes: tuple[str, ...]
    created_at: float


@dataclass(frozen=True)
class PlanCommand:
    """What the user wants of a plan, in Intake's words. ``origin``: the user's request that it came from.
    ``report``: what was done about it."""

    command_id: str
    plan_id: str
    kind: CommandKind
    text: str
    created_at: float
    origin: Mapping[str, Any] | None = None
    handled_at: float | None = None
    report: str | None = None


@dataclass(frozen=True)
class Question:
    """What the supervisor asks the user. ``settings``: the settings that are added to the plan when the user
    says yes, by step card. ``agreed``: that yes or no."""

    question_id: str
    plan_id: str
    text: str
    settings: Mapping[str, Mapping[str, Any]]
    asked_at: float
    answer: str | None = None
    agreed: bool | None = None
    answered_at: float | None = None


@dataclass(frozen=True)
class Refusal:
    """A call that KHAI has refused, and why. ``arguments``: what the caller gave it. In these and in the
    ``details`` long values are cut and secrets are masked. ``plan_id``: the plan that the call was about."""

    owner: str
    action: str
    code: str
    message: str
    details: Mapping[str, Any]
    arguments: Mapping[str, Any]
    created_at: float
    plan_id: str | None = None


@dataclass(frozen=True)
class AgentReport:
    """What an agent said after it had acted on a plan. Its private history is stored elsewhere."""

    plan_id: str
    agent: str
    report: str
    created_at: float
    command_id: str | None = None


@dataclass(frozen=True)
class OldPlan:
    """A plan that this site ran with an earlier version of KHAI. It has ended, and nothing of it can go on.
    ``report``: the file that says what came out; None when it has none."""

    plan_id: str
    owner: str
    status: str
    reason: str
    created_at: float
    report: str | None = None


__all__ = [
    "AgentReport",
    "CODE",
    "Decision",
    "OldPlan",
    "Plan",
    "PlanCommand",
    "PlanLimits",
    "Proposal",
    "Question",
    "Refusal",
    "SECONDS_PER_HOUR",
    "SUPERVISOR",
    "USER",
    "WrittenFile",
    "timestamp",
]
