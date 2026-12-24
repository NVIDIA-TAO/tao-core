# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans as the plan threads see them (``khai.harness.planning.ports.PlanBackend``)."""

from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from khai.core.workflow.names import PlanStatus
from khai.harness.workflow.plans.messages import Messages
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.plans.service import PlanService
from khai.harness.workflow.plans.view import PlanView

SAMPLE = 20  # how many of the last plans say how long a plan takes
_OPEN = tuple(status for status in PlanStatus if not status.ended)


class WorkflowPlanBackend:
    """``PlanBackend`` for plans that run as workflows. The threads wake the supervisor and talk to the user;
    everything that needs no agent is done by the plans' own driver."""

    def __init__(self, service: PlanService) -> None:
        self.service, self.store = service, service.store
        self.view, self.messages = PlanView(service.parts), Messages(service.parts)

    def queue(self) -> dict[str, Any]:
        """Every conversation's plans that need something. A plan that waits for a problem outside KHAI is
        ``executing``: it goes on by itself, so nothing is ``resuming``."""
        plans, now = self.store.plans(statuses=_OPEN), self.store.clock()
        times = self.store.run_times(SAMPLE)
        typical = median(times) if times else None
        waiting = dict.fromkeys(command.plan_id for command in self.store.waiting_commands())
        idle = [plan for plan in map(self.store.plan, waiting) if _is_idle(plan)]
        return {
            "queued": [
                {**self._entry(plan), "expected_seconds": typical}
                for plan in plans
                if plan.status is PlanStatus.QUEUED
            ],
            "executing": [
                {
                    **self._entry(plan),
                    "status": plan.status.value,
                    "leased": (plan.lease_until or 0.0) > now,
                    "remaining_seconds": _remaining(plan, typical, now),
                }
                for plan in plans
                if plan.status is not PlanStatus.QUEUED
            ],
            "commands": [self._entry(plan) for plan in idle],
            "resuming": [],
            "to_report": self.messages.unsent(),
        }

    def start(self, owner: str, plan_id: str, executor: str) -> Mapping[str, Any]:
        """Start a queued plan for ``executor``."""
        return self.service.start(owner, plan_id, executor)

    def status(self, owner: str, plan_id: str, lease: str | None = None) -> Mapping[str, Any]:
        """The plan as people and agents see it. With ``lease``, it belongs to that executor from now on."""
        plan = self.service.lease(owner, plan_id, lease) if lease else self.service.owned(owner, plan_id)
        return self.view.whole(plan)

    def runs(self, owner: str, plan_id: str, last: int) -> Sequence[str]:
        """The last reports about the plan, oldest first."""
        self.service.owned(owner, plan_id)
        return [report.report for report in self.store.reports(plan_id, last)]

    def record_run(self, owner: str, plan_id: str, run: Mapping[str, Any]) -> Mapping[str, Any]:
        """Keep an agent's report."""
        return self.service.record_run(owner, plan_id, run)

    def reported(self, owner: str, plan_id: str, event: str, ref: str | None = None) -> Mapping[str, Any]:
        """The user has heard a message."""
        self.service.owned(owner, plan_id)
        self.store.tell(plan_id, event, ref or "")
        return {"plan_id": plan_id, "event": event, "reported": True}

    def resume(self, owner: str, plan_id: str, idempotency_key: str) -> Mapping[str, Any]:
        """Go on with a failed plan."""
        return self.service.resume(owner, idempotency_key, plan_id)

    def _entry(self, plan: Plan) -> dict[str, Any]:
        terms = self.service.parts.domain(plan.plan_id).terms(plan.spec)
        return {"plan_id": plan.plan_id, "owner": plan.owner, **terms}


def _is_idle(plan: Plan) -> bool:
    """Whether no executor looks after the plan, so somebody has to wake the supervisor for a command."""
    return plan.status is PlanStatus.QUEUED or plan.status.ended


def _remaining(plan: Plan, typical: float | None, now: float) -> float | None:
    """How much longer a started plan is expected to run; None when nobody knows."""
    ran = now - plan.started_at if plan.started_at is not None else 0.0
    if typical is None or ran >= typical:
        return None
    left = typical - ran
    return left if plan.deadline is None else max(0.0, min(left, plan.deadline - now))


__all__ = ["WorkflowPlanBackend"]
