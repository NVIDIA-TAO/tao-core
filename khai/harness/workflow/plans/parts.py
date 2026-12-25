# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the parts of the plan layer share: the saved plans, the engine, the field of work and the site."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from khai.core.workflow.names import PlanStatus, Reason, RunState
from khai.harness.workflow.compile import Offer
from khai.harness.workflow.engine import WorkflowEngine
from khai.harness.workflow.plans.domain import GearChoice, PlanDomain, PlanFacts
from khai.harness.workflow.plans.records import USER, Decision, Plan
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.store import RunLimits, WorkflowStore

RUN_OVER = (RunState.ENDED, RunState.CANCELLED)
PREPARING = "KHAI gets what the next gear needs"  # why a plan runs while no gear does


def used_gpu_seconds(store: WorkflowStore, plan: Plan) -> float:
    """The GPU time that counts against the budget of ``plan``: what its steps have used so far, and what was
    used before it began."""
    return plan.limits.gpu_seconds_before + store.gpu_seconds(plan.plan_id)


@dataclass(frozen=True)
class PlanOptions:
    """Numbers that a site may change. ``waits``: how long KHAI waits before it tries a step again that failed
    for a reason outside KHAI, each time a bit longer; the last one repeats. ``useful_seconds``: with less
    than this left of the budget or the time, no further gear is worth starting. ``wrong_files``: how many
    wrong workflow files in a row end a plan, and ``idle_reports`` how many turns in which the supervisor
    decides nothing. ``overdue_seconds`` and ``waiting_seconds``: when the user is told that a decision takes
    long, and that a step still waits for a GPU. ``lease_seconds``: how long a plan belongs to the executor
    that asked for it last."""

    waits: tuple[float, ...] = (60.0, 300.0, 900.0, 1800.0)
    useful_seconds: float = 30.0
    wrong_files: int = 3
    idle_reports: int = 5
    overdue_seconds: float = 600.0
    waiting_seconds: float = 300.0
    lease_seconds: float = 120.0


@dataclass(frozen=True)
class PlanParts:
    """``domain``: the field of work, for a plan that exists (its id) or as the site is now (None). ``offer``:
    what the site has at this moment for a workflow file of a plan. ``workspace``: the folder of the plans'
    folders. ``close``: closes what is still open of a plan on the workers, once nothing of it runs any
    more."""

    store: PlanStore
    engine: WorkflowEngine
    domain: Callable[[str | None], PlanDomain]
    offer: Callable[[str], Offer]
    workspace: Path
    options: PlanOptions = PlanOptions()
    close: Callable[[str], None] = lambda plan_id: None

    def folder(self, plan_id: str) -> Path:
        """The folder of a plan."""
        return self.workspace / plan_id

    def facts(self, plan: Plan) -> PlanFacts:
        """The plan as things stand: a run that goes on has the results it has so far."""
        runs = [
            replace(run, delivered=self.engine.results(run.run_id)) if run.delivered is None else run
            for run in self.engine.store.runs(plan.plan_id)
        ]
        return PlanFacts(plan, tuple(runs), self.folder(plan.plan_id))

    def limits(self, plan: Plan) -> RunLimits:
        """The plan's limits as the engine keeps them."""
        gpu_seconds = plan.limits.gpu_seconds
        if gpu_seconds is not None:
            gpu_seconds -= plan.limits.gpu_seconds_before
        return RunLimits(gpu_seconds, plan.deadline, plan.limits.final_gpu_seconds, plan.limits.gpus)

    def gpu_seconds(self, plan: Plan) -> float:
        """The GPU time that counts against the plan's budget."""
        return used_gpu_seconds(self.engine.store, plan)

    def used_up(self, plan: Plan) -> Reason | None:
        """The limit that leaves no room for another gear, if one does."""
        least, deadline, budget = self.options.useful_seconds, plan.deadline, plan.limits.gpu_seconds
        if deadline is not None and deadline - self.store.clock() < least:
            return Reason.WALL_CLOCK
        return Reason.BUDGET if budget is not None and budget - self.gpu_seconds(plan) < least else None

    def choices(self, facts: PlanFacts) -> Sequence[GearChoice]:
        """The gears that may run next; none when the plan is done, or when its budget or its time is used
        up."""
        if self.used_up(facts.plan) is not None:
            return ()
        return self.domain(facts.plan.plan_id).choices(facts)

    def end(self, plan: Plan, decision: Decision) -> Plan:
        """Save that a plan is to end, and ask what runs for it to stop. The plan's driver does the rest."""
        stop = Reason.USER if decision.by == USER else Reason.SUPERVISOR
        with self.store.transaction():
            stopping = False
            for run in self.engine.store.runs(plan.plan_id):
                if run.state not in RUN_OVER and decision.status is not PlanStatus.FAILED:
                    self.engine.store.request_stop(run.run_id, stop.value)
                    stopping = True
            status = PlanStatus.STOPPING if stopping or decision.by == USER else PlanStatus.RUNNING
            return self.store.update(
                plan.plan_id, status=status, reason=decision.reason, decision=decision, retry_at=None
            )


__all__ = ["PREPARING", "PlanOptions", "PlanParts", "RUN_OVER", "used_gpu_seconds"]
