# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI does for a plan by itself, with no agent.

``carry_on`` does all of it that can be done now, in the calling thread. It drives the run of the gear, tries
a step again after a problem outside KHAI, and brings a plan to its end: it stops what runs, scores the test
set, delivers the best result and writes the report. Everything that it goes by is saved, so after a restart
it goes on at the same place, and calling it once more does no harm.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from khai.core.workflow.names import Cause, PlanStatus, Reason, RunState
from khai.harness.logs import log_event
from khai.harness.workflow.plans.parts import RUN_OVER, PlanParts
from khai.harness.workflow.plans.records import CODE, USER, Decision, Plan
from khai.harness.workflow.store import FINAL, OPEN, RunBusy, RunRecord

_LOGGER = logging.getLogger(__name__)
_WAITING = (PlanStatus.AWAITING_DECISION, PlanStatus.AWAITING_ANSWER)
_ACTIVE = (PlanStatus.RUNNING, PlanStatus.STOPPING, *_WAITING)


class PlanWork:
    """The work on the plans of ``parts``."""

    def __init__(self, parts: PlanParts) -> None:
        self.parts, self.store, self.engine = parts, parts.store, parts.engine
        self._reported: dict[str, int] = {}  # how many rounds the last report of a plan has

    def due(self) -> list[str]:
        """The plans that KHAI can do something for now, oldest first."""
        return [plan.plan_id for plan in self.store.plans(statuses=_ACTIVE) if self._is_due(plan)]

    def _is_due(self, plan: Plan) -> bool:
        now = self.store.clock()
        if plan.decision is None and plan.status in _WAITING:
            return plan.deadline is not None and plan.deadline <= now
        return plan.retry_at is None or plan.retry_at <= now

    def carry_on(self, plan_id: str) -> None:
        """Do what can be done for a plan now. It ends when the plan has ended, or has to wait: for the
        supervisor, for the user, or for a later time."""
        plan = self.store.plan(plan_id)
        if plan.status not in _ACTIVE or not self._is_due(plan):
            return
        if plan.decision is None:
            plan = self._time_is_up(plan) if plan.status in _WAITING else self._drive(plan)
        if plan.decision is not None:
            self._end(plan)

    def held_up(self, plan_id: str, error: Exception, times: int) -> None:
        """An error in KHAI itself has ended ``carry_on``, for the ``times``-th time in a row. The plan is as
        it was saved. It waits, each time a bit longer, and the user is told."""
        waits = self.parts.options.waits
        self.store.update(
            plan_id,
            retry_at=self.store.clock() + waits[min(times, len(waits)) - 1],
            reason=f"an error in KHAI itself holds it up: {type(error).__name__}: {error}",
        )

    def refresh_reports(self) -> None:
        """Write the report of each plan again that has finished a round since its last one, so the user can
        read it while the plan runs."""
        active = self.store.plans(statuses=(PlanStatus.RUNNING,))
        for plan in active:
            runs = self.engine.store.runs(plan.plan_id)
            rounds = sum(
                round.state != OPEN for run in runs for round in self.engine.store.rounds(run.run_id)
            )
            if rounds != self._reported.get(plan.plan_id, 0):
                self._reported[plan.plan_id] = (
                    rounds  # first, so a report that fails waits for the next round
                )
                self.parts.domain(plan.plan_id).report(self.parts.facts(plan))
        self._reported = {plan.plan_id: self._reported.get(plan.plan_id, 0) for plan in active}

    # ---- a gear that runs --------------------------------------------------------------------------------
    def _drive(self, plan: Plan) -> Plan:
        """Drive the run of the newest gear until it rests; the plan as it is then."""
        run = self.engine.store.runs(plan.plan_id)[-1]
        with self.store.transaction():
            self.engine.store.update_run(run.run_id, limits=self.parts.limits(plan))
            if plan.retry_at is not None:
                self.store.update(plan.plan_id, retry_at=None)
                if run.state is RunState.ATTENTION and _outside(run.detail["failures"]):
                    self.engine.retry(run.run_id, repair=False)
        try:
            if run.stop_request is not None and run.state is RunState.ATTENTION:
                run = self.engine.stop(run.run_id, Reason(run.stop_request))
            else:
                run = self.engine.advance(run.run_id)
        except RunBusy:
            return self.store.plan(plan.plan_id)
        return self._take_in(plan.plan_id, run)

    def _take_in(self, plan_id: str, run: RunRecord) -> Plan:
        """Save what a run that rests means for its plan."""
        with self.store.transaction():
            plan = self.store.plan(plan_id)
            if plan.decision is not None or run.state in (RunState.READY, RunState.RUNNING):
                return plan  # somebody ended the plan meanwhile, or the gateway closes
            if run.state is RunState.ATTENTION:
                failures = run.detail["failures"]
                if _outside(failures):
                    return self._wait(plan, run, failures)
                reason = f"a step of the gear {run.gear} has failed: {failures_text(failures)}"
                return self.store.update(plan_id, status=PlanStatus.AWAITING_DECISION, reason=reason)
            facts = self.parts.facts(plan)
            if self.parts.choices(facts):
                reason = f"the gear {run.gear} has ended ({run.reason}). What runs next?"
                return self.store.update(plan_id, status=PlanStatus.AWAITING_DECISION, reason=reason)
            used_up = self.parts.used_up(plan)
            why = {Reason.BUDGET: "the GPU budget is used up", Reason.WALL_CLOCK: "the time is up"}.get(
                used_up, f"the gear {run.gear} has ended ({run.reason}), and no other gear is left to run"
            )
            return self.parts.end(plan, Decision(CODE, why))

    def _wait(self, plan: Plan, run: RunRecord, failures: Sequence[Mapping[str, Any]]) -> Plan:
        """Try the failed steps again later: the problem lies outside KHAI, so nobody has to decide."""
        failed = [(failure["step"], failure["round"]) for failure in failures]
        tried = [
            (event["step"], event["round"])
            for event in self.engine.store.events(run.run_id, limit=100_000)
            if event["kind"] == "tried_again"
        ]
        waits = self.parts.options.waits
        pause = waits[min(max(tried.count(one) for one in failed), len(waits) - 1)]
        at = self.store.clock() + pause
        if plan.deadline is not None:
            at = min(at, plan.deadline)
        reason = f"it waits for a problem outside KHAI: {failures_text(failures)}"
        log_event(_LOGGER, "plan.waits", plan_id=plan.plan_id, session_id=plan.owner, reason=reason, at=at)
        return self.store.update(plan.plan_id, retry_at=at, reason=reason)

    def _time_is_up(self, plan: Plan) -> Plan:
        """End a plan whose time ran out while it waited for the supervisor or the user."""
        whom = "the user's answer" if plan.status is PlanStatus.AWAITING_ANSWER else "a decision"
        return self.parts.end(plan, Decision(CODE, f"the time is up while it waited for {whom}"))

    # ---- the end of a plan ---------------------------------------------------------------------------------
    def _end(self, plan: Plan) -> None:
        """Bring a plan to its end, as its decision says. It takes several calls when it has to wait."""
        plan_id, decision = plan.plan_id, plan.decision
        if decision.status is not PlanStatus.FAILED and not self._stop_runs(plan):
            return
        domain = self.parts.domain(plan_id)
        facts = self.parts.facts(plan)
        verdict = domain.verdict(facts)
        if decision.score and verdict.run_id is not None:
            if not self._score(plan, verdict.run_id):
                return
            facts = self.parts.facts(plan)
        status = decision.status or verdict.status
        reason = decision.reason
        if decision.status is None and verdict.reason != reason:
            reason = f"{reason}: {verdict.reason}"
        now = self.store.clock()
        ended = replace(plan, status=status, reason=reason, ended_at=now)
        delivery = domain.deliver(replace(facts, plan=ended), verdict)
        with self.store.transaction():
            if self.store.plan(plan_id).decision != decision:
                return  # the user stopped the plan at this moment: the next call ends it that way
            self.store.update(
                plan_id,
                status=status,
                reason=reason,
                delivery=delivery,
                ended_at=now,
                retry_at=None,
                executor_id=None,
                lease_until=None,
            )
            if plan.started_at is None:
                self.store.tell(plan_id, "ended")  # it never ran, so there is no result to tell
        log_event(
            _LOGGER,
            "plan.ended",
            plan_id=plan_id,
            session_id=plan.owner,
            status=status.value,
            reason=reason,
            by=decision.by,
            gpu_hours=round(self.parts.gpu_seconds(plan) / 3600, 3),
        )

    def _stop_runs(self, plan: Plan) -> bool:
        """End every run that goes on or stands still, all but the one whose test set is being scored. Whether
        nothing runs any more."""
        by_user = plan.decision.by == USER
        for run in self.engine.store.runs(plan.plan_id):
            if run.state in RUN_OVER or (run.part == FINAL and not by_user):
                continue
            run = self.engine.stop(run.run_id, Reason.USER if by_user else Reason.SUPERVISOR)
            if run.state not in RUN_OVER:
                return False
        return True

    def _score(self, plan: Plan, run_id: str) -> bool:
        """Score the test set with the best result. Whether that is over: a score that a problem outside KHAI
        prevents is tried again until the plan's time is up."""
        self.engine.store.update_run(run_id, limits=self.parts.limits(plan))
        try:
            run = self.engine.score(run_id)
        except RunBusy:
            return False
        if run.state is not RunState.ENDED:
            return False
        failures = run.detail.get("final", {}).get("failures") or ()
        time_left = plan.deadline is None or plan.deadline > self.store.clock()
        if failures and _outside(failures) and time_left:
            with self.store.transaction():
                if self.store.plan(plan.plan_id).decision == plan.decision:
                    self._wait(plan, run, failures)
            return False
        return True


def _outside(failures: Sequence[Mapping[str, Any]]) -> bool:
    """Whether trying again is all that the failures need."""
    return all(Cause(failure["cause"]).outside for failure in failures)


def failures_text(failures: Sequence[Mapping[str, Any]]) -> str:
    """Failed steps in one line, for people."""
    return "; ".join(_failure_text(**failure) for failure in failures)


def _failure_text(*, step: str, round: int, message: str, cause: str, **_more: Any) -> str:
    return f"{step}{f' in round {round}' if round else ''}: {message} ({cause})"


__all__ = ["PlanWork", "failures_text"]
