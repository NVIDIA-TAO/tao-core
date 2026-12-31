# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI does for a plan by itself, with no agent.

``carry_on`` does all of it that can be done now, in the calling thread. It gets what the next gear needs,
drives the run of the gear, tries again after a problem outside KHAI, and brings a plan to its end: it stops
what runs, scores the test set, delivers the best result and writes the report. Everything that it goes by is
saved, so after a restart it goes on at the same place, and calling it once more does no harm.
"""

import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

from khai.core.errors import KhaiError, ProviderError
from khai.core.workflow.names import Cause, PlanStatus, Reason, RunState
from khai.harness.logs import log_event
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.plans.parts import PREPARING, RUN_OVER, PlanParts
from khai.harness.workflow.plans.records import CODE, USER, Decision, Plan
from khai.harness.workflow.store import FINAL, OPEN, RunBusy, RunRecord

_LOGGER = logging.getLogger(__name__)
_WAITING = (PlanStatus.AWAITING_DECISION, PlanStatus.AWAITING_ANSWER)
_ACTIVE = (PlanStatus.RUNNING, PlanStatus.STOPPING, *_WAITING)
_LIMITS = {Reason.BUDGET: "the GPU budget is used up", Reason.WALL_CLOCK: "the time is up"}


class _Interrupted(Exception):
    """The preparation of a gear has to stop: the plan is to end, its time is up, or the gateway closes."""


class PlanWork:
    """The work on the plans of ``parts``."""

    def __init__(self, parts: PlanParts) -> None:
        self.parts, self.store, self.engine = parts, parts.store, parts.engine
        self._reported: dict[str, int] = {}  # how many rounds the last report of a plan has
        self._reporting = threading.Lock()  # held while the report of a plan that goes on is written
        self._unready: dict[str, int] = {}  # how often in a row a gear of a plan could not be prepared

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
                # first, so a report that fails waits for the next round
                self._reported[plan.plan_id] = rounds
                self._write_report(plan.plan_id)
        self._reported = {plan.plan_id: self._reported.get(plan.plan_id, 0) for plan in active}

    def _write_report(self, plan_id: str) -> None:
        """Write the report of a plan, unless the plan is about to end: then the last report is on its
        way."""
        with self._reporting:
            plan = self.store.plan(plan_id)
            if plan.decision is None:
                self.parts.domain(plan_id).report(self.parts.facts(plan))

    # ---- one gear after the other --------------------------------------------------------------------------
    def _drive(self, plan: Plan) -> Plan:
        """Go on with a plan until it has to wait: drive the run of its newest gear until it rests, and when
        that gear is over, get ready for the next one. The plan as it is then."""
        run = next(reversed(self.engine.store.runs(plan.plan_id)), None)
        if run is not None and run.state not in RUN_OVER:
            try:
                run = self._advance(plan, run)
            except RunBusy:
                return self.store.plan(plan.plan_id)
            plan = self._take_in(plan.plan_id, run)
            if run.state not in RUN_OVER:
                return plan
        return plan if plan.decision is not None else self._next_gear(plan, run)

    def _advance(self, plan: Plan, run: RunRecord) -> RunRecord:
        """Drive a run until it rests, with the plan's limits as they are now."""
        with self.store.transaction():
            self.engine.store.update_run(run.run_id, limits=self.parts.limits(plan))
            if plan.retry_at is not None:
                self.store.update(plan.plan_id, retry_at=None)
                if run.state is RunState.ATTENTION and _outside(run.detail["failures"]):
                    self.engine.retry(run.run_id, repair=False)
        if run.stop_request is not None and run.state is RunState.ATTENTION:
            return self.engine.stop(run.run_id, Reason(run.stop_request))
        return self.engine.advance(run.run_id)

    def _take_in(self, plan_id: str, run: RunRecord) -> Plan:
        """Save what a run that stands still means for its plan."""

        def stands_still(plan: Plan) -> Plan:
            if run.state is not RunState.ATTENTION:
                return plan  # the gear is over, or the gateway closes
            failures = run.detail["failures"]
            if _outside(failures):
                return self._wait(plan, run, failures)
            reason = f"a step of the gear {run.gear} has failed: {failures_text(failures)}"
            return self.store.update(plan_id, status=PlanStatus.AWAITING_DECISION, reason=reason)

        return self._unless_ended(plan_id, stands_still)

    def _next_gear(self, plan: Plan, last: RunRecord | None) -> Plan:
        """Get what the next gear needs, and wake the supervisor for it. With no gear left to run, the plan
        ends."""
        plan_id = plan.plan_id
        over = f"the gear {last.gear} has ended ({last.reason})" if last else "no gear has run"
        facts = self.parts.facts(plan)
        if not self.parts.choices(facts):
            limit = self._limit(facts)
            decision = Decision(CODE, _LIMITS.get(limit, f"{over}, and no other gear is left"), limit=limit)
            return self._unless_ended(plan_id, lambda now: self.parts.end(now, decision))
        begun = {"reason": PREPARING, "retry_at": None}
        self._unless_ended(plan_id, lambda now: self.store.update(plan_id, **begun))
        try:
            prepared = self.parts.domain(plan_id).prepare(facts, self._progress_of(plan_id))
        except _Interrupted:
            plan = self.store.plan(plan_id)
            stop = plan.decision is not None or self.engine.closed
            return plan if stop else self._next_gear(plan, last)  # its time is up, so it ends now
        except KhaiError as error:
            return self._unless_ended(plan_id, partial(self._not_ready, error=error))
        self._unready.pop(plan_id, None)
        first = "it needs the workflow file of its first gear"
        ready = {
            "status": PlanStatus.AWAITING_DECISION,
            "reason": f"{over}. What runs next?" if last else first,
            "prepared": prepared,
        }
        return self._unless_ended(plan_id, lambda now: self.store.update(plan_id, **ready))

    def _limit(self, facts: PlanFacts) -> Reason | None:
        """The limit that ends a plan which runs no other gear: it cut off the last one, or it leaves no room
        for the one that would be next. None: the plan is done."""
        if facts.last is not None and facts.last.reason in _LIMITS:
            return Reason(facts.last.reason)
        more = self.parts.domain(facts.plan.plan_id).choices(facts)
        return self.parts.used_up(facts.plan) if more else None

    def _progress_of(self, plan_id: str) -> Callable[[str], None]:
        """What the preparation of a gear calls to say how far it is. It raises when the work has to stop."""

        def report(text: str) -> None:
            plan = self.store.plan(plan_id)
            late = plan.deadline is not None and plan.deadline <= self.store.clock()
            if plan.decision is not None or late or self.engine.closed:
                raise _Interrupted
            if text != plan.reason:
                self._unless_ended(plan_id, lambda now: self.store.update(plan_id, reason=text))

        return report

    def _not_ready(self, plan: Plan, error: KhaiError) -> Plan:
        """What the next gear needs could not be had: wait when the problem lies outside KHAI, else the plan
        has failed."""
        if not isinstance(error, ProviderError):
            reason = f"KHAI could not get what the next gear needs: {error.message}"
            return self.parts.end(plan, Decision(CODE, reason, PlanStatus.FAILED, score=False))
        times = self._unready[plan.plan_id] = self._unready.get(plan.plan_id, 0) + 1
        return self._try_later(plan, times - 1, error.message)

    def _unless_ended(self, plan_id: str, change: Callable[[Plan], Plan]) -> Plan:
        """``change`` the plan as it is now, unless somebody has ended it meanwhile."""
        with self.store.transaction():
            plan = self.store.plan(plan_id)
            return plan if plan.decision is not None else change(plan)

    # ---- a problem outside KHAI ----------------------------------------------------------------------------
    def _wait(self, plan: Plan, run: RunRecord, failures: Sequence[Mapping[str, Any]]) -> Plan:
        """Try the failed steps again later: the problem lies outside KHAI, so nobody has to decide."""
        failed = [(failure["step"], failure["round"]) for failure in failures]
        tried = [
            (event["step"], event["round"])
            for event in self.engine.store.events(run.run_id, limit=100_000)
            if event["kind"] == "tried_again"
        ]
        return self._try_later(plan, max(tried.count(one) for one in failed), failures_text(failures))

    def _try_later(self, plan: Plan, tried: int, problem: str) -> Plan:
        """Go on with the plan after a pause. The more often it was ``tried`` again already, the longer the
        pause, but the plan never waits beyond its time."""
        waits = self.parts.options.waits
        at = self.store.clock() + waits[min(tried, len(waits) - 1)]
        if plan.deadline is not None:
            at = min(at, plan.deadline)
        reason = f"it waits for a problem outside KHAI: {problem}"
        log_event(_LOGGER, "plan.waits", plan_id=plan.plan_id, session_id=plan.owner, reason=reason, at=at)
        return self.store.update(plan.plan_id, retry_at=at, reason=reason)

    def _time_is_up(self, plan: Plan) -> Plan:
        """End a plan whose time ran out while it waited for the supervisor or the user."""
        whom = "the user's answer" if plan.status is PlanStatus.AWAITING_ANSWER else "a decision"
        why = f"the time is up while it waited for {whom}"
        return self.parts.end(plan, Decision(CODE, why, limit=Reason.WALL_CLOCK))

    # ---- the end of a plan ---------------------------------------------------------------------------------
    def _end(self, plan: Plan) -> None:
        """Bring a plan to its end, as its decision says. It takes several calls when it has to wait."""
        plan_id, decision = plan.plan_id, plan.decision
        self._unready.pop(plan_id, None)
        if decision.status is not PlanStatus.FAILED and not self._stop_runs(plan):
            return
        domain = self.parts.domain(plan_id)
        facts = self.parts.facts(plan)
        verdict = domain.verdict(facts)
        if decision.score and verdict.to_score and verdict.run_id is not None:
            if not self._score(plan, verdict.run_id):
                return
            facts = self.parts.facts(plan)
        self.parts.close(plan_id)
        status = decision.status or verdict.status
        reason = decision.reason
        if decision.status is None and verdict.reason != reason:
            reason = f"{reason}: {verdict.reason}"
        now = self.store.clock()
        ended = replace(plan, status=status, reason=reason, ended_at=now)
        with self._reporting:
            pass  # a report that is being written now would take the place of the last one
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
