# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What people and agents see of a plan: its status, its workflow runs, and the results and logs of its steps.

Nobody sees anything of the test set's score before the plan has ended: no decision may depend on it.
"""

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from khai.core.errors import ConflictError, NotFoundError
from khai.core.workflow.names import PlanStatus, RunState, StepState
from khai.harness.masking import mask_secrets
from khai.harness.workflow.engine import round_hours
from khai.harness.workflow.plans.domain import PlanFacts
from khai.harness.workflow.plans.parts import PlanParts
from khai.harness.workflow.plans.records import SECONDS_PER_HOUR, Plan, PlanCommand, Question, timestamp
from khai.harness.workflow.store import FINAL, OPEN, RunRecord, TryRecord

LOG_LINES, MAX_LOG_LINES = 60, 400  # of a step's log, from its end
LOG_BYTES = 64 * 1024  # most bytes of a log that one call reads
LOGS = ("job/operation.log", "log.txt")  # in a try's folder: what the Job wrote, and what its container did
TEST_SET = "benchmark"  # the stage that is shown while the test set is scored


class PlanView:
    """The plans of ``parts`` as people and agents see them."""

    def __init__(self, parts: PlanParts) -> None:
        self.parts, self.store, self.engine = parts, parts.store, parts.engine

    # ---- a plan ------------------------------------------------------------------------------------------
    def brief(self, plan: Plan) -> dict[str, Any]:
        """A plan in a few words. ``next``: what has to happen now: its turn has to come (``queued``), the
        supervisor has to handle a ``command`` or to ``decide``, KHAI works or the user has to answer
        (``wait``), or nothing (``done``)."""
        replaced_by = self.store.replaced_by(plan.plan_id)
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "next": "command" if self.store.commands(plan.plan_id, pending=True) else _next(plan),
            **({"parent_plan_id": plan.parent_plan_id} if plan.parent_plan_id else {}),
            **({"replaced_by": replaced_by} if replaced_by else {}),
        }

    def whole(self, plan: Plan) -> dict[str, Any]:
        """All there is to know about a plan. While it waits for the supervisor, also how the results stand
        (``standing``), which gears may run next (``next_gears``) and what their files can use of the plan
        (``plan_values``)."""
        facts, domain = self.parts.facts(plan), self.parts.domain(plan.plan_id)
        questions = self.store.questions(plan.plan_id)
        return {
            **self.brief(plan),
            "reason": plan.reason,
            "created_at": timestamp(plan.created_at),
            "started_at": timestamp(plan.started_at) if plan.started_at is not None else None,
            "request_trace": plan.spec.get("trace"),
            "budget": self._budget(plan),
            "gears": [self._gear(run) for run in facts.runs],
            "active": self._active(facts),
            "commands": [_command(one) for one in self.store.commands(plan.plan_id, pending=True)],
            **({"ended_at": timestamp(plan.ended_at)} if plan.ended_at is not None else {}),
            **({"tries_again_at": timestamp(plan.retry_at)} if plan.retry_at is not None else {}),
            **({"question": _question(questions[-1])} if questions else {}),
            **({"settings": plan.settings} if plan.settings else {}),
            **({"delivery": plan.delivery} if plan.delivery else {}),
            **domain.terms(plan.spec),
            **domain.view(facts),
            **(self._decision(facts) if plan.status is PlanStatus.AWAITING_DECISION else {}),
        }

    def _decision(self, facts: PlanFacts) -> dict[str, Any]:
        """What the supervisor has to know to decide."""
        domain, last = self.parts.domain(facts.plan.plan_id), facts.last
        verdict = domain.verdict(facts)
        failed = last is not None and last.state is RunState.ATTENTION
        choices = [] if failed else self.parts.choices(facts)
        gear = last.gear if failed else next((choice.gear for choice in choices), None)
        return {
            "standing": {
                "would_end_as": verdict.status.value,
                "because": verdict.reason,
                "result": dict(verdict.result),
            },
            "next_gears": [asdict(choice) for choice in choices],
            **({"plan_values": dict(domain.approved(facts, gear)[0].values)} if gear else {}),
        }

    def _budget(self, plan: Plan) -> dict[str, Any]:
        limits, deadline = plan.limits, plan.deadline
        hours = None if limits.gpu_seconds is None else limits.gpu_seconds / SECONDS_PER_HOUR
        return {
            "gpu_hours": hours,
            "gpu_hours_used": self.parts.gpu_seconds(plan) / SECONDS_PER_HOUR,
            **({"wall_clock_s": limits.wall_seconds} if limits.wall_seconds is not None else {}),
            **({"seconds_left": max(0, round(deadline - self.store.clock()))} if deadline else {}),
        }

    def _gear(self, run: RunRecord) -> dict[str, Any]:
        """One gear that has a workflow: where it stands, what it used, and the names of what it hands on."""
        rounds = self.engine.store.rounds(run.run_id)
        used = sum(one.gpu_seconds for one in self.engine.store.tries(run.run_id) if one.part != FINAL)
        return {
            "gear": run.gear,
            "number": run.number,
            "state": run.state.value,
            "reason": run.reason,
            "version": run.version,
            "rounds": sum(one.state != OPEN for one in rounds),
            "gpu_hours": round_hours(used),
            "hands_on": sorted(run.delivered or {}),
            "folder": str(run.folder),
            **({"failures": run.detail["failures"]} if run.detail.get("failures") else {}),
        }

    def _active(self, facts: PlanFacts) -> dict[str, Any] | None:
        """The run that goes on now, with the steps of the round that it is in, or those of the test set."""
        run = next((one for one in facts.runs if one.state in (RunState.READY, RunState.RUNNING)), None)
        if run is None:
            return None
        status, scoring = self.engine.status(run.run_id), run.part == FINAL
        final, round = self._final(run), status.get("round", 0)
        steps = [
            _progress(one)
            for one in status["steps"]
            if (one["step"] in final if scoring else one.get("round", 0) in (0, round))
        ]
        by_state = {
            state: [one["step"] for one in steps if one["status"] == state.value] for state in StepState
        }
        return {
            "stage": TEST_SET if scoring else run.gear,
            "progress": {
                "steps": steps,
                "steps_total": len(steps),
                "steps_done": sum(len(names) for state, names in by_state.items() if state.ended),
                "running": by_state[StepState.RUNNING],
                "next": next(iter(by_state[StepState.WAITING]), None),
                **({"round": round} if round and not scoring else {}),
            },
        }

    # ---- a gear and its steps ----------------------------------------------------------------------------
    def workflow(self, plan: Plan, gear: str | None = None) -> dict[str, Any]:
        """The run of a gear, or of the newest one, with all its steps."""
        run = self._run(plan, gear)
        view, closed = self.engine.status(run.run_id), set() if plan.status.ended else self._final(run)
        for step in view["steps"]:
            if step["step"] in closed:
                step.pop("error", None)  # it may quote the program's output
        return {"plan_id": plan.plan_id, **view, "folder": str(run.folder)}

    def step_result(
        self, plan: Plan, step: str, round: int | None = None, gear: str | None = None
    ) -> dict[str, Any]:
        """What a step was given and what came out of it, in its newest try."""
        run, record = self._try(plan, step, round, gear)
        return {
            **_try_view(plan, run, record),
            "request": record.request,
            "outputs": record.outputs,
            "worker": record.worker_id,
            "gpu_hours": round_hours(record.gpu_seconds),
            "taken_from": record.reused_from,
            "folder": str(record.key.folder(run.folder)),
        }

    def step_logs(
        self,
        plan: Plan,
        step: str,
        round: int | None = None,
        gear: str | None = None,
        lines: int = LOG_LINES,
    ) -> dict[str, Any]:
        """The end of a step's log, from its newest try: the Job's own log if there is one, else what the
        container printed."""
        run, record = self._try(plan, step, round, gear)
        files = [record.key.folder(run.folder) / name for name in LOGS]
        log = next((file for file in files if file.is_file()), None)
        return {
            **_try_view(plan, run, record),
            "log": str(log) if log else None,
            "text": _tail(log, max(1, min(lines, MAX_LOG_LINES))) if log else "",
        }

    def _run(self, plan: Plan, gear: str | None) -> RunRecord:
        runs = self.engine.store.runs(plan.plan_id)
        found = [run for run in runs if gear in (None, run.gear)]
        if not found:
            raise NotFoundError(
                "unknown_gear",
                f"{f'The gear {gear}' if gear else 'No gear'} of the plan {plan.plan_id} has no workflow yet",
                {"gears": [run.gear for run in runs]},
            )
        return found[-1]

    def _try(self, plan: Plan, step: str, round: int | None, gear: str | None) -> tuple[RunRecord, TryRecord]:
        """The newest try of a step: in ``round``, or in the last round that has it."""
        run = self._run(plan, gear)
        tries = self.engine.store.tries(run.run_id)
        found = [one for one in tries if one.key.step == step and round in (None, one.key.round)]
        if not found:
            raise NotFoundError(
                "unknown_step",
                f"The step {step} of the gear {run.gear} has not had its turn"
                f"{f' in round {round}' if round else ''}",
                {"steps": sorted({one.key.step for one in tries})},
            )
        record = max(found, key=lambda one: (one.key.round, one.key.attempt))
        if record.part == FINAL and not plan.status.ended:
            raise ConflictError(
                "test_set_closed",
                "What the test set shows can be read once the plan has ended: no decision may depend on it",
                {"step": step},
            )
        return run, record

    def _final(self, run: RunRecord) -> set[str]:
        """The steps that score the test set, as far as they have had their turn."""
        return {one.key.step for one in self.engine.store.tries(run.run_id) if one.part == FINAL}


def _next(plan: Plan) -> str:
    if plan.status is PlanStatus.QUEUED:
        return "queued"
    if plan.status.ended:
        return "done"
    return "decide" if plan.status is PlanStatus.AWAITING_DECISION else "wait"


def _command(command: PlanCommand) -> dict[str, Any]:
    return {
        "command_id": command.command_id,
        "kind": command.kind.value,
        "text": command.text,
        "created_at": timestamp(command.created_at),
    }


def _question(question: Question) -> dict[str, Any]:
    answered = question.answered_at is not None
    return {
        "question_id": question.question_id,
        "text": question.text,
        "settings": question.settings,
        "asked_at": timestamp(question.asked_at),
        **({"answer": question.answer, "agreed": question.agreed} if answered else {}),
    }


def _progress(step: Mapping[str, Any]) -> dict[str, Any]:
    """A step of the running gear, as the live view in the chat shows it."""
    return {
        "step": step["step"],
        "status": step["state"],
        "attempt": step.get("attempt", 1),
        **({"waiting_for": step["waiting_for"]} if "waiting_for" in step else {}),
    }


def _try_view(plan: Plan, run: RunRecord, record: TryRecord) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "gear": run.gear,
        "step": record.key.step,
        "round": record.key.round,
        "attempt": record.key.attempt,
        "state": record.state.value,
        "error": record.error,
    }


def _tail(log: Path, lines: int) -> str:
    """The last ``lines`` of a log, its secrets masked."""
    with log.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - LOG_BYTES))
        text = stream.read().decode("utf-8", "replace")
    return mask_secrets("\n".join(text.splitlines()[-lines:]))


__all__ = ["LOG_LINES", "MAX_LOG_LINES", "PlanView"]
