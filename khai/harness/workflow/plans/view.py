# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What people and agents see of a plan: its status, what was approved, its workflow files and their runs, and
the results and logs of its steps.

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
from khai.harness.workflow.plans.records import (
    SECONDS_PER_HOUR,
    AgentReport,
    Plan,
    PlanCommand,
    Question,
    WrittenFile,
    timestamp,
)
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
    def listed(self, owner: str) -> dict[str, Any]:
        """The plans of a conversation, oldest first."""
        return {
            "plans": [
                {**self.brief(plan), "reason": plan.reason, "created_at": timestamp(plan.created_at)}
                for plan in self.store.plans(owner)
            ]
        }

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

    def approved(self, plan: Plan) -> dict[str, Any]:
        """What the plan was approved to do (``spec``), the ``settings`` that the user has agreed to since,
        and the workflow ``files`` that were written for it."""
        return {
            "plan_id": plan.plan_id,
            "created_at": timestamp(plan.created_at),
            "spec": plan.spec,
            "settings": plan.settings,
            "files": [self._file(file) for file in self.store.files(plan.plan_id)],
        }

    def reports(self, plan: Plan, last: int) -> dict[str, Any]:
        """The ``last`` reports of the agents about a plan, oldest first."""
        found = self.store.reports(plan.plan_id, last)
        return {"plan_id": plan.plan_id, "reports": [_report(one) for one in found]}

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
    def workflow_file(
        self, plan: Plan, gear: str | None = None, version: int | None = None
    ) -> dict[str, Any]:
        """The text of the newest workflow file of a plan (or of a ``gear``, or with a ``version``). It may be
        a wrong one: then its ``problems`` say why. A ``version`` is the right file if there is one."""
        files = self.store.files(plan.plan_id)
        found = [one for one in files if gear in (None, one.gear) and version in (None, one.version)]
        if version is not None:
            found = [one for one in found if one.lock is not None] or found
        if not found:
            raise NotFoundError(
                "unknown_file",
                f"The plan {plan.plan_id} has no such workflow file",
                {"files": [{"gear": one.gear, "version": one.version} for one in files]},
            )
        file = found[-1]
        return {
            "plan_id": plan.plan_id,
            **self._file(file),
            **({"problems": list(file.problems)} if file.problems else {}),
            **({"notes": list(file.notes)} if file.notes else {}),
            "workflow": file.source,
        }

    def _file(self, file: WrittenFile) -> dict[str, Any]:
        """Which file it is, and what became of it: ``wrong``, ``checked``, or ``started``."""
        runs = {run.number: run.run_id for run in self.engine.store.runs(file.plan_id)}
        versions = self.engine.store.versions(runs[file.number]) if file.number in runs else []
        started = any((one["version"], one["source"]) == (file.version, file.source) for one in versions)
        return {
            "gear": file.gear,
            "version": file.version,
            "written_at": timestamp(file.created_at),
            "state": "wrong" if file.lock is None else "started" if started else "checked",
        }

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


def _report(report: AgentReport) -> dict[str, Any]:
    return {
        "agent": report.agent,
        "report": report.report,
        "created_at": timestamp(report.created_at),
        **({"command_id": report.command_id} if report.command_id else {}),
    }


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
