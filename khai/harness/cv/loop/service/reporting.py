# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plan commands of the KHAI CV service and what the user is told about a plan.

``Reporting`` stores the user's command about a plan and the agents' reports (one of which marks
a plan command handled), lists what the user has not been told yet (``unreported``: a plan's
start, each ended stage of a running plan, a decision that is overdue, the plan's end;
``handled``: a handled plan command), each with the text the user is told, and records when the
user was told (``reported``).
"""

import uuid
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.harness.agents.decision_provenance import disclosure
from khai.harness.cv.loop import request_trace
from khai.harness.cv.loop.records import (
    AgentReport,
    CommandKind,
    LoopStatus,
    Plan,
    PlanCommand,
    Stage,
)
from khai.harness.cv.loop.service.schemas import (
    AGENT_RUN_SCHEMA,
    ARGUMENTS_MESSAGE,
    COMMAND_SCHEMA,
    REPORT_EVENTS,
    REPORT_TEXTS,
)
from khai.harness.cv.loop.service.stages import (
    _failed_steps,
    _killed_failure,
    _rate_limited_failure,
    _worker_stopped_failure,
    stage_ended_reason,
    step_failed,
    waits_to_resume,
)
from khai.harness.cv.loop.service.state import (
    ServiceState,
    decision_provenance,
    execution_facts,
    timestamp,
)
from khai.harness.cv.schema import require_schema


class Reporting:
    """The plan commands and the reports of one owner's plans (``unreported``, ``handled`` and
    ``entry``: of any owner's plan, for the plan scheduler's queue)."""

    def __init__(self, state: ServiceState) -> None:
        self._state = state

    def post_command(
        self, plan: Plan, command: Any, origin: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Store the user's command about the plan as a pending plan command. ``origin``: the user's
        request of the turn that posted it (``request_trace.ORIGIN_SCHEMA``)."""
        require_schema(COMMAND_SCHEMA, command, "invalid_command", ARGUMENTS_MESSAGE)
        if origin is not None:
            require_schema(request_trace.ORIGIN_SCHEMA, origin, "invalid_arguments", ARGUMENTS_MESSAGE)
        replaced_by = self._state.store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"Plan {plan.plan_id} was replaced by {replaced_by}; post the command there",
                {"replaced_by": replaced_by},
            )
        kind = CommandKind(command["kind"])
        if kind is CommandKind.STOP and plan.status.terminal and not waits_to_resume(plan):
            raise ConflictError(
                "loop_finished",
                f"The loop already ended: {plan.status.value}",
                {"status": plan.status.value},
            )
        stored = PlanCommand(
            command_id=f"command-{uuid.uuid4().hex[:12]}",
            plan_id=plan.plan_id,
            kind=kind,
            text=command["text"],
            created_at=self._state.clock(),
            origin=origin or None,
        )
        self._state.store.add_command(stored)
        return {
            "command_id": stored.command_id,
            "plan_id": plan.plan_id,
            "kind": kind.value,
            "status": "pending",
        }

    def _plan_command(self, plan_id: str, command_id: str | None) -> PlanCommand:
        command = self._state.store.command(command_id) if command_id else None
        if command is None or command.plan_id != plan_id:
            raise NotFoundError(
                "unknown_command",
                f"Plan {plan_id} has no plan command {command_id}",
                {"plan_id": plan_id, "command_id": command_id},
            )
        return command

    def handled(self, command: PlanCommand) -> dict[str, Any]:
        """The ``to_report`` item of a handled plan command."""
        plan = self._state.store.plan(command.plan_id)
        return self._report(
            plan, "handled", command.command_id, kind=command.kind.value, report=command.report
        )

    def entry(self, plan: Plan) -> dict[str, Any]:
        """A plan's entry in the queue: its id, its owner, its revision and its approval facts."""
        return {
            "plan_id": plan.plan_id,
            "owner": plan.owner,
            "revision": plan.revision,
            **execution_facts(plan),
        }

    def _report(
        self, plan: Plan, event: str, ref: str | None = None, text: str | None = None, **fields: Any
    ) -> dict[str, Any]:
        """A ``to_report`` item: whose plan, the event, its ``ref`` (what ``reported`` names) and the
        ``text`` the user is told (``REPORT_TEXTS[text or event]``, filled from ``fields``)."""
        text = REPORT_TEXTS[text or event].format(plan_id=plan.plan_id, status=plan.status.value, **fields)
        if event == "submitted":
            text += "\n\n" + execution_facts(plan)["execution_disclosure"]
        provenance = decision_provenance(self._state, self._state.store.stages(plan.plan_id))
        if event in ("progress", "ended", "decision_overdue") and (notice := disclosure(provenance)):
            text += "\n\n" + notice
        return {
            **self.entry(plan),
            "event": event,
            "status": plan.status.value,
            "text": text,
            **({"ref": ref} if ref else {}),
        }

    def unreported(self, plan: Plan) -> list[dict[str, Any]]:
        """What the user has not been told about the plan yet: its start, its stages' ends and an
        overdue decision while it runs, then its end. A plan that never started, or that was
        replaced, is not reported (the user asked for that); an ended plan's report covers its
        stages. A failed plan's end carries the raw error (``raw_error``: its worker's preflight
        report), which the user sees as it is."""
        if plan.started_at is None:
            return []
        items = []
        if plan.submitted_reported_at is None:
            items.append(self._report(plan, "submitted"))
        if not plan.status.terminal:
            items.extend(self._unreported_stages(plan))
        elif plan.ended_reported_at is None and self._state.store.replaced_by(plan.plan_id) is None:
            if plan.status is LoopStatus.FAILED:
                items.append({**self._failed_report(plan), "raw_error": plan.reason})
                return items
            runs = self._state.store.agent_runs(plan.plan_id, 1)
            report = (runs[0].report if runs else None) or plan.reason or "no report"
            items.append(self._report(plan, "ended", report=report))
        return items

    def _failed_report(self, plan: Plan) -> dict[str, Any]:
        """The ``ended`` item of a failed plan: its worker failed the preflight check, the
        gateway could not read an input file or its data could not be staged (``failed``), a step of
        a plan that judges no
        candidate failed (``step_failed``), its host killed a step's Job (``killed``), or its gap
        analysis was rate-limited or its worker stopped its Job and it resumes
        by itself (``rate_limited``/``worker_stopped``) or no more (``*_final``)."""
        stages = self._state.store.stages(plan.plan_id)
        most = self._state.ports.max_auto_resumes
        if stages and _killed_failure(self._state.store.steps(stages[-1])) is not None:
            return self._report(plan, "ended", text="killed")
        if step_failed(self._state.store, plan):
            return self._report(plan, "ended", text="step_failed")
        if stages and _worker_stopped_failure(self._state.store.steps(stages[-1])) is not None:
            text = "worker_stopped"
        elif stages and _rate_limited_failure(self._state.store.steps(stages[-1])) is not None:
            text = "rate_limited"
        else:
            return self._report(plan, "ended", text="failed")
        if plan.auto_resume_at is None:
            return self._report(plan, "ended", text=f"{text}_final", most=most)
        resume_at = timestamp(plan.auto_resume_at)
        number = plan.auto_resumes + 1
        return self._report(plan, "ended", text=text, resume_at=resume_at, number=number, most=most)

    def _unreported_stages(self, plan: Plan) -> list[dict[str, Any]]:
        """The running plan's ended stages the user was not told about (``progress``), and its
        decision when it is overdue (``decision_overdue``)."""
        stages = self._state.store.stages(plan.plan_id)
        ended = [
            stage
            for stage in stages
            if stage.ended_at is not None and stage.progress_reported_at is None
        ]
        items = []
        if ended:
            attempts = self._state.store.attempts(plan.plan_id)
            items = [
                self._report(
                    plan,
                    "progress",
                    stage.ref,
                    summary=_progress_summary(stage, attempts[stage.attempt - 1].model_id),
                )
                for stage in ended
            ]
        latest = stages[-1] if stages else None
        if (
            plan.status is LoopStatus.AWAITING_DECISION
            and latest is not None
            and latest.ended_at is not None
            and latest.decision_overdue_reported_at is None
        ):
            waited = self._state.clock() - latest.ended_at
            if waited >= self._state.ports.decision_overdue_seconds:
                summary = _overdue_summary(plan, latest, waited)
                items.append(self._report(plan, "decision_overdue", latest.ref, summary=summary))
        return items

    def _stage_ref(self, plan_id: str, ref: str | None) -> Stage:
        """The plan's stage named ``<attempt>/<gear>``."""
        attempt, _, gear = (ref or "").partition("/")
        if not attempt.isdigit() or not gear:
            raise ValidationError(
                "invalid_stage", "stage must be <attempt>/<gear>, as the queue item's ref", {"stage": ref}
            )
        return self._state.stage(plan_id, int(attempt), gear)

    def reported(self, plan_id: str, event: str, ref: str | None = None) -> dict[str, Any]:
        """Record when the user was told about ``event``, on the plan, the stage or the plan
        command that ``ref`` names; a repeat changes nothing."""
        if event not in REPORT_EVENTS:
            raise ValidationError(
                "invalid_event", f"event must be one of {', '.join(REPORT_EVENTS)}", {"event": event}
            )
        plan = self._state.owned_plan(plan_id)
        field_name = f"{event}_reported_at"
        if event == "handled":
            record, update = self._plan_command(plan_id, ref), self._state.store.update_command
            field_name = "reported_at"
        elif event in ("progress", "decision_overdue"):
            record, update = self._stage_ref(plan_id, ref), self._state.store.update_stage
        else:
            record, update = plan, self._state.store.update_plan
        if getattr(record, field_name) is None:
            with self._state.store.transaction():
                update(replace(record, **{field_name: self._state.clock()}))
        return {"plan_id": plan_id, "event": event, **({"ref": ref} if ref else {})}

    def record_run(self, plan_id: str, run: Any) -> dict[str, Any]:
        """Store an agent's report at the plan's current revision and, with ``command_id``, mark
        that plan command handled."""
        require_schema(AGENT_RUN_SCHEMA, run, "invalid_agent_run", ARGUMENTS_MESSAGE)
        plan = self._state.owned_plan(plan_id)
        command = self._plan_command(plan_id, run["command_id"]) if "command_id" in run else None
        stored = AgentReport(
            plan_id=plan_id,
            revision=plan.revision,
            agent=run["agent"],
            report=run["report"],
            created_at=self._state.clock(),
        )
        with self._state.store.transaction():
            self._state.store.add_agent_run(stored)
            if command is not None and command.handled_at is None:
                self._state.store.update_command(
                    replace(command, handled_at=stored.created_at, report=run["report"])
                )
                replaced_by = self._state.store.replaced_by(plan_id)
                if replaced_by is not None:
                    self._state.store.move_pending_commands(plan_id, replaced_by)
        return {"plan_id": plan_id, "revision": plan.revision}


def _progress_summary(stage: Stage, model_id: str) -> str:
    """One line about an ended stage: its model and status, each target's value against its
    target, and the failed steps' errors."""
    outcome = stage.outcome or {}
    parts = [f"attempt {stage.attempt} {stage.gear} stage ({model_id}) {stage.status.value}"]
    measured = [
        f"{target['metric']}"
        f" {'not measured' if target['value'] is None else _number(target['value'])}"
        f" ({_target_text(target)})"
        for target in outcome.get("targets", {}).values()
    ]
    if measured:
        parts.append(", ".join(measured))
    failed = _failed_steps(outcome)
    if failed:
        parts.append(failed)
    return "; ".join(parts)


def _target_text(target: Mapping[str, Any]) -> str:
    """A target as ``_progress_summary`` names it: ``no target`` when the plan was given none (it
    reports what it measured)."""
    return "no target" if target["target"] is None else f"target {_number(target['target'])}"


def _number(value: Any) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _overdue_summary(plan: Plan, stage: Stage, waited: float) -> str:
    """One line about a late decision: how long, after which stage, and why the plan waits when
    that is more than the stage ending (a budget ran out)."""
    text = (
        f"the plan has waited {_duration(waited)} for the plan supervisor's decision after"
        f" attempt {stage.attempt}'s {stage.gear} stage ended"
    )
    return text if plan.reason == stage_ended_reason(stage) else f"{text} ({plan.reason})"


def _duration(seconds: float) -> str:
    """``45 s`` under two minutes, ``12 min`` under two hours, else ``3.5 h``."""
    if seconds < 120:
        return f"{round(seconds)} s"
    if seconds < 7200:
        return f"{round(seconds / 60)} min"
    return f"{seconds / 3600:.1f} h"
