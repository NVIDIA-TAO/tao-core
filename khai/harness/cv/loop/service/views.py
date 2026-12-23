# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The status views of the KHAI CV service: what ``status`` and ``attempt_result`` return.

``Views`` reads the store and changes nothing: a plan in its owner's list (``brief``), a plan's
status (``view``: its targets, budget, attempts and stages, the offered gears, its pending plan
commands and the running stage with the decision it is parked on) and a stage of an attempt's
result (``stage_detail``). ``gears_view`` is the offered gears as ``status`` and ``catalog`` list
them.
"""

from collections.abc import Mapping
from typing import Any

from khai.harness.cv.gears import offered_gears
from khai.harness.cv.loop.evidence import outcome_view
from khai.harness.cv.loop.records import (
    Attempt,
    LoopStatus,
    Plan,
    Stage,
    StageStatus,
)
from khai.harness.cv.loop.service.next_stage import NextStage
from khai.harness.cv.loop.service.run_records import budget_view
from khai.harness.cv.loop.service.schemas import NO_TARGET
from khai.harness.cv.loop.service.stages import computed_judgment, waits_to_resume
from khai.harness.cv.loop.service.state import (
    ServiceState,
    decision_provenance,
    execution_facts,
    is_code_stage,
    timestamp,
    values,
)
from khai.harness.cv.targets import targets


class Views:
    """The views of one owner's plans; ``next_stage`` gives what an ended stage left unmet."""

    def __init__(self, state: ServiceState, next_stage: NextStage) -> None:
        self._state = state
        self._next_stage = next_stage

    def brief(self, plan: Plan) -> dict[str, Any]:
        """A plan in its owner's list: its status, what comes next, its task and revision, the plan
        it replaced and the one that replaced it."""
        brief = {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "next": (
                "command" if self._state.store.pending_commands(plan.plan_id) else _next_action(plan.status)
            ),
            "task": plan.spec["source_task"]["task"],
            "revision": plan.revision,
        }
        if plan.parent_plan_id is not None:
            brief["parent_plan_id"] = plan.parent_plan_id
        if waits_to_resume(plan):  # its gap analysis was rate-limited: the scheduler resumes it
            brief["resume_at"] = timestamp(plan.auto_resume_at)
        replaced_by = self._state.store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            brief["replaced_by"] = replaced_by
        return brief

    def view(self, plan: Plan) -> dict[str, Any]:
        """A plan's status: its brief with its reason, targets, budget, attempts, the offered gears,
        its pending plan commands and, while a stage runs, that stage and the decision it is parked
        on."""
        attempts = self._state.store.attempts(plan.plan_id)
        stages = self._state.store.stages(plan.plan_id)
        gears = plan.spec["gears"]
        view = {
            **self.brief(plan),
            **execution_facts(plan),
            "reason": plan.reason,
            # when the plan executor started it (shifted past any time it spent failed)
            "started_at": None if plan.started_at is None else timestamp(plan.started_at),
            # the user requests the plan came from (plans created before it was kept have none)
            "request_trace": plan.spec.get("trace"),
            "targets": targets(gears),
            "decision_provenance": decision_provenance(self._state, stages),
            "budget": self._budget_view(plan, len(attempts)),
            "attempts": [
                {
                    **self._attempt_view(attempt, stages),
                    "methods": self._methods_view(self._gear_methods(attempt, stages)),
                }
                for attempt in attempts
            ],
            "gears": gears_view(offered_gears(self._state.context)),
            "allowed": self._next_stage.allowed(plan),
            "active": None,
            "commands": [
                {
                    "command_id": command.command_id,
                    "kind": command.kind.value,
                    "text": command.text,
                    "created_at": timestamp(command.created_at),
                }
                for command in self._state.store.pending_commands(plan.plan_id)
            ],
        }
        if not view["targets"]:
            view["no_target"] = NO_TARGET
        unaddressed = self._next_stage.unaddressed(stages[-1]) if stages else None
        if unaddressed is not None:
            view["unaddressed"] = unaddressed
        ended = next(
            (
                stage
                for stage in reversed(stages)
                if stage.ended_at is not None and not is_code_stage(stage)
            ),
            None,
        )
        if ended is not None:
            view["judgment"] = computed_judgment(ended)
        if stages and stages[-1].status is StageStatus.RUNNING:
            view.update(self._running_view(stages[-1], view["next"]))
        return view

    def _running_view(self, stage: Stage, following: str) -> dict[str, Any]:
        """What a plan's status says while ``stage`` runs: the stage and its steps (``active``, with
        its run's ``progress`` when the backend reports it) and, when the plan would only wait
        (``following``), the decision the stage is parked on (``next``: ``gear_decision``).
        """
        view: dict[str, Any] = {}
        decision = self._state.runner.pending_decision(stage)
        if decision is not None and following == "wait":
            view.update(next="gear_decision", decision=dict(decision))
        steps = [
            {"step": step.name, "status": step.status.value} for step in self._state.store.steps(stage)
        ]
        view["active"] = {"attempt": stage.attempt, "stage": stage.gear, "steps": steps}
        progress = self._state.runner.progress(stage)
        if progress is not None:
            view["active"]["progress"] = dict(progress)
        return view

    def _attempt_view(self, attempt: Attempt, stages: list[Stage]) -> dict[str, Any]:
        own = [stage for stage in stages if stage.attempt == attempt.number]
        return {
            "attempt": attempt.number,
            "model": attempt.model_id,
            "revision": attempt.revision,
            "reason": attempt.reason,
            "stages": [self._stage_view(stage) for stage in own],
        }

    def _gear_methods(self, attempt: Attempt, stages: list[Stage]) -> Mapping[str, Any]:
        """The CV methods the attempt's first stage ran with (``{module: {name, params}}``), from
        its gear session's request."""
        gear = attempt.gears.get("gear")
        for stage in stages:
            if stage.attempt == attempt.number and stage.gear == gear:
                for step in self._state.store.steps(stage):
                    methods = (step.job or {}).get("methods")
                    if methods:
                        return methods
        return {}

    def _methods_view(self, methods: Mapping[str, Any]) -> dict[str, Any]:
        """``methods`` (``_gear_methods``), each one that asks a VLM with its ``vlm``: the model
        its next Job asks and whose choice it is (``CvContext.vlm``)."""
        view = {}
        for module, spec in methods.items():
            vlm = self._state.context.vlm(module, spec)
            view[module] = {**spec, "vlm": vlm} if vlm is not None else dict(spec)
        return view

    def _stage_view(self, stage: Stage) -> dict[str, Any]:
        """A stage for the plan's status: its gear and workflow, its values, its judgment and,
        once it succeeded, what it left unmet (``verdict``)."""
        view = {
            "stage": stage.gear,
            "workflow": stage.workflow,
            "status": stage.status.value,
            "values": values(stage.outcome),
            "judgment": stage.judgment,
        }
        if stage.status is StageStatus.SUCCEEDED:
            view["verdict"] = self._next_stage.verdict(stage)
        if stage.outcome and stage.outcome["artifacts"].get("student"):
            view["student"] = stage.outcome["artifacts"]["student"]
        timing = self._state.runner.timings(stage)
        if timing:
            view["timing"] = timing
        return view

    def _budget_view(self, plan: Plan, teachers_used: int) -> dict[str, Any]:
        return budget_view(self._state, plan, teachers_used)

    def stage_detail(self, stage: Stage) -> dict[str, Any]:
        """A stage for its attempt's result: its outcome, its judgment and each step with its error,
        output and GPU seconds."""
        steps = [
            {
                "step": step.name,
                "status": step.status.value,
                "error": step.error,
                "error_code": step.error_code,
                "error_details": step.error_details,
                "output": step.job.get("output") if step.job else None,
                "gpu_seconds": step.gpu_seconds,
            }
            for step in self._state.store.steps(stage)
        ]
        return {
            "stage": stage.gear,
            "workflow": stage.workflow,
            "status": stage.status.value,
            # an old outcome's inline failure groups are summarized here too (``evidence.py``)
            "outcome": outcome_view(
                stage.outcome, self._state.context.defaults["limits"]["top_failures"]
            ),
            "judgment": stage.judgment,
            "timing": self._state.runner.timings(stage) or None,
            "steps": steps,
        }


def gears_view(offered: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The gears a plan can choose for a next stage, for its status: what each addresses, the
    workflow a stage of it runs unless the decision names one, and its guide (what the plan
    supervisor needs to know to choose it and to judge its stage), as its declaration gives them.
    """
    return [
        {
            "gear": name,
            "addresses": list(gear.get("addresses", [])),
            "workflow": gear.get("workflow"),
            "guide": gear.get("guide"),
        }
        for name, gear in sorted(offered.items())
    ]


def _next_action(status: LoopStatus) -> str:
    if status is LoopStatus.AWAITING_DECISION:
        return "decide"
    if status is LoopStatus.IDLE:
        return "follow_up"  # a task plan waits for a follow-up or a close
    if status is LoopStatus.QUEUED:
        return "queued"
    return "done" if status.terminal else "wait"
