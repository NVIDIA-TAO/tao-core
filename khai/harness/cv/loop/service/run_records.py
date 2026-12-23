# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plan's run record and its report, written into the delivery folder.

``RunRecords`` assembles what ``loop.run_record.build`` reads from the loop store (the KPI judged
by the delivered stage, else the latest judged one; the budget; every attempt's rounds as its
stage's ``signals.rounds`` gives them; the session request's CV ``methods``; the delivered model
card; the planning-model usage when the telemetry sink is a ``ModelUsageReader``; the running
stage's ``progress``) and writes ``report.json`` plus ``report.md`` each time a gear stage ends
or its run finishes a step (``running``) and when the plan ends (``final``).
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from khai.core.cv.loading import load
from khai.core.interfaces.telemetry import ModelUsageReader
from khai.harness.cv.loop import run_record
from khai.harness.cv.loop.policies import policy_of
from khai.harness.cv.loop.records import (
    SECONDS_PER_HOUR,
    Plan,
    Stage,
    StageStatus,
)
from khai.harness.cv.loop.service.schemas import DELIVERY_DIR
from khai.harness.cv.loop.service.state import ServiceState, decision_provenance, timestamp
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.targets import ACCURACY, targets


def budget_view(state: ServiceState, plan: Plan, teachers_used: int) -> dict[str, Any]:
    """A plan's budget as ``status`` shows it and the run record reads it."""
    budget = {
        "max_teachers": plan.max_teachers,
        "teachers_used": teachers_used,
        "gpu_hours": plan.spec["budget"]["gpu_hours"],
        "gpu_hours_used": state.store.gpu_seconds(plan.plan_id) / SECONDS_PER_HOUR,
    }
    if plan.deadline is not None:
        budget["seconds_left"] = max(0, round(plan.deadline - state.clock()))
    return budget


class RunRecords:
    """Writes a plan's run record (``report.json``) and its report (``report.md``)."""

    def __init__(self, state: ServiceState) -> None:
        self._state = state

    def write(self, plan: Plan, card: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The plan's run record and its report into the delivery folder: ``final`` with the
        delivered model ``card`` or once a failed workflow step ended the plan, else ``running``
        (written each time a gear stage ends or its run finishes a step). Returns the record."""
        # load, not an import: ``stages`` imports ``RunRecords`` (a cycle).
        step_failed = load("khai.harness.cv.loop.service.stages:step_failed")

        directory = self._state.workspace / plan.plan_id / DELIVERY_DIR
        directory.mkdir(parents=True, exist_ok=True)
        state = (
            run_record.FINAL if card is not None or step_failed(self._state.store, plan)
            else run_record.RUNNING
        )
        record = run_record.build(
            self._record_inputs(plan, card),
            state,
            self._state.workspace / plan.plan_id,
        )
        (directory / run_record.RECORD_FILE).write_text(json.dumps(record, indent=2))
        (directory / run_record.REPORT_FILE).write_text(run_record.render(record))
        return record

    def record_progress(self, plan: Plan, stage: Stage) -> None:
        """Rewrite the plan's running record when its run finished another step since it was written."""
        progress = self._state.runner.progress(stage) or {}
        path = self._state.workspace / plan.plan_id / DELIVERY_DIR / run_record.RECORD_FILE
        written = json.loads(path.read_text()).get("progress") if path.is_file() else None
        if (written or {}).get("steps_done") != progress.get("steps_done"):
            self.write(plan)

    def _record_inputs(self, plan: Plan, card: Mapping[str, Any] | None) -> dict[str, Any]:
        """What ``run_record.build`` reads, from the store: the KPI (judged by the delivered stage,
        else by the latest judged stage), the budget, every attempt's rounds and the methods its
        session request carried, the model card, and for a plan that runs one workflow rather than
        the DEFT loop (``task``: it has no supervisor decisions) its ``outcome``: the workflow, what
        its stage measured and the gap report it delivered."""
        # load, not an import: ``stages`` imports ``RunRecords`` (a cycle).
        resumable = load("khai.harness.cv.loop.service.stages:resumable")

        store = self._state.store
        stages = store.stages(plan.plan_id)
        attempts = store.attempts(plan.plan_id)
        skipped = {
            role
            for stage in stages
            for role in (((stage.outcome or {}).get("signals") or {}).get("skipped_datasets") or {})
        }
        gears = plan.spec["gears"]
        workflow = self._workflow(plan)
        kinds = {step["step"] for step in workflow.steps()}
        unjudged = policy_of(plan).id == "task"
        kpi = (targets(gears).get(ACCURACY) if "kpi" in gears else None) or {
            "metric": ACCURACY,
            "target": None,
            "direction": "maximize",
        }
        judged = (card or {}).get("targets", {}).get(ACCURACY)
        if judged is None:
            latest = next((st.judgment for st in reversed(stages) if st.judgment), None) or {}
            judged = latest.get("targets", {}).get(ACCURACY, {})
        delivered = None
        if card is not None:
            delivered = dict(card)
            origin = card.get("from") or {}
            if origin.get("attempt"):
                teacher = self._state.attempt(plan.plan_id, origin["attempt"]).model_id
                delivered["teacher"] = teacher
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "resumable": resumable(store, plan),
            "reason": plan.reason,
            "generated_at": timestamp(self._state.clock()),
            "data": run_record.data_of(plan.spec["source_task"]["data"], skipped),
            "kpi": {
                **kpi,
                "value": judged.get("value"),
                "met": bool(judged.get("met")) if kpi["target"] is not None else None,
            },
            "budget": budget_view(self._state, plan, len(attempts)),
            "attempts": [
                {
                    "number": attempt.number,
                    "teacher": attempt.model_id,
                    "methods": self._session_methods(store, stages, attempt.number),
                    "rounds": [
                        record
                        for stage in stages
                        if stage.attempt == attempt.number
                        for record in ((stage.outcome or {}).get("signals") or {}).get("rounds") or []
                    ],
                }
                for attempt in attempts
            ],
            "delivered": delivered,
            "unjudged": unjudged,
            "trains": "train" in kinds,
            "planning_model": self._model_usage(plan.plan_id),
            "progress": self._live_progress(stages),
            "decision_provenance": decision_provenance(self._state, stages),
            "wall_seconds": (
                self._state.clock() - plan.started_at if plan.started_at is not None else None
            ),
            "outcome": None if not unjudged else self._outcome(plan, workflow, stages, card),
        }

    def _workflow(self, plan: Plan) -> Any:
        """The plan's workflow: its request's predefined id or composed config."""
        task = plan.spec["source_task"]
        return resolve_workflow(
            task["workflow"], self._state.context.workflows, given=task.get("inputs") or {}
        )

    def _outcome(
        self,
        plan: Plan,
        workflow: Any,
        stages: Sequence[Stage],
        card: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """What ``run_record`` summarizes as the outcome of a plan that runs one workflow: the workflow
        (its id, title and kinds of step in order), what its delivered stage measured (else its latest
        stage that measured anything, ``_measured``) and the gap report it delivered."""
        directory = self._state.workspace / plan.plan_id / DELIVERY_DIR
        files = (card or {}).get("files") or {}
        return {
            "workflow": {
                "id": workflow.id,
                "title": workflow.title,
                "steps": list(dict.fromkeys(step["step"] for step in workflow.steps())),
            },
            "metrics": _measured(stages, card),
            "gap_report": _delivered_json(directory, files.get("gap_report")),
        }

    def _session_methods(
        self, store: Any, stages: list[Stage], attempt: int
    ) -> Mapping[str, Any]:
        """The CV methods the attempt's stage ran with (``{module: {name, params}}``), from its
        gear session's request."""
        for stage in stages:
            if stage.attempt == attempt:
                for step in store.steps(stage):
                    methods = (step.job or {}).get("methods")
                    if methods:
                        return methods
        return {}

    def _model_usage(self, plan_id: str) -> Mapping[str, Any] | None:
        """The plan's planning-model calls, tokens and per-agent totals, when the telemetry
        collector can total them."""
        recorder = self._state.ports.telemetry
        sink = recorder.sink if recorder is not None else None
        return sink.model_usage(recorder.scope, plan_id) if isinstance(sink, ModelUsageReader) else None

    def _live_progress(self, stages: list[Stage]) -> Mapping[str, Any] | None:
        """Where the running stage's run is (``progress``), or None when no stage runs."""
        if not stages or stages[-1].status is not StageStatus.RUNNING:
            return None
        progress = self._state.runner.progress(stages[-1])
        return dict(progress) if progress is not None else None


def _delivered_json(directory: Path, name: str | None) -> Mapping[str, Any] | None:
    """The JSON object the delivery folder holds at ``name`` (its path there), or None when there is none
    or it does not read as one."""
    if not name:
        return None
    try:
        document = json.loads((directory / name).read_text())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, Mapping) else None


def _measured(stages: Sequence[Stage], card: Mapping[str, Any] | None) -> dict[str, Any]:
    """The metrics the delivered stage measured (``card``'s ``from``; without a card, the latest stage
    that measured any): those of its step that gave the KPI's value, else of its last step that
    measured anything, as the stage outcome keeps them (``limits.report_metrics``)."""
    delivered = (card or {}).get("from")
    for stage in reversed(stages):
        if delivered and (stage.attempt, stage.gear) != (delivered["attempt"], delivered["stage"]):
            continue
        outcome = stage.outcome or {}
        steps = [step for step in outcome.get("steps") or () if step.get("metrics")]
        if steps:
            gave_kpi = ((outcome.get("targets") or {}).get(ACCURACY) or {}).get("step")
            return dict(next((step for step in steps if step["step"] == gave_kpi), steps[-1])["metrics"])
    return {}


__all__ = ["RunRecords", "budget_view"]
