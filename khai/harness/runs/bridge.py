# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs one stage's recipe, a step at a time, through that stage's execution backend.

Each step's job is saved as SUBMITTING before it is submitted. A step left in SUBMITTING
(the process died, or the submit call failed) is reconciled by looking up the job id stored with
it (``StepRecord.job_id``): a job the backend never received is submitted again, a known one is
not. A failed submit
keeps the step SUBMITTING with the error recorded on it (the outcome is uncertain); it is
reconciled on the next advance, never retried in a loop, so the plan's wall-time and GPU budgets
bound the retries. The GPU time a
backend charges for a finished job is recorded on its step, and a failed job's error with its code
(``error_code``) and details (``error_details``) when the backend gives them.

A gear session backend may park its job on a decision (``DecidingPort``): the stage reports it
(``pending_decision``) and passes the answer on (``answer_decision``); the job then continues. It
may also report where its run is (``ProgressPort``: ``progress``) for the plan's status, and what it
saved about a job (``evidence``) for a diagnosis.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from khai.core.cv.container import ExecutionPort, JobState, JobStatus
from khai.core.errors import ConflictError, KhaiError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.harness.cv.extract import StepReport
from khai.harness.cv.loop.records import Stage, StagePorts, StageStatus, StepRecord, StepStatus
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.recipes import StageInputs, Step, StepOutput
from khai.harness.cv.schema import schema_issues


@runtime_checkable
class DecidingPort(Protocol):
    """A gear backend whose session can park on a decision (``cv/sessions/sessions.py``)."""

    def pending_decision(self, job_id: str) -> Mapping[str, Any] | None:
        """The decision the job is parked on (with the session's ``step``), or None."""

    def answer_decision(
        self,
        job_id: str,
        step: str,
        answer: Mapping[str, Any],
        answered_by: str,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        """Answer the job's parked decision of ``step``; the job continues."""


@runtime_checkable
class DecisionProvenancePort(Protocol):
    """A backend retaining the source and failure reason of every accepted decision."""

    def decision_history(self, job_id: str) -> list[dict[str, Any]]:
        """Read accepted decisions without advancing the job or contacting its worker."""


@runtime_checkable
class ProgressPort(Protocol):
    """A gear backend that reports where its session's run is and what it saved about it
    (``cv/sessions/sessions.py``)."""

    def progress(self, job_id: str) -> Mapping[str, Any] | None:
        """The session's live progress (state, run steps, round, evaluations), or None."""

    def evidence(self, job_id: str) -> Mapping[str, Any] | None:
        """What the session saved, for a diagnosis (state, error and details, model files, failed
        run steps), or None."""


@runtime_checkable
class TimingPort(Protocol):
    """A gear backend that sums its session's Job phase timings (``cv/sessions/sessions.py``)."""

    def job_timings(self, job_id: str) -> Mapping[str, Mapping[str, Any]]:
        """The session's Job timing totals by run step (jobs, phases, request/result bytes)."""


@runtime_checkable
class RuntimeConfigPort(Protocol):
    """A gear backend whose saved session can take new runtime settings (``cv/sessions/sessions.py``)."""

    def change_runtime_config(self, job_id: str, config: Mapping[str, Any]) -> None:
        """Merge ``config`` (settings that change only how the work runs) into the session's model
        configuration, for the steps still to run, and record the change."""


_FINAL_STEP_STATUS = {
    JobState.SUCCEEDED: StepStatus.SUCCEEDED,
    JobState.FAILED: StepStatus.FAILED,
    JobState.CANCELLED: StepStatus.CANCELLED,
}


class StageRunner:
    """Advances stages, each with the recipe of its place in its attempt and the backend of its
    name there (``StagePorts``); never decides what to run next across stages."""

    def __init__(
        self,
        store: LoopStore,
        stages: StagePorts,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self._telemetry = telemetry
        self._store = store
        self._stages = stages

    def advance(
        self, stage: Stage, inputs: StageInputs, should_stop: Callable[[], bool] | None = None
    ) -> StageStatus:
        """Move the stage forward as far as it can go now; RUNNING while a job is in flight."""
        done: dict[str, StepOutput] = {}
        for record, step in self._pairs(stage):
            if record.status is StepStatus.PENDING:
                if should_stop is not None and should_stop():
                    return StageStatus.RUNNING
                try:
                    record = self._submit(record, step.job(inputs, done))
                except KhaiError as error:
                    failed = replace(
                        record, status=StepStatus.FAILED, error=error.message, error_code=error.code
                    )
                    record = self._save(failed)
            if record.status is StepStatus.SUBMITTING:
                record = self._reconcile(record)
            if record.status is StepStatus.SUBMITTED:
                record = self._poll(record, step)
            if record.status is not StepStatus.SUCCEEDED:
                return StageStatus.FAILED if record.status.terminal else StageStatus.RUNNING
            done[step.name] = _output(record)
        return StageStatus.SUCCEEDED

    def drain(self, stage: Stage) -> StageStatus:
        """Stop the stage: submit nothing more, cancel what is in flight; CANCELLED once nothing is."""
        with observe(
            self._telemetry,
            "deft.stop_request",
            component="run_control_bridge",
            category="deft",
            plan_id=stage.plan_id,
            attributes={"gear": stage.gear, "attempt": stage.attempt},
        ):
            in_flight = False
            for record, step in self._pairs(stage):
                if record.status is StepStatus.PENDING:
                    self._save(replace(record, status=StepStatus.CANCELLED))
                elif record.status in (StepStatus.SUBMITTING, StepStatus.SUBMITTED):
                    in_flight = self._cancel(record, step) or in_flight
            return StageStatus.RUNNING if in_flight else StageStatus.CANCELLED

    def pending_decision(self, stage: Stage) -> Mapping[str, Any] | None:
        """The decision a job of the stage is parked on, or None."""
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.status is StepStatus.SUBMITTED and isinstance(backend, DecidingPort):
                decision = backend.pending_decision(record.job_id)
                if decision is not None:
                    return decision
        return None

    def progress(self, stage: Stage) -> Mapping[str, Any] | None:
        """Where the stage's running job is, when its backend reports it (``ProgressPort``)."""
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.status is StepStatus.SUBMITTED and isinstance(backend, ProgressPort):
                progress = backend.progress(record.job_id)
                if progress is not None:
                    return progress
        return None

    def evidence(self, stage: Stage) -> list[dict[str, Any]]:
        """What the stage's backend saved about each job the stage submitted (``ProgressPort``), with
        the step and job id; none from a backend that keeps no such record (the scripted ones)."""
        found = []
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.job is None or not isinstance(backend, ProgressPort):
                continue
            evidence = backend.evidence(record.job_id)
            if evidence is not None:
                found.append({"step": record.name, "job_id": record.job_id, **evidence})
        return found

    def timings(self, stage: Stage) -> dict[str, Any]:
        """The stage's Job phase totals (``TimingPort``): how many ended Jobs reported a
        ``JobResult.timing``, each phase summed over them, and their request/result bytes;
        empty when none did."""
        totals: dict[str, Any] = {"jobs": 0, "phases": {}, "request_bytes": 0, "result_bytes": 0}
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.job is None or not isinstance(backend, TimingPort):
                continue
            for step in backend.job_timings(record.job_id).values():
                totals["jobs"] += step["jobs"]
                for phase, value in step["phases"].items():
                    totals["phases"][phase] = totals["phases"].get(phase, 0) + value
                totals["request_bytes"] += step["request_bytes"]
                totals["result_bytes"] += step["result_bytes"]
        return totals if totals["jobs"] else {}

    def decision_history(self, stage: Stage) -> list[dict[str, Any]]:
        """Read the saved answers from every provenance-capable job of a stage."""
        decisions = []
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.job is not None and isinstance(backend, DecisionProvenancePort):
                decisions.extend(backend.decision_history(record.job_id))
        return decisions

    def answer_decision(
        self,
        stage: Stage,
        step: str,
        answer: Mapping[str, Any],
        answered_by: str,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        """Pass the answer to the stage's job parked on a decision of ``step``."""
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.status is StepStatus.SUBMITTED and isinstance(backend, DecidingPort):
                if (backend.pending_decision(record.job_id) or {}).get("step") == step:
                    if provenance is None:
                        backend.answer_decision(record.job_id, step, answer, answered_by)
                    else:
                        backend.answer_decision(record.job_id, step, answer, answered_by, provenance)
                    return
        raise ConflictError(
            "decision_not_pending",
            f"No job of the stage is parked on a decision of {step}",
            {"step": step},
        )

    def change_runtime_config(self, stage: Stage, config: Mapping[str, Any]) -> list[str]:
        """Give each job of the stage whose backend takes runtime settings ``config``
        (``RuntimeConfigPort``); the ids of the jobs that took it."""
        changed = []
        for record, _ in self._pairs(stage):
            backend = self._backend(record)
            if record.job is not None and isinstance(backend, RuntimeConfigPort):
                backend.change_runtime_config(record.job_id, config)
                changed.append(record.job_id)
        return changed

    def reports(self, stage: Stage) -> list[StepReport]:
        """Every step of the stage, as the report extractor reads it."""
        return [
            StepReport(
                step=step,
                status=record.status.value,
                output=_output(record) if record.status is StepStatus.SUCCEEDED else None,
                error=record.error,
            )
            for record, step in self._pairs(stage)
        ]

    def _pairs(self, stage: Stage) -> list[tuple[StepRecord, Step]]:
        return list(zip(self._store.steps(stage), self._stages.at(stage.position).steps))

    def _backend(self, record: StepRecord) -> ExecutionPort:
        return self._stages.at(record.position).backends(record.gear)

    def _submit(self, record: StepRecord, job: Mapping[str, Any]) -> StepRecord:
        record = self._save(replace(record, status=StepStatus.SUBMITTING, job=job))
        return self._send(record)

    def _send(self, record: StepRecord) -> StepRecord:
        try:
            self._backend(record).submit(record.job_id, record.job)
        except KhaiError as error:
            return self._save(replace(record, error=error.message))
        return self._save(replace(record, status=StepStatus.SUBMITTED, error=None))

    def _reconcile(self, record: StepRecord) -> StepRecord:
        if self._backend(record).status(record.job_id) is None:
            return self._send(record)
        return self._save(replace(record, status=StepStatus.SUBMITTED))

    def _poll(self, record: StepRecord, step: Step) -> StepRecord:
        status = self._backend(record).status(record.job_id)
        if status is None:
            return self._save(replace(record, status=StepStatus.SUBMITTING))
        record = replace(record, gpu_seconds=max(record.gpu_seconds, status.gpu_seconds))
        if not status.state.terminal:
            return self._save(record)
        if status.state is not JobState.SUCCEEDED:
            return self._finish(record, status)
        result = dict(self._backend(record).result(record.job_id))
        issues = schema_issues(step.result_schema, result)
        if issues:
            return self._save(
                replace(
                    record,
                    status=StepStatus.FAILED,
                    error=f"invalid result: {issues[0]}",
                    gpu_seconds=record.gpu_seconds,
                )
            )
        return self._save(
            replace(
                record,
                job=self._placed(record),
                status=StepStatus.SUCCEEDED,
                result=result,
                gpu_seconds=record.gpu_seconds,
            )
        )

    def _placed(self, record: StepRecord) -> Mapping[str, Any]:
        """The step's recorded ``job`` with where it ran (``worker``, ``image``) when the backend
        answers placement (``Sessions.placement``: its run Jobs' recorded placements); unchanged
        for a backend that keeps none."""
        placed = getattr(self._backend(record), "placement", None)
        found = placed(record.job_id) if placed is not None else None
        return {**record.job, **found} if found and record.job is not None else record.job

    def _cancel(self, record: StepRecord, step: Step) -> bool:
        """Request cancellation of an in-flight job; True while it has not stopped yet."""
        status = self._backend(record).status(record.job_id)
        if status is None:
            self._save(replace(record, status=StepStatus.CANCELLED, error="stopped before the job started"))
            return False
        if status.state.terminal:
            self._poll(replace(record, status=StepStatus.SUBMITTED), step)
            return False
        self._save(replace(record, gpu_seconds=max(record.gpu_seconds, status.gpu_seconds)))
        self._backend(record).cancel(record.job_id)
        return True

    def _finish(self, record: StepRecord, status: JobStatus) -> StepRecord:
        return self._save(
            replace(
                record,
                job=self._placed(record),
                status=_FINAL_STEP_STATUS[status.state],
                error=status.error,
                error_code=status.error_code,
                error_details=status.error_details,
                gpu_seconds=max(record.gpu_seconds, status.gpu_seconds),
            )
        )

    def _save(self, record: StepRecord) -> StepRecord:
        with self._store.transaction():
            self._store.update_step(record)
        if self._telemetry is not None:
            self._telemetry.record(
                "deft.step_state",
                component="run_control_bridge",
                category="deft",
                outcome=record.status.value,
                plan_id=record.plan_id,
                job_id=record.job_id,
                attributes={"gear": record.gear, "attempt": record.attempt, "step_id": record.name},
                measurements={"execution_seconds": record.gpu_seconds},
            )
        return record


def _output(record: StepRecord) -> StepOutput:
    return StepOutput(output=Path(record.job.get("output", "")), result=record.result)
