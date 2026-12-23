# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stage lifecycle of the KHAI CV service: how an attempt's stages start, run and end.

``StageLifecycle`` starts an attempt with its first stage and adds a stage to it, moves a started
plan toward its plan (``reconcile``: the wall-time and GPU limits, then the running stage's jobs
through the stage runner), records an ended stage's outcome and the judgment on it, and stops a
plan or sets it running again (after a decision, or after its worker failed the preflight check).
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from khai.core.cv.schema import workflow_id
from khai.core.cv.validation import digest
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.extract import extract
from khai.harness.cv.loop.evidence import bound_outcome
from khai.harness.cv.loop.policies import policy_of
from khai.harness.cv.loop.records import (
    SECONDS_PER_HOUR,
    Attempt,
    LoopStatus,
    Plan,
    Stage,
    StageStatus,
    StepRecord,
    StepStatus,
)
from khai.harness.cv.loop.service.run_records import RunRecords
from khai.harness.cv.loop.service.schemas import (
    PLAN_FAILING_CODES,
    RATE_LIMITED,
    VALUE_TOLERANCE,
    WORKER_STOPPED,
)
from khai.harness.cv.loop.service.state import (
    RUN_CODE_WORKFLOW,
    ServiceState,
    checkpoint,
    is_study_stage,
    loop_stage,
    timestamp,
    values,
)
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.methods import merge_stage_settings
from khai.harness.cv.recipes import StageInputs
from khai.harness.cv.registries.workflows import recorded_version
from khai.harness.cv.runner.job_client import killed_job
from khai.harness.cv.targets import bound, meets, targets
from khai.harness.logs import log_event
from khai.harness.runs.supervisor import (
    WALL_TIME_REASON,
    budget_spent,
    gpu_stop_reason,
    past_deadline,
)

_LOGGER = logging.getLogger(__package__)

IDLE_TIMEOUT = "idle_timeout"


class StageLifecycle:
    """The lifecycle of the stages of one owner's plans (``reconcile``: of any owner's plan)."""

    def __init__(self, state: ServiceState, records: "RunRecords") -> None:
        self._state = state
        self._records = records
        # the service fills this once its ``Experiments`` exists: a study hooks the lifecycle
        # (a pending one keeps its plan open past ``idle_days``, and a stage's end moves it)
        self.experiments = None

    def start_attempt(self, plan: Plan, reason: str) -> Stage:
        """Start the next attempt with the gears of the plan's current revision: its first stage
        is the gear and workflow of the plan's request."""
        number = len(self._state.store.attempts(plan.plan_id)) + 1
        gears = plan.spec["gears"]
        attempt = Attempt(
            plan_id=plan.plan_id,
            number=number,
            revision=plan.revision,
            gears=gears,
            reason=reason,
        )
        self._state.store.add_attempt(attempt)
        stage = Stage(
            plan_id=plan.plan_id,
            attempt=number,
            gear=gears["gear"],
            # the label: the workflow's id (a single-step request's ``step_<type>``, a composed
            # config's); the stage's own ``workflow`` comes from the request's, not this record's
            workflow=workflow_id(gears),
            status=StageStatus.RUNNING,
        )
        self.add_stage(stage)
        return stage

    def add_stage(self, stage: Stage) -> None:
        """Store a new stage with the steps of the recipe at its place in its attempt."""
        steps = self._state.stage_ports.at(stage.position).steps
        self._state.store.add_stage(stage, tuple(step.name for step in steps))

    def _inputs(self, plan: Plan, stage: Stage) -> StageInputs:
        attempt = self._state.attempt(plan.plan_id, stage.attempt)
        started = self._started_by(plan, stage)
        earlier = self._state.attempt_stages(stage)[: stage.position - 1]
        # a follow-up may run a gear again: its workspace folder is its own, not the earlier stage's
        folder = stage.gear
        if any(own.gear == stage.gear for own in earlier):
            folder = f"{stage.gear}-{stage.position}"
        output_root = self._state.workspace / plan.plan_id / f"attempt-{attempt.number}" / folder
        attempt_cap = (
            attempt.gpu_seconds
            if not started.budget
            else started.budget["gpu_hours"] * SECONDS_PER_HOUR
        )
        remaining = min(
            plan.gpu_seconds - self._state.store.gpu_seconds(plan.plan_id),
            attempt_cap - self._state.store.gpu_seconds(plan.plan_id, attempt.number),
        )
        gears = {
            **attempt.gears,
            "budget": {**attempt.gears["budget"], "gpu_hours": remaining / SECONDS_PER_HOUR},
        }
        if started.inputs is not None:
            gears["inputs"] = dict(started.inputs)
        return StageInputs(
            gears=gears,
            binding=(
                self._state.catalog.get(attempt.model_id)
                if attempt.model_id is not None
                else None
            ),
            output_root=output_root,
            plan_id=plan.plan_id,
            revision=started.revision,
            gear=stage.gear,
            workflow=(
                plan.spec["source_task"]["workflow"]
                if not earlier
                else (started.workflow or stage.workflow)
            ),
            workflow_version=started.workflow_version,
            settings=self.settings_for(plan, stage),
            # the stage starts from the last stage that gave a checkpoint: a code stage or a
            # failed follow-up between gives none and is skipped
            checkpoint=next(
                (given for previous in reversed(earlier) if (given := checkpoint(previous))),
                None,
            ),
            evidence=self._evidence(plan, stage),
        )

    def _evidence(self, plan: Plan, stage: Stage) -> tuple[dict[str, Any], ...]:
        """What the plan's earlier ``run_code`` stages gathered: each succeeded one's bundle
        reference (its staged ``code`` input, by digest — the bundle document holds its purpose,
        sources and entry), marked ``evidence_only`` — the stage's decide requests carry it as
        evidence, never as a plan input.
        """
        found = []
        for earlier in self._state.store.stages(plan.plan_id):
            if (
                earlier.position >= stage.position
                or earlier.status is not StageStatus.SUCCEEDED
                or earlier.workflow != RUN_CODE_WORKFLOW
            ):
                continue
            for step in self._state.store.steps(earlier):
                code = ((step.job or {}).get("inputs") or {}).get("code")
                if code:
                    found.append(
                        {
                            "stage": earlier.position,
                            "kind": earlier.workflow,
                            "role": "evidence_only",
                            "code": dict(code),
                        }
                    )
        return tuple(found)

    def settings_for(self, plan: Plan, stage: Stage) -> dict[str, Any]:
        """The stage's approved settings, including its persisted starting revision."""
        attempt = self._state.attempt(plan.plan_id, stage.attempt)
        return merge_stage_settings(
            attempt.gears["gears"].get(stage.gear, {}), self._started_by(plan, stage).settings,
        )

    def _started_by(self, plan: Plan, stage: Stage) -> "_Started":
        """The plan revision a stage runs and the settings its decision changed: the attempt's
        revision for its first stage, the revision its ``next-stage`` decision wrote for a later
        one (each revision runs one stage).
        """
        attempt = self._state.attempt(plan.plan_id, stage.attempt)
        if stage.position == 1:
            version = recorded_version(
                plan.spec["source_task"]["workflow"], attempt.gears.get("workflow_version")
            )
            return _Started(attempt.revision, {}, version)
        # the attempt's stage-adding decisions, oldest first: each one added the next stage, so the
        # stage at position p ran the revision of the (p - 1)-th. The gear is no key here — a task
        # plan's follow-ups may run one again.
        added = []
        for item in self._state.store.revision_summaries(plan.plan_id):
            decision = item["decision"] or {}
            if (
                decision.get("action") in ("next-stage", "follow_up")
                and decision.get("attempt") == stage.attempt
            ):
                added.append(item)
        if len(added) >= stage.position - 1:
            item = added[stage.position - 2]
            decision = item["decision"]
            return _Started(
                item["revision"],
                decision.get("settings", {}),
                decision.get("workflow_version", 1),
                _recorded_workflow(stage, decision),
                decision.get("inputs"),
                decision.get("budget"),
            )
        return _Started(plan.revision, {})

    def reconcile(self, plan: Plan) -> None:
        """Move one started plan toward its plan: its wall-time limit first, then its running stage
        (advanced, or drained when the plan is stopping or out of GPU budget)."""
        if plan.status is LoopStatus.IDLE:
            # a study waiting for its next decision holds its plan open past ``idle_days``
            # (``idle_tick`` also ends a deciding one whose wall time is spent)
            if self.experiments is None or not self.experiments.idle_tick(plan):
                self._close_idle(plan)
            return
        if past_deadline(plan.deadline, self._state.clock()) and plan.status is not LoopStatus.STOPPING:
            with self._state.store.transaction():
                self.stop(plan, WALL_TIME_REASON)
            plan = self._state.store.plan(plan.plan_id)
            if plan.status.terminal:
                return
        stage = self._state.store.stages(plan.plan_id)[-1]
        if stage.status is not StageStatus.RUNNING:
            if plan.status is LoopStatus.STOPPING:
                with self._state.store.transaction():
                    self._state.store.update_plan(replace(plan, status=LoopStatus.STOPPED))
            return
        budget_reason = self._gpu_exhausted(plan, stage)
        # a study's active trial drains on the study's own stop or wall time — a pending step
        # submits nothing once it stopped, and the stage's end confirms the study's ``stopped``
        study_reason = (
            self.experiments.drain_reason(plan, stage)
            if self.experiments is not None
            else None
        )
        if plan.status is LoopStatus.STOPPING or budget_reason or study_reason is not None:
            status = self._state.runner.drain(stage)
        else:
            # a session trial's mailbox first: observe its waiting turn and publish the
            # study's persisted intent, then the stage advances — nothing republishes a stop
            if self.experiments is not None:
                self.experiments.publish_command(plan, stage)
            status = self._state.runner.advance(
                stage,
                self._inputs(plan, stage),
                lambda: bool(
                    self._gpu_exhausted(plan, stage)
                    or (
                        self.experiments is not None
                        and self.experiments.drain_reason(plan, stage) is not None
                    )
                ),
            )
            budget_reason = self._gpu_exhausted(plan, stage)
            study_reason = (
                self.experiments.drain_reason(plan, stage)
                if self.experiments is not None
                else None
            )
            if (budget_reason or study_reason is not None) and status is StageStatus.RUNNING:
                status = self._state.runner.drain(stage)
        if status is not StageStatus.RUNNING:
            self._end_stage(plan, replace(stage, status=status), budget_reason)
        else:
            self._records.record_progress(plan, stage)

    def _end_stage(self, plan: Plan, stage: Stage, budget_reason: str | None) -> None:
        """Record the ended stage's outcome; the plan then waits for the plan supervisor's decision,
        unless it was stopping (``stopped``), the stage's worker failed its preflight check
        (``failed``, the check's report as its reason: nothing is decided, the plan cannot run), its
        data could not be staged (``failed``, the staging error as its reason, before any training
        ran; ``site_input_invalid``), its
        host killed a step's Job (``failed`` with the step's error as its reason: no teacher is counted
        as tried, and the user resumes it once the host has the memory), its
        gap analysis was rate-limited (``failed`` with the step's error as its reason, and an
        automatic resume ``rate_limit_resume_seconds`` later while ``max_auto_resumes`` allows) or its
        worker stopped a step's Job when its accounting database failed (the same,
        ``worker_stopped_resume_seconds`` later) or a
        step of a plan that judges no candidate failed (``failed``, the failed steps' errors as its
        reason: it does not resume)."""
        attempt = self._state.attempt(plan.plan_id, stage.attempt)
        outcome = extract(
            self._state.runner.reports(stage), targets(attempt.gears), self._state.context.defaults["limits"]
        )
        outcome["gpu_hours_used"] = (
            self._state.store.gpu_seconds(plan.plan_id, attempt.number) / SECONDS_PER_HOUR
        )
        # each round's full failure groups move to the plan's evidence folder; the stored outcome
        # keeps the bounded summary (``bound_outcome``, ``evidence.py``)
        outcome = bound_outcome(
            outcome,
            self._state.workspace / plan.plan_id,
            stage.attempt,
            stage.gear,
            self._state.context.defaults["limits"]["top_failures"],
        )
        steps = self._state.store.steps(stage)
        killed = _killed_failure(steps)
        worker_stopped = _worker_stopped_failure(steps)
        preflight = _plan_failure(
            [
                step
                for step in steps
                if step.error_code != RATE_LIMITED
                and step.error_code != WORKER_STOPPED
                and not killed_job(step.error_code, step.error)
            ]
        )
        rate_limited = _rate_limited_failure(steps)
        failed_unjudged = stage.status is StageStatus.FAILED and _judges_nothing(plan)
        now = self._state.clock()
        with self._state.store.transaction():
            self._state.store.update_stage(replace(stage, outcome=outcome, ended_at=now))
            # a study's trial stage moves its study before the plan's own classification:
            # ``"idle"`` — evidence reached the next decision (the trial's code succeeded or
            # failed as a candidate); ``"normal"`` — the study ended and the plan takes its
            # usual end (an end outside the trial's code is never a candidate's)
            study_route = (
                self.experiments.stage_ended(plan, stage, steps, outcome, now=now)
                if self.experiments is not None
                else None
            )
            if plan.status is LoopStatus.STOPPING:
                self._state.store.update_plan(replace(plan, status=LoopStatus.STOPPED))
            elif study_route == "idle":
                # the trial's stage gave the study its next decision's evidence: the plan idles
                # on it (``deciding``) or waits on the study's end, never on the failed_trial path
                self._state.store.update_plan(
                    replace(plan, status=LoopStatus.IDLE, reason=stage_ended_reason(stage))
                )
            elif preflight is not None:
                self._state.store.update_plan(replace(plan, status=LoopStatus.FAILED, reason=preflight))
            elif killed is not None:
                self._state.store.update_plan(replace(plan, status=LoopStatus.FAILED, reason=killed))
            elif worker_stopped is not None or rate_limited is not None:
                # a study's trial stage never auto-resumes: its study already ended, and a
                # resume would re-run the trial outside the study's approved scope
                resumes = study_route is None and plan.auto_resumes < self._state.ports.max_auto_resumes
                delay = (
                    self._state.ports.worker_stopped_resume_seconds
                    if worker_stopped is not None
                    else self._state.ports.rate_limit_resume_seconds
                )
                resume_at = now + delay if resumes else None
                reason = worker_stopped if worker_stopped is not None else rate_limited
                self._state.store.update_plan(
                    replace(
                        plan, status=LoopStatus.FAILED, reason=reason, auto_resume_at=resume_at
                    )
                )
                log_event(
                    _LOGGER,
                    "plan.worker_stopped" if worker_stopped is not None else "plan.rate_limited",
                    level=logging.WARNING,
                    plan_id=plan.plan_id,
                    attempt=stage.attempt,
                    gear=stage.gear,
                    resume_at=timestamp(resume_at) if resume_at is not None else None,
                    auto_resumes=plan.auto_resumes,
                    max_auto_resumes=self._state.ports.max_auto_resumes,
                )
            elif failed_unjudged:
                # a task plan has no other teacher to try, and ``idle`` would claim its steps ran
                reason = _failed_steps(outcome) or stage_ended_reason(stage)
                self._state.store.update_plan(
                    replace(plan, status=LoopStatus.FAILED, reason=reason)
                )
            else:
                reason = budget_reason or stage_ended_reason(stage)
                self._state.store.update_plan(
                    replace(plan, status=policy_of(plan).outcome(None), reason=reason)
                )
        self._records.write(self._state.store.plan(plan.plan_id))
        if self._state.ports.telemetry is not None:
            recorder = self._state.ports.telemetry
            recorder.record(
                "deft.stage_completed",
                component="deft_runner",
                category="deft",
                outcome=stage.status.value,
                plan_id=plan.plan_id,
                attributes={"gear": stage.gear, "attempt": stage.attempt, "stop_reason": budget_reason},
                measurements={
                    "attempt_execution_seconds": outcome["gpu_hours_used"] * SECONDS_PER_HOUR,
                    "artifact_count": len(outcome["artifacts"]),
                },
            )
            for name, target in outcome["targets"].items():
                value = target.get("value")
                recorder.record(
                    "deft.metric",
                    component="results_provenance",
                    category="deft",
                    outcome="measured" if type(value) in (int, float) else "unavailable",
                    plan_id=plan.plan_id,
                    attributes={
                        "metric_name": target["metric"],
                        "gear": stage.gear,
                        "attempt": stage.attempt,
                        "step_id": target.get("step"),
                    },
                    measurements={
                        "value": value if type(value) in (int, float) else None,
                        "target": target.get("target")
                        if type(target.get("target")) in (int, float)
                        else None,
                    },
                )
            baseline = outcome.get("signals", {}).get("baseline_metrics", {})
            for name, value in baseline.items():
                if type(value) in (int, float):
                    recorder.record(
                        "deft.baseline_metric",
                        component="results_provenance",
                        category="deft",
                        outcome="measured",
                        plan_id=plan.plan_id,
                        attributes={"metric_name": name, "gear": stage.gear, "attempt": stage.attempt},
                        measurements={"value": value},
                    )
        log_event(
            _LOGGER,
            "plan.stage_ended",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=stage.attempt,
            gear=stage.gear,
            stage_status=stage.status.value,
            budget_reason=budget_reason,
            preflight_failed=preflight is not None,
        )

    def record_judgment(
        self, plan: Plan, judgment: Mapping[str, Any] | None
    ) -> Mapping[str, Any]:
        """Store ``judgment`` on the plan's latest stage, once it matches that stage's extracted
        outcome (``judgment_mismatch`` otherwise). An omitted judgment is the computed one
        (``computed_judgment``): each extracted target's value and whether it meets its target."""
        stages = self._state.store.stages(plan.plan_id)
        latest = loop_stage(stages) or stages[-1]
        if judgment is None:
            judgment = computed_judgment(latest)
        issues = _judgment_issues(latest, judgment)
        if issues:
            extracted = values(latest.outcome)
            raise ValidationError(
                "judgment_mismatch",
                "The judgment does not match the extracted outcome",
                {
                    "issues": issues,
                    "attempt": latest.attempt,
                    "stage": latest.gear,
                    "extracted": extracted,
                },
            )
        self._state.store.update_stage(replace(latest, judgment=judgment))
        return judgment

    def _close_idle(self, plan: Plan) -> None:
        """Close an idle task plan that waited longer than ``planner.plan.idle_days`` for a
        follow-up (``completed`` with the ``idle_timeout`` reason)."""
        days = self._state.context.defaults["planner"]["plan"]["idle_days"]
        stages = self._state.store.stages(plan.plan_id)
        ended_at = stages[-1].ended_at if stages else None
        ended_at = plan.started_at if ended_at is None else ended_at
        if ended_at is None or self._state.clock() - ended_at < days * 86400:
            return
        self._state.store.update_plan(
            replace(plan, status=LoopStatus.COMPLETED, reason=IDLE_TIMEOUT)
        )
        log_event(
            _LOGGER, "plan.idle_timeout", plan_id=plan.plan_id, revision=plan.revision,
            idle_days=days,
        )

    def _gpu_exhausted(self, plan: Plan, stage: Stage) -> str | None:
        attempt = self._state.attempt(plan.plan_id, stage.attempt)
        return gpu_stop_reason(
            (self._state.store.gpu_seconds(plan.plan_id), plan.gpu_seconds),
            (self._state.store.gpu_seconds(plan.plan_id, attempt.number), attempt.gpu_seconds),
        )

    def attempt_gpu_spent(self, attempt: Attempt) -> bool:
        """Whether the attempt has used its GPU budget."""
        return budget_spent(
            self._state.store.gpu_seconds(attempt.plan_id, attempt.number), attempt.gpu_seconds
        )

    def resume(self, plan: Plan, stage: Stage, reason: str) -> dict[str, Any]:
        """Set the plan running again after a decision started ``stage``."""
        self._state.store.update_plan(replace(plan, status=LoopStatus.RUNNING, reason=reason))
        return {
            "plan_id": plan.plan_id,
            "status": LoopStatus.RUNNING.value,
            "attempt": stage.attempt,
            "stage": stage.gear,
            "revision": plan.revision,
        }

    def resume_plan(
        self,
        plan: Plan,
        automatic: bool = False,
        runtime_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Set a failed plan running again from its failed stage: the steps that failed with a
        plan-failing code are pending again and the plan's lease is released. ``automatic``: the plan
        scheduler's resume of a plan waiting for it (``queue``'s ``resuming``), counted against
        ``max_auto_resumes``; a resume by the user starts that count again. ``runtime_config``: new
        values for settings that change only how the work runs (the teacher's ``runtime_config``,
        e.g. fewer data-loader workers after a Job was killed for memory), applied to the steps
        still to run and recorded with the gear session; ``not_runtime_config`` names any other
        setting. A plan a killed Job ended ``exhausted`` before ``job_killed`` existed resumes
        like a failed one. ``plan_not_resumable``
        for one a failed step of its workflow ended (a plan that judges no candidate: it needs a
        new plan)."""
        stages = self._state.store.stages(plan.plan_id)
        latest = stages[-1] if stages else None
        if latest is not None and latest.status in (
            StageStatus.FAILED,
            StageStatus.CANCELLED,
        ) and is_study_stage(self._state.store, plan.plan_id, latest.position):
            # a study's trial stage ended with its study: its outputs stay evidence and a
            # resume would re-run it outside the study's approved scope
            raise ConflictError(
                "study_evidence_only",
                f"Plan {plan.plan_id}'s last stage ran a study trial: it does not resume",
                {"plan_id": plan.plan_id, "stage": latest.position},
            )
        if step_failed(self._state.store, plan):
            raise ConflictError(
                "plan_not_resumable",
                f"Plan {plan.plan_id} failed on a step of its workflow: it does not resume; fix what"
                " the step's error names, then ask for a new plan",
                {"status": plan.status.value, "reason": plan.reason},
            )
        if plan.status is not LoopStatus.FAILED and not _ended_by_killed_job(
            self._state.store, plan
        ):
            raise ConflictError(
                "plan_not_failed",
                f"Plan {plan.plan_id} is {plan.status.value}: only a failed plan, or one a killed Job"
                " ended, resumes",
                {"status": plan.status.value},
            )
        replaced_by = self._state.store.replaced_by(plan.plan_id)
        if replaced_by is not None:
            raise ConflictError(
                "plan_replaced",
                f"Plan {plan.plan_id} was replaced by {replaced_by}; it does not resume",
                {"replaced_by": replaced_by},
            )
        if automatic and not waits_to_resume(plan):
            raise ConflictError(
                "no_automatic_resume",
                f"Plan {plan.plan_id} waits for no automatic resume",
                {"auto_resumes": plan.auto_resumes},
            )
        now = self._state.clock()
        stage = self._state.store.stages(plan.plan_id)[-1]
        if runtime_config:
            self._change_runtime_config(stage, runtime_config)
        rate_limited = _rate_limited_failure(self._state.store.steps(stage)) is not None
        killed = _killed_failure(self._state.store.steps(stage)) is not None
        worker_stopped = _worker_stopped_failure(self._state.store.steps(stage)) is not None
        for step in self._state.store.steps(stage):
            if step.status is StepStatus.FAILED and (
                step.error_code in PLAN_FAILING_CODES
                or killed_job(step.error_code, step.error)
            ):
                self._state.store.update_step(
                    replace(
                        step,
                        status=StepStatus.PENDING,
                        error=None,
                        error_code=None,
                        error_details=None,
                    )
                )
        self._state.store.update_stage(
            replace(
                stage,
                status=StageStatus.RUNNING,
                outcome=None,
                judgment=None,
                ended_at=None,
                progress_reported_at=None,
                decision_overdue_reported_at=None,
            )
        )
        failed_for = now - (stage.ended_at if stage.ended_at is not None else now)
        what = (
            "runs its rate-limited gap analysis again"
            if rate_limited
            else "runs its killed step again"
            if killed
            else "checks its worker again and runs the step it stopped again"
            if worker_stopped
            else "checks its worker again"
        )
        by = (
            f"by itself ({plan.auto_resumes + 1} of {self._state.ports.max_auto_resumes})"
            if automatic
            else ""
        )
        reason = f"resumed{' ' + by if by else ''}: attempt {stage.attempt} {stage.gear} stage {what}"
        if runtime_config:
            settings = ", ".join(f"{path} {value}" for path, value in _settings(runtime_config))
            reason += f", with {settings}"
        plan = replace(
            plan,
            status=LoopStatus.RUNNING,
            reason=reason,
            started_at=(plan.started_at if plan.started_at is not None else now) + failed_for,
            executor_id=None,
            lease_until=None,
            ended_reported_at=None,
            auto_resume_at=None,
            auto_resumes=plan.auto_resumes + 1 if automatic else 0,
        )
        self._state.store.update_plan(plan)
        log_event(
            _LOGGER,
            "plan.resumed",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=stage.attempt,
            gear=stage.gear,
            failed_for_s=round(failed_for, 1),
            automatic=automatic,
            rate_limited=rate_limited,
            worker_stopped=worker_stopped,
            auto_resumes=plan.auto_resumes,
            runtime_config=dict(runtime_config) if runtime_config else None,
        )
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "attempt": stage.attempt,
            "stage": stage.gear,
            "revision": plan.revision,
        }

    def _change_runtime_config(self, stage: Stage, config: Mapping[str, Any]) -> None:
        """Give the stage's gear session ``config``: only settings its teacher names ``runtime_config``
        (they change how the work runs, not what it learns or measures), else ``not_runtime_config``."""
        attempt = self._state.attempt(stage.plan_id, stage.attempt)
        manifest = self._state.context.host(attempt.model_id).binding.spec.manifest
        allowed = sorted(manifest.get("runtime_config") or ())
        others = sorted(path for path, _ in _settings(config) if path not in allowed)
        if others:
            raise ValidationError(
                "not_runtime_config",
                f"Only settings that change how the work runs change on resume"
                f" ({', '.join(allowed) or f'{attempt.model_id} names none'}); not {', '.join(others)}",
                {"settings": others, "allowed": allowed},
            )
        self._state.runner.change_runtime_config(stage, config)

    def retry_plan(self, plan: Plan) -> dict[str, Any]:
        """Set an ended plan running again from its last stage, after ``PlanWrites.retry`` recorded
        the user's ``retry`` revision. A stage that failed or was cancelled runs its failed and
        cancelled steps again — and its not-run ones, pending already — while its succeeded steps
        keep their recorded results; a stage that ended succeeded needs no re-run, so the plan
        waits for the plan supervisor's next decision under the retry's budget. The lease is
        released for the plan executor, the time the plan spent ended is not counted against its
        wall-clock budget and its end is reported again."""
        stage = self._state.store.stages(plan.plan_id)[-1]
        if stage.status in (StageStatus.FAILED, StageStatus.CANCELLED) and is_study_stage(
            self._state.store, plan.plan_id, stage.position
        ):
            # a retry re-runs the last stage's failed and cancelled steps: a study's trial
            # stays evidence — it never runs again outside the study's approved scope
            raise ConflictError(
                "study_evidence_only",
                f"Plan {plan.plan_id}'s last stage ran a study trial: it does not retry",
                {"plan_id": plan.plan_id, "stage": stage.position},
            )
        now = self._state.clock()
        ended_for = now - (stage.ended_at if stage.ended_at is not None else now)
        started_at = (plan.started_at if plan.started_at is not None else now) + ended_for
        if stage.status is StageStatus.SUCCEEDED:
            plan = replace(
                plan,
                status=LoopStatus.AWAITING_DECISION,
                reason=(
                    "retried by the user: the last stage succeeded; its next decision runs with"
                    " the retry's budget"
                ),
                started_at=started_at,
                executor_id=None,
                lease_until=None,
                ended_reported_at=None,
            )
            self._state.store.update_plan(plan)
        else:
            for step in self._state.store.steps(stage):
                if step.status is not StepStatus.SUCCEEDED:
                    self._state.store.update_step(
                        replace(
                            step,
                            status=StepStatus.PENDING,
                            error=None,
                            error_code=None,
                            error_details=None,
                        )
                    )
            self._state.store.update_stage(
                replace(
                    stage,
                    status=StageStatus.RUNNING,
                    outcome=None,
                    judgment=None,
                    ended_at=None,
                    progress_reported_at=None,
                    decision_overdue_reported_at=None,
                )
            )
            plan = replace(
                plan,
                status=LoopStatus.RUNNING,
                reason=(
                    f"retried by the user: attempt {stage.attempt} {stage.gear} stage runs its"
                    " failed and not-run steps again"
                ),
                started_at=started_at,
                executor_id=None,
                lease_until=None,
                ended_reported_at=None,
                auto_resume_at=None,
                auto_resumes=0,
            )
            self._state.store.update_plan(plan)
        log_event(
            _LOGGER,
            "plan.retried",
            plan_id=plan.plan_id,
            revision=plan.revision,
            attempt=stage.attempt,
            gear=stage.gear,
            status=plan.status.value,
            ended_for_s=round(ended_for, 1),
        )
        return {
            "plan_id": plan.plan_id,
            "status": plan.status.value,
            "attempt": stage.attempt,
            "stage": stage.gear,
            "revision": plan.revision,
        }

    def stop(self, plan: Plan, reason: str) -> dict[str, Any]:
        """Stop a plan that has not ended: a running one is ``stopping`` until its stage is
        cancelled, one that waits for a decision or for its start is ``stopped``, and one the
        plan scheduler would resume by itself is ``stopped`` too (the automatic resume is
        cancelled; nothing runs meanwhile)."""
        if waits_to_resume(plan):  # its automatic resume is cancelled; nothing runs meanwhile
            plan = replace(plan, status=LoopStatus.STOPPED, reason=reason, auto_resume_at=None)
            self._state.store.update_plan(plan)
            if self.experiments is not None:
                self.experiments.plan_stopped(plan)
            log_event(
                _LOGGER, "plan.auto_resume_cancelled", plan_id=plan.plan_id, revision=plan.revision
            )
            return {"plan_id": plan.plan_id, "status": plan.status.value}
        if plan.status.terminal:
            raise ConflictError(
                "loop_finished",
                f"The loop already ended: {plan.status.value}",
                {"status": plan.status.value},
            )
        if plan.status is LoopStatus.RUNNING:
            plan = replace(plan, status=LoopStatus.STOPPING, reason=reason)
        elif plan.status in (LoopStatus.AWAITING_DECISION, LoopStatus.IDLE, LoopStatus.QUEUED):
            plan = replace(plan, status=LoopStatus.STOPPED, reason=reason)
        self._state.store.update_plan(plan)
        if self.experiments is not None:
            self.experiments.plan_stopped(plan)
        return {"plan_id": plan.plan_id, "status": plan.status.value}


@dataclass(frozen=True)
class _Started:
    """What started a stage: the plan ``revision`` it runs and the ``settings`` its decision
    changed (none for an attempt's first stage). ``workflow``: the config the decision recorded
    when it named a custom workflow (None: the stage's workflow is a predefined id). ``inputs``:
    the run inputs a follow-up stage stages (a follow-up decision records them resolved, like a
    request's ``inputs``); ``budget``: the budget a follow-up raised for its stage.
    """

    revision: int
    settings: Mapping[str, Any]
    workflow_version: int = 1
    workflow: Mapping[str, Any] | None = None
    inputs: Mapping[str, Any] | None = None
    budget: Mapping[str, Any] | None = None


def _recorded_workflow(stage: Stage, decision: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The workflow config a ``next-stage`` decision recorded for ``stage``, checked against the
    digest it recorded (``workflow_mismatch`` when the config is not the approved one)."""
    config, sha256 = decision.get("workflow_config"), decision.get("workflow_sha256")
    if config is None:
        return None
    if sha256 is None or digest(config) != sha256:
        raise ValidationError(
            "workflow_mismatch",
            f"The {stage.ref} stage's recorded workflow is not the one its decision approved",
            {"stage": stage.ref, "workflow": decision.get("workflow")},
        )
    return config


def computed_judgment(stage: Stage) -> dict[str, Any]:
    """The judgment the service computes for the ended ``stage`` when a decision gives none:
    every extracted target's value and whether it meets its target."""
    return {
        "attempt": stage.attempt,
        "stage": stage.gear,
        "targets": {
            name: {"value": target["value"], "met": meets(target["value"], target)}
            for name, target in (stage.outcome or {}).get("targets", {}).items()
        },
    }


def _judgment_issues(latest: Stage, judgment: Mapping[str, Any]) -> list[str]:
    if (judgment["attempt"], judgment["stage"]) != (latest.attempt, latest.gear):
        return [f"judge the latest stage: attempt {latest.attempt}, stage {latest.gear}"]
    extracted = (latest.outcome or {}).get("targets", {})
    if set(judgment["targets"]) != set(extracted):
        return [f"targets: judge exactly the targets {sorted(extracted)}"]
    issues = []
    for name, target in judgment["targets"].items():
        value = extracted[name]["value"]
        if value is None and (target["value"] is not None or target["met"]):
            issues.append(f"targets/{name}: no value was reported, so value must be null and met false")
        elif value is not None and (
            target["value"] is None or not math.isclose(target["value"], value, rel_tol=VALUE_TOLERANCE)
        ):
            issues.append(f"targets/{name}: value must be the extracted {value}")
        elif (issue := _met_issue(name, target["met"], extracted[name])) is not None:
            issues.append(issue)
    return issues


def _met_issue(name: str, judged: bool, target: Mapping[str, Any]) -> str | None:
    """The issue when the judged ``met`` disagrees with the extracted ``target``, else None."""
    met = meets(target["value"], target)
    if judged == met:
        return None
    reaches = "meets" if met else "does not meet"
    threshold = f"{bound(target['direction'])} {target['target']}"
    return f"targets/{name}: {target['value']} {reaches} {threshold}, so met must be {str(met).lower()}"


def stage_ended_reason(stage: Stage) -> str:
    """Why a plan waits after a stage ended without running out of a budget."""
    return f"attempt {stage.attempt} {stage.gear} stage {stage.status.value}"


def _plan_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with a plan-failing code (``PLAN_FAILING_CODES``: the worker's
    failed preflight check, a site input the gateway could not read or the plan's data could not
    be staged), or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and step.error_code in PLAN_FAILING_CODES:
            return step.error or "the worker failed its preflight check"
    return None


def _rate_limited_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with ``vlm_rate_limited`` (its gap analysis' VLM endpoint still
    rate-limited it after its retries), or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and step.error_code == RATE_LIMITED:
            return step.error or "the VLM endpoint of the gap analysis rate-limited it (HTTP 429)"
    return None


def _worker_stopped_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with ``worker_accounting_unavailable`` (its worker stopped its Job
    when the worker's accounting database was unavailable), or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and step.error_code == WORKER_STOPPED:
            return step.error or "its worker stopped it: the worker's accounting database was unavailable"
    return None


def _settings(config: Mapping[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    """Each setting of a nested ``config`` as (its dotted path, its value)."""
    found = []
    for key, value in config.items():
        path = f"{prefix}{key}"
        found.extend(_settings(value, f"{path}.") if isinstance(value, Mapping) else [(path, value)])
    return found


def _killed_failure(steps: list[StepRecord]) -> str | None:
    """The error of a step failed with ``job_killed`` (its Job's host killed it, most often out of
    memory) and what to do, or None."""
    for step in steps:
        if step.status is StepStatus.FAILED and killed_job(step.error_code, step.error):
            error = step.error or "its Job's host killed it"
            return f"{error}; free memory on the worker's host, then ask KHAI to resume the plan"
    return None


def _ended_by_killed_job(store: LoopStore, plan: Plan) -> bool:
    """Whether ``plan`` ended ``exhausted`` because its last stage's Job was killed (``killed_job``):
    a plan that ended so before a killed Job failed its plan instead, and that resumes like one."""
    stages = store.stages(plan.plan_id)
    killed = bool(stages) and _killed_failure(store.steps(stages[-1])) is not None
    return plan.status is LoopStatus.EXHAUSTED and killed


def _judges_nothing(plan: Plan) -> bool:
    """Whether the plan's workflow judges no candidate (a task plan): it ends ``idle`` once its
    steps ran."""
    return policy_of(plan).id == "task"


def step_failed(store: LoopStore, plan: Plan) -> bool:
    """Whether ``plan`` failed because a step of its workflow failed (a task plan, ``_end_stage``),
    not its worker, a site input, a rate limit or a Job its worker stopped: it does not resume. An
    optimize plan never fails on a step, so it is never one."""
    if plan.status is not LoopStatus.FAILED or not _judges_nothing(plan):
        return False
    stages = store.stages(plan.plan_id)
    if not stages:
        return False
    steps = store.steps(stages[-1])
    return (
        _plan_failure(
            [
                step
                for step in steps
                if step.error_code != RATE_LIMITED
                and step.error_code != WORKER_STOPPED
                and not killed_job(step.error_code, step.error)
            ]
        )
        is None
        and _rate_limited_failure(steps) is None
        and _worker_stopped_failure(steps) is None
        and _killed_failure(steps) is None
    )


def resumable(store: LoopStore, plan: Plan) -> bool:
    """Whether ``resume_plan`` runs ``plan`` again: it failed, but not on a step of its workflow, or
    a killed Job ended it ``exhausted`` before ``job_killed`` existed."""
    return (
        plan.status is LoopStatus.FAILED and not step_failed(store, plan)
    ) or _ended_by_killed_job(store, plan)


def _failed_steps(outcome: Mapping[str, Any]) -> str:
    """``<step> failed: <error>`` for each step of a stage's outcome that has an error (capped at
    ``limits.report_error_chars`` by ``extract``), joined; empty when none says why."""
    failed = [step for step in outcome.get("steps", []) if step.get("error")]
    return "; ".join(f"{step['step']} failed: {step['error']}" for step in failed)


def waits_to_resume(plan: Plan) -> bool:
    """Whether ``plan`` failed and the plan scheduler resumes it by itself."""
    return plan.status is LoopStatus.FAILED and plan.auto_resume_at is not None
