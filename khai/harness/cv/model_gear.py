# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model Gear: the student loop for the deployment target, as its own session on the workflow runner
(``cv/runner``, the ``compress`` workflow).

The Model Gear is a loop, not one job: it takes the trained teacher down the fit ladder (FP16, INT8,
mixed precision, QKD, each measured where it deploys) and, when no rung meets every limit, searches
students (the NAS controller), profiles them on the target, distills the teacher into them, scores
them, keeps the Pareto-best and takes the chosen one down the same ladder. The fine-tune loop only
starts the session, polls it and reads its final outcome. The ``compress`` steps ``fit`` and
``measure_students`` are not built yet (``runner/gears/model_gear/steps.py``): until they are, a session
fails with their reason.

- ``ModelGearSession`` is the stage's single step. Its job is khai.core's session request
  (``khai.core.cv.schema.gears.ModelGearRequest``: the trained teacher, the unsealed datasets, the
  deployment, the search space, the student's KPI, the budget) inside the loop's envelope
  (``SESSION_JOB_SCHEMA``) with what that request does not carry: the plan and revision, who answers
  the decisions, the other ``compress`` settings and the binding's configuration.
- ``ModelGearSessions`` is the gear's backend (``gear_session.GearSessions``); ``submit`` converts
  the envelope into the run's job (``run_job``). Its result is a
  ``khai.core.cv.schema.gears.ModelGearResult``: the deployed model (``student``: the chosen
  student, or the teacher when one of its rungs already meets every limit), the deployed engine
  (``checkpoint``), and its task metrics with its latency and memory (``metrics``).
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from khai.core.cv.container import JobState
from khai.core.cv.schema.gears import ModelGearRequest, ModelGearResult
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Gear, RunState
from khai.harness.cv.errors import fail
from khai.harness.cv.gear_session import GearSessions, SessionCancel, SessionState
from khai.harness.cv.plan.data import sealed
from khai.harness.cv.recipes import StageInputs, Step, StepOutput
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.schema import TEXT_SCHEMA

PART = "Model Gear"
WORKFLOW = "compress"
TEACHER = "teacher"  # the deployed model's id when a teacher rung already meets every limit
GATE, FINAL_FIT, PARETO = "compress_teacher", "fit_student", "pareto"
STUDENT = "student"  # the deployed model's id when no Pareto pick names it

DEFAULT_SEARCH = {"method": "catalog"}  # the search space when the revision names none

_OBJECT = {"type": "object"}
SESSION_JOB_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["request", "plan_id", "revision", "decisions", "settings", "config"],
    "properties": {
        "request": json_schema(ModelGearRequest),
        "plan_id": TEXT_SCHEMA,
        "revision": {"type": "integer", "minimum": 1},
        "decisions": _OBJECT,  # {answerer}
        "settings": _OBJECT,  # the compress settings the request has no field for (rounds, ...)
        "config": _OBJECT,  # the binding's configuration to override
        # the plan's GPU-hour budget counts each GPU the session's containers get (GPUs x hours); left
        # out for a plan approved before, whose budget counts Job wall time
        "budget_counts_gpus": {"type": "boolean"},
    },
}
MODEL_GEAR_RESULT_SCHEMA = json_schema(ModelGearResult)


class ModelGearSession(Step):
    """The stage's single step: the session request for the trained teacher. Its result names the
    deployed model and carries its measured metrics and engine.
    """

    name, operation = "model_gear", "model_gear"
    job_schema = SESSION_JOB_SCHEMA
    result_schema = MODEL_GEAR_RESULT_SCHEMA
    reports_targets = True

    def artifacts(self, output: StepOutput) -> dict[str, Any]:
        artifacts: dict[str, Any] = {}
        if output.result.get("student"):
            artifacts["student"] = output.result["student"]["model_id"]
        if output.result.get("checkpoint"):
            artifacts["checkpoint"] = output.result["checkpoint"]
        return artifacts

    def _job(self, inputs: StageInputs, done: Mapping[str, StepOutput]) -> dict[str, Any]:
        gears = inputs.gears
        settings = dict(gears["model_gear"].get("settings", {}))
        search = settings.pop("search_space", DEFAULT_SEARCH)
        request = {
            "schema_version": 1,
            "teacher": {
                "model_id": gears["model"]["model_id"],
                "pack": gears["model"]["model_id"],  # the site binding: the session resolves its pack
                "checkpoint": inputs.trained_teacher,
            },
            "datasets": {role: data for role, data in gears["datasets"].items() if not sealed(data)},
            "model_gear": {
                "deployment": gears["model_gear"]["deployment"],
                "search": [search],
                "student_kpi": gears["kpi"],
            },
            "budget": dict(gears["budget"]),
            "output": f"{inputs.plan_id}/revision-{inputs.revision}/{Gear.MODEL_GEAR.value}",
            **({"gpu_type": inputs.gpu_type} if inputs.gpu_type else {}),
            **({"gpu_devices": list(inputs.gpu_devices)} if inputs.gpu_devices else {}),
            **({"gpu_count": inputs.gpu_count} if inputs.gpu_count else {}),
        }
        return {
            "request": request,
            "plan_id": inputs.plan_id,
            "revision": inputs.revision,
            "decisions": gears["decisions"],
            "settings": settings,
            "config": dict(gears["data_gear"].get("config", {})),
            **({"budget_counts_gpus": True} if inputs.budget_counts_gpus else {}),
        }


class ModelGearSessions(GearSessions):
    """The Model Gear backend: ``compress`` sessions on the workflow runner (see the module
    docstring).
    """

    part = PART
    request_schema = SESSION_JOB_SCHEMA

    def job(self, envelope: Mapping[str, Any]) -> dict[str, Any]:
        return run_job(envelope)

    def spec(
        self,
        job: Mapping[str, Any],
        bound: BoundRunner,
        providers: WorkspaceProviders,
        control: SessionCancel,
    ) -> dict[str, Any]:
        """The revision's run spec: the data staged and checked, the settings checked against the
        workflow, the trained teacher as the starting checkpoint.
        """
        context = self._site.context
        _, datasets, _, _ = self.staged(job, bound, providers, control)
        workflow = resolve_workflow(job["workflow"], context.workflows)
        issues = workflow.settings_issues(job["settings"], ["settings"])
        if issues:
            fail(ErrorCode.INVALID_SETTINGS, "; ".join(issue["message"] for issue in issues))
        teacher = Path(urlparse(job["teacher"]).path)
        if not teacher.is_file():
            fail(ErrorCode.INVALID_CHECKPOINT, f"The trained teacher {job['teacher']} is not readable")
        return {
            "plan_id": job["plan_id"],
            "revision": job["revision"],
            "decisions": job["decisions"],
            "workflow": workflow.id,
            "workflow_version": workflow.version,
            "settings": dict(job["settings"]),
            "binding": context.host(job["binding"]).id,
            "checkpoint": bound.runner.artifacts.put_file(teacher, ArtifactSchema.CHECKPOINT),
            "datasets": datasets,
            "kpi": job["kpi"],
            "gear": Gear.MODEL_GEAR.value,
            "budget": job["budget"],
        }

    def finished(
        self, record: dict[str, Any], bound: BoundRunner, run: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The deployed model: the teacher when its fit ladder met every limit (the run stopped at
        the gate), else the chosen student fitted and scored by the final steps.
        """
        runner = bound.runner
        results = runner.result(run["id"])
        if run["status"] not in (RunState.SUCCEEDED, RunState.STOPPED):
            return {**record, "state": SessionState.FAILED, "error": run.get("reason") or "failed"}
        gate = results.get(GATE) or {}
        if gate.get("holds"):
            deployed, fitted = TEACHER, gate
        elif FINAL_FIT in results:
            deployed, fitted = _chosen(run, results), results[FINAL_FIT]
        else:
            return {**record, "state": SessionState.FAILED, "error": run.get("reason") or "no student"}
        rung = next(
            (entry for entry in fitted.get("rungs", []) if entry["model"] == fitted.get("model")),
            None,
        )
        if rung is None:
            return {**record, "state": SessionState.FAILED, "error": "the fit ladder measured nothing"}
        metrics = {**rung["metrics"], **rung["measured"]}
        result = {
            "status": JobState.SUCCEEDED.value,
            "metrics": metrics,
            "student": {"model_id": deployed},
            "checkpoint": runner.artifacts.path(rung["model"]).as_uri(),
            "report": (
                f"{rung['action']} rung of {deployed}; fit ladder "
                f"{' -> '.join(entry['action'] for entry in fitted['rungs'])} ({fitted['action']})"
            ),
        }
        ModelGearResult.check(result, "Model Gear result")
        return {**record, "state": SessionState.SUCCEEDED, "result": result}


def run_job(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The run's job from a session envelope: khai.core's ``ModelGearRequest`` in the runner's terms
    (the ``compress`` settings with its deployment and search space, the student's KPI, the binding,
    the trained teacher), with the envelope's plan, revision, decisions, settings and configuration.
    """
    request = ModelGearRequest.check(envelope["request"], "Model Gear request")
    model_gear = request["model_gear"]
    settings = {
        **envelope["settings"],
        "deployment": model_gear["deployment"],
        "search_space": model_gear["search"][0],
    }
    return {
        "plan_id": envelope["plan_id"],
        "revision": envelope["revision"],
        "binding": request["teacher"]["model_id"],
        "teacher": request["teacher"]["checkpoint"],
        "workflow": WORKFLOW,
        "settings": settings,
        "config": dict(envelope["config"]),
        "data": request["datasets"],
        "kpi": model_gear["student_kpi"],
        "decisions": envelope["decisions"],
        "budget": request["budget"],
        "gpu_type": request.get("gpu_type"),
        "gpu_devices": request.get("gpu_devices"),
        "gpu_count": request.get("gpu_count"),
        "budget_counts_gpus": bool(envelope.get("budget_counts_gpus")),
    }


def _chosen(run: Mapping[str, Any], results: Mapping[str, Any]) -> str:
    """The id of the student the last Pareto pick chose (its step is ``<round>_pareto``)."""
    picks = [step["id"] for step in run["graph"]["steps"] if step["id"].endswith(PARETO)]
    chosen = [results[pick].get("chosen") for pick in picks if isinstance(results.get(pick), Mapping)]
    return next((pick for pick in reversed(chosen) if pick), STUDENT)


MODEL_GEAR_STEPS: tuple[Step, ...] = (ModelGearSession(),)
