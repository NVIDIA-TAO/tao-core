# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs and scripted collaborators of the gear session tests
(``unit/test_gear_session_data.py``, ``unit/test_gear_session_model.py``).

Those tests pin what the one gear session (``harness/cv/sessions/sessions.py`` ``GearSessions``, its
step ``recipes.GearSession`` and its result ``gear_result.py``) does for an attempt's two stages:
they were written against the two per-gear session classes it replaced, and changed only where
the single request and result change what a stage does. Nothing here runs a Job, a container or
the engine:

* the stage inputs are one revision's ``GEARS`` on the scripted site's teacher
  (``harness_session_support.ScriptedSite``: the built-in ``siglip2-pas`` model bound as ``pas``);
* ``FakeStaging`` stands in for a session's staging and experiment check;
* ``EndedRunner`` stands in for the engine once a run ended: its run record and step results.
"""

import copy
import weakref
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from harness_session_support import METRIC, PROFILE, SPACE, TEACHER, ScriptedOperations

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import KhaiError
from khai.harness.cv.extract import StepReport, extract
from khai.harness.cv.recipes import SESSION_STAGE, StageInputs, Step, StepOutput
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.operations import RevisionOperations
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.sessions import build
from khai.harness.cv.sessions.build import Driver
from khai.harness.cv.sessions.records import SessionState
from khai.harness.cv.sessions.sessions import GearSessions
from khai.harness.cv.targets import targets

PLAN = "plan-1"
FIRST_GEAR = "data_gear"  # the gear the first stage of ``GEARS`` is named after
RUN_ID = "run_1"
OUTPUT = Path("/work/stage")
START = {"uri": "s3://ckpt/pas.pt", "sha256": "5" * 64, "schema": "model-checkpoint"}
DATASETS = {
    "proxy": {"uri": "s3://data/proxy"},
    "mining_pool": {"uri": "s3://data/mining_pool"},
    "benchmark": {"uri": "s3://data/benchmark", "sealed": True},
}
UNSEALED = {role: DATASETS[role] for role in ("proxy", "mining_pool")}
HELDOUT = {"benchmark": DATASETS["benchmark"]}
LATENCY_GUARD = {"task": "system", "metric": "latency_ms", "max": 20}
KPI = {
    "objectives": [{"task": PROFILE, "metric": METRIC, "target": 0.7, "direction": "maximize"}],
    "guards": [LATENCY_GUARD],
}
DEPLOYMENT = {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"}
POLICY = {"embedding_space": SPACE, "top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
DECISIONS = {"answerer": "agent", "no_gain_patience": 2}
BUDGET = {"gpu_hours": 2, "wall_clock_s": 3600}
CONFIG = {"train": {"seed": 7}}
# One plan revision's gears (``harness/cv/task.py`` ``GEARS_SCHEMA``), as ``Teachers.compile`` stores them.
GEARS = {
    "model": {"model_id": TEACHER, "checkpoint": START},
    "gear": FIRST_GEAR,
    "workflow": "deft_mining",
    "datasets": DATASETS,
    "kpi": KPI,
    "gears": {FIRST_GEAR: {
        "embedding_space": SPACE, "iterations": 2, "epochs": 3, "config": CONFIG,
        "methods": {"mining": {"name": "knn_embedding", "params": {
            key: value for key, value in POLICY.items() if key != "embedding_space"
        }}},
    }},
    "deployment": DEPLOYMENT,
    "decisions": DECISIONS,
    "budget": BUDGET,
}
# What ``GearSessions._runner`` reads of a run's job, to bind the teacher of the scripted site.
RUNNER_JOB = {"binding": TEACHER, "config": {}, "plan_id": PLAN, "revision": 1}
GraphStep = tuple[str, str, str]  # a run's step: its id, its component and its workflow part
_TEACHERS: "weakref.WeakKeyDictionary[Any, Any]" = weakref.WeakKeyDictionary()  # site -> bound teacher


def gears(**changes: Any) -> dict[str, Any]:
    """``GEARS`` (a copy) with the given top-level keys replaced; a key given as None is left out."""
    changed = {**copy.deepcopy(GEARS), **changes}
    return {key: value for key, value in changed.items() if value is not None}


def first_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The ``gears`` map of a revision whose first stage (``FIRST_GEAR``) has ``settings``."""
    return {FIRST_GEAR: dict(settings)}


def stage_inputs(stage_gears: Mapping[str, Any], **fields: Any) -> StageInputs:
    """The inputs of the first stage of revision 1 of ``PLAN`` for ``stage_gears`` (its gear with
    that gear's settings and the gears' workflow); ``fields`` set the others, or another stage's.
    """
    gear = stage_gears["gear"]
    stage = {"gear": gear, "workflow": stage_gears["workflow"], "settings": stage_gears["gears"][gear]}
    workflow = fields.get("workflow", stage["workflow"])
    stage["workflow_version"] = 2 if workflow == "deft_mining" else 1
    values = {"binding": None, "output_root": OUTPUT, "plan_id": PLAN, "revision": 1, **stage, **fields}
    return StageInputs(gears=stage_gears, **values)


def session_step() -> Step:
    """The single step of a stage that is a gear session, the same for every stage
    (``recipes.SESSION_STAGE``)."""
    [step] = SESSION_STAGE
    return step


def dataset_reference(role: str) -> dict[str, str]:
    """The snapshot reference the fake staging gives ``role``."""
    return {"uri": f"file:///objects/{role}", "sha256": role[0] * 64, "schema": "khai.dataset.v1"}


class FakeStaging:
    """Stands in for a session's staging (``GearSessions.staged``) and experiment check
    (``runner.staging.check_experiment``). Every role it is given becomes a snapshot reference;
    the experiment's workflow is resolved on the site and its settings come back with ``pinned`` on
    top (as the real check pins a mining policy's embedding space). ``staged_roles`` and ``checked``
    record what each was asked, ``staged_jobs`` and ``drivers`` what ``staged`` got beside the roles.
    """

    context = object()  # the staging context ``staged`` hands to ``check_experiment``

    def __init__(self, site: Any, pinned: Mapping[str, Any] | None = None) -> None:
        self.site, self.pinned = site, dict(pinned or {})
        self.staged_jobs: list[dict[str, Any]] = []
        self.staged_roles: list[dict[str, Any]] = []
        self.checked: list[tuple[Any, dict[str, Any], Any]] = []
        self.drivers: list[Driver] = []

    def staged(self, job: Mapping[str, Any], data: Mapping[str, Any], driver: Driver) -> tuple:
        self.staged_jobs.append(dict(job))
        self.staged_roles.append(dict(data))
        self.drivers.append(driver)
        datasets = {role: dataset_reference(role) for role in data}
        skipped = {
            role: entry["uri"]
            for role, entry in data.items()
            if isinstance(entry, Mapping) and entry.get("if_present")
        }
        for role in skipped:
            datasets.pop(role)
        return (
            self.context,
            datasets,
            {role: {"format": "fixture"} for role in datasets},
            skipped,
        )

    def check_experiment(self, context: Any, experiment: Mapping[str, Any], inputs: Any) -> tuple:
        self.checked.append((context, dict(experiment), inputs))
        host = self.site.context.host(experiment["binding"])
        workflow = resolve_workflow(experiment["workflow"], self.site.context.workflows)
        return host, workflow, {**experiment["settings"], **self.pinned}


def fake_staging(
    monkeypatch: pytest.MonkeyPatch, sessions: GearSessions, pinned: Mapping[str, Any] | None = None
) -> FakeStaging:
    """``sessions`` with its staging and the session module's experiment check faked."""
    staging = FakeStaging(sessions._site, pinned)
    monkeypatch.setattr(sessions, "staged", staging.staged)
    monkeypatch.setattr(build, "check_experiment", staging.check_experiment)
    return staging


class EndedRunner:
    """Stands in for the engine's ``Runner`` once a run ended: the run record (``runs.get``), its
    step results by step id (``result``), the site's artifact cache (``artifacts``) and the Jobs
    client (``operations``: a workflow's ``result`` decision submits one ``decide`` Job through it).
    """

    def __init__(
        self,
        run: Mapping[str, Any],
        results: Mapping[str, Any],
        artifacts: Any,
        operations: Any = None,
    ) -> None:
        self.runs = SimpleNamespace(get={run["id"]: run}.__getitem__)
        self._results = {run["id"]: results}
        self.artifacts = artifacts
        self.operations = operations

    def result(self, run_id: str) -> Mapping[str, Any]:
        return self._results[run_id]


def ended(sessions: GearSessions, run: Mapping[str, Any], results: Mapping[str, Any]) -> BoundRunner:
    """The site's model (really bound, as ``GearSessions._runner`` binds it; once per site, as
    binding a model is slow) with an ``EndedRunner`` of ``run`` and its step ``results``; its
    ``operations`` are the site's scripted Jobs of plan ``PLAN`` revision 1.
    """
    site = sessions._site
    if site not in _TEACHERS:
        _TEACHERS[site] = sessions._runner(RUNNER_JOB)[0].binding
    operations = RevisionOperations(ScriptedOperations(site.providers, site), PLAN, 1)
    runner = EndedRunner(run, results, site.providers.artifacts, operations)
    return BoundRunner(runner, _TEACHERS[site])


def ended_run(status: str, reason: str | None, steps: Iterable[GraphStep] = ()) -> dict[str, Any]:
    """An engine run record that ended as ``status`` for ``reason``, every step of it completed."""
    graph = [{"id": step_id, "component": component, "part": part} for step_id, component, part in steps]
    states = {step["id"]: {"status": "completed", "duration_seconds": 1.0} for step in graph}
    return {"id": RUN_ID, "status": status, "reason": reason, "graph": {"steps": graph}, "steps": states}


def session_record(job: Mapping[str, Any], spec: Mapping[str, Any], **fields: Any) -> dict[str, Any]:
    """A session record as ``GearSessions._run`` hands it to ``finished``: running, its run known."""
    return {"job": dict(job), "spec": dict(spec), "state": SessionState.RUNNING, "run_id": RUN_ID, **fields}


def stage_outcome(step: Step, result: Mapping[str, Any]) -> dict[str, Any]:
    """What the loop keeps of a stage whose single ``step`` succeeded with ``result``
    (``extract.extract``, with ``GEARS``' targets and the CV defaults' limits)."""
    report = StepReport(step, "succeeded", StepOutput(OUTPUT, result))
    return extract([report], targets(GEARS), load_cv_defaults()["limits"])


def refusal(call: Callable[..., Any], *arguments: Any) -> KhaiError:
    """The ``KhaiError`` ``call(*arguments)`` is refused with."""
    with pytest.raises(KhaiError) as refused:
        call(*arguments)
    return refused.value
