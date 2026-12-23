# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An attempt's first stage as a gear session: the request its step builds (``recipes.GearSession``),
the run spec the session makes of it (``sessions.sessions.GearSessions.spec``), its result once the run
ended (``finished``, ``gear_result.py``; for the DEFT workflows the data gear rules' ``RESULT``
function) and what the loop keeps of it (``extract.extract``). No Job, container or engine runs: the
stage inputs, the staging and the ended run are scripted (``gear_session_cases``).

These tests were written against the per-gear session class this one replaced
(``harness/cv/data_gear.py``) and pin what it did; a test changed since says why in its docstring.
"""

import copy
from typing import Any

import pytest
from gear_session_cases import (
    BUDGET,
    CONFIG,
    DATASETS,
    DECISIONS,
    DEPLOYMENT,
    GEARS,
    HELDOUT,
    KPI,
    LATENCY_GUARD,
    OUTPUT,
    PLAN,
    START,
    UNSEALED,
    FakeStaging,
    dataset_reference,
    ended,
    ended_run,
    fake_staging,
    first_settings,
    gears,
    refusal,
    session_record,
    session_step,
    stage_inputs,
    stage_outcome,
)
from harness_session_support import (
    ANSWERS,
    METRIC,
    PROFILE,
    PROTOCOL,
    SPACE,
    START_METRICS,
    TEACHER,
    TRAINED_METRICS,
    ScriptedSite,
)

from khai.core.cv.schema.gears import GearRequest, GearResult
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ArtifactSchema
from khai.harness.cv import gear_result
from khai.harness.cv.recipes import GEAR_REQUEST_SCHEMA, GEAR_RESULT_SCHEMA, GearSession, StepOutput
from khai.harness.cv.registries.workflows import resolve_workflow
from khai.harness.cv.runner.staging import CheckInputs, objective
from khai.harness.cv.runner.workflows import WorkflowSources
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.sessions.build import Driver
from khai.harness.cv.sessions.records import SESSIONS_DIR, SessionState
from khai.harness.cv.sessions.sessions import REQUEST_SCHEMA, GearSessions

GEAR = "data_gear"  # the name of the attempt's first stage: the gear of its workflow's steps
STEP = "session"  # the name and operation of the stage's single step
JOB_ID = f"plan-1.1.{GEAR}.{STEP}"
OUTPUT_KEY = f"{PLAN}/revision-1/{GEAR}"
SETTINGS = {"embedding_space": SPACE, "iterations": 2, "epochs": 3}
# The request of a mining plan with a deployment (``GEARS``): it is also the session's job.
DEFT_REQUEST = {
    "schema_version": 1,
    "plan_id": PLAN,
    "revision": 1,
    "gear": GEAR,
    "workflow": "deft_mining",
    "workflow_version": 2,
    "settings": SETTINGS,
    "methods": GEARS["gears"][GEAR]["methods"],
    "binding": TEACHER,
    "checkpoint": START,
    "config": CONFIG,
    "datasets": UNSEALED,
    "inputs": {},
    "heldout": HELDOUT,
    "kpi": KPI,
    "budget": BUDGET,
    "decisions": DECISIONS,
    "output": OUTPUT_KEY,
    "deployment": DEPLOYMENT,
}
def request(workflow: Any, **fields: Any) -> dict[str, Any]:
    """``DEFT_REQUEST`` for ``workflow`` (``deft_mining`` is version 2, every other 1) with
    ``fields`` over it."""
    return {
        **DEFT_REQUEST,
        "workflow_version": 2 if workflow == "deft_mining" else 1,
        "workflow": workflow,
        **fields,
    }
# A plan of a workflow without a selection policy, for a request without a deployment.
TRAIN_GEARS = gears(
    workflow="train", gears=first_settings({"epochs": 3, "config": {}}), deployment=None
)
TRAIN_REQUEST = {
    **{key: value for key, value in DEFT_REQUEST.items() if key not in {"deployment", "methods"}},
    "workflow": "train",
    "workflow_version": 1,
    "settings": {"epochs": 3},
    "config": {},
}
ONE_STEP = {"step": "export"}
OWN_WORKFLOW = {
    "id": "proxy_score",
    "version": 1,
    "title": "Score on the proxy set",
    "description": "Evaluate the checkpoint once.",
    "baseline": [{"step": "evaluate", "id": "baseline", "role": "proxy"}],
    "round": [],
    "rounds": 0,
}
# A config whose steps are two gears' (the data gear's pool check, the model gear's quantize).
TWO_GEARS = {**OWN_WORKFLOW, "baseline": [{"step": "check_pool"}], "final": [{"step": "quantize"}]}
STAGED = {role: dataset_reference(role) for role in DATASETS}
# The run spec of ``DEFT_REQUEST`` once staged and checked (the fakes of ``gear_session_cases``).
DEFT_SPEC = {
    "plan_id": PLAN,
    "revision": 1,
    "decisions": DECISIONS,
    "workflow": "deft_mining",
    "workflow_version": 2,
    "settings": {**SETTINGS, "deployment": DEPLOYMENT},
    "config": CONFIG,
    "binding": TEACHER,
    "checkpoint": START,
    "datasets": STAGED,
    "inputs": {},
    "kpi": KPI,
    "gear": GEAR,
    "budget": BUDGET,
    # the DEFT endpoint a data gear spec pins ({model, base_url}: the astra method's described
    # defaults when the site configures no endpoint; ``GearSessions._pin_decision_endpoint``)
    "decision_endpoint": {
        "model": "azure/openai/gpt-6-astra",
        "base_url": "https://inference-api.nvidia.com/v1",
    },
}
# What ``spec`` only hands on to staging (a reference checkpoint never reads the bound runner).
DRIVER = Driver(object(), object(), object())
CHECKER = "decide.branch.kpi-config"  # the KPI & Config checker's component: its result is the verdict
VERDICT = {"branch": "stop", "cause": "kpi_target_reached", "reasons": ["the KPI is met"]}


def _query(sample_id: str, identity: str, nearest: str | None = None) -> dict[str, Any]:
    """A retrieval query of an evaluation's predictions: a miss at 1 when ``nearest`` is another."""
    hit = nearest is None
    return {
        "sample_id": sample_id,
        "identity": identity,
        "evaluable": True,
        "recall_at_1": hit,
        "nearest_identity": identity if hit else nearest,
    }


# (metrics, per-query predictions) of the starting checkpoint and of the round's trained one.
BEFORE = (START_METRICS, [_query("q1", "a", "b"), _query("q2", "a", "b"), _query("q3", "c")])
AFTER = (TRAINED_METRICS, [_query("q1", "a"), _query("q2", "a", "b"), _query("q3", "c")])
MEASURED = {"latency_ms": 12.5, "memory_mb": 512.0}
FAILURE = {"kind": "retrieval.miss_at_1", "slice": None, "affected_count": 2, "support": 3}
SELECTED = {
    "method": "knn_embedding",
    "policy": {"min_similarity": 0.5, "max_samples": 200},
    "query_sample_ids": ["q1", "q2"],
}
ROUND_STEPS = [
    ("baseline", "evaluate.siglip2-pas", "baseline"),
    ("baseline_check", CHECKER, "baseline"),
    ("i1_gap", "analyze.gap", "round"),
    ("i1_select", "select.neighbors", "round"),
    ("i1_train", "train.siglip2-pas", "round"),
    ("i1_evaluate", "evaluate.siglip2-pas", "round"),
    ("i1_best", "select.checkpoint.best", "round"),
    ("i1_deployed", "check.deployment", "round"),
    ("i1_check", CHECKER, "round"),
]
ANSWERED = [
    {"step": "baseline_check", "point": "next_branch", "answered_by": "gear-agent"},
    {"step": "i1_route", "point": "routing", "answered_by": "gear-agent"},
]
# The session's history of the round of ``_round`` (``runner.report.iteration_records``).
# The baseline every round of the stage is measured against: the KPI metric's value in the
# baseline evaluation, which step evaluated it and where that step's result is stored (None in the
# scripted run: it keeps no result reference on the step records).
BASELINE = {
    "value": START_METRICS[METRIC],
    "metric": METRIC,
    "evaluation": {"step": "baseline", "result": None},
}
ROUND_RECORD = {
    "iteration": 1,
    "root_causes": {
        "iteration": 1,
        "dataset": {"role": "proxy", "digest": dataset_reference("proxy")["sha256"]},
        "failures": [
            {"kind": "retrieval.miss_at_1", "failing": 2, "of": 3},
            {
                "kind": "retrieval.miss_at_1",
                "failing": 2,
                "of": 2,
                "group": "identity=a",
                "id": None,
                "examples": [],
                "group_map": {"before": None, "after": None, "of": 0},
            },
        ],
        "failed_queries": None,
        "analyzed_queries": None,
        "failed_map": {"before": None, "after": None},
        "grouped_queries": 2,
        "top_confusions": [{"identity": "a", "confused_with": "b", "count": 2}],
    },
    "action": {
        "method": "knn_embedding",
        "min_similarity": 0.5,
        "max_samples": 200,
        "top_k": None,
        "seeds": 2,
        "selected": 2,
        "similarity": {"min": 0.62, "max": 0.81},
        "training_rows": None,
        "epochs": 3,
    },
    "cost": {"gpu_seconds": None, "execution_seconds": None},
    "effect": {
        "metric_before": START_METRICS,
        "metric_after": TRAINED_METRICS,
        "miss_at_1_before": {"missed": 2, "of": 3},
        "miss_at_1_after": {"missed": 1, "of": 3},
        "seeds_fixed": {"fixed": 1, "of": 2},
        "kept": True,
        "map_change": None,
        "check": {"cause": "kpi_target_reached", "reasons": ["the KPI is met"]},
    },
    "decisions": [ANSWERED[1]],
}


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> ScriptedSite:
    """One scripted site for the module (building its model registry is the slow part): the tests
    share its content-addressed artifact cache."""
    return ScriptedSite(tmp_path_factory.mktemp("data-gear") / "gears")


@pytest.fixture
def sessions(site) -> GearSessions:
    return GearSessions(site, GEAR)


@pytest.fixture
def step() -> GearSession:
    """The first stage's single step."""
    return session_step()


def _spec(sessions, job) -> dict[str, Any]:
    return sessions.spec(job, DRIVER)


def _evaluation(cache, checkpoint, scored) -> dict[str, Any]:
    """A proxy evaluation's result for ``checkpoint``: ``scored`` is its (metrics, predictions)."""
    metrics, queries = scored
    return {
        "schema_version": 1,
        "metrics": dict(metrics),
        "protocol": PROTOCOL,
        "predictions": cache.put_json(queries),
        "assets": [],
        "provenance": {
            "checkpoint": checkpoint,
            "dataset": dataset_reference("proxy"),
            "dataset_role": "proxy",
            "binding_digest": "d" * 64,
        },
    }


def _trained(site) -> dict[str, str]:
    """The checkpoint the round's train step made, in the site's artifact cache."""
    return site.providers.artifacts.put_json({"round": 1}, ArtifactSchema.CHECKPOINT)


def _round(site, kept=True) -> dict[str, Any]:
    """One DEFT round's step results: the baseline misses the KPI, the round mines two samples,
    trains and reaches it; ``kept``: whether its candidate was accepted. The trained checkpoint was
    measured where it deploys (``i1_deployed``)."""
    cache, trained = site.providers.artifacts, _trained(site)
    before, after = _evaluation(cache, site.start, BEFORE), _evaluation(cache, trained, AFTER)
    selection = cache.put_json({"matches": [{"similarity": 0.62}, {"similarity": 0.81}]})
    best = (
        {"checkpoint": trained, "evaluation": after}
        if kept
        else {"checkpoint": site.start, "evaluation": before}
    )
    return {
        "baseline": before,
        "baseline_check": {"branch": "data_gear", "cause": "", "reasons": ["the KPI is not met"]},
        "i1_gap": {
            "failures": [FAILURE, {**FAILURE, "slice": "identity=a", "support": 2}],
            "context": {"dataset_role": "proxy", "dataset": dataset_reference("proxy")},
            "gap_report": {
                "kind": "khai.gap-report",
                "iteration": 1,
                "dataset": {"role": "proxy", "digest": dataset_reference("proxy")["sha256"]},
            },
        },
        "i1_select": {"count": 2, "provenance": {**SELECTED, "selection": selection}},
        "i1_train": {"schema_version": 1, "checkpoint": trained, "provenance": {"epochs": 3}},
        "i1_evaluate": after,
        "i1_best": {"schema_version": 1, "accepted": kept, **best},
        "i1_deployed": {"holds": True, "measured": MEASURED, "checkpoint": trained},
        "i1_check": VERDICT,
    }


def _record(sessions, workflow="deft_mining", **fields) -> dict[str, Any]:
    """The running session's record for ``workflow`` from the site's starting checkpoint."""
    resolved = resolve_workflow(workflow, sessions._site.context.workflows)
    spec = {**DEFT_SPEC, "checkpoint": sessions._site.start, "workflow": resolved.id}
    return session_record(request(workflow), spec, **fields)


def _reached(sessions, record=None) -> dict[str, Any]:
    """The record ``finished`` returns for the round of ``_round`` that reached the KPI."""
    run = ended_run("stopped", "kpi_target_reached", ROUND_STEPS)
    bound = ended(sessions, run, _round(sessions._site))
    return sessions.finished(record or _record(sessions), bound, run)


# --- the step and its request (``recipes.GearSession``)


def test_the_stage_is_the_one_session_step_with_the_session_contracts(step):
    """Changed: the stage's single step is named ``session`` whatever the stage (it was named
    after its gear). Its name and operation, the request and result schemas it is checked against
    (the one request and result of every gear), and that its metrics are the stage's target
    values."""
    assert isinstance(step, GearSession)
    assert (step.name, step.operation, step.reports_targets) == (STEP, STEP, True)
    assert step.job_schema is GEAR_REQUEST_SCHEMA == json_schema(GearRequest)
    assert step.result_schema is GEAR_RESULT_SCHEMA == json_schema(GearResult)
    assert REQUEST_SCHEMA == GEAR_REQUEST_SCHEMA


def test_a_mining_plan_with_a_deployment_builds_the_full_request(step):
    """Changed: the request is one flat document. The workflow's settings travel whole (the
    selection policy among them: no mining method or params are named), the binding's
    configuration overrides are ``config``, the sealed benchmark is held out, the starting
    checkpoint is the model's reference and the deployment is the plan's."""
    request = step.job(stage_inputs(gears()), {})

    assert request == DEFT_REQUEST
    assert GearRequest.check(request) is request


def test_building_the_request_leaves_the_revisions_gears_unchanged(step):
    stage_gears = gears()
    before = copy.deepcopy(stage_gears)

    request = step.job(stage_inputs(stage_gears), {})
    request["settings"]["iterations"] = 9

    assert stage_gears == before


def test_a_plan_without_a_policy_or_a_deployment_names_no_deployment(step):
    """No deployment in the gears: none in the request; the settings pass through unchanged."""
    assert step.job(stage_inputs(TRAIN_GEARS), {}) == TRAIN_REQUEST


@pytest.mark.parametrize("workflow", [ONE_STEP, OWN_WORKFLOW], ids=["single-step", "custom"])
def test_the_requests_own_workflow_replaces_the_gears_workflow_id(step, workflow):
    """The stage inputs' workflow (one step, or a config of the request's own) is the request's;
    the rest of the request is the same."""
    request = step.job(stage_inputs(TRAIN_GEARS, workflow=workflow), {})

    assert request == {**TRAIN_REQUEST, "workflow": workflow}


@pytest.mark.parametrize(
    "workflow",
    ["train", "hpo", "no_such_workflow", ONE_STEP, TWO_GEARS],
    ids=["train", "hpo", "unknown", "single-step", "two-gears"],
)
def test_the_request_names_the_gear_of_its_stage_whatever_the_workflow(step, workflow):
    """Changed: the request's gear is the stage's name, which the plan gives the stage
    (``gears.first_gear``: the one gear the workflow's steps belong to, else the workflow's id;
    for a later stage the ``next-stage`` decision's gear). The step derives nothing from the
    workflow it is given."""
    request = step.job(stage_inputs(TRAIN_GEARS, workflow=workflow), {})

    assert request["gear"] == TRAIN_GEARS["gear"]
    assert request["output"] == OUTPUT_KEY  # the session's output key is the stage's, whatever runs


def test_a_checkpoint_source_travels_whole_as_the_requests_checkpoint(step):
    """A starting checkpoint without a ``uri`` (a catalog source) is the request's ``checkpoint``
    as it is; the session's model preparation turns it into a reference."""
    source = {"source": "ngc://nvidia/tao/siglip2:1.0", "file": "model.pth"}
    stage_gears = gears(model={"model_id": TEACHER, "checkpoint": source})

    request = step.job(stage_inputs(stage_gears), {})

    assert request["checkpoint"] == source


def test_a_role_is_held_out_when_it_is_sealed_or_named_benchmark(step):
    """A sealed role of any name and an unsealed ``benchmark`` are both held out of the request's
    datasets."""
    sealed, unsealed = {"uri": "s3://data/holdout", "sealed": True}, {"uri": "s3://data/benchmark"}
    datasets = {**UNSEALED, "training": sealed, "benchmark": unsealed}

    request = step.job(stage_inputs(gears(datasets=datasets)), {})

    assert request["datasets"] == UNSEALED
    assert request["heldout"] == {"training": sealed, "benchmark": unsealed}


def test_a_plan_whose_roles_are_all_held_out_builds_an_empty_datasets_job(step):
    """All roles sealed means ``datasets`` is empty and every role is under ``heldout`` — a valid
    request since a model-free workflow may read no data; a workflow that needs a role is refused
    at staging (``check_experiment``: ``workflow.dataset_roles``)."""
    request = step.job(stage_inputs(gears(datasets=HELDOUT)), {})

    assert request["datasets"] == {}
    assert request["heldout"] == HELDOUT


# --- submitting (``GearSessions.submit``)


def test_the_backend_is_named_after_its_gear_and_keeps_its_records_in_the_gears_folder(sessions):
    """Its session records live under ``sessions/data_gear``, as the class it replaced kept them."""
    assert sessions.gear == GEAR
    assert sessions._sessions == sessions._site.root / SESSIONS_DIR / GEAR
    assert sessions.request_issue(DEFT_REQUEST) is None


def test_a_submitted_job_that_is_not_a_request_is_refused_and_not_recorded(sessions):
    """``invalid_arguments``, before a session record or a driver exists: a job the request's
    schema refuses (here the wrapped form the per-gear class took) and one that breaks a rule the
    schema cannot say (a sealed role among the datasets)."""
    wrapped = {"request": DEFT_REQUEST, "plan_id": PLAN, "revision": 1}
    sealed = {**DEFT_REQUEST, "datasets": DATASETS}

    for job in (wrapped, sealed, {**DEFT_REQUEST, "teacher": {"model_id": TEACHER}}):
        refused = refusal(sessions.submit, JOB_ID, job)
        assert refused.code == "invalid_arguments"
        assert refused.message.startswith("Invalid data_gear session request: ")
    assert "sealed benchmark" in refusal(sessions.submit, JOB_ID, sealed).message
    assert sessions.status(JOB_ID) is None


def test_the_recorded_job_is_the_request_with_what_it_may_leave_out(tmp_path, monkeypatch):
    """Changed: no conversion. The session records the request as its job, ``config`` and
    ``heldout`` filled when the request leaves them out."""
    sessions = GearSessions(ScriptedSite(tmp_path / "gears"), GEAR)
    monkeypatch.setattr(sessions, "_drive", lambda job_id: None)  # record only: no driver
    bare = {key: value for key, value in DEFT_REQUEST.items() if key not in ("config", "heldout")}

    sessions.submit(JOB_ID, bare)
    sessions.submit(f"plan-1.2.{GEAR}.{STEP}", DEFT_REQUEST)

    budget = {
        "execution_budget_seconds": BUDGET["gpu_hours"] * 3600,
        "execution_budget_group": "r1",
    }
    assert sessions._load(JOB_ID) == {
        "job": {**DEFT_REQUEST, "config": {}, "heldout": {}, **budget},
        "state": SessionState.SUBMITTED,
    }
    assert sessions._load(f"plan-1.2.{GEAR}.{STEP}")["job"] == {**DEFT_REQUEST, **budget}


# --- the run spec (``GearSessions.spec``, ``sources``)


def test_the_mining_run_spec_field_by_field(sessions, monkeypatch):
    """Every field of the run spec; the job's deployment is the ``deployment`` setting of a
    workflow that declares it; no ``workflow_ref`` for a predefined id."""
    fake_staging(monkeypatch, sessions)

    spec = _spec(sessions, DEFT_REQUEST)
    methods = spec.pop("methods")
    assert methods["mining"] == {
        "name": "knn_embedding",
        "params": {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5, "chunk_size": 512},
    }
    assert spec == DEFT_SPEC


def test_the_session_stages_the_roles_its_workflow_reads_or_accepts(sessions, monkeypatch):
    """``deft_mining`` reads the proxy and the pool and its mine step holds the benchmark out;
    ``train`` reads training and proxy and accepts a benchmark, so the pool is not staged; one
    export step reads no dataset, but the sealed benchmark is still staged to be checked against
    the others. The held-out roles are staged with the others."""
    staging = fake_staging(monkeypatch, sessions)

    for workflow in ("deft_mining", "train", ONE_STEP):
        _spec(sessions, request(workflow, settings={}))

    assert [sorted(roles) for roles in staging.staged_roles] == [
        ["benchmark", "mining_pool", "proxy"],
        ["benchmark", "proxy"],
        ["benchmark"],
    ]
    assert staging.staged_roles[0] == DATASETS
    assert staging.staged_jobs[0] == DEFT_REQUEST | {"settings": {}}
    assert staging.drivers == [DRIVER] * 3


def test_the_experiment_check_gets_the_staged_data_and_the_jobs_experiment(sessions, monkeypatch):
    """The objective is built from the binding's task profile and the job's KPI; the experiment is
    the binding's id with the job's checkpoint, workflow and settings. Changed: the deployment is
    already among the settings the check sees (it was added after the check)."""
    staging = fake_staging(monkeypatch, sessions)
    context = sessions._site.context

    _spec(sessions, DEFT_REQUEST)

    goal = objective(context, {"task": [PROFILE], "kpi": KPI}, [context.host(TEACHER)])
    experiment = {
        "binding": TEACHER,
        "checkpoint": START,
        "workflow": "deft_mining",
        "settings": {**SETTINGS, "deployment": DEPLOYMENT},
        "given": [],
    }
    snapshots = {role: {"format": "fixture"} for role in STAGED}
    assert staging.checked == [(FakeStaging.context, experiment, CheckInputs(goal, STAGED, snapshots))]


def test_the_run_spec_takes_the_settings_the_experiment_check_returns(sessions, monkeypatch):
    """The spec preserves settings returned by the staging provider."""
    fake_staging(monkeypatch, sessions, {"embedding_space": SPACE})

    spec = _spec(sessions, {**DEFT_REQUEST, "settings": {}})

    assert spec["settings"] == {"embedding_space": SPACE, "deployment": DEPLOYMENT}


def test_the_deployment_is_a_setting_only_when_the_job_has_one_and_the_workflow_declares_it(
    sessions, monkeypatch
):
    """``train`` declares no setting of the deployment type; a job without a deployment adds none
    to ``deft_mining``."""
    fake_staging(monkeypatch, sessions)
    bare = {key: value for key, value in DEFT_REQUEST.items() if key != "deployment"}

    train = _spec(
        sessions,
        {**DEFT_REQUEST, "workflow_version": 1, "workflow": "train", "settings": {"epochs": 3}},
    )

    assert train["settings"] == {"epochs": 3}
    assert _spec(sessions, bare)["settings"] == SETTINGS
    assert _spec(sessions, {**DEFT_REQUEST, "deployment": None})["settings"] == SETTINGS


def test_the_deployment_fills_every_setting_of_its_type_whatever_its_name(sessions, monkeypatch):
    """New: the session finds the settings to fill by their declared type, not by the name
    ``deployment``; the job's deployment wins over a value the settings already give."""
    fake_staging(monkeypatch, sessions)
    typed = {"$type": "deployment"}
    declared = {"runs_on": typed, "also_on": typed, "epochs": {"type": "integer"}}
    workflow = {**OWN_WORKFLOW, "settings": declared}
    settings = {"epochs": 3, "also_on": {"device": "other"}}

    spec = _spec(sessions, request(workflow, settings=settings))

    assert spec["settings"] == {"epochs": 3, "runs_on": DEPLOYMENT, "also_on": DEPLOYMENT}


@pytest.mark.parametrize(
    ("workflow", "resolved"),
    [("deft_mining", "deft_mining"), ("evaluation", "evaluate"), (ONE_STEP, "step_export")],
    ids=["id", "alias", "single-step"],
)
@pytest.mark.parametrize("gear", ["data_gear", "hpo_gear", "any_gear"])
def test_the_run_is_stamped_with_the_requests_gear(sessions, monkeypatch, workflow, resolved, gear):
    """Changed: the spec names the resolved workflow id (an alias resolved, one step expanded) and
    the gear the request names, whatever it is; the session derives none."""
    fake_staging(monkeypatch, sessions)

    spec = _spec(sessions, request(workflow, settings={}, gear=gear))

    assert (spec["workflow"], spec["gear"]) == (resolved, gear)


@pytest.mark.parametrize("workflow", [ONE_STEP, OWN_WORKFLOW], ids=["single-step", "custom"])
def test_a_workflow_of_the_requests_own_is_pinned_and_travels_with_the_session(
    sessions, monkeypatch, workflow
):
    """The spec pins the config by id, version, checksum and source; the session hands the run
    that config by its checksum."""
    fake_staging(monkeypatch, sessions)
    job = request(workflow, settings={})
    resolved = resolve_workflow(workflow, sessions._site.context.workflows)

    spec = _spec(sessions, job)

    assert spec["workflow_ref"] == resolved.ref()
    assert (spec["workflow_ref"]["source"], spec["workflow_version"]) == ("custom", 1)
    assert sessions.sources(job) == WorkflowSources(configs={resolved.sha256: resolved.config})


def test_a_predefined_workflow_is_not_pinned_and_needs_no_source(sessions, monkeypatch):
    """No ``workflow_ref`` in the spec, the runner's own workflows as source."""
    fake_staging(monkeypatch, sessions)

    assert "workflow_ref" not in _spec(sessions, DEFT_REQUEST)
    assert sessions.sources(DEFT_REQUEST) == WorkflowSources()


def test_generic_staging_leaves_embedding_identity_resolution_to_the_gear(tmp_path):
    """With the real ``GearSessions.staged`` and ``staging.check_experiment`` (only the Jobs are
    scripted): the session's checks add the embedding space the staged data carries to a
    selection policy that names none; ``evaluate`` has no such setting. Staging sends no
    ``check_embeddings`` Job: that check is the mining step's own, asked for by its layout."""
    site = ScriptedSite(tmp_path / "gears")
    sessions = GearSessions(site, GEAR)
    job = {**DEFT_REQUEST, "checkpoint": site.start, "config": {}, "settings": {}}
    bound, providers = sessions._runner(job)
    driver = Driver(bound, providers, sessions._records.cancel_control(JOB_ID))

    mined = sessions.spec(job, driver)
    scored = sessions.spec({**job, "workflow": "evaluate", "workflow_version": 1, "settings": {}}, driver)

    assert mined["settings"] == {"deployment": DEPLOYMENT}
    assert (mined["checkpoint"], sorted(mined["datasets"])) == (site.start, sorted(DATASETS))
    assert (scored["settings"], sorted(scored["datasets"])) == ({}, ["benchmark", "proxy"])
    staging = ["probe", "snapshot"]
    assert site.ran == [*staging * 3, "check_disjoint", *staging * 2, "check_disjoint"]


def test_settings_the_workflow_does_not_declare_are_refused_by_its_own_schema(tmp_path):
    """The request's settings are checked by the workflow's ``settings`` schema: a name it does
    not declare is ``invalid_settings``."""
    site = ScriptedSite(tmp_path / "gears")
    sessions = GearSessions(site, GEAR)
    job = {
        **DEFT_REQUEST,
        "checkpoint": site.start,
        "config": {},
        "workflow": "evaluate",
        "workflow_version": 1,
    }
    bound, providers = sessions._runner(job)

    refused = refusal(sessions.spec, job, Driver(bound, providers, sessions._records.cancel_control(JOB_ID)))

    assert refused.code == "invalid_settings"
    assert refused.message == (
        "Workflow evaluate does not accept settings ['embedding_space', 'epochs', 'iterations']"
    )


# --- the session result (``GearSessions.finished``, ``gear_result.py``, the data gear rules' ``RESULT``)


def test_a_run_that_reached_the_kpi_gives_its_best_checkpoint_and_metrics(sessions):
    """The session succeeds; ``metrics`` are the best evaluation's task metrics and its deployment
    measurements in one dict; ``checkpoint`` is the file URI of the best checkpoint's object in the
    cache; ``report`` is ``<stop reason>: <stop cause>``. Changed: the result is the header of
    every gear (``gear``, ``workflow``, the checker's last ``verdict``) with the history in
    ``details``."""
    record = _reached(sessions)

    result = record["result"]
    assert (record["state"], result["status"]) == (SessionState.SUCCEEDED, "succeeded")
    assert result["metrics"] == {**TRAINED_METRICS, **MEASURED}
    assert result["checkpoint"] == _trained(sessions._site)["uri"]
    assert result["report"] == "target_met: kpi_target_reached"
    assert (result["gear"], result["workflow"], result["verdict"]) == (GEAR, "deft_mining", VERDICT)
    assert sorted(result) == [
        "artifacts",
        "checkpoint",
        "details",
        "gear",
        "metrics",
        "report",
        "schema_version",
        "status",
        "verdict",
        "workflow",
    ]
    assert list(result["details"]) == ["baseline", "rounds"]
    assert schema_issues(GEAR_RESULT_SCHEMA, result) == []


def test_the_result_holds_the_rounds_with_the_decisions_answered_in_them(sessions):
    """``details.rounds`` is the run's history (``runner.report.iteration_records``) with the
    record's answered decisions: those of no round first, as iteration 0."""
    record = _reached(sessions, _record(sessions, decisions=ANSWERED))

    assert record["result"]["details"] == {
        "baseline": BASELINE,
        "rounds": [
            {"iteration": 0, "baseline": BASELINE, "decisions": [ANSWERED[0]]},
            {**ROUND_RECORD, "baseline": BASELINE},
        ],
    }


def test_a_session_without_an_answered_decision_has_rounds_without_decisions(sessions):
    """A record without ``decisions`` (a policy-answered session) gives none."""
    details = _reached(sessions)["result"]["details"]
    assert details["rounds"] == [{**ROUND_RECORD, "baseline": BASELINE, "decisions": []}]
    assert details["baseline"] == BASELINE


def test_the_finished_record_keeps_what_the_session_recorded(sessions):
    """The record's own fields stay, with the state and the result on top; the round's gap
    report is the artifact its result carries."""
    started = _record(sessions, gpu_seconds=12.0, preflight={"worker_id": "scripted"})

    record = _reached(sessions, started)

    assert {key: record[key] for key in started if key != "state"} == {
        key: started[key] for key in started if key != "state"
    }
    assert list(record["result"]["artifacts"]) == ["gap_report"]
    assert GearResult.check(record["result"]) is record["result"]


def test_a_round_whose_candidate_was_not_kept_gives_the_starting_checkpoint(sessions):
    """The run ended without a better checkpoint, so the result is the baseline's
    metrics (no deployment measurement belongs to it) and the starting checkpoint; the history says
    the candidate was not kept."""
    site = sessions._site
    run = ended_run("stopped", "no_improvement", ROUND_STEPS)

    record = sessions.finished(_record(sessions), ended(sessions, run, _round(site, kept=False)), run)

    result = record["result"]
    assert record["state"] == SessionState.SUCCEEDED
    assert (result["metrics"], result["checkpoint"]) == (START_METRICS, site.start["uri"])
    assert result["report"] == "no_gain: no_improvement"
    assert [entry["effect"]["kept"] for entry in result["details"]["rounds"]] == [False]


def test_a_run_that_evaluated_and_kept_nothing_gives_the_specs_checkpoint_and_its_final_slots(sessions):
    """One export step alone. No metric, the spec's starting checkpoint, and what the ``final``
    step gave under its slot name: the references in its result, without the ones of its
    ``provenance``. Changed: a workflow that is not a DEFT one gets the run result mapped as it is,
    so its ``details`` are empty (the result had an empty ``rounds``), and a run no checker judged
    has no ``verdict``."""
    site, cache = sessions._site, sessions._site.providers.artifacts
    graph = cache.put_json({"onnx": 1}, ArtifactSchema.ONNX_MODEL)
    metadata = cache.put_json({"graphs": [graph["sha256"]]}, ArtifactSchema.EXPORT_METADATA)
    exported = {"metadata": metadata, "files": [graph, graph], "provenance": {"checkpoint": site.start}}
    run = ended_run("succeeded", "graph_completed", [("export", "export.siglip2-pas", "final")])

    record = sessions.finished(_record(sessions, ONE_STEP), ended(sessions, run, {"export": exported}), run)

    assert record["result"] == {
        "schema_version": 1,
        "status": "succeeded",
        "gear": GEAR,
        "workflow": "step_export",
        "metrics": {},
        "checkpoint": site.start["uri"],
        "report": "max_rounds: graph_completed",
        "artifacts": {"exported": [metadata, graph]},
        "details": {},
    }


def test_a_final_step_that_did_not_run_or_gave_no_reference_gives_no_slot(sessions):
    """No result for the step, or a result without an artifact reference."""
    run = ended_run("succeeded", "graph_completed", [("export", "export.siglip2-pas", "final")])
    record = _record(sessions, ONE_STEP)

    skipped = sessions.finished(record, ended(sessions, run, {}), run)
    empty = sessions.finished(record, ended(sessions, run, {"export": {"files": []}}), run)

    assert skipped["result"]["artifacts"] == empty["result"]["artifacts"] == {}


def test_a_search_gives_the_kept_trials_hyperparameters_as_one_document(sessions):
    """The run result's ``hyperparameters`` (the train step whose checkpoint is the best) are
    stored as one JSON artifact under the ``hyperparameters`` slot. Changed: the search is no DEFT
    workflow, so its result has no history in ``details``."""
    site, cache = sessions._site, sessions._site.providers.artifacts
    tuned, values = _trained(site), {"train.optim.weight_decay": 0.01}
    steps = [ROUND_STEPS[0], *ROUND_STEPS[4:7]]
    results = {
        "baseline": _evaluation(cache, site.start, BEFORE),
        "i1_train": {"checkpoint": tuned, "provenance": {"hyperparameters": values}},
        "i1_evaluate": _evaluation(cache, tuned, AFTER),
    }
    run = ended_run("stopped", "kpi_target_reached", steps)

    record = sessions.finished(_record(sessions, "hpo"), ended(sessions, run, results), run)

    (kept,) = record["result"]["artifacts"]["hyperparameters"]
    assert cache.read_json(kept) == values
    assert record["result"]["checkpoint"] == tuned["uri"]
    assert (record["result"]["workflow"], record["result"]["details"]) == ("hpo", {})


@pytest.mark.parametrize(
    ("status", "reason", "error"),
    [
        ("failed", "step i1_train failed: out of memory", "step i1_train failed: out of memory"),
        ("failed", None, "failed"),
        ("needs_recovery", "", "failed"),
    ],
)
def test_a_run_that_did_not_succeed_fails_the_session_with_its_stop_cause(sessions, status, reason, error):
    """A failed run (or one that needs recovery) fails the session with the run's reason,
    ``failed`` without one; there is no result."""
    run = ended_run(status, reason, ROUND_STEPS[:1])
    results = {"baseline": _evaluation(sessions._site.providers.artifacts, sessions._site.start, BEFORE)}

    record = sessions.finished(_record(sessions), ended(sessions, run, results), run)

    assert (record["state"], record["error"]) == (SessionState.FAILED, error)
    assert "result" not in record


def test_a_result_decision_whose_parts_are_no_result_is_refused(sessions, monkeypatch):
    """Whatever the workflow's ``result`` decision gives, the result is checked against the
    header of every gear: a ``ValueError`` naming the gear, which fails the session in its driver."""
    parts = {"schema_version": 1, "result": {"metrics": "none"}}
    answered = {"decision": parts, "reason": "a result whose metrics are no mapping"}
    monkeypatch.setitem(ANSWERS, "decide", lambda client, options: answered)
    run = ended_run("stopped", "kpi_target_reached", ROUND_STEPS)

    with pytest.raises(ValueError, match="Invalid data_gear session result: metrics"):
        sessions.finished(_record(sessions), ended(sessions, run, _round(sessions._site)), run)


def test_references_are_found_in_order_each_once(sessions):
    """``gear_result.references``: nested mappings and lists are searched; a reference is exactly
    ``{uri, sha256, schema}``; one found twice is listed once."""
    cache = sessions._site.providers.artifacts
    first, second = cache.put_json({"n": 1}), cache.put_json({"n": 2})
    value = {"a": [first, {"b": second}], "c": first, "d": {**second, "extra": 1}, "e": "text"}

    assert gear_result.references(value) == [first, second]
    assert gear_result.references(first) == [first]
    assert gear_result.references("text") == []


# --- what the step reports upward (``GearSession.artifacts`` and ``signals``, ``extract.extract``)


def test_the_stage_outcome_of_a_run_that_reached_the_kpi(sessions, step):
    """The stage's artifacts are the session's checkpoint; its target values are read from the
    result's flat ``metrics`` (the deployment's latency among them); ``signals.rounds`` is the
    result's ``details.rounds``: the outcome's keys are what they were."""
    result = _reached(sessions)["result"]

    outcome = stage_outcome(step, result)

    assert outcome["artifacts"] == {
        "checkpoint": result["checkpoint"],
        "slots": result["artifacts"],
    }
    assert outcome["signals"] == {
        "baseline": BASELINE,
        "rounds": [{**ROUND_RECORD, "baseline": BASELINE, "decisions": []}],
    }
    assert {name: (target["value"], target["step"]) for name, target in outcome["targets"].items()} == {
        "kpi": (TRAINED_METRICS[METRIC], STEP),
        "latency": (MEASURED[LATENCY_GUARD["metric"]], STEP),
    }
    assert outcome["steps"] == [
        {
            "step": STEP,
            "operation": STEP,
            "status": "succeeded",
            "metrics": dict(sorted({**TRAINED_METRICS, **MEASURED}.items())),
        }
    ]


def test_the_stage_outcome_lists_the_runs_other_artifacts_as_slots(step):
    """A result with ``artifacts`` reports them under ``slots``; one without (or with none)
    reports the checkpoint alone. No metric: every target value is None. Every entry of
    ``details`` is a signal under its own name."""
    exported = [{"uri": "file:///objects/a", "sha256": "a" * 64, "schema": "model-onnx"}]
    header = {"schema_version": 1, "status": "succeeded", "gear": GEAR, "workflow": "step_export"}
    bare = {**header, "metrics": {}, "checkpoint": "file:///objects/c", "details": {"rounds": [], "other": 1}}

    outcome = stage_outcome(step, {**bare, "artifacts": {"exported": exported}})

    assert outcome["artifacts"] == {"checkpoint": "file:///objects/c", "slots": {"exported": exported}}
    for without in (bare, {**bare, "artifacts": {}}):
        assert step.artifacts(StepOutput(OUTPUT, without)) == {"checkpoint": "file:///objects/c"}
    assert outcome["signals"] == {"rounds": [], "other": 1}
    assert stage_outcome(step, {**header, "metrics": {}})["signals"] == {}
    assert {target["value"] for target in outcome["targets"].values()} == {None}
