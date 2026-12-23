# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stage after an attempt's first as a gear session: the request its step builds
(``recipes.GearSession``: its gear's workflow, from the checkpoint the first stage trained), the run
spec the session makes of it (``sessions.sessions.GearSessions.spec``), its result once the run ended
(``finished``; for ``compress`` the model gear rules' ``RESULT`` function) and what the loop keeps of
it (``extract.extract``). No Job, container or engine runs: the stage inputs, the staging and the
ended run are scripted (``gear_session_cases``).

These tests were written against the per-gear session class this one replaced
(``harness/cv/model_gear.py``) and pin what it did; a test changed since says why in its docstring.

The ``compress`` steps ``fit`` and ``measure_students`` are not built, so no run reaches the result
function today: the step results it is given here are the shape its code reads.
"""

import copy
import hashlib
from typing import Any

import pytest
from gear_session_cases import (
    BUDGET,
    CONFIG,
    DATASETS,
    DECISIONS,
    DEPLOYMENT,
    HELDOUT,
    KPI,
    LATENCY_GUARD,
    OUTPUT,
    PLAN,
    START,
    UNSEALED,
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
from harness_session_support import METRIC, TEACHER, TRAINED_METRICS, ScriptedSite

from khai.core.cv.schema.gears import GearRequest, GearResult
from khai.core.cv.vocab import ArtifactSchema
from khai.harness.cv.recipes import GEAR_REQUEST_SCHEMA, GEAR_RESULT_SCHEMA, GearSession, StepOutput
from khai.harness.cv.runner.workflows import WorkflowSources
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.sessions.build import Driver
from khai.harness.cv.sessions.records import SESSIONS_DIR, SessionState
from khai.harness.cv.sessions.sessions import GearSessions

GEAR = "model_gear"  # the name of the stage after the first: the gear its decision named
STEP = "session"  # the name and operation of the stage's single step
JOB_ID = f"plan-1.1.{GEAR}.{STEP}"
TRAINED = "file:///work/plan-1/attempt-1/data/trained.pth"  # the first stage's checkpoint
CATALOG = {"method": "catalog"}
OUTPUT_KEY = f"{PLAN}/revision-2/{GEAR}"
# The request of the stage of ``GEARS`` (revision 2): it is also the session's job.
MODEL_REQUEST = {
    "schema_version": 1,
    "plan_id": PLAN,
    "revision": 2,
    "gear": GEAR,
    "workflow": "compress",
    "workflow_version": 1,
    "settings": {},
    "binding": TEACHER,
    "checkpoint": TRAINED,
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
SEARCH = {"method": "weight_sharing", "experimental": True}
SETTINGS = {"search_space": SEARCH, "search_rounds": 2, "candidates": 3}  # a revision's own
# ``compress`` reads the proxy and the pool; the held-out benchmark is staged to be checked against them
STAGED = {role: dataset_reference(role) for role in {**UNSEALED, **HELDOUT}}
PROVIDERS, CONTROL = object(), object()
MEASURED = {"latency_ms": 12.5, "memory_mb": 512.0}
FP16_METRICS = {METRIC: 0.79}
INT8_METRICS = {METRIC: 0.76}
GATE_STEP = ("compress_teacher", "fit.ladder", "gate")
FIT_STEP = ("fit_student", "fit.ladder", "final")
ROUND_PICKS = [
    ("i1_pareto", "select.students.pareto", "round"),
    ("i2_pareto", "select.students.pareto", "round"),
]
HEADER = {"schema_version": 1, "status": "succeeded", "gear": GEAR, "workflow": "compress"}


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> ScriptedSite:
    """One scripted site for the module (building its model registry is the slow part): the tests
    share its content-addressed artifact cache."""
    return ScriptedSite(tmp_path_factory.mktemp("model-gear") / "gears")


@pytest.fixture
def sessions(site) -> GearSessions:
    return GearSessions(site, GEAR)


@pytest.fixture
def step() -> GearSession:
    """The single step of the stage after the first."""
    return session_step()


@pytest.fixture
def trained(tmp_path) -> str:
    """The trained checkpoint as a readable local file; its URI."""
    weights = tmp_path / "trained.pth"
    weights.write_text("trained weights")
    return weights.as_uri()


def _inputs(stage_gears=None, **fields):
    """The stage's inputs: revision 2 runs ``compress`` as the ``GEAR`` stage with no settings of
    its own, starting from the checkpoint the first stage trained."""
    stage = {"gear": GEAR, "workflow": "compress", "settings": {}}
    started = {"revision": 2, "checkpoint": TRAINED}
    return stage_inputs(stage_gears or gears(), **{**stage, **started, **fields})


def _driver(sessions) -> Driver:
    """A driver whose runner stores a starting checkpoint in the site's artifact cache."""
    return Driver(ended(sessions, ended_run("ready", None), {}), PROVIDERS, CONTROL)


def _engine(site, action) -> dict[str, str]:
    """The quantized model the ``action`` rung made, in the site's artifact cache."""
    return site.providers.artifacts.put_json({"rung": action}, ArtifactSchema.QUANTIZED_CHECKPOINT)


def _fitted(site, holds=True) -> dict[str, Any]:
    """A fit step's result as ``finished`` reads it: the FP16 rung missed a limit, the INT8 rung is
    the kept ``model``; ``holds``: whether it meets every limit."""
    fp16, int8 = _engine(site, "fp16"), _engine(site, "int8")
    slow = {"latency_ms": 31.0, "memory_mb": 900.0}
    rungs = [
        {"action": "fp16", "model": fp16, "metrics": FP16_METRICS, "measured": slow, "holds": False},
        {"action": "int8", "model": int8, "metrics": INT8_METRICS, "measured": MEASURED, "holds": holds},
    ]
    return {"schema_version": 1, "action": "int8", "holds": holds, "model": int8, "rungs": rungs}


def _record(sessions, **fields) -> dict[str, Any]:
    """The running session's record of ``MODEL_REQUEST``; its run spec pins the checkpoint the
    run started from (a reference) and the workflow's settings, as a real run spec does."""
    spec = {
        "plan_id": PLAN,
        "revision": 2,
        "workflow": "compress",
        "gear": GEAR,
        "kpi": KPI,
        "checkpoint": sessions._site.start,
        "settings": {},
    }
    return session_record(MODEL_REQUEST, spec, **fields)


def _finished(sessions, run, results) -> dict[str, Any]:
    return sessions.finished(_record(sessions), ended(sessions, run, results), run)


def _searched(sessions, picks) -> dict[str, Any]:
    """The record ``finished`` returns for a run whose teacher missed a limit and whose final steps
    fitted a student; ``picks``: the ``chosen`` of each round's Pareto pick, in order (None: the
    pick has no result)."""
    site = sessions._site
    chosen = {
        step[0]: {"front": [], "improved": True, "chosen": pick} for step, pick in zip(ROUND_PICKS, picks)
    }
    results = {
        "compress_teacher": _fitted(site, holds=False),
        **{step: result for step, result in chosen.items() if result["chosen"] is not None},
        "fit_student": _fitted(site),
    }
    run = ended_run("succeeded", "graph_completed", [GATE_STEP, *ROUND_PICKS[: len(picks)], FIT_STEP])
    return _finished(sessions, run, results)


# --- the step and its request (``recipes.GearSession``)


def test_the_stage_is_the_one_session_step_with_the_session_contracts(step):
    """The stage's single step, its name and operation, the request and result schemas it is
    checked against: the same step class and documents as the first stage's."""
    assert isinstance(step, GearSession)
    assert (step.name, step.operation, step.reports_targets) == (STEP, STEP, True)
    assert (step.job_schema, step.result_schema) == (GEAR_REQUEST_SCHEMA, GEAR_RESULT_SCHEMA)
    assert step is session_step()


def test_a_plan_with_a_deployment_builds_the_full_request(step):
    """Changed: the request is the one flat document of every gear. The trained checkpoint, the
    unsealed datasets (the sealed benchmark held out beside them), the deployment, the plan's KPI,
    the binding's configuration overrides, and the settings the revision gives ``compress``: no
    search space is added (the workflow's own default is the catalog search)."""
    request = step.job(_inputs(), {})

    assert request == MODEL_REQUEST
    assert GearRequest.check(request) is request


def test_building_the_request_leaves_the_revisions_gears_unchanged(step):
    stage_gears = gears()
    before = copy.deepcopy(stage_gears)

    request = step.job(_inputs(stage_gears, settings=SETTINGS), {})
    request["settings"]["candidates"] = 9

    assert stage_gears == before


def test_the_revisions_settings_travel_whole(step):
    """Changed: ``search_space`` stays one of the workflow's settings (it left them for a field of
    the per-gear request)."""
    assert step.job(_inputs(settings=SETTINGS), {})["settings"] == SETTINGS


def test_a_plan_without_a_deployment_builds_a_request_without_one(step):
    """Changed: the step read the deployment unguarded (a ``KeyError``; the loop refuses the stage
    before, ``loop/service.py`` ``_model_gear_unneeded``). The request now has none, and the
    session refuses it with the workflow's own settings schema (see
    ``test_settings_the_compress_workflow_does_not_accept_are_refused``)."""
    request = step.job(_inputs(gears(deployment=None)), {})

    assert request == {key: value for key, value in MODEL_REQUEST.items() if key != "deployment"}


@pytest.mark.parametrize("workflow", ["quantize", {"step": "export"}], ids=["predefined", "single-step"])
def test_the_request_names_the_workflow_of_its_stage_whatever_the_plan_started_with(step, workflow):
    """Changed: the stage runs the workflow it names (its ``next-stage`` decision's, else its
    gear's own), not one the site gives its gear; the workflow the plan's request started with
    (the gears') is not read."""
    request = step.job(_inputs(gears(workflow="deft"), workflow=workflow), {})

    assert request == {**MODEL_REQUEST, "workflow": workflow}


def test_the_configuration_is_the_revisions_or_empty(step):
    """``{}`` when the revision's gears name no configuration override."""
    request = step.job(_inputs(gears(gears=first_settings({"iterations": 2}))), {})

    assert request == {**MODEL_REQUEST, "config": {}}


def test_a_role_is_held_out_when_it_is_sealed_or_named_benchmark(step):
    """Changed: one rule for every stage. The per-gear step dropped a role by its ``sealed`` flag
    alone and held none out, so an unsealed role named ``benchmark`` stayed among the datasets and
    the session refused the request."""
    sealed, unsealed = {"uri": "s3://data/holdout", "sealed": True}, {"uri": "s3://data/benchmark"}
    datasets = {**UNSEALED, "training": sealed, "benchmark": unsealed}

    request = step.job(_inputs(gears(datasets=datasets)), {})

    assert request["datasets"] == UNSEALED
    assert request["heldout"] == {"training": sealed, "benchmark": unsealed}


def test_a_stage_without_a_trained_checkpoint_starts_from_the_models_own(step):
    """Changed: a stage no earlier stage trained a checkpoint for starts from the model's own, as
    a first stage does (the per-gear step built an invalid job)."""
    request = step.job(_inputs(checkpoint=None), {})

    assert request == {**MODEL_REQUEST, "checkpoint": START}


# --- submitting (``GearSessions.submit``)


def test_the_backend_is_named_after_its_gear_and_keeps_its_records_in_the_gears_folder(sessions):
    """Its session records live under ``sessions/model_gear``, as the class it replaced kept them;
    a predefined workflow needs no source."""
    assert sessions.gear == GEAR
    assert sessions._sessions == sessions._site.root / SESSIONS_DIR / GEAR
    assert sessions.request_issue(MODEL_REQUEST) is None
    assert sessions.sources(MODEL_REQUEST) == WorkflowSources()


def test_a_submitted_job_that_is_not_a_request_is_refused_and_not_recorded(sessions):
    """``invalid_arguments``, before a session record or a driver exists; an unsealed role named
    ``benchmark`` among the datasets is refused here (it was a plain ``ValueError``)."""
    wrapped = {"request": MODEL_REQUEST, "plan_id": PLAN, "revision": 2}
    benchmark = {**MODEL_REQUEST, "datasets": {**UNSEALED, "benchmark": {"uri": "s3://data/benchmark"}}}

    for job in (wrapped, benchmark):
        refused = refusal(sessions.submit, JOB_ID, job)
        assert refused.code == "invalid_arguments"
        assert refused.message.startswith("Invalid model_gear session request: ")
    assert "sealed benchmark: benchmark" in refusal(sessions.submit, JOB_ID, benchmark).message
    assert sessions.status(JOB_ID) is None


# --- the run spec (``GearSessions.spec``)


def test_the_run_spec_field_by_field(sessions, monkeypatch, trained):
    """Every field of the run spec. The starting checkpoint is the trained checkpoint's file stored
    in the artifact cache; the gear is the request's; a ``compress`` spec pins no ``workflow_ref``.
    Changed: the deployment is a ``compress`` setting because the workflow declares a setting of
    that type (the per-gear request carried it there)."""
    fake_staging(monkeypatch, sessions)
    job = {**MODEL_REQUEST, "checkpoint": trained, "settings": {"search_space": CATALOG}}

    spec = sessions.spec(job, _driver(sessions))

    digest = hashlib.sha256(b"trained weights").hexdigest()
    stored = sessions._site.providers.artifacts.root / digest
    assert spec.pop("methods")["measure"]["name"] == "trt_latency"
    assert spec == {
        "plan_id": PLAN,
        "revision": 2,
        "decisions": DECISIONS,
        "workflow": "compress",
        "workflow_version": 1,
        "settings": {"search_space": CATALOG, "deployment": DEPLOYMENT},
        "config": CONFIG,
        "binding": TEACHER,
        "checkpoint": {"uri": stored.as_uri(), "sha256": digest, "schema": "model-checkpoint"},
        "datasets": STAGED,
        "inputs": {},
        "kpi": KPI,
        "gear": GEAR,
        "budget": BUDGET,
    }


def test_the_session_stages_what_its_workflow_reads_and_runs_the_experiment_check(
    sessions, monkeypatch, trained
):
    """Changed: every gear's stage gets the same pre-run steps. The session stages the roles
    ``compress`` reads (the proxy and the pool: it staged every role of the job) and runs the
    experiment check (``runner.staging.check_experiment``: the per-gear class ran none, so nothing
    checked the binding, the GPUs, the operations or the dataset roles)."""
    staging = fake_staging(monkeypatch, sessions)
    driver = _driver(sessions)
    job = {**MODEL_REQUEST, "checkpoint": trained, "datasets": {**UNSEALED, "training": DATASETS["proxy"]}}

    spec = sessions.spec(job, driver)

    assert staging.staged_jobs == [job]
    assert staging.drivers == [driver]
    assert (
        sorted(staging.staged_roles[0])
        == sorted(spec["datasets"])
        == ["benchmark", "mining_pool", "proxy"]
    )
    [(_, experiment, inputs)] = staging.checked
    assert experiment == {
        "binding": TEACHER,
        "checkpoint": spec["checkpoint"],
        "workflow": "compress",
        "settings": {"deployment": DEPLOYMENT},
        "given": [],
    }
    assert inputs.datasets == STAGED


def _real(tmp_path) -> tuple[GearSessions, Driver, dict[str, Any]]:
    """A session on a scripted site of its own with the real staging and experiment check (only
    the Jobs are scripted), its driver and a valid ``compress`` job from a trained file."""
    sessions = GearSessions(ScriptedSite(tmp_path / "gears"), GEAR)
    weights = tmp_path / "trained.pth"
    weights.write_text("trained weights")
    job = {**MODEL_REQUEST, "checkpoint": weights.as_uri(), "config": {}}
    bound, providers = sessions._runner(job)
    return sessions, Driver(bound, providers, sessions._records.cancel_control(JOB_ID)), job


def test_a_compress_job_passes_the_real_checks_with_the_workflows_default_search_space(tmp_path):
    """The catalog search is the default of the workflow's ``search_space`` setting (the per-gear
    step added it to every request), so a job that names none is accepted and the spec keeps the
    settings as the request gave them."""
    sessions, driver, job = _real(tmp_path)

    spec = sessions.spec(job, driver)

    assert spec["settings"] == {"deployment": DEPLOYMENT}
    assert (spec["workflow"], spec["gear"]) == ("compress", GEAR)
    assert sorted(spec["datasets"]) == ["benchmark", "mining_pool", "proxy"]
    staging = ["probe", "snapshot"]
    assert sessions._site.ran == [*staging * 3, "check_disjoint"]


@pytest.mark.parametrize(
    ("settings", "deployment", "message"),
    [
        ({}, None, "settings needs ['deployment']"),
        ({"search_rounds": 0}, DEPLOYMENT, "settings.search_rounds must satisfy minimum: 1"),
        ({"rounds": 2}, DEPLOYMENT, "Workflow compress does not accept settings ['rounds']"),
    ],
    ids=["missing", "out-of-bounds", "unknown-name"],
)
def test_settings_the_compress_workflow_does_not_accept_are_refused(tmp_path, settings, deployment, message):
    """The settings are checked against the workflow's settings schema, after the data was staged:
    ``invalid_settings``. Changed: a name the workflow does not declare is refused too (the
    per-gear class checked the schema's bounds only)."""
    sessions, driver, job = _real(tmp_path)

    refused = refusal(sessions.spec, {**job, "settings": settings, "deployment": deployment}, driver)

    assert (refused.code, refused.message) == ("invalid_settings", message)
    assert sessions._site.ran == ["probe", "snapshot"] * 3 + ["check_disjoint"]


def test_a_job_whose_data_lacks_a_role_the_workflow_reads_is_refused(tmp_path):
    """New for this stage (the experiment check): ``compress`` reads the proxy and the pool."""
    sessions, driver, job = _real(tmp_path)

    refused = refusal(sessions.spec, {**job, "datasets": {"proxy": UNSEALED["proxy"]}}, driver)

    assert refused.code == "missing_datasets"


@pytest.mark.parametrize("missing", [TRAINED, "s3://models/trained.pth"], ids=["missing-file", "not-local"])
def test_a_checkpoint_uri_that_is_not_a_readable_local_file_is_refused(sessions, monkeypatch, missing):
    """The URI's path must be a file on this machine: ``invalid_checkpoint``. Changed: the message
    names the checkpoint (it said "the trained teacher"), and the checkpoint is read before the
    settings are checked (it was read after)."""
    fake_staging(monkeypatch, sessions)
    job = {**MODEL_REQUEST, "checkpoint": missing, "settings": {"search_rounds": 0}}

    refused = refusal(sessions.spec, job, _driver(sessions))

    assert refused.code == "invalid_checkpoint"
    assert refused.message == f"The checkpoint {missing} is not a readable file"


def test_a_checkpoint_uri_that_is_a_folder_is_refused(sessions, monkeypatch, tmp_path):
    fake_staging(monkeypatch, sessions)

    folder = tmp_path.as_uri()

    refused = refusal(sessions.spec, {**MODEL_REQUEST, "checkpoint": folder}, _driver(sessions))

    assert refused.code == "invalid_checkpoint"
    assert refused.message == f"The checkpoint {folder} is not a readable file"


# --- the session result (``GearSessions.finished``, the model gear rules' ``RESULT``)


def test_a_bound_model_whose_fit_ladder_holds_is_the_deployed_model(sessions):
    """The run stopped at the gate. ``metrics`` are the kept rung's task metrics and its
    measurements; ``checkpoint`` is the file URI of that rung's model; ``report`` names the rung
    and the ladder. Changed: the result is the header of every gear, and it names no ``model_id``
    when the bound model is the deployed one (the per-gear result named a student ``teacher``)."""
    site = sessions._site
    run = ended_run("stopped", "deployment_met", [GATE_STEP])

    record = _finished(sessions, run, {"compress_teacher": _fitted(site)})

    assert record["state"] == SessionState.SUCCEEDED
    assert record["result"] == {
        **HEADER,
        "metrics": {**INT8_METRICS, **MEASURED},
        "checkpoint": _engine(site, "int8")["uri"],
        "report": "int8 rung of teacher; fit ladder fp16 -> int8 (int8)",
        "artifacts": {},  # the run's default part: this run reached no ``final`` step
        "details": {},
    }
    assert schema_issues(GEAR_RESULT_SCHEMA, record["result"]) == []


def test_the_gate_wins_over_a_fitted_student(sessions):
    """A gate that holds is the result even when the run also fitted a student: the gate's rung,
    and no ``model_id``."""
    site = sessions._site
    fitted = {**_fitted(site), "action": "fp16", "model": _engine(site, "fp16")}
    results = {"compress_teacher": _fitted(site), "fit_student": fitted}

    record = _finished(sessions, ended_run("succeeded", None, [GATE_STEP, FIT_STEP]), results)

    assert "model_id" not in record["result"]
    assert record["result"]["checkpoint"] == _engine(site, "int8")["uri"]


def test_the_last_pareto_pick_names_the_deployed_student(sessions):
    """The bound model missed a limit and the final steps fitted a student: its id (``model_id``)
    is the ``chosen`` of the last round's Pareto pick (the steps whose id ends in ``pareto``, in
    graph order)."""
    record = _searched(sessions, ["student-a", "student-b"])

    assert record["state"] == SessionState.SUCCEEDED
    assert record["result"]["model_id"] == "student-b"
    assert record["result"]["metrics"] == {**INT8_METRICS, **MEASURED}
    assert record["result"]["checkpoint"] == _engine(sessions._site, "int8")["uri"]
    assert record["result"]["report"] == "int8 rung of student-b; fit ladder fp16 -> int8 (int8)"


@pytest.mark.parametrize(
    ("picks", "deployed"),
    [(["student-a", None], "student-a"), ([None, None], "student"), ([], "student")],
    ids=["earlier-round", "no-pick-chose", "no-round"],
)
def test_a_round_without_a_choice_falls_back_to_an_earlier_pick_then_to_student(sessions, picks, deployed):
    """A pick without a result is skipped; with none the deployed model is named ``student``."""
    assert _searched(sessions, picks)["result"]["model_id"] == deployed


def test_a_pick_that_chose_nothing_is_skipped(sessions):
    """A Pareto pick whose result names no ``chosen`` falls back like one without a result."""
    site = sessions._site
    results = {
        "compress_teacher": _fitted(site, holds=False),
        "i1_pareto": {"front": [], "improved": True, "chosen": "student-a"},
        "i2_pareto": {"front": [], "improved": False, "chosen": None},
        "fit_student": _fitted(site),
    }
    run = ended_run("succeeded", "graph_completed", [GATE_STEP, *ROUND_PICKS, FIT_STEP])

    assert _finished(sessions, run, results)["result"]["model_id"] == "student-a"


@pytest.mark.parametrize(
    ("reason", "error"), [("pareto_converged", "pareto_converged"), (None, "no student")]
)
def test_a_run_that_found_no_student_fails_the_session(sessions, reason, error):
    """The gate does not hold and no ``fit_student`` result exists: the session fails with the
    run's reason, ``no student`` without one; there is no result."""
    site = sessions._site
    run = ended_run("stopped", reason, [GATE_STEP, ROUND_PICKS[0]])

    record = _finished(sessions, run, {"compress_teacher": _fitted(site, holds=False)})

    assert (record["state"], record["error"]) == (SessionState.FAILED, error)
    assert "result" not in record


@pytest.mark.parametrize(
    ("status", "reason", "error"),
    [
        ("failed", "step short failed", "step short failed"),
        ("failed", None, "failed"),
        ("needs_recovery", "", "failed"),
    ],
)
def test_a_run_that_neither_succeeded_nor_stopped_fails_the_session(sessions, status, reason, error):
    """Only ``succeeded`` and ``stopped`` runs are read; any other fails the session with the
    run's reason, ``failed`` without one, even when the gate holds."""
    run = ended_run(status, reason, [GATE_STEP])

    record = _finished(sessions, run, {"compress_teacher": _fitted(sessions._site)})

    assert (record["state"], record["error"]) == (SessionState.FAILED, error)
    assert "result" not in record


def test_a_fit_whose_kept_model_is_no_rungs_fails_the_session(sessions):
    """No rung made the fit's ``model`` (or the fit names none)."""
    fitted = {**_fitted(sessions._site), "model": None}

    record = _finished(
        sessions, ended_run("stopped", "deployment_met", [GATE_STEP]), {"compress_teacher": fitted}
    )

    assert (record["state"], record["error"]) == (SessionState.FAILED, "the fit ladder measured nothing")


def test_the_finished_record_keeps_what_the_session_recorded(sessions):
    """The record's own fields stay, with the state and a valid result on top."""
    started = _record(sessions, gpu_seconds=12.0, decisions=[{"step": "i1_propose"}])
    run = ended_run("stopped", "deployment_met", [GATE_STEP])
    bound = ended(sessions, run, {"compress_teacher": _fitted(sessions._site)})

    record = sessions.finished(started, bound, run)

    assert {key: record[key] for key in started if key != "state"} == {
        key: started[key] for key in started if key != "state"
    }
    assert GearResult.check(record["result"]) is record["result"]
    assert sorted(record["result"]) == [
        "artifacts",
        "checkpoint",
        "details",
        "gear",
        "metrics",
        "report",
        "schema_version",
        "status",
        "workflow",
    ]


# --- what the step reports upward (``GearSession.artifacts``, ``extract.extract``)


def test_the_stage_outcome_of_a_deployed_student(sessions, step):
    """The stage's artifacts are the deployed model's id (``student``, the result's ``model_id``)
    and its checkpoint, and what the run's ``final`` steps gave by slot (the result's default
    ``artifacts``: the gear's result decision replaces only the parts it gives); its target values
    are read from the result's ``metrics``; the result has no ``details``, so the stage gives no
    signal."""
    result = _searched(sessions, ["student-a"])["result"]

    outcome = stage_outcome(step, result)

    assert outcome["artifacts"] == {
        "student": "student-a",
        "checkpoint": result["checkpoint"],
        "slots": result["artifacts"],
    }
    assert sorted(result["artifacts"]) == ["student"]
    assert outcome["signals"] == {}
    assert {name: (target["value"], target["step"]) for name, target in outcome["targets"].items()} == {
        "kpi": (INT8_METRICS[METRIC], STEP),
        "latency": (MEASURED[LATENCY_GUARD["metric"]], STEP),
    }
    assert outcome["steps"] == [
        {
            "step": STEP,
            "operation": STEP,
            "status": "succeeded",
            "metrics": dict(sorted({**INT8_METRICS, **MEASURED}.items())),
        }
    ]


def test_a_deployed_bound_model_is_reported_without_a_student(sessions, step):
    """Changed: the stage's artifacts name no ``student`` when the bound model is deployed (it was
    the literal ``teacher``), so the loop delivers it under the binding's own id."""
    run = ended_run("stopped", "deployment_met", [GATE_STEP])
    result = _finished(sessions, run, {"compress_teacher": _fitted(sessions._site)})["result"]

    assert step.artifacts(StepOutput(OUTPUT, result)) == {"checkpoint": result["checkpoint"]}


@pytest.mark.parametrize("empty", [{}, {"model_id": None, "checkpoint": None}], ids=["absent", "null"])
def test_a_result_without_a_model_or_a_checkpoint_reports_no_artifact(step, empty):
    """Both are optional in the result; an absent or null one adds nothing."""
    result = {**HEADER, "metrics": TRAINED_METRICS, **empty}

    assert GearResult.check(result) is result
    assert step.artifacts(StepOutput(OUTPUT, result)) == {}
    assert stage_outcome(step, result)["artifacts"] == {}
