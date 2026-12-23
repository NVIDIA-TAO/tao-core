# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one gear session class (``sessions.sessions.GearSessions``) for a gear tao-khai has no code for,
and for the session records the per-gear classes it replaced left on disk.

* The toy gear (``tests/fixtures/toy_gear/describe.json``: a describe document and nothing else)
  runs as a stage through the same class, from request to result: the engine, the staging and the
  checks are the real ones, only the Jobs are scripted (``harness_session_support``). Its result is
  the run result mapped as it is, checked against the header and, for ``details``, against the
  ``result`` schema of the toy ``gear.yaml``.
* One exported step alone runs through a session filed under any gear name.
* Plan tier: a ``next-stage`` decision that names the toy gear and its workflow runs that workflow
  as the attempt's next stage, through the same session step and class as the first stage.
* A record a per-gear class wrote (its run job's keys, its result's fields) is read as it is today.
"""

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest
from describe_fixtures import declarations as fixture_declarations
from gear_session_cases import ended, ended_run, fake_staging, session_record, session_step, stage_outcome
from harness_cv_support import describe_documents
from harness_session_support import (
    ANSWERS,
    METRIC,
    PROFILE,
    TEACHER,
    ScriptedOperations,
    ScriptedSite,
    SessionHarness,
    data,
    stage_request,
)
from harness_support import judgment

from khai.core.cv.schema.gears import GearResult
from khai.core.cv.validation import digest
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.core.errors import KhaiError
from khai.harness.cv.gear_result import run_parts, session_result
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.recipes import GEAR_RESULT_SCHEMA
from khai.harness.cv.runner.steps import EndedRun, NoResult
from khai.harness.cv.schema import schema_issues
from khai.harness.cv.sessions.build import Driver
from khai.harness.cv.sessions.records import SESSIONS_DIR, SessionState
from khai.harness.cv.sessions.sessions import GearSessions

TOY_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "toy_gear" / "describe.json"
TOY, TOY_FLOW = "toy_gear", "toy_flow"
WAIT_SECONDS, POLL_SECONDS = 30.0, 0.02
KPI = {"objectives": [{"task": PROFILE, "metric": METRIC, "direction": "maximize"}]}
IMAGES = ("pytorch", "deploy", "data_services", "toy")
POOL_CHECK = {"schema_version": 1, "count": 3, "identity_policy": "sample_id"}  # the toy step's report


def toy_document(result: Any = None) -> dict[str, Any]:
    """The toy describe document; ``result``: another ``result`` schema for its ``gear.yaml``."""
    document = json.loads(TOY_FIXTURE.read_text())
    # These mixed-image tests already have the real data fixture's pool-check declaration.
    document["capabilities"]["gears"][TOY]["components"].pop("inspect.pool.remaining", None)
    if result is not None:
        document["capabilities"]["gears"][TOY]["gear"]["result"] = result
    return document


def toy_site(root: Path, document: dict[str, Any]) -> ScriptedSite:
    """A scripted site whose images describe the shipped gears and the toy gear (``document``)."""
    documents = {**describe_documents(), "toy": document}
    return ScriptedSite(root, Offers.from_documents(documents, ImageRouting("pytorch", IMAGES, {})))


@pytest.fixture
def toy_declared(monkeypatch):
    """The toy gear's declarations joined over the described images' (as the host installs the
    site's ``Offers.declarations()``), and a scripted answer for the toy step's pool-check Job."""
    gears = {**fixture_declarations().gears, **toy_document()["capabilities"]["gears"]}
    monkeypatch.setitem(ANSWERS, "profile", lambda client, options: dict(POOL_CHECK))
    with install_declarations({"gears": gears}):
        yield


def request(site: ScriptedSite, **fields: Any) -> dict[str, Any]:
    """A session request on the site's model from its starting checkpoint; ``fields`` set the gear
    and the workflow."""
    return {
        "schema_version": 1,
        "plan_id": "plan-1",
        "revision": 1,
        "settings": {},
        "binding": TEACHER,
        "checkpoint": site.start,
        "datasets": {"proxy": {"uri": "s3://data/proxy"}},
        "kpi": KPI,
        "budget": {"gpu_hours": 1},
        "decisions": {"answerer": "policy"},
        "output": "plan-1/revision-1/session",
        **fields,
    }


def run_session(sessions: GearSessions, job: dict[str, Any]) -> dict[str, Any]:
    """Submit ``job`` and wait for the session to end; its record."""
    sessions.submit("plan-1.1.session", job)
    deadline = time.monotonic() + WAIT_SECONDS
    while not sessions.status("plan-1.1.session").state.terminal:
        assert time.monotonic() < deadline, "the session did not end"
        time.sleep(POLL_SECONDS)
    return sessions._load("plan-1.1.session")


# --- a gear that is a describe document only


def test_a_toy_gear_runs_as_a_stage_through_the_one_session_class(tmp_path, toy_declared):
    """No file under ``khai/harness`` knows the toy gear: its session is ``GearSessions`` named
    after it, its records are under ``sessions/toy_gear``, its run is stamped with its name and its
    result is the run result mapped as it is: a valid header whose empty ``details`` the toy
    ``gear.yaml``'s ``result`` schema accepts."""
    site = toy_site(tmp_path / "gears", toy_document())
    sessions = GearSessions(site, TOY)

    record = run_session(sessions, request(site, gear=TOY, workflow=TOY_FLOW))

    assert record["state"] == SessionState.SUCCEEDED, record.get("error")
    assert (site.root / SESSIONS_DIR / TOY / "plan-1.1.session.json").is_file()
    assert (record["spec"]["gear"], record["spec"]["workflow"]) == (TOY, TOY_FLOW)
    assert site.ran == ["probe", "snapshot", "check_disjoint", "check_disjoint", "profile"]
    result = sessions.result("plan-1.1.session")
    assert result == {
        "schema_version": 1,
        "status": "succeeded",
        "gear": TOY,
        "workflow": TOY_FLOW,
        "metrics": {},
        "checkpoint": site.start["uri"],
        "report": "max_rounds: graph_completed",
        "artifacts": {},
        "details": {},
    }
    assert GearResult.check(result) is result
    assert schema_issues(GEAR_RESULT_SCHEMA, result) == []
    assert schema_issues(site.context.offers.gear(TOY)["result"], result["details"]) == []


def test_details_the_gears_result_schema_refuses_fail_the_session(tmp_path, toy_declared):
    """The same run for a toy gear whose ``result`` schema needs a field: the empty ``details``
    are refused, so the session fails and has no result."""
    needs_notes = {"type": "object", "required": ["notes"]}
    site = toy_site(tmp_path / "gears", toy_document(needs_notes))
    sessions = GearSessions(site, TOY)

    record = run_session(sessions, request(site, gear=TOY, workflow=TOY_FLOW))

    assert record["state"] == SessionState.FAILED
    assert record["error"].startswith("Invalid toy_gear session result: details: ")
    assert "notes" in record["error"]
    assert "result" not in record


def test_a_gear_that_declares_no_result_schema_has_unchecked_details(tmp_path, toy_declared):
    document = toy_document()
    del document["capabilities"]["gears"][TOY]["gear"]["result"]
    site = toy_site(tmp_path / "gears", document)

    record = run_session(GearSessions(site, TOY), request(site, gear=TOY, workflow=TOY_FLOW))

    assert (record["state"], record["result"]["details"]) == (SessionState.SUCCEEDED, {})


def test_one_step_alone_runs_as_a_session_of_any_gear_name(tmp_path):
    """``{"step": "export"}`` is the session's whole workflow: one export Job, no dataset staged,
    and the exported model under its slot name in the result."""
    site = ScriptedSite(tmp_path / "gears")
    sessions = GearSessions(site, "some_gear")

    record = run_session(sessions, request(site, gear="some_gear", workflow={"step": "export"}))

    assert record["state"] == SessionState.SUCCEEDED, record.get("error")
    assert (record["spec"]["workflow"], record["spec"]["gear"]) == ("step_export", "some_gear")
    assert (record["spec"]["datasets"], site.ran) == ({}, ["export"])
    exported = record["result"]["artifacts"]["exported"]
    assert sorted(reference["schema"] for reference in exported) == ["model-export-metadata", "model-onnx"]
    assert (record["result"]["workflow"], record["result"]["details"]) == ("step_export", {})


COMPILE_FLOW = {
    "id": "compile_flow",
    "version": 1,
    "title": "Compile and check",
    "description": "Compile an exported artifact, then check the deployment.",
    "settings": {"deployment": {"$type": "deployment"}},
    "baseline": [],
    "round": [],
    "rounds": 0,
    "final": [{"step": "compile"}, {"step": "check_deployment"}],
}
DEPLOYMENT = {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"}


def _export_json(root: Path) -> Path:
    """A real exported artifact's ``export.json`` (``khai.export.v1``) beside the graph it lists."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "vision.onnx").write_bytes(b"onnx bytes")
    export_json = root / "export.json"
    export_json.write_text(json.dumps({
        "schema": "khai.export.v1", "model": "m", "format": "onnx", "opset_version": 17,
        "batch_size": -1, "source": "0" * 64, "producer": {"package": "khai", "version": "1"},
        "graphs": [{
            "name": "vision",
            "file": {
                "path": "vision.onnx",
                "sha256": hashlib.sha256(b"onnx bytes").hexdigest(),
                "size_bytes": 10,
            },
            "inputs": [{"name": "i", "dtype": "float32", "shape": [1]}],
            "outputs": [{"name": "o", "dtype": "float32", "shape": [1]}],
        }],
        "validation": {"onnx_checker": True},
    }))
    return export_json


def test_a_model_free_plan_runs_a_compile_stage_on_its_exported_input(tmp_path):
    """A request with no ``model`` and no ``data`` whose workflow binds no model (compile ->
    check_deployment: neither ``compile`` nor ``measure`` is a model-pack operation) is drafted,
    created and started: its stage runs as a session whose job and run spec carry no binding or
    checkpoint, the ``inputs.exported`` artifact fills the compile step's slot and the stage
    succeeds on the scripted Jobs."""
    exported = _export_json(tmp_path / "export")
    task = {
        "schema_version": 1,
        "workflow": COMPILE_FLOW,
        "task": PROFILE,
        "budget": {"gpu_hours": 2},
        "deployment": DEPLOYMENT,
        "inputs": {"exported": {"kind": "khai/model-export@1", "uri": exported.as_uri()}},
    }
    harness = SessionHarness(tmp_path)

    plan_id = harness.start(task)
    status = harness.run_stage(plan_id)

    [stage] = status["attempts"][0]["stages"]
    assert (stage["stage"], stage["workflow"], stage["status"]) == (
        "model_gear", "compile_flow", "succeeded",
    )
    record = harness.session(plan_id)
    assert "binding" not in record["job"] and "checkpoint" not in record["job"]
    assert record["job"]["inputs"]["exported"]["kind"] == "khai/model-export@1"
    assert "binding" not in record["spec"] and "checkpoint" not in record["spec"]
    assert (harness.site.ran[-2], harness.site.ran[-1]) == ("compile", "measure")


# --- a plan's next stage of the toy gear

UNMET_KPI = {"objectives": [{"metric": METRIC, "target": 0.7}]}  # the starting checkpoint misses it


def toy_offers(addresses: list[str]) -> Offers:
    """The shipped gears and the toy gear, which addresses ``addresses`` and, its ``gear.yaml``
    declaring no workflow of its own here, needs a stage to name one."""
    document = toy_document()
    gear = document["capabilities"]["gears"][TOY]["gear"]
    gear["addresses"] = addresses
    gear.pop("workflow", None)
    documents = {**describe_documents(), "toy": document}
    return Offers.from_documents(documents, ImageRouting("pytorch", IMAGES, {}))


def test_a_next_stage_naming_the_toy_gears_workflow_runs_it_through_the_same_session(
    tmp_path, toy_declared
):
    """An evaluation misses its KPI and the toy gear addresses the task: the plan supervisor's
    ``next-stage`` names it and its workflow (its ``gear.yaml`` declares none of its own). The
    stage runs that workflow as a session filed under the gear's name, by the same step as the
    first stage's, from the first stage's checkpoint; the gear then cannot run again in the attempt.
    """
    harness = SessionHarness(tmp_path, toy_offers(["task"]))
    plan_id = harness.start(stage_request("evaluate", data=data("proxy"), kpi=UNMET_KPI))
    status = harness.run_stage(plan_id)
    decision = {"judgment": judgment(status), "gear": TOY, "reason": "work on the task"}
    with pytest.raises(KhaiError) as unnamed:
        harness.service.start_next_stage("next-stage-1", plan_id, decision)

    started = harness.service.start_next_stage("next-stage-2", plan_id, {**decision, "workflow": TOY_FLOW})

    assert unnamed.value.code == "invalid_decision"
    assert (started["attempt"], started["stage"], started["status"]) == (1, TOY, "running")
    status = harness.run_stage(plan_id)
    first, second = harness.stage(plan_id)["stages"]
    assert (second["stage"], second["workflow"], second["status"]) == (TOY, TOY_FLOW, "succeeded")
    assert [step["step"] for stage in (first, second) for step in stage["steps"]] == ["session"] * 2
    assert (harness.site.root / SESSIONS_DIR / TOY / f"{plan_id}.1.{TOY}.session.json").is_file()
    record = harness.session(plan_id, 2)
    assert (record["job"]["gear"], record["spec"]["gear"], record["spec"]["workflow"]) == (TOY, TOY, TOY_FLOW)
    assert record["job"]["checkpoint"] == first["outcome"]["artifacts"]["checkpoint"]
    assert (record["result"]["details"], harness.site.ran[-1]) == ({}, "profile")
    again = {**decision, "judgment": judgment(status), "workflow": TOY_FLOW}
    with pytest.raises(KhaiError) as repeated:
        harness.service.start_next_stage("next-stage-3", plan_id, again)
    assert repeated.value.code == "gear_already_ran"


def _on_the_toy_stage(tmp_path, toy_declared):
    """The harness and plan of the toy site once its evaluate stage ended unmet on the task."""
    harness = SessionHarness(tmp_path, toy_offers(["task"]))
    plan_id = harness.start(stage_request("evaluate", data=data("proxy"), kpi=UNMET_KPI))
    return harness, plan_id, harness.run_stage(plan_id)


def _decision(status, workflow) -> dict[str, Any]:
    return {"judgment": judgment(status), "gear": TOY, "reason": "compose", "workflow": workflow}


# a stage's own workflow: the toy step, then the shared export step
CUSTOM_FLOW = {
    "id": "custom_flow",
    "version": 1,
    "title": "Composed flow",
    "description": "The toy step, then the shared export step.",
    "baseline": [],
    "round": [],
    "rounds": 0,
    "final": [{"step": "toy_check"}, {"step": "export"}],
}


def test_a_next_stage_with_a_composed_workflow_of_the_chosen_gear(tmp_path, toy_declared):
    """A next-stage ``workflow`` may be a workflow config: the toy gear's step plus a base step
    (a stage runs one gear's steps and the base steps). The decision records the resolved config
    and its digest, the stage runs it and a fresh service over the same store resumes it to the
    same result."""
    harness, plan_id, status = _on_the_toy_stage(tmp_path, toy_declared)

    started = harness.service.start_next_stage(
        "next-stage-1", plan_id, _decision(status, CUSTOM_FLOW)
    )
    assert (started["attempt"], started["stage"], started["status"]) == (1, TOY, "running")

    restarted = SessionHarness(tmp_path, toy_offers(["task"]))  # a fresh service, the same store
    status = restarted.run_stage(plan_id)

    first, second = restarted.stage(plan_id)["stages"]
    assert (second["stage"], second["workflow"], second["status"]) == (
        TOY,
        "custom_flow",
        "succeeded",
    )
    record = restarted.session(plan_id, 2)
    assert record["job"]["workflow"] == CUSTOM_FLOW
    assert record["spec"]["workflow"] == "custom_flow"
    ref = record["spec"]["workflow_ref"]
    assert (ref["id"], ref["source"]) == ("custom_flow", "custom")
    assert ref["sha256"] == digest(record["job"]["workflow"])
    assert restarted.site.ran[-2:] == ["profile", "export"]


def test_a_next_stage_with_one_step_alone(tmp_path, toy_declared):
    """The single-step form ``{"step", "options"}`` expands to the one-step workflow
    ``step_<type>`` and runs it as the gear's stage."""
    harness, plan_id, status = _on_the_toy_stage(tmp_path, toy_declared)

    harness.service.start_next_stage(
        "next-stage-1", plan_id, _decision(status, {"step": "toy_check"})
    )
    status = harness.run_stage(plan_id)

    second = harness.stage(plan_id)["stages"][1]
    assert (second["stage"], second["workflow"], second["status"]) == (
        TOY,
        "step_toy_check",
        "succeeded",
    )
    record = harness.session(plan_id, 2)
    assert record["spec"]["workflow"] == "step_toy_check"
    assert record["spec"]["workflow_ref"]["id"] == "step_toy_check"


@pytest.mark.parametrize(
    "workflow,code,detail",
    [
        (
            {"id": "mixed_flow", "final": [{"step": "check_pool"}]},
            "workflow_gear_mismatch",
            "data_gear",
        ),
        (
            {"id": "dangling_flow", "final": [{"step": "auto_label"}]},
            "invalid_workflow",
            "no earlier step gives",
        ),
    ],
    ids=["a-step-of-another-gear", "a-need-no-earlier-step-gives"],
)
def test_a_composed_workflow_a_stage_cannot_run_is_refused(
    tmp_path, toy_declared, workflow, code, detail
):
    """One gear per stage: steps of another gear are refused by name, and a step needing a slot
    no earlier step gives fails the same catalog check a request's own workflow does."""
    harness, plan_id, status = _on_the_toy_stage(tmp_path, toy_declared)
    config = {
        "version": 1,
        "title": "Refused",
        "description": "A workflow the stage cannot run.",
        "baseline": [],
        "round": [],
        "rounds": 0,
        **workflow,
    }

    with pytest.raises(KhaiError) as refused:
        harness.service.start_next_stage("next-stage-1", plan_id, _decision(status, config))

    assert refused.value.code == code
    assert detail in refused.value.message


# --- records the per-gear session classes wrote

DATASETS = {"proxy": {"uri": "s3://data/proxy"}, "mining_pool": {"uri": "s3://data/mining_pool"}}
SEALED = {"benchmark": {"uri": "s3://data/benchmark", "sealed": True}}
SHARED = {
    "plan_id": "plan-1",
    "binding": TEACHER,
    "config": {},
    "kpi": KPI,
    "decisions": {"answerer": "agent"},
    "budget": {"gpu_hours": 2},
}
DEPLOYMENT = {"device": "jetson-agx-orin", "runtime": "trt", "precision": "int8"}
POLICY = {"top_k": 5, "max_samples": 200, "similarity_threshold": 0.5}
# The run job the first stage's class recorded: the datasets with the sealed roles under ``data``.
OLD_FIRST_JOB = {
    **SHARED,
    "revision": 1,
    "checkpoint": {"uri": "file:///objects/start", "sha256": "5" * 64, "schema": "model-checkpoint"},
    "workflow": "deft_mining",
    "settings": {"iterations": 2, "selection_policy": POLICY},
    "data": {**DATASETS, **SEALED},
    "deployment": DEPLOYMENT,
}
OLD_FIRST_SPEC = {"plan_id": "plan-1", "revision": 1, "workflow": "deft_mining", "gear": "data_gear"}
ROUNDS = [{"iteration": 1, "effect": {"kept": True}, "decisions": []}]
EXPORTED = [{"uri": "file:///objects/a", "sha256": "a" * 64, "schema": "model-onnx"}]
OLD_FIRST_RESULT = {
    "status": "succeeded",
    "metrics": {METRIC: 0.8, "latency_ms": 12.5},
    "checkpoint": "file:///objects/best",
    "rounds": ROUNDS,
    "report": "target_met: kpi_target_reached",
    "artifacts": {"exported": EXPORTED},
}
# The run job the next stage's class recorded: its starting checkpoint a URI under ``teacher``.
OLD_NEXT_SPEC = {"plan_id": "plan-1", "revision": 2, "workflow": "compress", "gear": "model_gear"}
OLD_NEXT_RESULT = {
    "status": "succeeded",
    "metrics": {METRIC: 0.76, "latency_ms": 12.5},
    "student": {"model_id": "student-b"},
    "checkpoint": "file:///objects/engine",
    "report": "int8 rung of student-b; fit ladder fp16 -> int8 (int8)",
}


def old_next_job(trained: str) -> dict[str, Any]:
    settings = {"deployment": DEPLOYMENT, "search_space": {"method": "catalog"}}
    job = {"revision": 2, "teacher": trained, "workflow": "compress", "settings": settings, "data": DATASETS}
    return {**SHARED, **job}


def stored(sessions: GearSessions, job_id: str, record: dict[str, Any]) -> None:
    """``record`` on disk exactly as given: the adapter runs on read only."""
    sessions._sessions.mkdir(parents=True, exist_ok=True)
    (sessions._sessions / f"{job_id}.json").write_text(json.dumps(record))


@pytest.fixture(scope="module")
def site(tmp_path_factory) -> ScriptedSite:
    return ScriptedSite(tmp_path_factory.mktemp("old-records") / "gears")


def test_a_run_job_recorded_before_the_envelope_is_read_with_its_keys(site):
    """Recovery: the first stage's old run job names its datasets ``data`` and no gear. Read, it
    has the envelope's keys (every role under ``datasets``: both groups are staged alike) and the
    gear of the folder that holds it; nothing else changes and the file is not rewritten."""
    sessions = GearSessions(site, "data_gear")
    record = {"job": OLD_FIRST_JOB, "state": SessionState.SUBMITTED}
    stored(sessions, "old-first", record)

    job = sessions._load("old-first")["job"]

    kept = {key: value for key, value in OLD_FIRST_JOB.items() if key != "data"}
    assert job == {**kept, "gear": "data_gear", "datasets": OLD_FIRST_JOB["data"], "heldout": {}}
    assert json.loads((sessions._sessions / "old-first.json").read_text()) == record


def test_an_old_session_requires_reapproval_before_staging(site, monkeypatch):
    sessions = GearSessions(site, "data_gear")
    stored(sessions, "old-resumed", {"job": OLD_FIRST_JOB, "state": SessionState.SUBMITTED})
    monkeypatch.setattr(
        sessions, "_opened", lambda *_: pytest.fail("opened a worker before checking version")
    )
    monkeypatch.setattr(sessions, "staged", lambda *_: pytest.fail("staged before checking version"))
    with pytest.raises(KhaiError, match="Reapprove") as error:
        sessions._run("old-resumed", sessions._load("old-resumed"))
    assert error.value.code == "workflow_mismatch"


def test_the_old_teacher_key_is_the_checkpoint_the_session_starts_from(site, monkeypatch, tmp_path):
    """Recovery: the next stage's old run job names its starting weights ``teacher`` (a file URI)
    where the envelope has ``checkpoint``; a resumed session stores that file as its starting
    checkpoint, as the old class did."""
    weights = tmp_path / "trained.pth"
    weights.write_text("trained weights")
    sessions = GearSessions(site, "model_gear")
    stored(sessions, "old-next", {"job": old_next_job(weights.as_uri()), "state": SessionState.SUBMITTED})
    fake_staging(monkeypatch, sessions)

    job = sessions._load("old-next")["job"]
    bound, providers = sessions._runner(job)
    spec = sessions.spec(job, Driver(bound, providers, object()))

    assert (job["checkpoint"], job["gear"], "teacher" in job) == (weights.as_uri(), "model_gear", False)
    assert site.providers.artifacts.path(spec["checkpoint"]).read_text() == "trained weights"
    assert (spec["gear"], spec["workflow"], sorted(spec["datasets"])) == (
        "model_gear",
        "compress",
        ["mining_pool", "proxy"],
    )


def test_an_old_result_with_rounds_is_read_under_the_header(site):
    """Recovery: a session that succeeded under the old class is polled now. Its result's
    top-level ``rounds`` are ``details.rounds``, the header names the gear and workflow of its run
    spec, it passes the step's result schema and the stage outcome is what it was."""
    sessions = GearSessions(site, "data_gear")
    record = {"job": OLD_FIRST_JOB, "spec": OLD_FIRST_SPEC, "state": SessionState.SUCCEEDED}
    stored(sessions, "old-done", {**record, "result": OLD_FIRST_RESULT})

    result = sessions.result("old-done")

    kept = {key: value for key, value in OLD_FIRST_RESULT.items() if key != "rounds"}
    assert result == {
        **kept,
        "schema_version": 1,
        "gear": "data_gear",
        "workflow": "deft_mining",
        "details": {"rounds": ROUNDS},
    }
    assert schema_issues(GEAR_RESULT_SCHEMA, result) == []
    outcome = stage_outcome(session_step(), result)
    assert outcome["signals"] == {"rounds": ROUNDS}
    assert outcome["artifacts"] == {"checkpoint": "file:///objects/best", "slots": {"exported": EXPORTED}}


def test_an_old_result_with_a_student_is_read_under_the_header(site):
    """Recovery: the old ``student.model_id`` is the header's ``model_id``, so the stage outcome
    still names the student."""
    sessions = GearSessions(site, "model_gear")
    record = {"job": old_next_job("file:///t.pth"), "spec": OLD_NEXT_SPEC, "state": SessionState.SUCCEEDED}
    stored(sessions, "old-student", {**record, "result": OLD_NEXT_RESULT})

    result = sessions.result("old-student")

    kept = {key: value for key, value in OLD_NEXT_RESULT.items() if key != "student"}
    assert result == {
        **kept,
        "schema_version": 1,
        "gear": "model_gear",
        "workflow": "compress",
        "model_id": "student-b",
    }
    assert schema_issues(GEAR_RESULT_SCHEMA, result) == []
    outcome = stage_outcome(session_step(), result)
    assert outcome["artifacts"] == {"student": "student-b", "checkpoint": "file:///objects/engine"}


def test_an_old_result_without_a_student_or_a_checkpoint_is_still_a_result(site):
    sessions = GearSessions(site, "model_gear")
    result = {"status": "succeeded", "metrics": {}, "student": None, "checkpoint": None}
    record = {"job": old_next_job("file:///t.pth"), "spec": OLD_NEXT_SPEC, "result": result}
    stored(sessions, "old-empty", {**record, "state": SessionState.SUCCEEDED})

    read = sessions.result("old-empty")

    assert ("student" in read, read.get("model_id")) == (False, None)
    assert schema_issues(GEAR_RESULT_SCHEMA, read) == []


def test_a_record_of_today_is_read_as_it_is(site):
    sessions = GearSessions(site, "data_gear")
    job = {**request(site, gear="hpo_gear", workflow="hpo"), "config": {}, "heldout": {}}
    named = {"gear": "hpo_gear", "workflow": "hpo"}
    result = {"schema_version": 1, "status": "succeeded", **named, "metrics": {}}
    record = {"job": job, "spec": named, "state": SessionState.SUCCEEDED}
    stored(sessions, "today", {**record, "result": result})

    assert sessions._load("today") == {**copy.deepcopy(record), "result": result}


# --- a workflow's result decision: one decide Job of the ended run

RESULT_FLOW = "toy_result_flow"
DECIDE = "decide"


def result_request(site: ScriptedSite, **fields: Any) -> dict[str, Any]:
    """``request`` on the toy gear's ``toy_result_flow`` (its ``result: toy.result``)."""
    return request(site, gear=TOY, workflow=RESULT_FLOW, **fields)


def scripted_result(monkeypatch, decision: Any, reason: str = "scripted result") -> list:
    """A scripted ``decide`` answer for the toy result decision; returns the list its inputs land in."""
    inputs = []

    def answer(client, options):
        inputs.append(options["input"])
        return {"decision": decision, "reason": reason}

    monkeypatch.setitem(ANSWERS, DECIDE, answer)
    return inputs


def test_a_result_decision_gives_details_and_report(tmp_path, toy_declared, monkeypatch):
    """``toy.result`` answers ``{"result": {"details", "report"}}``: those parts replace the
    engine's defaults; metrics, checkpoint and artifacts stay the run's."""
    site = toy_site(tmp_path / "gears", toy_document())
    inputs = scripted_result(
        monkeypatch, {"schema_version": 1, "result": {"details": {"choice": "left"}, "report": "toy says"}}
    )

    record = run_session(GearSessions(site, TOY), result_request(site))

    assert record["state"] == SessionState.SUCCEEDED, record.get("error")
    result = record["result"]
    assert (result["details"], result["report"]) == ({"choice": "left"}, "toy says")
    assert (result["metrics"], result["checkpoint"]) == ({}, site.start["uri"])
    assert site.ran[-1] == DECIDE
    [given] = inputs
    assert (given["gear"], given["workflow"], given["schema_version"]) == (TOY, RESULT_FLOW, 1)
    assert given["run"]["status"] == "succeeded"
    assert set(given["run"]) == {
        "status", "stop_reason", "stop_cause", "metrics", "checkpoint", "report", "artifacts"
    }
    assert given["steps"] and given["steps"][0]["id"] == "toy_check"
    assert given["decisions"] == [] and given["documents"] == {}


def test_a_result_decision_gives_model_id_and_a_checkpoint_reference(
    tmp_path, toy_declared, monkeypatch
):
    """``model_id`` joins the result and a ``checkpoint`` given as an artifact reference resolves
    through the run's artifact store to the verified file URI."""
    site = toy_site(tmp_path / "gears", toy_document())
    trained = site.providers.artifacts.put_json({"weights": "trained"}, "model-checkpoint")
    scripted_result(
        monkeypatch,
        {"schema_version": 1, "result": {"model_id": "toy-student", "checkpoint": trained}},
    )

    record = run_session(GearSessions(site, TOY), result_request(site))

    assert record["state"] == SessionState.SUCCEEDED, record.get("error")
    assert record["result"]["model_id"] == "toy-student"
    assert record["result"]["checkpoint"] == site.providers.artifacts.path(trained).as_uri()


def test_a_result_decisions_no_result_fails_the_session_with_its_reason(
    tmp_path, toy_declared, monkeypatch
):
    scripted_result(monkeypatch, {"schema_version": 1, "no_result": "nothing improved"}, "no result")
    site = toy_site(tmp_path / "gears", toy_document())

    record = run_session(GearSessions(site, TOY), result_request(site))

    assert (record["state"], record["error"]) == (SessionState.FAILED, "nothing improved")
    assert "result" not in record


def test_a_pending_result_decision_is_refused(tmp_path, toy_declared, monkeypatch):
    """A result decision never asks: a ``pending`` fails the session."""
    pending = {
        "point": "toy_result",
        "question": "which?",
        "answer_schema": {"type": "object"},
        "recommendation": {},
    }
    monkeypatch.setitem(ANSWERS, DECIDE, lambda client, options: {"pending": pending})
    site = toy_site(tmp_path / "gears", toy_document())

    record = run_session(GearSessions(site, TOY), result_request(site))

    assert record["state"] == SessionState.FAILED
    assert "never asks" in record["error"]


def test_a_result_part_the_contract_does_not_name_is_refused(tmp_path, toy_declared, monkeypatch):
    scripted_result(monkeypatch, {"schema_version": 1, "result": {"surprise": 1}})
    site = toy_site(tmp_path / "gears", toy_document())

    record = run_session(GearSessions(site, TOY), result_request(site))

    assert record["state"] == SessionState.FAILED
    assert "unknown result part" in record["error"] and "surprise" in record["error"]


def test_details_the_result_schema_refuses_fail_the_session(tmp_path, toy_declared, monkeypatch):
    """``details`` the gear's ``result`` schema refuses fail the session as the default path's do."""
    needs_notes = {"type": "object", "required": ["notes"]}
    scripted_result(monkeypatch, {"schema_version": 1, "result": {"details": {"other": 1}}})
    site = toy_site(tmp_path / "gears", toy_document(needs_notes))

    record = run_session(GearSessions(site, TOY), result_request(site))

    assert record["state"] == SessionState.FAILED
    assert record["error"].startswith("Invalid toy_gear session result: details: ")


def test_a_failed_run_still_asks_the_result_decision(tmp_path, toy_declared, monkeypatch):
    """The run's end is terminal whatever it is: a failed run asks the decision too, and its
    ``no_result`` fails the session with the reason the decision gives."""
    site = toy_site(tmp_path / "gears", toy_document())
    sessions = GearSessions(site, TOY)
    inputs = scripted_result(monkeypatch, {"schema_version": 1, "no_result": "run failed"})
    run = ended_run(
        "failed", "step toy_check failed: toy broke", [("toy_check", "inspect.pool.remaining", "final")]
    )
    results = {"toy_check": {"schema_version": 1}}
    bound = ended(sessions, run, results)
    spec = {"gear": TOY, "workflow": RESULT_FLOW, "kpi": KPI, "checkpoint": site.start, "settings": {}}
    record = session_record(result_request(site), spec)
    finished = EndedRun(record, run, bound.runner, lambda ended: run_parts(ended, bound, site.context))

    with pytest.raises(NoResult, match="run failed"):
        session_result(finished, bound, site.context, site.context.offers)

    assert inputs[0]["run"]["status"] == "failed"
    assert inputs[0]["run"]["stop_cause"] == "step toy_check failed: toy broke"


def test_a_repeated_finished_asks_the_same_result_decision_job(
    tmp_path, toy_declared, monkeypatch
):
    """Crash/resume safety: the result decision Job is keyed by the session's run, so asking
    ``finished`` again for the same ended run submits the same Job (the worker re-attaches it)."""
    site = toy_site(tmp_path / "gears", toy_document())
    sessions = GearSessions(site, TOY)
    submissions = []
    original = ScriptedOperations.run

    def recording(self, submission, job):
        if job.payload["operation"] == DECIDE:
            submissions.append((submission.scope.run_id, submission.step_id))
        return original(self, submission, job)

    monkeypatch.setattr(ScriptedOperations, "run", recording)
    scripted_result(monkeypatch, {"schema_version": 1, "result": {"details": {}}})
    job = result_request(site)
    sessions.submit("plan-1.1.session", job)
    deadline = time.monotonic() + WAIT_SECONDS
    while not sessions.status("plan-1.1.session").state.terminal:
        assert time.monotonic() < deadline
        time.sleep(POLL_SECONDS)
    record = sessions._load("plan-1.1.session")
    assert record["state"] == SessionState.SUCCEEDED, record.get("error")
    bound, _ = sessions._runner(record["job"])
    run = bound.runner.runs.get(record["run_id"])
    ended = EndedRun(record, run, bound.runner, lambda ended: run_parts(ended, bound, site.context))

    session_result(ended, bound, site.context, site.context.offers)
    session_result(ended, bound, site.context, site.context.offers)

    assert len(submissions) == 3  # the session's own plus the two repeated asks
    assert len(set(submissions)) == 1  # one Job key: the run's
