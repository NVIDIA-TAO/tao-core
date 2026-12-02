# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflows composed from the user's ask (``planner.compose``), their plan profile (``Workflow.profile``),
and plans that run one: a gap analysis only, or training only on the user's own training set."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import TEACHER_B, Harness, judgment, task, teacher

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import KhaiError, ValidationError
from khai.harness.cv.data_gear import DataGearSession, DataGearSessions, _staged_role, run_job
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.loop.service import _deliver_files
from khai.harness.cv.planner.compose import compose
from khai.harness.cv.recipes import StageInputs
from khai.harness.cv.registries.workflows import PlanProfile, resolve_workflow
from khai.harness.cv.runner.results import ResultScope, run_result, training_of
from khai.harness.cv.task import PlanCompiler

GAP_ANALYSIS = {"evaluate": True, "analyze": True}
TRAINING = {"train": "training"}
TRAINING_DATA = {role: f"s3://data/{role}" for role in ("proxy", "training", "benchmark")}


def training_only(**changes):
    """A request for training only on the user's own training set: no mining pool, no deployment."""
    value = task(**{"workflow": {"intent": TRAINING}, "data": dict(TRAINING_DATA), **changes})
    del value["deployment"]
    return value


# --- composing


@pytest.mark.parametrize(
    "intent, sections, roles",
    [
        (GAP_ANALYSIS, {"baseline": ["evaluate"], "round": [], "final": ["analyze"]}, ["proxy"]),
        (TRAINING, {"baseline": [], "round": ["train"], "final": []}, ["proxy", "training"]),
        (
            {"train": "training", "evaluate_after_train": True, "epochs": 3},
            {"baseline": [], "round": ["train", "evaluate"], "final": []},
            ["proxy", "training"],
        ),
        (
            {"train": "training", "keep": "better"},
            {"baseline": ["evaluate"], "round": ["train", "evaluate", "keep_best"], "final": []},
            ["proxy", "training"],
        ),
        (
            {"analyze": True, "train": "training"},
            {"baseline": ["evaluate"], "round": ["train"], "final": ["analyze"]},
            ["proxy", "training"],
        ),
    ],
)
def test_each_ask_composes_a_workflow_the_validator_accepts(intent, sections, roles):
    config = compose(intent)
    workflow = resolve_workflow(config)

    assert {part: [step["step"] for step in config[part]] for part in sections} == sections
    assert list(workflow.dataset_roles) == roles
    assert workflow.id.startswith("user_") and workflow.id == compose(dict(intent))["id"]
    assert workflow.rounds({}) == (1 if sections["round"] else 0)


def test_the_epochs_of_the_ask_set_the_training_step():
    (train,) = compose({"train": "training", "epochs": 3})["round"]

    assert (train["epochs"], train["data"], train["validate_on"]) == (3, "training", "proxy")


@pytest.mark.parametrize(
    "intent, issue",
    [
        ({}, "asks for no step"),
        ({"evaluate": False}, "asks for no step"),
        ({"evaluate_after_train": True}, "only with train"),
        ({"evaluate": True, "keep": "better"}, "only with train"),
        ({"evaluate": True, "epochs": 3}, "only with train"),
        ({"train": "pool"}, "workflow/intent"),
        ({"mine": True}, "workflow/intent"),
    ],
)
def test_an_ask_that_composes_nothing_valid_is_refused_with_the_reason(intent, issue):
    with pytest.raises(ValidationError) as refused:
        compose(intent)

    assert refused.value.code == "invalid_intent"
    assert any(issue in text for text in refused.value.detail["issues"])


def test_the_profile_keeps_the_deft_loop_and_lets_other_workflows_only_finish():
    deft = resolve_workflow("deft_mining").profile()
    gap = resolve_workflow(compose(GAP_ANALYSIS)).profile()
    trained = resolve_workflow(compose(TRAINING)).profile()
    better = resolve_workflow(compose({"train": "training", "keep": "better"})).profile()

    assert deft == PlanProfile(
        ("deployment", "kpi_target"),
        ("propose", "model-gear", "finish"),
        ("checkpoint", "training_artifacts", "gap_report"),
        ("candidate_found", "exhausted"),
    )
    assert gap == PlanProfile(("kpi_target",), ("finish",), ("gap_report",), ("completed",))
    assert trained == PlanProfile(
        ("kpi_target",), ("finish",), ("checkpoint", "training_artifacts"), ("completed",)
    )
    assert better.ends_as == ("candidate_found", "exhausted")
    assert resolve_workflow("deft_mining").mines() and not resolve_workflow(compose(TRAINING)).mines()


# --- planning


def test_the_site_defaults_replace_the_intent_with_its_composed_workflow(harness):
    completed = SiteDefaults().complete(task(workflow={"intent": GAP_ANALYSIS}), harness.context)

    assert completed.task["workflow"] == compose(GAP_ANALYSIS)
    composed = [line for line in completed.applied if line.startswith("workflow = ")]
    assert len(composed) == 1 and "composed from the intent" in composed[0]


def test_a_training_only_plan_needs_no_deployment_or_mining_pool_and_shows_what_it_delivers(harness):
    draft = PlanCompiler(harness.context).draft(training_only())

    assert draft["task"]["workflow"]["id"] == compose(TRAINING)["id"]
    assert draft["first_gears"]["workflow"] == compose(TRAINING)
    loop = draft["summary"]["loop"]
    assert (loop["delivers"], loop["ends_as"]) == (["checkpoint", "training_artifacts"], ["completed"])
    assert "deployment" not in draft["summary"]["execution_constraints"]


def test_the_deft_loop_still_needs_a_deployment(harness):
    value = task()
    del value["deployment"]

    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).draft(value)

    assert any(issue.startswith("deployment:") for issue in refused.value.detail["issues"])


def test_the_planning_catalog_lists_the_steps_and_the_intent_agents_compose_from(harness):
    planning = PlanCompiler(harness.context).input_requirements()

    steps = {step["id"] for step in planning["steps"]}
    assert {"evaluate", "train", "keep_best", "analyze", "mine"} <= steps
    assert "distill" not in steps  # a Model Gear step: not in a plan's Data Gear
    assert set(planning["workflow_intent"]["properties"]) >= {"evaluate", "analyze", "train"}
    deft = next(row for row in planning["workflows"] if row["id"] == "deft_mining")
    assert deft["plan"]["actions"] == ["propose", "model-gear", "finish"]


# --- the session


def host_binding():
    return SimpleNamespace(binding=SimpleNamespace(config={}, spec=SimpleNamespace(manifest={})))


def test_the_session_runs_the_plans_composed_workflow_without_the_mining_checks(harness, tmp_path):
    gears = PlanCompiler(harness.context).draft(training_only())["first_gears"]
    envelope = DataGearSession().job(StageInputs(gears, host_binding(), tmp_path, "plan-1", 1), {})
    unknown_mining = {"name": "uncertainty", "params": {}}  # the DEFT loop refuses it; this run never mines
    envelope["request"]["data_gear"]["methods"]["mining"] = unknown_mining

    job = run_job(envelope)

    assert envelope["request"]["data_gear"]["workflow"] == compose(TRAINING)
    assert "deployment" not in envelope["request"]
    assert (job["workflow"], job["deployment"]) == (compose(TRAINING), None)


def test_a_session_request_without_a_workflow_runs_deft_mining(harness, tmp_path):
    gears = PlanCompiler(harness.context).draft(task())["first_gears"]
    envelope = DataGearSession().job(StageInputs(gears, host_binding(), tmp_path, "plan-1", 1), {})
    del envelope["request"]["data_gear"]["workflow"]

    assert run_job(envelope)["workflow"] == "deft_mining"
    envelope["request"]["data_gear"]["methods"]["mining"] = {"name": "uncertainty", "params": {}}
    with pytest.raises(KhaiError):
        run_job(envelope)


def test_the_session_gives_the_run_a_custom_workflows_config_by_its_sha256(harness):
    sessions = DataGearSessions.__new__(DataGearSessions)
    sessions._site = SimpleNamespace(context=harness.context)
    config = compose(TRAINING)

    sources = sessions.workflow_sources({"workflow": config})

    assert sources.configs == {resolve_workflow(config).sha256: config}
    assert sessions.workflow_sources({"workflow": "deft_mining"}).configs is None


# --- the run's result


CANDIDATE = {"sha256": "c" * 64, "uri": "u://trained", "schema": "model-checkpoint"}
START = {"sha256": "s" * 64, "uri": "u://start", "schema": "model-checkpoint"}


def finished_run(components):
    return {
        "id": "run-1",
        "status": "succeeded",
        "reason": "graph_completed",
        "graph": {
            "steps": [{"id": key, "part": "round", "component": value} for key, value in components.items()]
        },
        "steps": {key: {"status": "completed"} for key in components},
    }


def scope():
    return ResultScope({}, "task", None, defaults=load_cv_defaults())


def test_a_training_only_run_reports_its_trained_checkpoint_and_stops():
    results = {"i1_train": {"checkpoint": CANDIDATE, "artifacts": {}, "provenance": {}}}

    result = run_result(results, finished_run({"i1_train": "train.m"}), scope())

    assert (result["best_checkpoint"], result["metrics"], result["outcome"]) == (CANDIDATE, {}, "stop")


def test_a_trained_checkpoint_reports_its_own_evaluation_not_the_baselines():
    evaluation = {"metrics": {"miou": 0.9}, "provenance": {"dataset_role": "proxy", "checkpoint": CANDIDATE}}
    results = {
        "baseline": {"metrics": {"miou": 0.5}, "provenance": {"dataset_role": "proxy", "checkpoint": START}},
        "i1_train": {"checkpoint": CANDIDATE, "provenance": {}},
        "i1_evaluate": evaluation,
    }
    components = {"baseline": "evaluate.m", "i1_train": "train.m", "i1_evaluate": "evaluate.m"}

    result = run_result(results, finished_run(components), scope())

    assert (result["best_checkpoint"], result["metrics"]) == (CANDIDATE, {"task": {"miou": 0.9}})
    assert result["baseline_metrics"] == {"task": {"miou": 0.5}}


def test_an_ask_without_training_may_give_the_training_fields_at_the_value_that_asks_for_nothing():
    """The agent may fill every field: ``evaluate_after_train: false`` and ``keep: trained`` ask for
    nothing."""
    neutral = {**GAP_ANALYSIS, "train": "none", "evaluate_after_train": False, "keep": "trained"}

    assert compose(neutral) == compose(GAP_ANALYSIS)


# --- the plan


def test_a_training_only_plan_may_only_finish_and_ends_completed(tmp_path):
    """On the scripted backend (its recipes read a mining pool, so the request gives one the workflow
    does not read)."""
    harness = Harness(tmp_path)
    plan_id = harness.create(training_only(data={**TRAINING_DATA, "mining_pool": "s3://data/mining_pool"}))
    status = harness.reconcile_until_decision(plan_id)
    proposal = {"judgment": judgment(status), "gears": teacher(TEACHER_B), "reason": "another teacher"}

    with pytest.raises(ValidationError) as refused:
        harness.service.propose("propose-1", plan_id, proposal)
    assert (refused.value.code, list(refused.value.detail["actions"])) == ("action_not_allowed", ["finish"])
    exhausted = {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
    with pytest.raises(ValidationError) as refused:
        harness.service.finish("finish-1", plan_id, exhausted)
    assert list(refused.value.detail["ends_as"]) == ["completed"]

    finished = harness.service.finish("finish-2", plan_id, {**exhausted, "kind": "completed"})

    assert finished["status"] == "completed"
    assert harness.service.status(plan_id)["next"] == "done"
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert card["workflow"] == compose(TRAINING)["id"]
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    assert record["header"]["stop"]["case"] == "completed"


def test_a_gap_analysis_only_plan_delivers_its_report_and_no_model(tmp_path):
    """The best Data Gear checkpoint is the start checkpoint: a workflow that trains nothing delivers no
    model, even when that checkpoint is a local file."""
    harness = Harness(tmp_path)
    request = task(**{"workflow": {"intent": GAP_ANALYSIS}})
    del request["deployment"]
    plan_id = harness.create(request)
    status = harness.reconcile_until_decision(plan_id)
    weights = tmp_path / "work" / plan_id / "attempt-1" / "data" / "train" / "model.ckpt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"weights")

    finished = harness.service.finish(
        "finish-1", plan_id, {"kind": "completed", "judgment": judgment(status), "reason": "done"}
    )

    assert finished["delivery"]["model"] is None
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert (card["file"], card["sha256"]) == (None, None)
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    headline = record["header"]["headline"]
    assert (headline["end_is"], headline["start"]) == ("start", headline["end"])


def test_a_deft_plan_cannot_end_completed(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)

    with pytest.raises(ValidationError) as refused:
        harness.service.finish(
            "finish-1", plan_id, {"kind": "completed", "judgment": judgment(status), "reason": "done"}
        )

    assert refused.value.code == "action_not_allowed"


@pytest.mark.parametrize(
    "workflow, staged",
    [
        (compose(TRAINING), {"proxy", "training", "benchmark"}),
        ("deft_mining", {"proxy", "mining_pool", "benchmark"}),
    ],
)
def test_the_session_stages_only_the_roles_its_workflow_reads_and_the_sealed_benchmark(workflow, staged):
    """A training set taken from the mining pool (plan-d0af5f5d48a2) overlaps the pool; training only never
    reads the pool, so the pool is not staged and not checked against the training set."""
    data = {role: {"uri": f"s3://data/{role}"} for role in ("proxy", "training", "mining_pool", "benchmark")}
    flow = resolve_workflow(workflow)

    assert {role for role, value in data.items() if _staged_role(flow, role, value)} == staged


def test_the_delivery_copies_the_training_files_and_the_gap_report(tmp_path):
    made = tmp_path / "made"
    made.mkdir()
    (made / "training.json").write_text("{}")
    (made / "report.json").write_text("{}")
    artifacts = {
        "training/training.json": (made / "training.json").as_uri(),
        "training/resume.ckpt": "s3://elsewhere/resume.ckpt",  # not a local file: not copied
        "gap_report": (made / "report.json").as_uri(),
    }

    files = _deliver_files(tmp_path / "delivery", artifacts)

    assert files == {"gap_report": "gap_report.json", "training/training.json": "training/training.json"}
    assert (tmp_path / "delivery" / "training" / "training.json").is_file()


def test_the_training_files_are_those_of_the_training_that_made_the_delivered_checkpoint():
    """A DEFT run trains every round; the kept checkpoint may be an earlier round's."""
    earlier = {"checkpoint": CANDIDATE, "artifacts": {"training.json": START}}
    results = {"i1_train": earlier, "i2_train": {"checkpoint": START, "artifacts": {}}}
    run = finished_run({"i1_train": "train.m", "i2_train": "train.m"})

    assert training_of(results, run, CANDIDATE) is earlier
    assert training_of(results, run, {"sha256": "0" * 64}) is None
