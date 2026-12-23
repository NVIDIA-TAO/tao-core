# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflows composed from the user's ask (``planner.compose``), their plan profile (``Workflow.profile``),
and plans that run one: a gap analysis only, training only on the user's own training set, or mining
near the found failures.

The plan policy stays the command authority here: a workflow whose profile judges no candidate compiles
to a task plan — the DEFT commands (``propose``, ``finish``) are refused ``not_an_optimize_plan`` and the
plan ends ``completed`` through ``close``. A judged profile under a task loop is refused at compile
time (``invalid_task``): it could never end.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from harness_support import SCENARIO, TASK_PROFILES, TEACHER_B, Harness, judgment, task, teacher

from khai.core.cv.container import JobState, JobStatus
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.errors import ConflictError, KhaiError, ValidationError
from khai.harness.cv.defaults import SiteDefaults
from khai.harness.cv.execution.fake import ScriptedExecution
from khai.harness.cv.loop.service.delivery import _deliver_files
from khai.harness.cv.planner import compose as compose_module
from khai.harness.cv.planner.compose import compose
from khai.harness.cv.recipes import GearSession, StageInputs
from khai.harness.cv.registries.catalog import entries
from khai.harness.cv.registries.workflows import PlanProfile, resolve_workflow
from khai.harness.cv.runner.results import ResultScope, run_result, training_of
from khai.harness.cv.sessions import build
from khai.harness.cv.sessions.build import Driver, _read_by
from khai.harness.cv.sessions.sessions import GearSessions
from khai.harness.cv.task import PlanCompiler, PlanHeader

GAP_ANALYSIS = {"evaluate": True, "analyze": True}
TRAINING = {"train": "training"}
TRAINING_DATA = {role: f"s3://data/{role}" for role in ("proxy", "training", "benchmark")}
NO_TARGET = {"objectives": [{"metric": "miou"}]}
DEPLOYMENT_SETTINGS = {"deployment": {"$type": "deployment"}}
DEPLOYMENT = {"device": "jetson-agx-orin", "runtime": "trt", "precision": "fp16"}
# A recorded gap report (the Mask Grounding DINO analyzer's): nine failure groups of three kinds
GAP_REPORT = Path(__file__).resolve().parents[2] / "system" / "cv" / "fixtures" / "referring_analysis.json"


def without_target(intent, **changes):
    """A request for ``intent`` whose KPI names a metric but no target, with no deployment."""
    value = task(**{"workflow": {"intent": intent}, "kpi": NO_TARGET, **changes})
    del value["deft_mining"], value["deployment"], value["methods"]
    return value


def training_only(**changes):
    """A request for training only on the user's own training set: no mining pool, no deployment."""
    return without_target(TRAINING, **{"data": dict(TRAINING_DATA), **changes})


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
        (
            {"evaluate": True, "analyze": True, "mine": True},
            {"baseline": ["evaluate"], "round": ["analyze", "route", "mine"], "final": []},
            ["mining_pool", "proxy"],  # the benchmark is an optional role, not one it reads
        ),
        (
            {"mine": True, "mine_kinds": ["missing_object"]},
            {"baseline": ["evaluate"], "round": ["analyze", "route", "mine"], "final": []},
            ["mining_pool", "proxy"],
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
    evaluations = [step for part in sections for step in config[part] if step["step"] == "evaluate"]
    assert all(step["stop_at_kpi"] is False for step in evaluations)  # a target is reported, never stopped at


def test_the_epochs_of_the_ask_set_the_training_step():
    (train,) = compose({"train": "training", "epochs": 3})["round"]

    assert (train["epochs"], train["data"], train["validate_on"]) == (3, "training", "proxy")


def test_a_mining_ask_marks_the_benchmark_optional_and_keeps_it_out_of_the_mine():
    config = compose({"mine": True})
    workflow = resolve_workflow(config)

    assert config["optional_roles"] == ["benchmark"]
    assert list(workflow.required_roles) == ["mining_pool", "proxy"]
    mine = next(step for step in config["round"] if step["step"] == "mine")
    assert mine["heldout"] == []  # staging holds the sealed benchmark out of the pool by itself


@pytest.mark.parametrize(
    "intent, steps, settings",
    [
        ({"export": True}, ["export"], {}),
        ({"compile": True}, ["export", "compile"], DEPLOYMENT_SETTINGS),
        ({"measure": True}, ["export", "compile", "check_deployment"], DEPLOYMENT_SETTINGS),
        # each intent implies the earlier ones; combined asks take the strongest
        ({"export": True, "compile": True}, ["export", "compile"], DEPLOYMENT_SETTINGS),
        (
            {"export": True, "compile": True, "measure": True},
            ["export", "compile", "check_deployment"],
            DEPLOYMENT_SETTINGS,
        ),
    ],
)
def test_a_deployment_ask_composes_the_data_free_chain(intent, steps, settings):
    """The deployment intents compose the catalog's export → compile → check_deployment chain:
    data-free baseline steps fed by the bound checkpoint, reading no dataset role, with the
    run's ``deployment`` filling the deploy steps' deployment-typed options."""
    config = compose(intent)
    workflow = resolve_workflow(config)

    assert [step["step"] for step in config["baseline"]] == steps
    assert (config["round"], config["rounds"], config["final"]) == ([], 0, [])
    assert config.get("settings", {}) == settings
    assert list(workflow.dataset_roles) == []
    assert workflow.id.startswith("user_") and workflow.id == compose(dict(intent))["id"]


def test_a_deployment_ask_may_read_the_requests_staged_inputs():
    config = compose({"measure": True}, inputs={"students": {"uri": "s3://i", "sha256": "0" * 64}})

    assert [step["step"] for step in config["baseline"]] == ["export", "compile", "check_deployment"]


def test_a_deployment_ask_the_catalog_cannot_reach_is_refused_naming_it(monkeypatch):
    """No chain: the catalog lacks the level's step, or none reaches its operations."""
    catalog = dict(catalog_steps())
    del catalog["check_deployment"]
    monkeypatch.setattr(compose_module, "catalog_steps", lambda: catalog)
    with pytest.raises(ValidationError) as refused:
        compose({"measure": True})

    assert refused.value.code == "invalid_intent"
    assert any("check_deployment" in issue for issue in refused.value.detail["issues"])

    monkeypatch.undo()
    monkeypatch.setattr(compose_module, "data_free_chain", lambda *args: None)
    with pytest.raises(ValidationError) as refused:
        compose({"measure": True})

    assert refused.value.code == "invalid_intent"
    assert any("no data-free chain" in issue for issue in refused.value.detail["issues"])


@pytest.mark.parametrize(
    "intent, issue",
    [
        ({}, "asks for no step"),
        ({"evaluate": False}, "asks for no step"),
        ({"export": False}, "asks for no step"),
        ({"evaluate_after_train": True}, "only with train"),
        ({"evaluate": True, "keep": "better"}, "only with train"),
        ({"evaluate": True, "epochs": 3}, "only with train"),
        ({"mine_kinds": ["missing_object"]}, "only with mine"),
        ({"analyze": True, "mine_kinds": ["missing_object"]}, "only with mine"),
        ({"train": "pool"}, "workflow/intent"),
        ({"mine": True, "train": "training"}, "deft_mining"),  # mining to train on is the DEFT loop
        # the deployment intents read no dataset: they never combine with the data steps
        ({"export": True, "evaluate": True}, "evaluate: not with export"),
        ({"compile": True, "analyze": True}, "analyze: not with compile"),
        ({"measure": True, "mine": True}, "mine: not with measure"),
        ({"measure": True, "train": "training"}, "train: not with measure"),
        ({"export": True, "train": "training"}, "train: not with export"),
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
    mined = resolve_workflow(compose({"mine": True})).profile()

    # the DEFT loop's mined samples are its training data, not a delivery; only a mining-only
    # workflow delivers a selection
    assert deft == PlanProfile(
        ("deployment", "kpi_target"),
        ("propose", "model-gear", "finish"),
        ("checkpoint", "training_artifacts", "gap_report"),
        ("candidate_found", "exhausted"),
    )
    assert gap == PlanProfile((), ("finish",), ("gap_report",), ("completed",))
    assert trained == PlanProfile((), ("finish",), ("checkpoint", "training_artifacts"), ("completed",))
    assert mined == PlanProfile((), ("finish",), ("gap_report", "mined_selection"), ("completed",))
    assert (better.requires, better.ends_as) == (("kpi_target",), ("candidate_found", "exhausted"))
    assert resolve_workflow("deft_mining").mines() and not resolve_workflow(compose(TRAINING)).mines()


# --- planning


def test_the_site_defaults_replace_the_intent_with_its_composed_workflow(harness):
    completed = SiteDefaults().complete(task(workflow={"intent": GAP_ANALYSIS}), harness.context)

    assert completed.task["workflow"] == compose(GAP_ANALYSIS)
    composed = [line for line in completed.applied if line.startswith("workflow = ")]
    assert len(composed) == 1 and "composed from the intent" in composed[0]


def test_a_measure_intent_drafts_a_deployment_check_without_data(harness):
    """End to end: ``task_draft`` of ``workflow: {intent: {measure: true}}`` with a deployment and
    no data composes the export → compile → check chain the deployment fills, and drafts."""
    request = without_target({"measure": True}, data={})
    request["deployment"] = DEPLOYMENT

    draft = PlanCompiler(harness.context).draft(request)

    composed = draft["task"]["workflow"]
    assert [step["step"] for step in composed["baseline"]] == ["export", "compile", "check_deployment"]
    assert composed["settings"] == DEPLOYMENT_SETTINGS
    assert draft["task"]["deployment"] == DEPLOYMENT and not draft["task"].get("data")
    assert draft["summary"]["targets"] == {}


def test_a_training_only_plan_needs_no_deployment_or_mining_pool_and_shows_what_it_delivers(harness):
    draft = PlanCompiler(harness.context).draft(training_only())

    assert draft["task"]["workflow"]["id"] == compose(TRAINING)["id"]
    assert draft["first_gears"]["workflow"] == compose(TRAINING)  # the gears name its id
    loop = draft["summary"]["loop"]
    assert (loop["delivers"], loop["ends_as"]) == (["checkpoint", "training_artifacts"], ["completed"])
    assert "deployment" not in draft["summary"]["execution_constraints"]


@pytest.mark.parametrize(
    "intent, data",
    [
        ({"evaluate": True}, {"proxy": "s3://data/proxy"}),
        (GAP_ANALYSIS, {"proxy": "s3://data/proxy"}),
        (TRAINING, {"proxy": "s3://data/proxy", "training": "s3://data/training"}),
    ],
)
def test_a_plan_that_judges_nothing_needs_no_kpi_target_and_only_the_datasets_it_reads(harness, intent, data):
    draft = PlanCompiler(harness.context).draft(without_target(intent, data=data))

    assert set(draft["task"]["data"]) == set(data)
    assert draft["summary"]["targets"] == {}
    assert "deployment" not in draft["summary"]


def test_a_plan_that_judges_nothing_may_leave_the_kpi_out(harness):
    request = without_target(GAP_ANALYSIS, data={"proxy": "s3://data/proxy"})
    del request["kpi"]

    draft = PlanCompiler(harness.context).draft(request)

    assert draft["summary"]["targets"] == {}
    assert all(objective.get("target") is None for objective in draft["task"]["kpi"]["objectives"])


def test_a_judged_workflow_under_a_task_loop_is_refused_at_compile_time(harness):
    """``keep: better`` needs a KPI target or guard, which makes the plan an optimize one; without
    either the pair is impossible — the plan could never end the candidate the workflow judges."""
    request = without_target({"train": "training", "keep": "better"}, data=dict(TRAINING_DATA))

    with pytest.raises(ValidationError) as refused:
        PlanCompiler(harness.context).check(request)

    assert refused.value.code == "invalid_task"
    assert any("needs an optimize plan" in issue for issue in refused.value.detail["issues"])


@pytest.mark.parametrize(
    "budget, filled",
    [
        (None, 'budget = {"gpu_hours": 200, "wall_clock_s": 360000}'),
        ({"wall_clock_s": 600}, "budget.gpu_hours = 200"),
    ],
)
def test_a_plan_without_gpu_hours_gets_the_planners_default_budget(harness, budget, filled):
    request = without_target(GAP_ANALYSIS, data={"proxy": "s3://data/proxy"})
    del request["budget"]
    if budget is not None:
        request["budget"] = budget

    draft = PlanCompiler(harness.context).draft(request)

    assert draft["task"]["budget"]["gpu_hours"] == 200
    assert [line for line in draft["defaults_applied"] if line.startswith("budget")] == [
        f"{filled} (planner.budget)"
    ]


def test_a_deft_plan_without_a_kpi_is_asked_for_a_target(harness):
    """No KPI means a task plan: the draft asks for the target, and the compile refuses the pair —
    the DEFT loop's judged profile cannot end one (``invalid_task``)."""
    request = task()
    del request["kpi"]
    compiler = PlanCompiler(harness.context)
    draft = compiler.draft(request)

    assert any(item["field"].startswith("kpi.objectives") for item in draft["missing"])
    with pytest.raises(ValidationError) as refused:
        compiler.compile(request, draft["digest"], PlanHeader("plan-1", "2026-10-22T00:00:00Z"))
    assert any("KPI target or guard" in issue for issue in refused.value.detail["issues"])


def test_a_null_deployment_counts_as_left_out(harness):
    """The agent writes "no deployment" as ``deployment: null``: training only drafts without one, and
    the DEFT loop's draft reports it missing and its compile refuses (``invalid_task``)."""
    draft = PlanCompiler(harness.context).draft({**training_only(), "deployment": None})

    assert "deployment" not in draft["task"] and "deployment" not in draft["summary"]

    compiler = PlanCompiler(harness.context)
    request = task(deployment=None)
    draft = compiler.draft(request)
    assert [field["field"] for field in draft["missing"]] == ["deployment"]
    with pytest.raises(ValidationError) as refused:
        compiler.compile(request, draft["digest"], PlanHeader("plan-1", "2026-10-22T00:00:00Z"))
    assert any(issue.startswith("deployment:") for issue in refused.value.detail["issues"])


@pytest.mark.parametrize(
    "workflow, roles, conditional",
    [
        ({"intent": GAP_ANALYSIS}, ["proxy"], []),
        ({"intent": TRAINING}, ["proxy", "training"], []),
        ("deft_mining", ["mining_pool", "proxy"], ["benchmark"]),
    ],
)
def test_a_data_root_fills_only_the_roles_the_workflow_reads(harness, workflow, roles, conditional):
    partial = task(workflow=workflow, data_root="s3://root/")
    del partial["data"]

    completed = SiteDefaults().complete(partial, harness.context)

    assert completed.task["data"] == {
        **{role: f"s3://root/{role}" for role in roles},
        **{
            role: {"uri": f"s3://root/{role}", "if_present": True}
            for role in conditional
        },
    }
    assert sorted(line.split(" ")[0] for line in completed.applied if line.startswith("data.")) == [
        f"data.{role}" for role in sorted(roles + conditional)
    ]
    assert [
        line for line in completed.applied if "used if present" in line
    ] == ['data.benchmark = "s3://root/benchmark" (from the data root, used if present)'] * len(
        conditional
    )


@pytest.mark.parametrize("workflow", [None, ["deft_mining"], 3])
def test_a_data_root_beside_a_workflow_that_is_none_fills_nothing_and_does_not_raise(harness, workflow):
    """A workflow that is neither an id nor a config is the planner's to report (``invalid_workflow``);
    the data root expanded nothing for it, instead of raising ``AttributeError``."""
    partial = task(workflow=workflow, data_root="s3://root/")
    del partial["data"]

    completed = SiteDefaults().complete(partial, harness.context)

    assert completed.task["workflow"] == workflow
    assert not [line for line in completed.applied if "from the data root" in line]
    with pytest.raises(KhaiError) as refused:
        resolve_workflow(workflow, harness.context.workflows)
    assert refused.value.code == "invalid_workflow"


def test_a_data_root_beside_an_unknown_workflow_leaves_the_data_defaults_to_fill(harness):
    """An unknown workflow fills no role from the data root, and leaves no empty ``data`` behind that
    would keep the site's ``data`` default out (``data`` is filled whole)."""
    partial = task(workflow="no_such_workflow", data_root="s3://root/")
    del partial["data"]
    site = SiteDefaults({"request": {"data": {"proxy": "s3://site/proxy"}}})

    completed = site.complete(partial, harness.context)

    assert completed.task["data"] == {"proxy": "s3://site/proxy"}


def test_the_deft_loop_still_needs_a_deployment(harness):
    value = task()
    del value["deployment"]
    compiler = PlanCompiler(harness.context)
    draft = compiler.draft(value)

    with pytest.raises(ValidationError) as refused:
        compiler.compile(value, draft["digest"], PlanHeader("plan-1", "2026-10-22T00:00:00Z"))

    assert any(issue.startswith("deployment:") for issue in refused.value.detail["issues"])


def test_the_planning_catalog_lists_the_steps_and_the_intent_agents_compose_from(harness):
    # the steps and workflows are the catalog's own top-level rows (``service.catalog``); planning
    # keeps the intent schema an agent composes a workflow from
    rows = {row["id"]: row for row in entries(harness.context) if row["kind"] == "steps"}
    assert {"evaluate", "train", "keep_best", "analyze", "mine"} <= set(rows)
    planning = PlanCompiler(harness.context).input_requirements()
    assert "steps" not in planning and "workflows" not in planning
    assert set(planning["workflow_intent"]["properties"]) >= {"evaluate", "analyze", "train"}
    workflows = {row["id"]: row for row in entries(harness.context) if row["kind"] == "workflows"}
    deft = workflows["deft_mining"]
    assert deft["plan"]["actions"] == ["propose", "model-gear", "finish"]
    assert deft["settings_schema"]["type"] == "object"  # an agent composes against the schema


# --- the session


def host_binding():
    return SimpleNamespace(binding=SimpleNamespace(config={}, spec=SimpleNamespace(manifest={})))


def stage_inputs(gears, folder, **more) -> StageInputs:
    """The inputs of the first stage of ``gears``: its gear with that gear's settings and the
    gears' workflow."""
    gear = gears["gear"]
    stage = {"gear": gear, "workflow": gears["workflow"], "settings": gears["gears"][gear]}
    return StageInputs(gears, host_binding(), folder, "plan-1", 1, **{**stage, **more})


def test_the_session_runs_the_plans_composed_workflow(harness, tmp_path):
    gears = PlanCompiler(harness.context).draft(training_only())["first_gears"]
    request = GearSession().job(stage_inputs(gears, tmp_path), {})

    assert request["workflow"] == compose(TRAINING)
    assert "deployment" not in request


def test_the_sessions_run_spec_skips_the_mining_method_resolution(harness, monkeypatch):
    """A mining method the DEFT loop refuses rides a composed workflow's run spec untouched: the
    workflow never mines, so the request's methods are not resolved (``run_spec``)."""
    gears = PlanCompiler(harness.context).draft(training_only())["first_gears"]
    request = GearSession().job(stage_inputs(gears, Path("/out")), {})
    job = {
        **{key: request[key] for key in request if key != "binding"},
        "methods": {"mining": {"name": "uncertainty", "params": {}}},
    }
    def staged(job, data, driver):
        return None, {}, {}, {}

    checked = []

    def fake_check(context, experiment, inputs):
        checked.append(experiment)
        return None, resolve_workflow(experiment["workflow"], harness.context.workflows), experiment[
            "settings"
        ]

    monkeypatch.setattr(build, "check_experiment", fake_check)
    spec = build.run_spec(
        harness.context, job, Driver(SimpleNamespace(), None, None), staged
    )

    assert spec["workflow"] == compose(TRAINING)["id"]
    assert spec["workflow_ref"]  # a config's run spec pins it by reference
    assert spec["methods"]["mining"] == {"name": "uncertainty", "params": {}}
    assert "deployment" not in spec["settings"]


def test_a_gear_session_for_a_workflow_that_needs_a_deployment_without_one_is_refused(harness, tmp_path):
    gears = {**PlanCompiler(harness.context).draft(task())["first_gears"]}
    del gears["deployment"]

    with pytest.raises(KhaiError) as refused:
        GearSession().job(stage_inputs(gears, tmp_path), {})

    assert refused.value.code == "invalid_settings"


def test_the_session_gives_the_run_a_custom_workflows_config_by_its_sha256(harness):
    sessions = GearSessions.__new__(GearSessions)
    sessions._site = SimpleNamespace(context=harness.context)
    config = compose(TRAINING)

    sources = sessions.sources({"workflow": config})

    assert sources.configs == {resolve_workflow(config).sha256: config}
    assert sessions.sources({"workflow": "deft_mining"}).configs is None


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


def test_a_training_only_plan_may_only_close_and_ends_completed(tmp_path):
    """On the scripted backend (its recipes read a mining pool, so the request gives one the workflow
    does not read). A task plan takes no supervisor decisions (``not_an_optimize_plan``); it ends
    ``completed`` through ``close``."""
    harness = Harness(tmp_path)
    plan_id = harness.create(training_only(data={**TRAINING_DATA, "mining_pool": "s3://data/mining_pool"}))
    status = harness.reconcile_until_decision(plan_id)
    proposal = {"judgment": judgment(status), "gears": teacher(TEACHER_B), "reason": "another teacher"}

    with pytest.raises(KhaiError) as refused:
        harness.service.propose("propose-1", plan_id, proposal)
    assert refused.value.code == "not_an_optimize_plan"
    exhausted = {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
    with pytest.raises(KhaiError) as refused:
        harness.service.finish("finish-1", plan_id, exhausted)
    assert refused.value.code == "not_an_optimize_plan"

    finished = harness.service.close("close-1", plan_id, "done")

    assert finished["status"] == "completed"
    assert harness.service.status(plan_id)["next"] == "done"
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert card["workflow"] == compose(TRAINING)["id"]
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    assert record["header"]["stop"]["case"] == "completed"


def test_a_gap_analysis_only_plan_delivers_its_report_and_no_model(tmp_path):
    """The best Data Gear checkpoint is the start checkpoint: a workflow that trains nothing delivers no
    model, even when that checkpoint is a local file (``CHECKPOINT`` is not among what it delivers)."""
    harness = Harness(tmp_path)
    plan_id = harness.create(without_target(GAP_ANALYSIS))
    harness.reconcile_until_decision(plan_id)
    weights = tmp_path / "work" / plan_id / "attempt-1" / "data_gear" / "train" / "model.ckpt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"weights")

    finished = harness.service.close("close-1", plan_id, "done")

    assert finished["delivery"]["model"] is None
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert (card["file"], card["sha256"]) == (None, None)
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    headline = record["header"]["headline"]
    assert (headline["end_is"], headline["start"]) == ("start", headline["end"])


def test_a_gap_analysis_only_plans_report_says_what_its_evaluation_and_gap_analysis_found(tmp_path):
    """The run record's ``outcome``: what the evaluation scored and a summary of the delivered gap report
    (a recorded analyzer result, where the stage's gap report artifact points); the model card has no
    candidate to compare with the baseline."""
    harness = Harness(tmp_path)
    plan_id = harness.create(without_target(GAP_ANALYSIS))
    harness.reconcile_until_decision(plan_id)
    running = json.loads((tmp_path / "work" / plan_id / "delivery" / "report.json").read_text())
    analysis = tmp_path / "work" / plan_id / "attempt-1" / "data_gear" / "mine" / "gap_report.json"
    analysis.parent.mkdir(parents=True, exist_ok=True)
    analysis.write_text(GAP_REPORT.read_text())

    finished = harness.service.close("close-1", plan_id, "done")

    assert running["header"]["record_state"] == "running" and running["outcome"]["gap_analysis"] is None
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    outcome, end = record["outcome"], record["header"]["headline"]["end"]
    workflow = compose(GAP_ANALYSIS)
    assert outcome["workflow"] == {
        "id": workflow["id"],
        "title": workflow["title"],
        "steps": ["evaluate", "analyze"],
    }
    evaluation = outcome["evaluation"]
    kpi = evaluation["kpi"]
    assert (evaluation["checkpoint"], kpi["value"], kpi["met"]) == ("start", end, None)
    assert evaluation["metrics"] == {"miou": end}  # what the stage's KPI step measured
    gap = outcome["gap_analysis"]
    assert (gap["file"], gap["analyzed"], gap["failed"]) == ("gap_report.json", 5, 3)
    assert gap["failure_groups"] == 9
    assert outcome["mining"] is None
    report = Path(finished["delivery"]["report"]).read_text()
    assert f"miou {end:.3f}, no target given." in report
    assert "5 tuning-set samples analysed; 3 have at least one failure (60%)." in report
    assert "| 1 | referring.false_presence | the whole kind | 1 of 2 (50%) | 0.200 | [10, 1, 0] |" in report
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert card["kpi_change"] == {
        "metric": "miou",
        "data_role": "tuning",
        "baseline": end,  # the start checkpoint's score: nothing was trained
        "candidate": None,
        "absolute_change": None,
        "relative_change": None,
    }
    # what the plan supervisor's final report quotes
    assert finished["delivery"]["outcome"] == outcome
    assert finished["delivery"]["kpi_change"] == card["kpi_change"]


def test_a_gap_analysis_only_plan_without_a_kpi_target_ends_completed_with_its_record(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create(without_target(GAP_ANALYSIS))
    harness.reconcile_until_decision(plan_id)

    finished = harness.service.close("close-1", plan_id, "done")

    assert finished["status"] == "completed"
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    header, headline = record["header"], record["header"]["headline"]
    assert (header["stop"]["case"], header["target_met"]) == ("completed", None)
    assert (headline["metric"], headline["target"], headline["gap"]) == ("miou", None, None)
    assert headline["end"] is not None  # what the evaluation measured
    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert card["targets"]["kpi"]["target"] is None and card["targets"]["kpi"]["value"] == headline["end"]
    report = Path(finished["delivery"]["report"]).read_text()
    assert "no target given" in report and "target none" in report and "short by" not in report


def test_a_gap_analysis_with_a_kpi_target_reports_against_it_when_the_supervisor_ends_it(tmp_path):
    """A targeted request is an optimize plan whatever its workflow judges: the supervisor ends it
    (``exhausted`` — nothing it ran was a candidate) and the record still reports the measurement
    against the target."""
    harness = Harness(tmp_path)
    request = task(workflow={"intent": GAP_ANALYSIS})
    del request["deployment"], request["deft_mining"]
    plan_id = harness.create(request)
    status = harness.reconcile_until_decision(plan_id)

    finished = harness.service.finish(
        "finish-1", plan_id, {"kind": "exhausted", "judgment": judgment(status), "reason": "done"}
    )

    assert finished["status"] == "exhausted"
    record = json.loads(Path(finished["delivery"]["record"]).read_text())
    header = record["header"]
    assert header["headline"]["target"] == request["kpi"]["objectives"][0]["target"]
    assert header["target_met"] is False and header["headline"]["gap"] > 0
    assert "short by" in Path(finished["delivery"]["report"]).read_text()


def test_a_deft_plan_cannot_end_completed(tmp_path):
    harness = Harness(tmp_path)
    plan_id = harness.create()
    status = harness.reconcile_until_decision(plan_id)

    with pytest.raises(ValidationError) as refused:
        harness.service.finish(
            "finish-1", plan_id, {"kind": "completed", "judgment": judgment(status), "reason": "done"}
        )

    assert refused.value.code == "invalid_decision"  # ``completed`` is no optimize decision kind


def test_a_model_card_without_a_kpi_target_neither_meets_nor_misses_it(tmp_path):
    """On the scripted backend, as above (it reads a mining pool the workflow does not)."""
    harness = Harness(tmp_path)
    data = {**TRAINING_DATA, "mining_pool": "s3://data/mining_pool"}
    plan_id = harness.create(without_target(TRAINING, data=data))
    harness.reconcile_until_decision(plan_id)

    finished = harness.service.close("close-1", plan_id, "done")

    card = json.loads(Path(finished["delivery"]["model_card"]).read_text())
    assert (card["targets"]["kpi"]["target"], card["targets"]["kpi"]["met"]) == (None, None)


class _DatasetFails(ScriptedExecution):
    """A gear backend whose Jobs fail on the dataset (the Astra vocabulary is not there)."""

    ERROR = "The Astra gap analysis reads the dataset's PAS vocabulary at /data/vocab, which is not there"

    def __init__(self):
        super().__init__(SCENARIO, TASK_PROFILES)

    def status(self, job_id):
        return JobStatus(JobState.FAILED, self.ERROR, 0.0, "dataset")


def test_a_failed_step_fails_a_plan_that_judges_nothing_instead_of_completing_it(tmp_path):
    """A gap analysis whose dataset lacked the Astra vocabulary ended ``completed`` with nothing made
    (seen on the GPU worker); it has no other teacher to try, so the failed step fails the plan."""
    harness = Harness(tmp_path)
    harness.reopen(_DatasetFails())
    plan_id = harness.create(without_target(GAP_ANALYSIS))
    harness.service.reported(plan_id, "submitted")

    status = harness.reconcile_until_decision(plan_id)

    assert (status["status"], status["next"]) == ("failed", "done")
    assert status["reason"].endswith(f" failed: {_DatasetFails.ERROR}")  # named by its step
    (ended,) = harness.service.queue()["to_report"]
    assert (ended["status"], ended["raw_error"]) == ("failed", status["reason"])
    assert "a step of its workflow failed" in ended["text"] and "preflight" not in ended["text"]
    with pytest.raises(ConflictError) as refused:
        harness.service.resume_plan("resume-1", plan_id)
    assert refused.value.code == "plan_not_resumable"
    assert refused.value.info.details["reason"] == status["reason"]
    record = json.loads((tmp_path / "work" / plan_id / "delivery" / "report.json").read_text())
    assert (record["header"]["record_state"], record["header"]["stop"]["case"]) == ("final", "step_failed")
    assert record["resume"]["possible"] is False
    assert [action["what"] for action in record["next_actions"]] == [
        "fix what the step's error names, then ask KHAI for a new plan"
    ]


class _TracebackFails(_DatasetFails):
    ERROR = "Traceback (most recent call last):\n" + '  File "train.py", line 1, in <module>\n' * 200


def test_a_failed_steps_reason_is_capped_like_its_report(tmp_path):
    """The plan's reason (also the ``ended`` report's ``raw_error``) keeps each step's error only up to
    ``limits.report_error_chars``, as the stage's outcome does, not a whole traceback."""
    harness = Harness(tmp_path)
    harness.reopen(_TracebackFails())
    plan_id = harness.create(without_target(GAP_ANALYSIS))
    harness.service.reported(plan_id, "submitted")

    status = harness.reconcile_until_decision(plan_id)

    limit = harness.context.defaults["limits"]["report_error_chars"]
    assert status["reason"].endswith(f" failed: {_TracebackFails.ERROR[:limit]}")
    assert len(status["reason"]) < len(_TracebackFails.ERROR)


def test_a_failed_step_of_a_deft_plan_still_waits_for_the_plan_supervisor(tmp_path):
    harness = Harness(tmp_path)
    harness.reopen(_DatasetFails())
    plan_id = harness.create()

    assert harness.reconcile_until_decision(plan_id)["status"] == "awaiting_decision"


@pytest.mark.parametrize(
    "workflow, staged",
    [
        (compose(TRAINING), {"proxy", "training", "benchmark"}),
        ("deft_mining", {"proxy", "mining_pool", "benchmark"}),
    ],
)
def test_the_session_stages_only_the_roles_its_workflow_reads_and_the_sealed_benchmark(workflow, staged):
    """A training set taken from the mining pool overlaps the pool; training only never reads the pool,
    so the pool is not staged and not checked against the training set. The benchmark, held out by
    name, is staged to be checked against the others."""
    data = {role: {"uri": f"s3://data/{role}"} for role in ("proxy", "training", "mining_pool", "benchmark")}
    flow = resolve_workflow(workflow)

    assert set(_read_by(flow, data)) == staged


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
