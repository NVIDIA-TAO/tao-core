# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an approved plan allows the workflow file of each of its gears."""

import pytest
from cv_plan_support import MODEL, START
from cv_request_support import made
from skill_support import KHAIS_CODE
from workflow_support import lock, step

from khai.core.workflow.names import StepType
from khai.harness.cv.methods import VISION_MODEL
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.prepare import MODELS, SKIPPED
from khai.harness.cv.plan.spec import IMAGE_GROUPS, PLAN_VALUES, ROUNDS, PlannedWork
from khai.harness.cv.plan.values import GearValues
from khai.harness.workflow.compile import ApprovedStep

LR, SCHEDULER, EPOCHS = "train.optim.vision_lr", "train.optim.scheduler", "train.num_epochs"
BATCH = "dataset.train.batch_size"
TRAIN = "data-gear/train/train"
HANDED = {"best": "khai.evaluation", "rows": "khai.training-rows"}


SEARCH_SKILLS = KHAIS_CODE.get("hpo-gear", "gear.py:SKILLS")
MODEL_SKILLS = KHAIS_CODE.get("model-gear", "gear.py:SKILLS")


class Handed:
    """The store of the engine, in which every gear has handed on a model and its rows."""

    def lock_document(self, run_id):
        """The file of any gear."""
        return {**lock(step("baseline"), deliver=dict.fromkeys(HANDED, "${steps.baseline.outputs.out}")),
                "delivers": HANDED}  # fmt: skip


def values(desk, *runs, settings=None, beyond_target=False, **request):
    """The values of the plan for a request, after these ``runs``. ``settings``: what the user has agreed to
    since the approval."""
    new = desk.plan(**request)
    prepared = {MODELS: {MODEL: {"config": {}, "checkpoint": START}}, SKIPPED: [], GEARS: {"data": MODEL}}
    facts = desk.facts(new, *runs, prepared=prepared, settings=settings or {})
    work = PlannedWork.of_plan(new.spec, desk.context.workflows)
    model = desk.requests.models.model(work, MODEL)
    return GearValues(desk.context, Handed(), facts, work, beyond_target), model


def allowed(desk, given, gear, model, after=None):
    """What the file of a gear may use, and the kit that completes it."""
    return desk.requests.gears.of(gear).approved(given, gear, model, after)


def search(desk, *, settings=None, after="data", **wanted):
    """What the search of a plan is allowed, and the kit for its file."""
    runs = [made(0.6, rows=True), made(0.7, "data-2", 2, rows=True)]
    request = {"gears": {"hpo": wanted}, "deft_mining": {"epochs": 3}}
    given, model = values(desk, *runs, settings=settings, **request)
    return allowed(desk, given, "hpo", model, after)


# ---- the Data Gear -----------------------------------------------------------------------------------------
def test_the_file_of_a_loop_can_read_all_gears_before_it(desk):
    given, model = values(desk, made(0.6, rows=True), made(0.7, "data-2", 2))
    approved, kit = allowed(desk, given, "data-2", model)
    assert approved.gears == {"data": HANDED}  # not itself
    assert (approved.rounds, approved.values["rounds"], approved.gpus) == ("rounds", 2, 2)
    assert "trials" not in approved.values and not kit.read_later


def test_a_gear_that_looks_beyond_the_target_never_ends_because_of_it(desk):
    """It still knows which of two models is better."""
    goals = []
    for beyond_target in (False, True):
        given, model = values(desk, beyond_target=beyond_target)
        [goal] = allowed(desk, given, "data-2", model)[0].values["target"]["objectives"]
        goals.append(goal)
    assert goals[0].pop("target") == 0.85
    assert goals[0] == goals[1]


@pytest.mark.parametrize(
    ("request_", "hands_on"),
    [
        ({"gears": {"hpo": {}}}, True),
        ({}, False),
        (
            {
                "gears": {"hpo": {}},
                "workflow": {"intent": {"train": "training", "evaluate_after_train": True}},
                "roles": ("proxy", "training"),
            },
            False,
        ),
    ],
    ids=["a search trains on them", "no gear needs them", "the data is a folder of the user"],
)
def test_a_loop_hands_on_its_rows_when_a_search_may_need_them(desk, request_, hands_on):
    given, model = values(desk, **request_)
    assert allowed(desk, given, "data", model)[1].read_later == ({"rows"} if hands_on else set())


def test_the_names_that_a_step_card_can_use_are_those_of_a_data_gear(desk):
    """The check of a request knows them before there is a plan (``PLAN_VALUES``)."""
    given, model = values(desk)
    assert allowed(desk, given, "data", model)[0].values.keys() == PLAN_VALUES
    once, model = values(desk, workflow={"intent": {"evaluate": True}})
    assert allowed(desk, once, "data", model)[0].values.keys() == PLAN_VALUES - {ROUNDS}
    images, model = values(desk, workflow={"intent": {"generate": ["shoe color=grey"]}})
    approved = allowed(desk, images, "data", model)[0].values
    assert approved[IMAGE_GROUPS] == ["shoe color=grey"]
    assert approved.keys() == PLAN_VALUES - {ROUNDS} | {IMAGE_GROUPS}


# ---- the steps of the site's own skills --------------------------------------------------------------------
CHECK = """
name: label-check
description: Remove mined rows whose caption does not fit the image.
task: {type: docker, image: tools, command: [check, "${inputs.rows}", "${with.min_score}", "${with.words}"]}
requirements: {gpu: 1, network: [vision_model]}
inputs: {rows: {format: khai.selection}}
params:
  min_score: {type: number, default: 0.25}
  words: {type: string, required: false}
  model: {type: string, default: "${plan.model}"}
outputs: {rows: {format: khai.selection, path: rows.json}}
"""
OWN = {"extra_steps": [{"uses": "label-check", "purpose": "Check the captions"}]}


def test_the_file_of_every_data_gear_has_to_use_the_steps_that_the_user_asked_for(desk):
    desk.own_skills(CHECK)
    given, model = values(desk, made(0.6, rows=True), **OWN, gears={"hpo": {}})
    step = ApprovedStep("Check the captions", StepType.DOCKER, 1, frozenset({VISION_MODEL}))
    for gear in ("data", "data-2"):
        approved = allowed(desk, given, gear, model)[0]
        assert approved.steps == {"label-check": step}
        # what the card takes from the plan is no setting that the user has approved
        assert approved.settings == {"label-check": {"min_score": 0.25}}
    assert "label-check" not in approved.skills  # nobody may use it without the user
    searched = allowed(desk, given, "hpo", model, "data")[0]
    assert (searched.steps, searched.settings) == ({}, {})


def test_what_the_user_agreed_to_later_comes_on_top_for_such_a_step(desk):
    desk.own_skills(CHECK)
    agreed = {
        "label-check": {"words": "hats", "runtime": {"env": {"A": "1"}}},
        "data-gear/mine": {"max_samples": 9},
    }
    given, model = values(desk, settings=agreed, **OWN)
    assert allowed(desk, given, "data", model)[0].settings == {
        "label-check": {"min_score": 0.25, "words": "hats", "runtime": {"env": {"A": "1"}}},
        "data-gear/mine": {"max_samples": 9},
    }
    agreed["label-check"] = {"min_score": 0.5}
    given, model = values(desk, settings=agreed, **OWN)
    assert allowed(desk, given, "data", model)[0].settings["label-check"] == {"min_score": 0.5}


# ---- the search for better training settings ---------------------------------------------------------------
def test_a_search_gets_what_the_user_has_seen_and_nothing_else(desk):
    approved, kit = search(desk, trials=4, method="grid", gpus_per_trial=1)
    named = approved.values
    assert (approved.rounds, named["trials"], named["epochs"], named["patience"]) == ("trials", 4, 3, None)
    assert "rounds" not in named and "methods" not in named
    assert {name: one for name, one in named["search"].items() if name != "space"} == {
        "method": "grid",
        "seed": 0,
        "default_first": True,
    }
    assert SCHEDULER in named["search"]["space"]["params"]
    assert (approved.gpus, approved.skills, approved.gears) == (1, SEARCH_SKILLS, {"data": HANDED})
    # the model has the settings of the whole plan, so that the scores can be compared with those before
    assert kit.binding.config["train"]["num_gpus"] == 2


def test_a_search_reads_only_the_gear_with_the_best_model(desk):
    assert search(desk, after="data-2")[0].gears == {"data-2": HANDED}


def test_what_the_user_agreed_to_later_holds_for_every_trial(desk):
    agreed = {TRAIN: {"hyperparameters": {BATCH: 16, LR: 1e-5}}, "data-gear/evaluate": {"runtime": 1}}
    approved, kit = search(desk, settings=agreed)
    assert kit.training[TRAIN] == {BATCH: 16, LR: 1e-5}
    # there it would be all that a trial gets
    assert approved.settings == {"data-gear/evaluate": {"runtime": 1}}
    searched = approved.values["search"]["space"]["params"]
    assert LR not in searched and SCHEDULER in searched

    # unless the user wants this very setting to be tried out
    named = {"params": {LR: {"low": 1e-6, "high": 1e-4}}}
    approved, _ = search(desk, settings=agreed, space=named)
    assert LR in approved.values["search"]["space"]["params"]


def test_a_search_over_the_epochs_begins_with_those_of_the_plan(desk):
    approved, kit = search(desk, space={"params": {EPOCHS: {"low": 1, "high": 5}}})
    assert approved.values["epochs"] is None  # it would come before the number that a trial tries out
    assert kit.training[TRAIN] == {EPOCHS: 3}


# ---- small copies of the best model ------------------------------------------------------------------------
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
LIMITS = [
    {"task": "system", "metric": "latency_ms", "max": 5},
    {"task": "system", "metric": "memory_mb", "max": 600},
]
FAST = {"kpi": {"objectives": [{"target": 0.85}], "guards": LIMITS}, "deployment": HERE}


def copies(desk, after="data-2", **request):
    """What the Model Gear of a plan is allowed, and the kit for its file."""
    runs = [made(0.6, rows=True), made(0.9, "data-2", 2, rows=True)]
    given, model = values(desk, *runs, **{**FAST, **request})
    return allowed(desk, given, "model", model, after)


def test_the_model_gear_gets_what_the_user_has_seen_and_nothing_else(desk):
    approved, kit = copies(desk)
    named = approved.values
    assert (approved.rounds, named["max_precisions"]) == ("max_precisions", 2)
    assert named["precisions"] == ["fp16", "int8"]
    assert named["deployment"] == {**HERE, "batch": None, "gpu_type": "rtx-pro-6000"}
    assert [(one["metric"], one["max"]) for one in named["limits"]] == [("latency_ms", 5), ("memory_mb", 600)]
    assert named["methods"] == {
        "quantize": ["ptq_fp16", "ptq_int8"],
        "compile": "tensorrt",
        "measure": "trt_latency",
    }
    assert not {"rounds", "trials", "epochs", "patience", "search"} & named.keys()
    assert approved.skills == MODEL_SKILLS
    # the model has the settings of the whole plan, so that the scores can be compared with those before
    assert (approved.gpus, kit.binding.config["train"]["num_gpus"]) == (2, 2)


def test_the_model_gear_reads_only_the_gear_with_the_best_model(desk):
    assert copies(desk)[0].gears == {"data-2": HANDED}


def test_an_engine_for_the_gpus_of_the_plan_itself_asks_for_no_other_gpu(desk):
    local = {"device": "local", "runtime": "trt", "batch": 4}
    approved, _ = copies(desk, deployment=local, gears={"model": {}})
    assert approved.values["deployment"] == {**local, "gpu_type": None}


def test_the_methods_of_the_request_hold_for_the_copies(desk):
    method = {"name": "ptq_int8", "params": {"calibration_samples": 64}}
    approved, kit = copies(desk, methods={"quantize": method}, gears={"model": {"precisions": ["int8"]}})
    assert approved.values["methods"]["quantize"] == ["ptq_int8"]
    assert kit.methods["quantize"] == [method]


def test_what_the_user_agreed_to_later_holds_for_the_copies(desk):
    agreed = {"model-gear/compile": {"runtime": 1}}
    assert copies(desk, settings=agreed)[0].settings == agreed
