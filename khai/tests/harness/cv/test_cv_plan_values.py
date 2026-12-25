# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an approved plan allows the workflow file of each of its gears."""

import pytest
from cv_plan_support import MODEL, START
from cv_request_support import made
from workflow_support import lock, step

from khai.harness.cv.plan.choices import SEARCH_SKILLS
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.prepare import MODELS, SKIPPED
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.plan.values import GearValues

LR, SCHEDULER, EPOCHS = "train.optim.vision_lr", "train.optim.scheduler", "train.num_epochs"
BATCH = "dataset.train.batch_size"
TRAIN = "deft-train/train"
HANDED = {"best": "khai.evaluation", "rows": "khai.training-rows"}


class Handed:
    """The store of the engine, in which every gear has handed on a model and its rows."""

    def lock_document(self, run_id):
        """The file of any gear."""
        return {**lock(step("baseline"), deliver=dict.fromkeys(HANDED, "${steps.baseline.outputs.out}")),
                "delivers": HANDED}  # fmt: skip


def values(desk, *runs, settings=None, **request):
    """The values of the plan for a request, after these ``runs``. ``settings``: what the user has agreed to
    since the approval."""
    new = desk.plan(**request)
    prepared = {MODELS: {MODEL: {"config": {}, "checkpoint": START}}, SKIPPED: [], GEARS: {"data": MODEL}}
    facts = desk.facts(new, *runs, prepared=prepared, settings=settings or {})
    work = PlannedWork.of_plan(new.spec, desk.context.workflows)
    model = desk.requests.models.model(work, MODEL)
    return GearValues(desk.context, Handed(), facts, work), model


def search(desk, *, settings=None, after="data", **wanted):
    """What the search of a plan is allowed, and the kit for its file."""
    runs = [made(0.6, rows=True), made(0.7, "data-2", 2, rows=True)]
    request = {"gears": {"hpo": wanted}, "deft_mining": {"epochs": 3}}
    given, model = values(desk, *runs, settings=settings, **request)
    space = given.work.extra_gears["hpo"]["space"]
    return given.search("hpo", model, after, space)


# ---- the Data Gear -----------------------------------------------------------------------------------------
def test_the_file_of_a_loop_can_read_all_gears_before_it(desk):
    given, model = values(desk, made(0.6, rows=True), made(0.7, "data-2", 2))
    approved, kit = given.data_gear("data-2", model)
    assert approved.gears == {"data": HANDED}  # not itself
    assert (approved.rounds, approved.values["rounds"], approved.gpus) == ("rounds", 2, 2)
    assert "trials" not in approved.values and not kit.hands_on_rows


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
    assert given.data_gear("data", model)[1].hands_on_rows is hands_on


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
    agreed = {TRAIN: {"hyperparameters": {BATCH: 16, LR: 1e-5}}, "deft-evaluate": {"runtime": 1}}
    approved, kit = search(desk, settings=agreed)
    assert kit.training[TRAIN] == {BATCH: 16, LR: 1e-5}
    assert approved.settings == {"deft-evaluate": {"runtime": 1}}  # there it would be all that a trial gets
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
