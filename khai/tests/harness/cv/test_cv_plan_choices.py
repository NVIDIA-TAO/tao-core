# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request asks for, and the ready workflow file that does it."""

from dataclasses import replace

import pytest
from cv_gateway_support import follow
from cv_plan_support import cv_plan, methods

from khai.harness.cv.plan.choices import SKILL, allowed_skills, problems, ready_file, search_file
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.registries.workflows import resolve_workflow

TRAINS = ("proxy", "training")
TEST = ("benchmark", "best-on-benchmark", "start-on-benchmark")
TRAINED = "${steps.train.outputs.checkpoint}"
# Work that a user can ask for: the request, and what KHAI knows of it
WORK = {
    "loop": {},
    "train and keep": {"workflow": {"intent": {"train": "training", "keep": "better"}}, "roles": TRAINS},
    "train": {"workflow": {"intent": {"train": "training"}}, "roles": TRAINS},
    "train and score": {
        "workflow": {"intent": {"train": "training", "evaluate_after_train": True}},
        "roles": TRAINS,
    },
    "train and analyze": {"workflow": {"intent": {"train": "training", "analyze": True}}, "roles": TRAINS},
    "mine": {"workflow": {"intent": {"mine": True, "mine_kinds": ["attribute.violation"]}}},
    "analyze": {"workflow": {"intent": {"analyze": True}}},
    "score": {"workflow": {"intent": {"evaluate": True}}},
}


def own_work(*round_, **changes):
    """A workflow of the user's own: the start model is scored, and then these steps run in its round."""
    return {
        "id": "own",
        "version": 1,
        "title": "Own work",
        "description": "The user's own steps",
        "baseline": [{"step": "evaluate", "id": "baseline", "role": "proxy"}],
        "round": list(round_),
        "rounds": 1,
        "stops": ["target_met", "max_rounds"],
        **changes,
    }


# ---- what a request asks for -------------------------------------------------------------------------------
def test_a_request_says_what_the_plan_does_and_how_it_is_judged(desk):
    known = {name: desk.work(**one) for name, one in WORK.items()}
    assert {name for name, work in known.items() if work.is_loop} == {"loop"}
    assert {name for name, work in known.items() if work.is_judged} == {"loop", "train and keep"}
    trains = {"loop", "train and keep", "train", "train and score", "train and analyze"}
    assert {name for name, work in known.items() if work.trains} == trains
    scores = {"loop", "train and keep", "train and score"}
    assert {name for name, work in known.items() if work.scores_model} == scores
    assert known["loop"].rounds == 2
    assert known["mine"].only_kinds == known["mine"].kinds == ["attribute.violation"]
    assert (known["loop"].kinds, known["loop"].only_kinds, known["loop"].patience) == (None, None, 1)


def test_the_plan_reads_the_same_from_its_draft_and_from_its_record(desk):
    settings = {"deft_mining": {"iterations": 3, "epochs": 2}, "decisions": {"no_gain_patience": 2}}
    draft = desk.work(**settings, gpu_devices=[1])
    plan = PlannedWork.of_plan(desk.plan(**settings, gpu_devices=[1]).spec, desk.context.workflows)
    for work in (draft, plan):
        assert (work.rounds, work.epochs, work.patience, work.gpus) == (3, 2, 2, 1)
        assert work.gpu_devices == (1,)
        assert work.targets == {"kpi": {"metric": "retrieval_map", "target": 0.85, "direction": "maximize"}}


# ---- the ready file ----------------------------------------------------------------------------------------
def test_each_kind_of_work_has_its_ready_file(desk):
    found = {
        name: ready_file(desk.work(**one), test_set=False, generates=True)["start_from"]
        for name, one in WORK.items()
    }
    trains = "workflows/train-only.yaml"
    assert found == {
        "loop": "workflow.yaml",
        "train and keep": trains,
        "train": trains,
        "train and score": trains,
        "train and analyze": trains,
        "mine": "workflows/mining-only.yaml",
        "analyze": "workflows/gap-only.yaml",
        "score": "workflows/score-only.yaml",
    }


def test_a_plan_leaves_out_the_steps_that_it_has_no_use_for(desk):
    loop, train = desk.work(**WORK["loop"]), desk.work(**WORK["train"])
    assert ready_file(loop, test_set=True, generates=True)["leave_out"] == ()
    assert ready_file(loop, test_set=False, generates=False)["leave_out"] == ("generate", *TEST)
    assert ready_file(desk.work(**WORK["mine"]), test_set=False, generates=False)["leave_out"] == TEST[:1]

    alone = ready_file(train, test_set=True, generates=False)
    assert alone["leave_out"] == ("keep", "evaluate", "baseline")
    assert alone["change"] == (
        f"Under deliver, best is {TRAINED}",
        f"Under final, the checkpoint of best-on-benchmark is {TRAINED}",
    )


@pytest.mark.parametrize("test_set", [True, False], ids=["test set", "no test set"])
@pytest.mark.parametrize("name", WORK)
def test_a_file_that_is_changed_as_khai_says_is_a_right_one(desk, name, test_set):
    """The plan supervisor does what ``start_from``, ``leave_out`` and ``change`` say; the compile step then
    takes the file."""
    work = desk.work(**WORK[name])
    choice = ready_file(work, test_set=test_set, generates=work.is_loop)
    roles = [role for role in ("proxy", "mining_pool", "training") if role in work.workflow.dataset_roles]
    narrows = {"kinds": work.kinds, "only_kinds": work.only_kinds, "scores_model": work.scores_model}
    plan = cv_plan(
        chosen=methods("astra_attribute", generates=work.is_loop),
        roles=(*roles, *(["benchmark"] if test_set else [])),
        narrows=narrows,
        skills=allowed_skills(work, test_set=test_set, generates=work.is_loop),
    )
    compiled = plan.compile(follow({"skill": SKILL, **choice}))
    assert ("best" in compiled.document["deliver"]) == work.trains


def test_a_search_starts_from_the_file_that_reads_the_same_data(desk):
    loop, once = desk.work(**WORK["loop"]), desk.work(**WORK["train and score"])
    whole = {"start_from": "workflow.yaml", "leave_out": (), "change": ()}
    assert search_file(loop, test_set=True, after="data") == whole
    own_data = {"start_from": "workflows/training-set.yaml", "leave_out": TEST, "change": ()}
    assert search_file(once, test_set=False, after="data") == own_data
    another = ("Read the gear data-2: write ${gears.data-2.…} for every ${gears.data.…}",)
    assert search_file(loop, test_set=True, after="data-2") == {**whole, "change": another}


def test_a_gear_may_only_use_the_skills_of_its_work(desk):
    loop, score = desk.work(**WORK["loop"]), desk.work(**WORK["score"])
    everything = allowed_skills(loop, test_set=True, generates=True)
    assert everything - allowed_skills(loop, test_set=True, generates=False) == {"deft-generate"}
    assert allowed_skills(score, test_set=False, generates=False) == {"deft-data", "deft-evaluate"}
    train = desk.work(**WORK["train"])
    # a plan that scores nothing itself still scores the test set
    assert "deft-evaluate" in allowed_skills(train, test_set=True, generates=False)
    assert "deft-evaluate" not in allowed_skills(train, test_set=False, generates=False)


MINES = ({"step": "analyze", "id": "gap"}, {"step": "route"}, {"step": "mine", "id": "select"})
TRAIN = {"step": "train", "data": "training"}


@pytest.mark.parametrize(
    ("workflow", "why"),
    [
        ("hpo", "KHAI cannot run"),
        ("quantize", "KHAI cannot run"),
        (
            own_work(*MINES, {"step": "train"}),
            "work that mines and trains also needs the steps keep_best",
        ),
        (
            own_work({**TRAIN, "id": "first"}, {**TRAIN, "id": "second"}),
            "KHAI runs the step train only once",
        ),
        (
            own_work({**TRAIN, "validate_on": "training"}),
            "the step train has validate_on 'training', but KHAI only runs it with 'proxy'",
        ),
        (
            own_work(TRAIN, rounds=3),
            "only work that mines and trains can have more than one round",
        ),
    ],
    ids=["HPO", "quantization", "no choice of the best", "twice", "other data", "rounds"],
)
def test_work_that_no_ready_file_does_is_named(desk, workflow, why):
    work = replace(desk.work(**WORK["analyze"]), workflow=resolve_workflow(workflow))
    found = problems(work)
    assert any(why in line for line in found), found


def test_work_that_a_ready_file_does_has_no_problem(desk):
    assert {name: problems(desk.work(**one)) for name, one in WORK.items()} == dict.fromkeys(WORK, [])
