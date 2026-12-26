# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request asks for, and the ready workflow file that does it."""

from dataclasses import replace

import pytest
import worker_image
from cv_gateway_support import follow
from cv_plan_support import copy_plan, cv_plan, methods

from khai.harness.cv.formats import EVALUATION
from khai.harness.cv.plan.choices import (
    MODEL_SKILL,
    MODEL_SKILLS,
    SKILL,
    allowed_skills,
    copied,
    copies_file,
    problems,
    read_later,
    ready_file,
    search_file,
)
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
        name: ready_file(desk.work(**one), test_set=False, generates=True, reviews=True)["start_from"]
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
    nothing = {"test_set": False, "generates": False, "reviews": False}
    assert ready_file(loop, test_set=True, generates=True, reviews=True)["leave_out"] == ()
    assert ready_file(loop, **nothing)["leave_out"] == ("review", "generate", *TEST)
    assert ready_file(loop, test_set=True, generates=False, reviews=True)["leave_out"] == ("generate",)
    assert ready_file(desk.work(**WORK["mine"]), **nothing)["leave_out"] == TEST[:1]

    alone = ready_file(train, **{**nothing, "test_set": True})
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
    may = {"test_set": test_set, "generates": work.is_loop, "reviews": test_set}  # a loop with and without it
    choice = ready_file(work, **may)
    roles = [role for role in ("proxy", "mining_pool", "training") if role in work.workflow.dataset_roles]
    narrows = {"kinds": work.kinds, "only_kinds": work.only_kinds, "scores_model": work.scores_model}
    plan = cv_plan(
        chosen=methods("astra_attribute", generates=work.is_loop),
        roles=(*roles, *(["benchmark"] if test_set else [])),
        narrows=narrows,
        skills=allowed_skills(work, **may),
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


HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
BEST = "${gears.data.best.checkpoint}"


@pytest.mark.parametrize("test_set", [True, False], ids=["test set", "no test set"])
@pytest.mark.parametrize(
    ("name", "after", "calibration", "leave_out", "change"),
    [
        ("loop", "data", "mining_pool", (), ()),
        ("loop", "hpo", "mining_pool", (), (f"Write ${{gears.hpo.best.checkpoint}} for every {BEST}",)),
        ("loop", "data", None, ("pool",), ()),
        (
            "loop",
            "data",
            "calibration",
            (),
            (
                "In the step pool, write ${plan.data.calibration} for ${plan.data.mining_pool}, and role:"
                " calibration",
                "In the step disjoint, the name of the line mining_pool becomes calibration",
            ),
        ),
        (
            "train and keep",
            "data",
            "training",
            (),
            (
                "In the step pool, write ${plan.data.training} for ${plan.data.mining_pool}, and role:"
                " training",
                "In the step disjoint, the name of the line mining_pool becomes training",
            ),
        ),
        (
            "score",
            "data",
            None,
            ("pool",),
            (f"Write ${{gears.data.baseline.checkpoint}} for every {BEST}",),
        ),
    ],
    ids=["the pool", "a trial", "fp16 only", "images of their own", "a training set", "a start model"],
)
def test_the_ready_file_of_small_copies_fits_every_plan(
    desk, name, after, calibration, leave_out, change, test_set
):
    worker_image.write_data(desk.data, "calibration", 4, 90)
    precisions = ["fp16"] if calibration is None else ["fp16", "int8"]
    request = {**WORK[name], "gears": {"model": {"precisions": precisions}}, "deployment": HERE}
    if calibration == "calibration":
        request["roles"] = ("proxy", "mining_pool", "calibration")
    work = desk.work(**request)
    choice = copies_file(work, test_set=test_set, after=after)
    if test_set:
        # a plan that trains nothing makes copies of the start model, whose score is there already
        leave_out = leave_out if work.trains else (*leave_out, "trained-on-benchmark")
    else:
        leave_out = (
            *leave_out,
            "benchmark",
            "small-on-benchmark",
            "trained-on-benchmark",
            "start-on-benchmark",
        )
    assert choice == {"start_from": "workflow.yaml", "leave_out": leave_out, "change": change}

    # the plan supervisor does what it says, and the compile step then takes the file
    source, roles = copied(work, after), ("proxy", *([calibration] if calibration else ()))
    plan = copy_plan(
        *precisions,
        roles=(*roles, *(["benchmark"] if test_set else ())),
        gears={after: {source.split(".")[2]: EVALUATION}},
        narrows={"copied": source},
        skills=MODEL_SKILLS,
    )
    compiled = plan.compile(follow({"skill": MODEL_SKILL, **choice}))
    assert set(compiled.document["deliver"]) == {"best", "tried"}


def test_a_data_gear_hands_on_what_the_next_gears_read(desk):
    copies = {"gears": {"model": {}}, "deployment": HERE}
    assert read_later(desk.work(**WORK["score"], **copies)) == {"baseline"}  # there is no best model
    assert read_later(desk.work(**WORK["train and keep"], **copies)) == set()
    assert read_later(desk.work(gears={"model": {}, "hpo": {}}, deployment=HERE)) == {"rows"}


def test_a_gear_may_only_use_the_skills_of_its_work(desk):
    loop, score = desk.work(**WORK["loop"]), desk.work(**WORK["score"])
    all_of_it = {"test_set": True, "generates": True, "reviews": True}
    everything = allowed_skills(loop, **all_of_it)
    assert everything - allowed_skills(loop, **{**all_of_it, "generates": False}) == {"deft-generate"}
    assert everything - allowed_skills(loop, **{**all_of_it, "reviews": False}) == {"deft-review"}
    assert allowed_skills(score, **all_of_it) == {"deft-data", "deft-evaluate"}
    train, rest = desk.work(**WORK["train"]), {"generates": False, "reviews": False}
    # a plan that scores nothing itself still scores the test set
    assert "deft-evaluate" in allowed_skills(train, test_set=True, **rest)
    assert "deft-evaluate" not in allowed_skills(train, test_set=False, **rest)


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
