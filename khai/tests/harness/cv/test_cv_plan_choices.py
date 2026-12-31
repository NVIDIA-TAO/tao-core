# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request asks for, and the ready workflow file that does it."""

from dataclasses import replace

import pytest
from cv_gateway_support import follow
from cv_plan_support import MODEL, ROLES, cv_plan, methods
from skill_support import KHAIS_CODE

from khai.harness.cv.plan.gear import Offer
from khai.harness.cv.plan.prepare import SKIPPED
from khai.harness.cv.plan.spec import PlannedWork
from khai.harness.cv.registries.workflows import resolve_workflow

problems, ready_file, allowed_skills = (
    KHAIS_CODE.get("data-gear", f"ready_files.py:{name}")
    for name in ("problems", "ready_file", "allowed_skills")
)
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
    "images": {"workflow": {"intent": {"generate": ["shoe color=grey"]}}},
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
    assert {name for name, work in known.items() if not work.uses_model} == {"images"}
    assert (known["images"].image_groups, known["loop"].image_groups) == (["shoe color=grey"], None)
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
        "images": "workflows/generate-only.yaml",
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
    generates = work.is_loop or work.image_groups is not None
    may = {"test_set": test_set, "generates": generates, "reviews": test_set}  # a loop with and without it
    choice = ready_file(work, **may)
    roles = [role for role in ("proxy", "mining_pool", "training") if role in work.workflow.dataset_roles]
    narrows = {"kinds": work.kinds, "only_kinds": work.only_kinds, "scores_model": work.scores_model}
    plan = cv_plan(
        chosen=methods("astra_attribute", generates=generates),
        values={"image_groups": work.image_groups} if work.image_groups else {},
        roles=(*roles, *(["benchmark"] if test_set else [])),
        narrows=narrows,
        skills=allowed_skills(work, **may),
    )
    compiled = plan.compile(follow({"skill": "data-gear", **choice}))
    assert ("best" in compiled.document["deliver"]) == work.trains


def file_of(desk, gear, *, after, test_set, **request):
    """Where the file of a later gear starts from, for the plan of a request, and the work of the plan."""
    new = desk.plan(**{**request, "roles": (*request.get("roles", ROLES), "benchmark")})
    facts = desk.facts(new, prepared={SKIPPED: [] if test_set else ["benchmark"]})
    work = PlannedWork.of_plan(new.spec, desk.context.workflows)
    return desk.requests.gears.of(gear).file(work, facts, Offer(gear, MODEL, after, "")), work


def test_a_search_starts_from_the_file_that_reads_the_same_data(desk):
    loop = {**WORK["loop"], "gears": {"hpo": {}}}
    whole = {"start_from": "workflow.yaml", "leave_out": (), "change": ()}
    assert file_of(desk, "hpo", after="data", test_set=True, **loop)[0] == whole
    own_data = {"start_from": "workflows/training-set.yaml", "leave_out": TEST, "change": ()}
    once = {**WORK["train and score"], "gears": {"hpo": {}}}
    assert file_of(desk, "hpo", after="data", test_set=False, **once)[0] == own_data
    another = ("Read the gear data-2: write ${gears.data-2.…} for every ${gears.data.…}",)
    changed = file_of(desk, "hpo", after="data-2", test_set=True, **loop)[0]
    assert changed == {**whole, "change": another}


BEST = "${gears.data.best.checkpoint}"


def test_a_search_says_what_it_reads_of_the_data_gear(desk):
    assert desk.requests.gears.of("hpo").reads(desk.work(gears={"hpo": {}})) == {"rows"}


def test_a_gear_may_only_use_the_skills_of_its_work(desk):
    loop, score = desk.work(**WORK["loop"]), desk.work(**WORK["score"])
    all_of_it = {"test_set": True, "generates": True, "reviews": True}
    everything = allowed_skills(loop, **all_of_it)
    assert everything - allowed_skills(loop, **{**all_of_it, "generates": False}) == {"data-gear/generate"}
    assert everything - allowed_skills(loop, **{**all_of_it, "reviews": False}) == {"data-gear/review"}
    assert allowed_skills(score, **all_of_it) == {"data-gear/data", "data-gear/evaluate"}
    train, rest = desk.work(**WORK["train"]), {"generates": False, "reviews": False}
    # a plan that scores nothing itself still scores the test set
    assert "data-gear/evaluate" in allowed_skills(train, test_set=True, **rest)
    assert "data-gear/evaluate" not in allowed_skills(train, test_set=False, **rest)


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
