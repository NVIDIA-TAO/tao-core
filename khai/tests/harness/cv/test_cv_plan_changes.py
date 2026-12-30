# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A CV plan that the user changes: the new request, and when the user has to approve it again."""

import pytest
import worker_image
from cv_plan_support import MODEL, endpoint
from cv_request_support import cv_request

from khai.core.errors import ValidationError
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR
from khai.harness.cv.plan.changes import differences, same_steps
from khai.harness.cv.plan.spec import PlannedWork

SECOND = {"id": "siglip2-pas-b", "model": MODEL}
LATENCY = {"task": "system", "metric": "latency_ms", "max": 40}


def changed(desk, change, **before):
    """The approved plan of a request, and the draft of the request with ``change`` in it."""
    plan = desk.plan(**before)
    task = desk.requests.changed(desk.requests.draft(cv_request(desk.data, **before)), change)
    return plan.spec, desk.requests.draft(task)


def reasons(desk, change, **before):
    """Why the user has to approve a change."""
    return desk.requests.costs_more(*changed(desk, change, **before))


def both(desk, change, **before):
    """The work of the approved plan, and that of the changed one."""
    (spec, draft), workflows = changed(desk, change, **before), desk.context.workflows
    return PlannedWork.of_plan(spec, workflows), PlannedWork.of_draft(draft, workflows)


# ---- the new request ---------------------------------------------------------------------------------------
def test_a_change_only_touches_what_it_names(desk):
    draft = desk.draft(deft_mining={"iterations": 3, "epochs": 2})
    task = desk.requests.changed(draft, {"deft_mining": {"iterations": 1}})
    assert task["deft_mining"] == {**draft["task"]["deft_mining"], "iterations": 1, "epochs": 2}
    assert task["data"] == draft["task"]["data"]
    assert draft["task"]["deft_mining"]["iterations"] == 3  # the draft itself stays as it is


def test_new_data_and_a_new_model_take_the_whole_place_of_the_old_ones(desk):
    draft = desk.draft()
    task = desk.requests.changed(draft, {"data_root": "/data/other", "model": {"id": MODEL}})
    assert "data" not in task and task["data_root"] == "/data/other"
    assert task["model"] == {"id": MODEL}


def test_the_settings_of_the_old_work_go_with_it(desk):
    task = desk.requests.changed(desk.draft(), {"workflow": {"intent": {"analyze": True}}})
    assert "deft_mining" not in task
    assert task["workflow"] == {"intent": {"analyze": True}}


def test_a_run_time_that_khai_had_added_is_not_taken_for_the_users(desk):
    added = desk.requests.changed(desk.draft(), {"budget": {"gpu_hours": 3}})
    assert added["budget"] == {"gpu_hours": 3}
    own = desk.requests.changed(desk.draft(budget={"wall_clock_s": 7200}), {"budget": {"gpu_hours": 3}})
    assert own["budget"] == {"gpu_hours": 3, "wall_clock_s": 7200}
    given = desk.requests.changed(desk.draft(), {"budget": {"wall_clock_s": 3600}})
    assert given["budget"]["wall_clock_s"] == 3600


def test_an_empty_change_gives_the_same_request(desk):
    """Such as for a plan that goes on from one that was stopped."""
    draft = desk.draft(budget={"gpu_hours": 3})
    same = desk.requests.changed(draft, {})
    assert "wall_clock_s" not in same["budget"]  # KHAI had added it, so it is KHAI's to add again
    assert desk.requests.draft(same)["digest"] == draft["digest"]


@pytest.mark.parametrize("change", ["one round", None, ["rounds"]])
def test_a_change_that_is_no_request_is_refused(desk, change):
    with pytest.raises(ValidationError) as refused:
        desk.requests.changed(desk.draft(), change)
    assert refused.value.code == "invalid_change"


# ---- a change that goes on at once -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "change",
    [
        {"deft_mining": {"iterations": 1}},
        {"budget": {"gpu_hours": 2}},
        {"budget": {"wall_clock_s": 3600}},
        {"kpi": {"objectives": [{"target": 0.8}]}},
        {"deft_mining": {"epochs": 1}},
        {"decisions": {"no_gain_patience": 1}},
        {"gpu_count": 1},
    ],
    ids=["rounds", "GPU-hours", "time", "easier target", "epochs", "patience", "GPUs"],
)
def test_a_change_that_only_makes_the_plan_smaller_needs_no_approval(desk, change):
    before = {"deft_mining": {"epochs": 2}, "decisions": {"no_gain_patience": 2}, "gpu_count": 2}
    assert reasons(desk, change, **before) == []


def test_a_plan_with_a_target_less_needs_no_approval(desk):
    both = {"objectives": [{"target": 0.85}], "guards": [LATENCY]}
    assert reasons(desk, {"kpi": {"guards": []}}, kpi=both) == []


# ---- a change that the user approves -----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"budget": {"gpu_hours": 7.5}}, "the GPU budget goes from 5 to 7.5 GPU-hours"),
        ({"budget": {"wall_clock_s": 14_400}}, "the longest run time goes from 2 hours to 4 hours"),
        ({"deft_mining": {"iterations": 4}}, "the number of rounds goes from 2 to 4"),
        ({"deft_mining": {"epochs": 3}}, "the number of epochs of each training goes from 2 to 3"),
        (
            {"decisions": {"no_gain_patience": 2}},
            "the number of rounds in a row that may bring no better model goes from 1 to 2",
        ),
        ({"gpu_count": 2}, "the number of GPUs for each step goes from 1 to 2"),
        ({"kpi": {"objectives": [{"target": 0.9}]}}, "the target for retrieval_map goes from 0.85 to 0.9"),
        ({"kpi": {"guards": [LATENCY]}}, "a new target: latency_ms has to be 40 or less"),
        ({"methods": {"gap_analysis": {"name": "task_metrics"}}}, "methods.gap_analysis.name changes from"),
        (
            {"deft_mining": {"routed_kinds": ["attribute.violation", "retrieval.miss_at_1"]}},
            "deft_mining.routed_kinds changes from nothing to attribute.violation, retrieval.miss_at_1",
        ),
        ({"deployment": {"device": "thor"}}, "deployment.device changes from orin to thor"),
    ],
)
def test_a_change_that_can_cost_more_or_does_something_new_says_what_it_is(desk, change, why):
    before = {"budget": {"wall_clock_s": 7200}, "deft_mining": {"epochs": 2}, "gpu_count": 1}
    found = reasons(desk, change, **before)
    assert found and found[0].startswith(why), found


# ---- everything that is different --------------------------------------------------------------------------
SPEED = {"kpi": {"guards": [LATENCY]}}
HPO = {"gears": {"hpo": {"trials": 6}}}
COPY = {"gears": {"model": {}}, "deployment": {"device": "rtx-pro-6000", "runtime": "trt"}}


@pytest.mark.parametrize(
    ("before", "change", "what"),
    [
        ({}, {"budget": {"gpu_hours": 3}}, "the GPU budget goes from 5 to 3 GPU-hours"),
        ({}, {"budget": {"wall_clock_s": 3600}}, "the longest run time goes from 100 hours to 1 hour"),
        ({}, {"deft_mining": {"iterations": 1}}, "the number of rounds goes from 2 to 1"),
        ({"gpu_count": 2}, {"gpu_count": 1}, "the number of GPUs for each step goes from 2 to 1"),
        (
            {"deft_mining": {"epochs": 3}},
            {"deft_mining": {"epochs": 2}},
            "the number of epochs of each training goes from 3 to 2",
        ),
        (
            {},
            {"kpi": {"objectives": [{"target": 0.8}]}},
            "the target for retrieval_map goes from 0.85 to 0.8",
        ),
        (SPEED, {"kpi": {"guards": []}}, "latency_ms has no target any more"),
        (HPO, {"gears": {"hpo": {"trials": 4}}}, "the number of trials of the search goes from 6 to 4"),
        (HPO, {"gears": {"hpo": None}}, "there is no search for better training settings any more"),
        (COPY, {"gears": {"model": None}}, "there are no small copies of the best model any more"),
        (
            COPY,
            {"gears": {"model": {"precisions": ["fp16"]}}},
            "there is no small copy at int8 any more",
        ),
    ],
)
def test_what_only_makes_a_plan_smaller_is_a_difference_too(desk, before, change, what):
    """The user does not have to approve it for a running plan, but sees it for one that goes on."""
    old, new = both(desk, change, **before)
    assert differences(old, new, desk.requests.gears) == [what]
    assert reasons(desk, change, **before) == []


def test_what_can_cost_more_is_among_the_differences(desk):
    change = {"deft_mining": {"iterations": 4}, "budget": {"gpu_hours": 3}}
    assert differences(*both(desk, change), desk.requests.gears) == [
        "the GPU budget goes from 5 to 3 GPU-hours",
        "the number of rounds goes from 2 to 4",
    ]
    assert reasons(desk, change) == ["the number of rounds goes from 2 to 4"]
    assert differences(*both(desk, {}), desk.requests.gears) == []


@pytest.mark.parametrize(
    ("change", "same"),
    [
        ({"deft_mining": {"iterations": 4}, "budget": {"gpu_hours": 3}}, True),
        ({"kpi": {"objectives": [{"target": 0.9}]}}, True),
        (HPO, True),
        ({"deft_mining": {"epochs": 1}}, False),
        ({"gpu_count": 1}, False),
        ({"methods": {"gap_analysis": {"name": "task_metrics"}}}, False),
    ],
    ids=["limits", "target", "search", "epochs", "GPUs", "method"],
)
def test_the_steps_are_the_same_as_long_as_they_would_give_the_same(desk, change, same):
    assert same_steps(*both(desk, change)) is same


# ---- the steps of the site's own skills --------------------------------------------------------------------
CHECK = """
name: label-check
description: Remove mined rows whose caption does not fit the image.
task: {type: docker, image: tools, command: [check, "${inputs.rows}", "${with.min_score}", "${with.words}"]}
requirements: {gpu: 1}
inputs: {rows: {format: khai.selection}}
params:
  min_score: {type: number, default: 0.25}
  words: {type: string, required: false}
outputs: {rows: {format: khai.selection, path: rows.json}}
"""
OWN = {"uses": "label-check", "purpose": "Check the captions"}


def own(**settings):
    """What a request says about that step."""
    return {"extra_steps": [{**OWN, **({"settings": settings} if settings else {})}]}


@pytest.fixture
def adding(desk):
    """The desk of a site that has the step."""
    desk.own_skills(CHECK)
    return desk


def test_a_step_that_a_plan_gets_later_is_something_new(adding):
    assert reasons(adding, own()) == [
        "the plan also runs the step label-check of this site: Check the captions"
    ]


@pytest.mark.parametrize("nothing", [None, []])
def test_a_plan_can_do_without_a_step(adding, nothing):
    old, new = both(adding, {"extra_steps": nothing}, **own())
    assert (list(old.extra_steps), list(new.extra_steps)) == (["label-check"], [])
    assert differences(old, new, adding.requests.gears) == [
        "the plan does not run the step label-check any more"
    ]
    assert not same_steps(old, new)
    assert reasons(adding, {"extra_steps": nothing}, **own()) == []


def test_a_change_of_something_else_leaves_the_steps_as_they_are(adding):
    old, new = both(adding, {"deft_mining": {"iterations": 1}}, **own(min_score=0.5))
    assert new.extra_steps == old.extra_steps and old.extra_steps["label-check"]["settings"] == {
        "min_score": 0.5
    }
    assert same_steps(old, new)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (own(min_score=0.5), "the setting min_score of the step label-check changes from 0.25 to 0.5"),
        (own(words="hats"), "the setting words of the step label-check changes from nothing to hats"),
        (
            {"extra_steps": [{**OWN, "purpose": "Another one"}]},
            "the purpose of the step label-check changes from Check the captions to Another one",
        ),
    ],
)
def test_the_user_approves_what_else_a_step_does(adding, change, why):
    assert reasons(adding, change, **own()) == [why]


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        ("image: tools", "image: pytorch", "the image of the step label-check changes from tools to pytorch"),
        (
            "{gpu: 1}",
            "{gpu: 1, network: [vision_model]}",
            "the servers of the step label-check changes from nothing to vision_model",
        ),
        ("{gpu: 1}", "{gpu: 2}", "the number of GPUs for the step label-check goes from 1 to 2"),
        (
            "{gpu: 1}",
            "{gpu: 1, gpu_type: rtx-pro-6000}",
            "the gpu_type of the step label-check changes from nothing to rtx-pro-6000",
        ),
    ],
    ids=["image", "servers", "more GPUs", "a kind of GPU"],
)
def test_the_user_approves_what_an_admin_has_changed_since(adding, old, new, why):
    """The gateway has started again with another step card, and the user changes something else."""
    before = adding.plan(**own())
    adding.own_skills(CHECK.replace(old, new))
    task = adding.requests.changed(
        adding.requests.draft(cv_request(adding.data, **own())), {"budget": {"gpu_hours": 2}}
    )
    assert adding.requests.costs_more(before.spec, adding.requests.draft(task)) == [why]


def test_fewer_gpus_for_a_step_need_no_approval(desk):
    desk.own_skills(CHECK.replace("gpu: 1", "gpu: plan"))
    old, new = both(desk, {"gpu_count": 1}, **own(), gpu_count=2)
    assert "the number of GPUs for the step label-check goes from 2 to 1" in differences(
        old, new, desk.requests.gears
    )
    assert reasons(desk, {"gpu_count": 1}, **own(), gpu_count=2) == []


# ---- the search for better training settings ---------------------------------------------------------------
LR, DECAY, RANK = "train.optim.vision_lr", "train.optim.weight_decay", "peft.vision.rank"
SEARCH = {"gears": {"hpo": {"trials": 6, "epochs": 2}}, "deft_mining": {"epochs": 2}, "gpu_count": 2}


@pytest.mark.parametrize(
    "change",
    [{"hpo": None}, {"hpo": {"trials": 3}}, {"hpo": {"epochs": 1}}, {"hpo": {"gpus_per_trial": 1}}],
    ids=["no search", "trials", "epochs", "GPUs"],
)
def test_a_smaller_search_needs_no_approval(desk, change):
    assert reasons(desk, {"gears": change}, **SEARCH) == []


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"trials": 9}, ["the number of trials of the search goes from 6 to 9"]),
        ({"epochs": 3}, ["the number of epochs of each trial goes from 2 to 3"]),
        ({"method": "grid"}, ["gears.hpo.method changes from random to grid"]),
        ({"seed": 7}, ["gears.hpo.seed changes from 0 to 7"]),
        (
            {"space": {"params": {LR: {"low": 1e-6, "high": 1e-4}, DECAY: None, RANK: {"choices": [8]}}}},
            [
                "the search tries out other settings: also peft.vision.rank, train.optim.weight_decay no"
                " more, train.optim.vision_lr between other values"
            ],
        ),
    ],
    ids=["trials", "epochs", "method", "seed", "settings"],
)
def test_a_larger_search_or_another_one_has_to_be_approved(desk, change, why):
    assert reasons(desk, {"gears": {"hpo": change}}, **SEARCH) == why


def test_a_finer_grid_has_to_be_approved(desk):
    grid = {"method": "grid", "space": {"params": {DECAY: None}, "grid_points": 2}}
    before = {"gears": {"hpo": grid}}
    assert reasons(desk, {"gears": {"hpo": {"space": {"grid_points": 5}}}}, **before) == [
        "gears.hpo.space.grid_points changes from 2 to 5"
    ]


def test_a_search_that_the_plan_did_not_have_has_to_be_approved(desk):
    assert reasons(desk, {"gears": {"hpo": {}}}) == [
        "the plan may go on with a search for better training settings, of 8 trials"
    ]


def test_more_gpus_and_longer_trainings_count_for_the_trials_too(desk):
    before = {"gears": {"hpo": {}}, "deft_mining": {"epochs": 2}, "gpu_count": 1}
    assert reasons(desk, {"deft_mining": {"epochs": 3}, "gpu_count": 2}, **before) == [
        "the number of GPUs for each step goes from 1 to 2",
        "the number of epochs of each training goes from 2 to 3",
        "the number of GPUs for each trial goes from 1 to 2",
        "the number of epochs of each trial goes from 2 to 3",
    ]


# ---- small copies of the model -----------------------------------------------------------------------------
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
COPIES = {"gears": {"model": {"precisions": ["fp16", "int8"]}}, "deployment": HERE}
FAST = {"kpi": {"objectives": [{"target": 0.85}], "guards": [LATENCY]}, "deployment": HERE}


@pytest.mark.parametrize(
    "change",
    [{"model": None}, {"model": {"precisions": ["fp16"]}}],
    ids=["no copies", "one copy less"],
)
def test_fewer_small_copies_need_no_approval(desk, change):
    assert reasons(desk, {"gears": change}, **COPIES) == []


def test_more_small_copies_have_to_be_approved(desk):
    assert reasons(desk, {"gears": {"model": {}}}, deployment=HERE) == [
        "the plan may go on with small copies of its best model, at fp16 and int8"
    ]
    one = {"gears": {"model": {"precisions": ["fp16"]}}, "deployment": HERE}
    assert reasons(desk, {"gears": COPIES["gears"]}, **one) == [
        "the plan may also make a small copy of its best model at int8"
    ]


def test_other_images_for_the_int8_copy_have_to_be_approved(desk):
    worker_image.write_data(desk.data, "calibration", 4, 90)
    roles = ("proxy", "mining_pool")
    more = {"data": {role: str(desk.data / role) for role in (*roles, "calibration")}}
    assert reasons(desk, more, roles=roles, **COPIES) == [
        f"data.calibration.uri changes from nothing to {desk.data}/calibration",
        "the data that the int8 copy is made with changes from mining_pool to calibration",
    ]


def test_a_gear_that_khai_had_added_for_a_limit_goes_with_the_limit(desk):
    spec, draft = changed(desk, {"kpi": {"guards": []}}, **FAST)
    assert spec["source_task"]["gears"] == {"model": {"precisions": ["fp16", "int8"]}}
    assert "model" not in (draft["task"].get("gears") or {})
    assert desk.requests.costs_more(spec, draft) == []


def test_a_gear_that_khai_had_added_is_the_usual_one_of_the_site_again(desk):
    draft = desk.draft(**FAST)
    desk.change(defaults={"planner": {"gears": {"model": {"precisions": ["fp16"]}}}})
    task = desk.requests.changed(draft, {"deft_mining": {"iterations": 1}})
    assert desk.requests.draft(task)["task"]["gears"] == {"model": {"precisions": ["fp16"]}}
    own = desk.requests.changed(draft, {"gears": {"model": {"precisions": ["int8"]}}})
    assert own["gears"] == {"model": {"precisions": ["int8"]}}


def test_a_gear_that_the_user_has_named_stays_without_the_limit(desk):
    _, draft = changed(desk, {"kpi": {"guards": []}}, **FAST, gears={"model": {"precisions": ["fp16"]}})
    assert draft["task"]["gears"] == {"model": {"precisions": ["fp16"]}}


# ---- targets, models, data and servers ---------------------------------------------------------------------
def test_a_harder_limit_for_the_speed_is_a_harder_target(desk):
    kpi = {"objectives": [{"target": 0.85}], "guards": [LATENCY]}
    faster = {"kpi": {"guards": [{**LATENCY, "max": 30}]}}
    slower = {"kpi": {"guards": [{**LATENCY, "max": 50}]}}
    assert reasons(desk, faster, kpi=kpi) == ["the target for latency_ms goes from 40 to 30"]
    assert reasons(desk, slower, kpi=kpi) == []


def test_epochs_that_the_model_decides_may_be_more(desk):
    assert reasons(desk, {"deft_mining": {"epochs": 1}}) == [
        "the number of epochs of each training goes from as many as the model says to 1"
    ]


def test_another_model_has_to_be_approved(desk):
    desk.change(bindings=[SECOND])
    more = {"model": {"candidates": [MODEL, SECOND["id"]], "max_candidates": 2}}
    found = reasons(desk, more)
    assert found[0] == "the number of models to try goes from 1 to 2"
    assert any(line.startswith("model.candidates changes from") for line in found)


def test_other_data_has_to_be_approved(desk):
    roles = ("proxy", "mining_pool")
    other = {"proxy": str(desk.data / "proxy"), "mining_pool": str(desk.data / "training")}
    [why] = reasons(desk, {"data": other}, roles=roles)
    assert why == f"data.mining_pool.uri changes from {desk.data}/mining_pool to {desk.data}/training"


def test_other_work_says_only_what_it_does_besides(desk):
    """Neither the training that it does not do any more, nor the servers that it does not call."""
    settings = {"deft_mining": {"epochs": 2}}
    analyze = {"workflow": {"intent": {"analyze": True}}}
    [why] = reasons(desk, analyze, **settings)
    assert why.startswith("the work changes from DEFT loop")

    score = {"workflow": {"intent": {"evaluate": True}}}
    [why, server] = reasons(desk, analyze, **score)
    assert why.startswith("the work changes from")
    assert server == "the server vision_model changes from none to a-vision-model at http://vision.example/v1"


def test_more_gpu_hours_for_the_test_set_have_to_be_approved(desk):
    plan = desk.plan()
    task = desk.requests.changed(desk.draft(), {"deft_mining": {"iterations": 1}})
    for hours, why in ((0.5, []), (2, ["the GPU budget of the test set goes from 1 to 2 GPU-hours"])):
        desk.change(defaults={"planner": {"plan": {"final_benchmark_gpu_hours": hours}}})
        assert desk.requests.costs_more(plan.spec, desk.requests.draft(task)) == why


def test_a_server_that_the_site_has_changed_has_to_be_approved(desk):
    plan = desk.plan()
    draft = desk.requests.draft(cv_request(desk.data))
    task = desk.requests.changed(draft, {"deft_mining": {"iterations": 1}})
    newer = {**endpoint(IMAGE_GENERATOR), "model": "a-newer-one"}
    desk.change(sdg_endpoint={"generator": newer, "verifier": endpoint(IMAGE_CHECKER)})
    assert desk.requests.costs_more(plan.spec, desk.requests.draft(task)) == [
        "the server image_generator changes from an-image-model at http://draw.example/v1 to a-newer-one at"
        " http://draw.example/v1"
    ]
