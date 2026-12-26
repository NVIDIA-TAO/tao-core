# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request says about small copies of the best model (the Model Gear): completed, checked and shown."""

import pytest
import worker_image
from cv_request_support import cv_request
from workflow_support import A100, RTX, worker

from khai.harness.cv.plan.request import DEPLOYMENT_GPU_GONE
from khai.harness.cv.plan.spec import PlannedWork

HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
GOAL = {"objectives": [{"target": 0.85}]}
LATENCY = {"task": "system", "metric": "latency_ms", "max": 5}
FAST = {"kpi": {**GOAL, "guards": [LATENCY]}, "deployment": HERE}  # a limit that only an engine can show
NAMED = {"gears": {"model": {}}, "deployment": HERE}
SCORE = {"workflow": {"intent": {"evaluate": True}}, "roles": ("proxy",)}
# The plan runs on the desk's worker, and its engines are for a GPU that another worker may have
ELSEWHERE = {**FAST, "deployment": {"device": "a100", "runtime": "trt"}, "gpu_type": "rtx-pro-6000"}
NO_ORIN = (
    "no connected worker has the GPU orin, and an engine runs only on the type of GPU that it was built on."
    f" The connected workers have {RTX}"
)


def seen(draft):
    """What the user sees of the copies before the approval. None: the plan makes no copies."""
    return (draft["summary"]["execution_constraints"].get("gears") or {}).get("model")


def filled_in(draft):
    """What KHAI says that it has added about the gears."""
    return [line for line in draft["defaults_applied"] if line.startswith("gears")]


def unmeasured(draft):
    """The limits of the user that nobody will measure, with why."""
    warnings = draft["summary"].get("warnings") or []
    return {
        one["details"]["metric"]: one["details"].get("reasons")
        for one in warnings
        if one["code"] == "guard_not_measured"
    }


# ---- a limit that only an engine can show ------------------------------------------------------------------
@pytest.mark.parametrize(
    "limit",
    [LATENCY, {"task": "system", "metric": "throughput_per_s", "min": 100}],
    ids=["latency", "throughput"],
)
def test_a_limit_on_the_speed_of_the_model_brings_the_gear(desk, limit):
    draft = desk.draft(kpi={**GOAL, "guards": [limit]}, deployment=HERE)
    assert draft["task"]["gears"] == {"model": {"precisions": ["fp16", "int8"]}}
    assert seen(draft) == {"precisions": ["fp16", "int8"], "calibration": "mining_pool"}
    assert filled_in(draft) == [
        "gears.model = {'precisions': ['fp16', 'int8']} (only an engine for rtx-pro-6000 shows the"
        f" {limit['metric']})"
    ]
    assert unmeasured(draft) == {}


def test_a_plan_without_such_a_limit_has_no_model_gear(desk):
    draft = desk.draft(deployment=HERE)
    assert "gears" not in draft["task"] and seen(draft) is None
    assert draft["summary"]["execution_constraints"]["deployment"]["model_gear"] == "not_in_this_plan"
    assert "ask for small copies of the model" in draft["summary"]["execution_disclosure"]


def test_a_limit_that_cannot_be_measured_here_does_not_stop_the_plan(desk):
    draft = desk.draft(kpi=FAST["kpi"])  # for an Orin, which no worker has
    assert "gears" not in draft["task"] and seen(draft) is None
    assert unmeasured(draft) == {"latency_ms": [NO_ORIN]}
    assert f"KHAI cannot build an engine for it here: {NO_ORIN}." in draft["summary"]["execution_disclosure"]


def test_the_user_can_say_no_to_the_gear(desk):
    draft = desk.draft(**FAST, gears={"model": None})
    assert draft["task"]["gears"] == {"model": None} and seen(draft) is None
    assert filled_in(draft) == []  # it is the user's own word, and nothing that KHAI has filled in
    assert unmeasured(draft) == {"latency_ms": None}


# ---- the precisions of the copies --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("request_", "precisions", "source"),
    [
        ({}, ["fp16", "int8"], "planner.gears.model"),
        ({"deployment": {**HERE, "precision": "fp16"}}, ["fp16"], "deployment.precision"),
        ({"methods": {"quantize": {"name": "ptq_int8"}}}, ["int8"], "methods.quantize"),
        (SCORE, ["fp16"], "planner.gears.model"),  # no data to make an INT8 copy with
    ],
    ids=["as the site says", "the deployment", "the method", "no usual images"],
)
def test_a_request_only_has_to_name_the_gear(desk, request_, precisions, source):
    draft = desk.draft(**{**NAMED, **request_})
    assert seen(draft)["precisions"] == draft["task"]["gears"]["model"]["precisions"] == precisions
    assert filled_in(draft) == [f"gears.model.precisions = {precisions} ({source})"]


def test_the_site_says_which_copies_are_the_usual_ones(desk):
    desk.change(defaults={"planner": {"gears": {"model": {"precisions": ["int8"]}}}})
    assert seen(desk.draft(**NAMED))["precisions"] == ["int8"]


def test_the_copies_are_shown_in_the_order_in_which_khai_makes_them(desk):
    draft = desk.draft(gears={"model": {"precisions": ["int8", "fp16"]}}, deployment=HERE)
    assert draft["task"]["gears"]["model"]["precisions"] == ["int8", "fp16"]  # the user's own words
    assert seen(draft)["precisions"] == ["fp16", "int8"]
    assert filled_in(draft) == []


# ---- the images that an INT8 copy is made with -------------------------------------------------------------
@pytest.mark.parametrize(
    ("precisions", "roles", "role"),
    [
        (["int8"], ("proxy", "mining_pool"), "mining_pool"),
        (["int8"], ("proxy", "mining_pool", "training"), "mining_pool"),
        (["int8"], ("proxy", "mining_pool", "calibration"), "calibration"),
        (["fp16"], ("proxy", "mining_pool", "calibration"), None),
    ],
    ids=["the pool", "the pool before the training set", "its own", "no need"],
)
def test_the_user_sees_which_images_an_int8_copy_is_made_with(desk, precisions, roles, role):
    worker_image.write_data(desk.data, "calibration", 4, 90)
    draft = desk.draft(gears={"model": {"precisions": precisions}}, deployment=HERE, roles=roles)
    assert seen(draft)["calibration"] == role


def test_the_images_for_an_int8_copy_have_to_be_there(desk):
    [why] = desk.refused(**NAMED, roles=("proxy", "mining_pool", "calibration"))
    assert why.startswith("data/calibration: The calibration dataset folder")


# ---- requests that KHAI refuses ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("request_", "why"),
    [
        ({"deployment": {"device": "orin", "runtime": "trt"}}, f"gears/model: {NO_ORIN}"),
        (
            {"deployment": {"device": "local", "runtime": "ort"}},
            "gears/model: KHAI builds engines for TensorRT only, so deployment.runtime has to be trt; it is"
            " ort",
        ),
        (
            {"workflow": SCORE["workflow"], "deployment": None},
            "gears/model: a small copy is built for the GPU that it will run on, so the request needs a"
            " deployment (device and runtime)",
        ),
        (
            {"workflow": {"intent": {"train": "training"}}, "roles": ("proxy", "training")},
            "gears/model: only a model with a score can be copied, but this request wants no score of it",
        ),
        (
            {"gears": {"model": {"precisions": ["fp16"]}}, "deployment": {**HERE, "precision": "int8"}},
            "gears/model/precisions: has fp16, but deployment.precision is int8. Leave one of the two out",
        ),
        (
            {"deployment": {**HERE, "precision": "fp8"}},
            "gears/model/precisions: KHAI makes copies at fp16 or int8, and not at fp8",
        ),
        (
            {"methods": {"quantize": {"name": "mixed_precision"}}},
            "methods/quantize: the Model Gear of this plan runs ptq_fp16 or ptq_int8, and not"
            " mixed_precision",
        ),
        (
            {"methods": {"measure": {"name": "local_gpu"}}},
            "methods/measure: the Model Gear of this plan runs trt_latency, and not local_gpu",
        ),
        (
            {"deployment": {**HERE, "batch": 64}},
            "deployment/batch: an engine takes 1 to 32 images at once (methods.compile), but it would be"
            " measured with 64",
        ),
        (
            {**SCORE, "gears": {"model": {"precisions": ["int8"]}}},
            "gears/model/precisions: an int8 copy is made with a look at some usual images. Give the request"
            " one of these data sets: calibration, mining_pool or training",
        ),
    ],
    ids=[
        "no such GPU",
        "another runtime",
        "no deployment",
        "no score",
        "two answers",
        "a precision that KHAI does not make",
        "another way to make a copy",
        "another way to measure",
        "too many images at once",
        "no usual images",
    ],
)
def test_copies_that_the_plan_cannot_make_are_refused(desk, request_, why):
    assert desk.refused(**{**NAMED, **request_}) == [why]


def test_an_engine_for_the_gpus_of_the_plan_itself_needs_no_name_of_a_gpu(desk):
    draft = desk.draft(gears={"model": {}}, deployment={"device": "local", "runtime": "trt"})
    assert "measures it on the GPU that the plan runs on" in draft["summary"]["execution_disclosure"]


# ---- from the proposal to the plan -------------------------------------------------------------------------
def test_the_plan_is_the_one_that_the_user_has_seen(desk):
    task = cv_request(desk.data, **FAST)
    draft = desk.requests.draft(task)
    desk.change(defaults={"planner": {"gears": {"model": {"precisions": ["fp16"]}}}})
    work = PlannedWork.of_plan(desk.create(task, draft).spec, desk.context.workflows)
    assert work.extra_gears == {"model": seen(draft)} and work.makes_copies


def test_a_gear_that_a_new_worker_makes_possible_is_not_added_after_the_approval(desk):
    task = cv_request(desk.data, **ELSEWHERE)
    draft = desk.requests.draft(task)
    assert seen(draft) is None
    desk.workers.append(worker("w2", A100))
    work = PlannedWork.of_plan(desk.create(task, draft).spec, desk.context.workflows)
    assert not work.makes_copies
    assert seen(desk.requests.draft(task)) is not None  # a new proposal has it


def test_a_plan_is_proposed_again_when_the_gpu_for_its_engines_has_gone(desk):
    desk.workers.append(worker("w2", A100))
    draft = desk.draft(**ELSEWHERE)
    assert seen(draft) is not None and desk.requests.stale(draft) is None
    desk.workers.pop()
    gone = desk.requests.stale(draft)
    assert (gone["code"], gone["details"]) == (DEPLOYMENT_GPU_GONE, {"gpu_type": "a100"})
    assert "no connected worker has the GPU a100" in gone["message"]
