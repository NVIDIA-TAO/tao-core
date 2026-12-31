# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A request for CV work until it is an approved plan: what the user sees, what is refused before that, and
what the approval fixes."""

from dataclasses import replace

import cv_request_support
import pytest
from cv_plan_support import IMAGES, MODEL, START, endpoint
from cv_request_support import cv_request, one_gpu_specs, renamed
from workflow_support import RTX, worker

from khai.core.contracts.worker_channels import OutdatedWorker
from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.methods import IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.spec import SERVERS
from khai.harness.cv.registries.models import KnownModels, catalog_specs

ONE_GPU = "one_gpu_model"
SCORE = {"intent": {"evaluate": True}}
GAPS = {"intent": {"analyze": True}}


def constraints(draft):
    """The limits that the user sees."""
    return draft["summary"]["execution_constraints"]


def moved(name, **changes):
    """A server of the site with something changed."""
    return {**endpoint(name), **changes}


# ---- the proposal ------------------------------------------------------------------------------------------
def test_the_user_sees_how_many_gpus_count_and_which_servers_the_work_calls(desk):
    shown = constraints(desk.draft())
    assert (shown["budget"]["gpu_count"], shown["budget"]["gpu_count_basis"]) == (2, "gpus_of_first_worker")
    assert shown[SERVERS] == {
        IMAGE_CHECKER: {"model": "a-checking-model", "base_url": "http://check.example/v1"},
        IMAGE_GENERATOR: {"model": "an-image-model", "base_url": "http://draw.example/v1"},
        VISION_MODEL: {"model": "a-vision-model", "base_url": "http://vision.example/v1"},
    }


@pytest.mark.parametrize(
    ("site", "request_", "servers"),
    [
        ({}, {"workflow": GAPS}, {VISION_MODEL}),
        ({}, {"workflow": SCORE}, set()),
        ({"sdg_endpoint": None}, {}, {VISION_MODEL}),  # a site that cannot make images still mines
        (
            {},
            {"methods": {"gap_analysis": {"name": "task_metrics"}}},
            {IMAGE_CHECKER, IMAGE_GENERATOR, VISION_MODEL},
        ),
    ],
    ids=["gap analysis", "score", "no image servers", "no vision model in the gap analysis"],
)
def test_only_the_servers_that_the_work_calls_are_named(desk, site, request_, servers):
    desk.change(**site)
    assert set(constraints(desk.draft(**request_))[SERVERS]) == servers


def test_a_limit_that_no_step_measures_is_pointed_out(desk):
    latency = {"task": "system", "metric": "latency_ms", "max": 40}
    draft = desk.draft(kpi={"objectives": [{"target": 0.85}], "guards": [latency]})
    [warning] = [one for one in draft["summary"]["warnings"] if one["code"] == "guard_not_measured"]
    assert "measures latency_ms, so the plan cannot say whether it is 40 or less" in warning["message"]
    assert not desk.draft()["summary"].get("warnings")


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"decisions": {"no_gain_patience": 0}}, "decisions/no_gain_patience: must be a whole number"),
        ({"decisions": {"no_gain_patience": "two"}}, "decisions/no_gain_patience: must be a whole number"),
        ({"decisions": {"no_gain_patience": True}}, "decisions/no_gain_patience: must be a whole number"),
        (
            {"data": {"mining_pool": {"uri": "{data}/mining_pool", "sealed": True}}},
            "data/mining_pool: only the benchmark can be sealed",
        ),
    ],
)
def test_what_the_engine_cannot_do_is_refused_before_anybody_approves_it(desk, changes, why):
    pool = changes.get("data", {}).get("mining_pool")
    if pool:
        changes = {"data": {"mining_pool": {**pool, "uri": pool["uri"].format(data=desk.data)}}}
    [issue] = desk.refused(**changes)
    assert issue.startswith(why)


@pytest.mark.parametrize("place", ["s3://bucket/proxy", "data/proxy"])
def test_the_data_has_to_be_on_the_gateways_machine(desk, place):
    own = {"id": "own-model", "model": MODEL, "checkpoint": START}  # it needs no folder for downloads
    desk.change(stores=None, bindings=[own])
    issues = desk.refused(data={"proxy": place}, model={"id": "own-model"})
    assert issues == [
        f"data/proxy: KHAI needs a folder on the gateway's machine (its full path), not {place}"
    ]


def test_a_model_that_takes_no_number_of_epochs_says_so(desk, monkeypatch):
    trains = {"workflow": {"intent": {"train": "training", "epochs": 3}}, "roles": ("proxy", "training")}
    assert desk.work(**trains).epochs == 3

    def specs():
        for spec in catalog_specs():
            manifest = {**spec.manifest, "supports_epochs": False}
            yield replace(spec, supports_epochs=False, manifest=manifest)

    monkeypatch.setattr(cv_request_support, "catalog_specs", lambda: tuple(specs()))
    desk.change()
    [issue] = desk.refused(**trains)
    assert issue.endswith("/epochs: siglip2-pas does not take a number of epochs")


# ---- what a score has to know of the data ------------------------------------------------------------------
SEGMENTS = "segmentation.semantic.v1"


def segments(**changes):
    """A request for a model that says the class of each pixel."""
    objective = {"metric": "miou", "target": 0.5}
    return {"model": {"id": "segformer"}, "kpi": {"objectives": [objective]}, **changes}


def test_the_user_is_asked_for_what_the_score_needs_before_they_approve(desk):
    assert desk.refused(**segments()) == [
        f"scoring/{SEGMENTS}/class_ids: the score needs it: The ids of the classes in the masks, in the order"
        " of the model's outputs."
    ]


@pytest.mark.parametrize(
    "said",
    [
        {"scoring": {SEGMENTS: {"class_ids": [0, 3]}}},
        {"model": {"id": "segformer", "config": {"task_options": {"class_ids": [0, 3]}}}},
    ],
    ids=["for the score", "in the settings of the model"],
)
def test_the_user_may_say_it_in_two_places(desk, said):
    work = desk.work(**segments(**said))
    model = desk.requests.models.model(work, desk.requests.models.first(work))
    assert model.config["task_options"] == {"class_ids": [0, 3]}


def test_an_option_that_the_score_does_not_have_is_refused(desk):
    wrong = {"class_ids": [0, 3], "classes": 2}
    [issue] = desk.refused(**segments(model={"id": "segformer", "config": {"task_options": wrong}}))
    assert issue.startswith(f"scoring/{SEGMENTS}: ") and "'classes' was unexpected" in issue


# ---- a model that runs on one GPU --------------------------------------------------------------------------
@pytest.fixture
def small_desk(desk):
    """A site whose model has no settings for a number of GPUs. Its worker has two."""
    desk.change(known=KnownModels(one_gpu_specs()))
    return desk


def test_a_step_gets_one_gpu_when_the_model_cannot_use_more(small_desk):
    draft = small_desk.draft()
    budget = constraints(draft)["budget"]
    assert (budget["gpu_count"], budget["gpu_count_basis"]) == (1, ONE_GPU)
    assert (draft["summary"]["gpu"]["count"], draft["summary"]["gpu"]["count_basis"]) == (1, ONE_GPU)
    said = draft["summary"]["execution_disclosure"]
    assert "a step on a GPU gets 1 GPU, because the model runs on one)" in said
    assert "warnings" not in draft["summary"]
    assert small_desk.plan().limits.gpus is None  # several steps may still run side by side


@pytest.mark.parametrize("said", [{"gpu_count": 2}, {"gpu_devices": [0, 1]}])
def test_the_user_hears_that_the_model_uses_fewer_gpus_than_they_asked_for(small_desk, said):
    draft = small_desk.draft(**said)
    assert {name: draft["task"][name] for name in said} == said  # what the user says is never replaced
    assert constraints(draft)["budget"]["gpu_count"] == 1
    [warning] = draft["summary"]["warnings"]
    assert (warning["code"], warning["details"]) == (ONE_GPU, {"model": MODEL, "gpu_count": 2})
    assert warning["message"] == (
        f"You asked for 2 GPUs, but the model {MODEL} runs on one. So each step gets 1 GPU, and the plan"
        " never uses more than 2 at the same time."
    )
    assert small_desk.plan(**said).limits.gpus == 2


def test_one_gpu_is_all_that_such_a_model_needs(small_desk):
    draft = small_desk.draft(gpu_count=1)
    assert constraints(draft)["budget"]["gpu_count"] == 1 and "warnings" not in draft["summary"]


def test_a_model_that_can_use_more_gets_all_that_the_user_asks_for(desk):
    draft = desk.draft(gpu_count=2)
    budget = constraints(draft)["budget"]
    assert (budget["gpu_count"], budget["gpu_count_basis"]) == (2, "gpu_count")
    assert "warnings" not in draft["summary"]


# ---- a model that cannot do everything ---------------------------------------------------------------------
def test_a_model_has_to_do_every_step_of_the_work(desk):
    """Nobody should approve a plan that the compile step must refuse."""
    able = [one for one in renamed("ours").manifest["operations"] if one != "mine"]
    desk.change(known=KnownModels((*catalog_specs(), renamed("ours", operations=able))))
    [issue] = desk.refused(model={"id": "ours"})
    assert issue == "model/workflow: ours does not permit every operation deft_mining needs: it has no mine"
    assert desk.draft(model={"id": "ours"}, workflow=SCORE)["summary"]["teacher"]  # that mines nothing


def test_a_refusal_also_says_what_khai_had_added(desk):
    with pytest.raises(ValidationError) as refused:
        desk.draft(decisions={"no_gain_patience": 0})
    assert refused.value.code == "invalid_task"
    assert any(line.startswith("budget.wall_clock_s = ") for line in refused.value.detail["defaults_applied"])


def test_a_refusal_names_the_workers_that_a_person_has_to_upgrade(desk):
    """One of them may have what the plan needs."""
    old = OutdatedWorker(worker_id="A", gpus=worker("A", RTX).gpus, service_version="v0.9")
    desk.requests.outdated = lambda: [old]
    with pytest.raises(ValidationError) as refused:
        desk.draft(decisions={"no_gain_patience": 0})
    [named] = refused.value.detail["outdated_workers"]
    assert (named["worker_id"], named["service_version"]) == ("A", "v0.9")
    assert "Upgrade the worker service on that machine" in named["advice"]


# ---- until the approval ------------------------------------------------------------------------------------
def test_a_proposal_stays_valid_while_the_site_is_the_same(desk):
    draft = desk.draft()
    assert desk.requests.stale(draft) is None
    desk.change()  # the same site, started again
    assert desk.requests.stale(draft) is None


def test_another_vision_model_makes_a_proposal_stale(desk):
    draft = desk.draft()
    desk.change(vlm_endpoint=moved(VISION_MODEL, model="a-newer-model"))
    stale = desk.requests.stale(draft)
    assert stale["code"] == "deft_profile_changed"
    assert "/model deft is now a-newer-model at http://vision.example/v1" in stale["message"]


def test_another_image_server_makes_a_proposal_stale(desk):
    draft = desk.draft()
    checker = endpoint(IMAGE_CHECKER)
    desk.change(sdg_endpoint={"generator": moved(IMAGE_GENERATOR, model="a-newer-one"), "verifier": checker})
    stale = desk.requests.stale(draft)
    assert stale["code"] == "servers_changed"
    assert (
        "image_generator was an-image-model at http://draw.example/v1, now a-newer-one at"
        " http://draw.example/v1" in stale["message"]
    )
    assert stale["details"]["current"][IMAGE_GENERATOR]["model"] == "a-newer-one"


def test_the_user_sees_the_images_and_approves_no_others(desk):
    """The address of an image is in the master skills, and somebody can change it there."""
    small = desk.draft(workflow=GAPS)
    images = {name: IMAGES[name] for name in ("data_services", "pytorch")}
    assert constraints(small)["images"] == images
    own = ("pytorch_int8", "deploy_jetson")
    draft = desk.draft(gears={"model": {"deployment": {"device": "a board", "gpu_type": RTX}}})
    assert constraints(draft)["images"] == {**images, **{name: IMAGES[name] for name in own}}
    desk.pull(deploy_jetson="registry.example/deploy:v2")
    stale = desk.requests.stale(draft)
    assert stale["code"] == "images_changed"
    assert f"deploy_jetson was {IMAGES['deploy_jetson']}, now registry.example/deploy:v2" in stale["message"]
    assert desk.requests.stale(small) is None  # that plan has no use for it


def test_the_image_of_the_model_is_among_them(desk):
    own = "registry.example/ours:v1"
    desk.change(known=KnownModels((*catalog_specs(), replace(renamed("ours"), image=own))))
    desk.pull(ours=own)
    assert constraints(desk.draft(model={"id": "ours"}))["images"]["ours"] == own


def test_a_server_that_the_work_does_not_call_may_change(desk):
    draft = desk.draft(workflow=GAPS)
    desk.change(sdg_endpoint=None)
    assert desk.requests.stale(draft) is None


def test_a_proposal_is_stale_when_no_worker_has_its_gpus_any_more(desk):
    draft = desk.draft()
    desk.workers = [worker("w2", RTX)]
    stale = desk.requests.stale(draft)
    assert stale["code"] == "gpu_count_unavailable"
    assert stale["details"]["gpu_count"] == 2 and " 2 " in stale["message"] and "GPUs" in stale["message"]
    desk.workers.append(worker("w3", RTX, RTX, RTX))  # another worker with enough of them will do
    assert desk.requests.stale(draft) is None


# ---- the approval ------------------------------------------------------------------------------------------
def test_the_plan_has_the_limits_that_the_user_saw(desk):
    task = cv_request(desk.data, budget={"gpu_hours": 5, "wall_clock_s": 7200})
    draft = desk.requests.draft(task)
    desk.workers = [
        worker("w9", RTX, RTX, RTX),
        *desk.workers,
    ]  # it has more GPUs, but the plan stays as it is
    plan = desk.create(task, draft)
    assert plan.spec["execution_constraints"] == constraints(draft)
    assert (plan.spec["source_task"], plan.spec["task_digest"]) == (draft["task"], draft["digest"])
    assert plan.limits.gpu_seconds == 5 * 3600
    assert plan.limits.wall_seconds == 7200
    assert plan.limits.final_gpu_seconds == 3600  # the test set has an hour of its own
    assert plan.limits.gpus is None  # each step gets both GPUs of the first worker, and nobody asked for less


@pytest.mark.parametrize("said", [{"gpu_count": 1}, {"gpu_devices": [1]}])
def test_the_number_of_gpus_that_the_user_gave_is_a_limit_for_the_whole_plan(desk, said):
    assert desk.plan(**said).limits.gpus == 1


def test_the_user_sees_the_gpu_hours_that_the_test_set_has_on_top(desk):
    task = cv_request(desk.data)
    draft = desk.requests.draft(task)
    assert constraints(draft)["budget"]["test_set_gpu_hours"] == 1
    desk.change(defaults={"planner": {"plan": {"final_benchmark_gpu_hours": 3}}})
    assert desk.create(task, draft).limits.final_gpu_seconds == 3600  # what was approved
    assert desk.plan().limits.final_gpu_seconds == 3 * 3600


@pytest.mark.parametrize(
    "request_",
    [{"workflow": SCORE}, {"workflow": GAPS}, {"roles": ("proxy", "mining_pool")}],
    ids=["score", "gap analysis", "no test set"],
)
def test_a_plan_that_scores_no_test_set_gets_no_gpu_hours_for_it(desk, request_):
    assert "test_set_gpu_hours" not in constraints(desk.draft(**request_))["budget"]
    assert desk.plan(**request_).limits.final_gpu_seconds == 0


def test_the_plan_keeps_the_servers_of_its_approval(desk):
    resolved = desk.plan().resolved
    assert resolved["vlm_endpoint"] == endpoint(VISION_MODEL)
    assert resolved["sdg_endpoint"]["generator"] == endpoint(IMAGE_GENERATOR)
    assert resolved["cv_defaults"] == desk.context.defaults


def test_a_checkpoint_that_has_changed_since_the_proposal_is_refused(desk):
    start = desk.data / "start.pth"
    start.write_text("the weights that the user has seen")
    task = cv_request(desk.data, model={"checkpoint": str(start)})
    draft = desk.requests.draft(task)
    desk.create(task, draft)
    start.write_text("other weights")
    with pytest.raises(ConflictError) as refused:
        desk.create(task, draft)
    assert refused.value.code == "checkpoint_changed"
