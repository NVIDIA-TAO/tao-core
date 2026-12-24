# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which gear of a CV plan may run next, and on which model."""

import pytest
from cv_plan_support import MODEL, endpoint
from cv_request_support import ran

from khai.harness.cv.methods import IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.models import GEARS
from khai.harness.cv.plan.spec import PlannedWork

SECOND = {"id": "siglip2-pas-b", "model": MODEL}
PREFERRED = {"id": "siglip2-pas-c", "model": MODEL, "priority": 5}
TASK = "embedding.retrieval.v1"
KPI = {"objectives": [{"metric": "retrieval_map", "target": 0.85}]}  # both models have to serve it
SEVERAL = {"task": TASK, "kpi": KPI}
TWO = {**SEVERAL, "model": {"candidates": [MODEL, SECOND["id"]], "max_candidates": 2}}
THREE = {
    **SEVERAL,
    "model": {"candidates": [MODEL, SECOND["id"], PREFERRED["id"]], "max_candidates": 3},
}


def plan_of(desk, request, *runs, **prepared):
    """The work of an approved request, and the facts of its plan after these gears."""
    new = desk.plan(**request)
    facts = desk.facts(new, *runs, prepared={GEARS: prepared} if prepared else {})
    return PlannedWork.of_plan(new.spec, desk.context.workflows), facts


def next_gear(desk, request, *runs, missed=True, **prepared):
    """The gear that may run next, with its model."""
    work, facts = plan_of(desk, request, *runs, **prepared)
    models = desk.requests.models
    gear = models.next_gear(work, facts, missed)
    return gear and (gear, models.of(work, facts, gear))


# ---- one model after the other -----------------------------------------------------------------------------
def test_the_first_gear_works_on_the_model_that_the_user_approved(desk):
    assert next_gear(desk, {}) == ("data", MODEL)


def test_a_plan_with_one_model_has_no_second_gear(desk):
    assert next_gear(desk, {}, ran()) is None


def test_a_missed_target_lets_the_next_model_try(desk):
    desk.change(bindings=[SECOND])
    assert next_gear(desk, TWO, ran(), data=MODEL) == ("data-2", SECOND["id"])
    assert next_gear(desk, TWO, ran(), data=MODEL, missed=False) is None
    both = {"data": MODEL, "data-2": SECOND["id"]}
    assert next_gear(desk, TWO, ran(), ran("data-2", 2), **both) is None


def test_the_site_says_which_model_is_tried_first(desk):
    desk.change(bindings=[SECOND, PREFERRED])
    first = next_gear(desk, THREE)
    assert first == ("data", PREFERRED["id"])
    after = {"data": PREFERRED["id"]}
    gear, model = next_gear(desk, THREE, ran(), **after)
    assert gear == "data-2" and model in (MODEL, SECOND["id"])
    after["data-2"] = model
    assert next_gear(desk, THREE, ran(), ran("data-2", 2), **after)[1] not in after.values()


def test_a_gear_keeps_the_model_that_was_prepared_for_it(desk):
    desk.change(bindings=[SECOND, PREFERRED])
    # prepared before the site preferred another model
    assert next_gear(desk, THREE, ran(), data=MODEL, **{"data-2": SECOND["id"]}) == ("data-2", SECOND["id"])


def test_only_the_loop_tries_another_model(desk):
    desk.change(bindings=[SECOND])
    score = {**TWO, "workflow": {"intent": {"evaluate": True}}}
    assert next_gear(desk, score, ran(), data=MODEL) is None


# ---- what a gear uses of its model -------------------------------------------------------------------------
def used(desk, key=MODEL, **request):
    """What the plan of a request uses of a model."""
    work, _ = plan_of(desk, request)
    return desk.requests.models.model(work, key)


def test_a_model_comes_with_the_methods_of_its_card_and_the_servers_of_the_site(desk):
    model = used(desk)
    assert model.host.id == MODEL and model.generates
    assert {module: one["name"] for module, one in model.methods.items()} == {
        "gap_analysis": "astra_attribute",
        "mining": "knn_embedding",
        "synthetic": "zimage_t2i_v2",
    }
    server = endpoint(VISION_MODEL)
    asked = model.methods["gap_analysis"]["params"]
    assert (asked["model"], asked["base_url"]) == (server["model"], server["base_url"])
    assert model.methods["synthetic"]["params"]["generator"]["model"] == endpoint(IMAGE_GENERATOR)["model"]


def test_a_method_that_the_user_chose_comes_before_the_one_of_the_card(desk):
    chosen = {"mining": {"name": "knn_embedding", "params": {"max_samples": 7}}}
    model = used(desk, methods={**chosen, "gap_analysis": {"name": "task_metrics"}})
    assert model.methods["gap_analysis"]["name"] == "task_metrics"
    assert model.methods["mining"]["params"]["max_samples"] == 7


@pytest.mark.parametrize(
    ("site", "request_"),
    [({"sdg_endpoint": None}, {}), ({}, {"workflow": {"intent": {"mine": True}}})],
    ids=["no servers for it", "work that is no loop"],
)
def test_nothing_is_generated_without_servers_or_outside_the_loop(desk, site, request_):
    desk.change(**site)
    model = used(desk, **request_)
    assert not model.generates and "synthetic" not in model.methods


def test_the_next_model_has_settings_of_its_own(desk):
    desk.change(bindings=[{**SECOND, "config": {"dataset": {"train": {"batch_size": 3}}}}])
    model = used(desk, SECOND["id"], **TWO)
    assert model.host.id == SECOND["id"]
    assert model.gears["model"]["model_id"] == SECOND["id"]
    assert model.host.binding.config["dataset"]["train"]["batch_size"] == 3
