# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a gear of a CV plan uses of its model."""

import pytest
from cv_plan_support import MODEL, endpoint

from khai.harness.cv.methods import IMAGE_GENERATOR, VISION_MODEL
from khai.harness.cv.plan.spec import PlannedWork

SECOND = {"id": "siglip2-pas-b", "model": MODEL}
TWO = {
    "task": "embedding.retrieval.v1",
    "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.85}]},  # both models have to serve it
    "model": {"candidates": [MODEL, SECOND["id"]], "max_candidates": 2},
}


def used(desk, key=MODEL, **request):
    """What the plan of a request uses of a model."""
    work = PlannedWork.of_plan(desk.plan(**request).spec, desk.context.workflows)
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


def test_what_the_user_says_of_the_score_is_a_setting_of_the_model(desk):
    """The programs read it there, so a training and every score go by the same."""
    options = {"embedding.retrieval.v1": {"trace_depth": 2}}
    assert used(desk, scoring=options).config["task_options"] == {"trace_depth": 2}
    assert "task_options" not in used(desk).config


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
