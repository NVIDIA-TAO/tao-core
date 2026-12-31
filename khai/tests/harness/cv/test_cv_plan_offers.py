# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which gears of a CV plan may run next, and on which model."""

import pytest
from cv_plan_support import MODEL
from cv_request_support import made, offers, offers_after, ran

SECOND = {"id": "siglip2-pas-b", "model": MODEL}
PREFERRED = {"id": "siglip2-pas-c", "model": MODEL, "priority": 5}
KPI = {"objectives": [{"metric": "retrieval_map", "target": 0.85}]}  # all models have to serve it
SEVERAL = {"task": "embedding.retrieval.v1", "kpi": KPI}
TWO = {**SEVERAL, "model": {"candidates": [MODEL, SECOND["id"]], "max_candidates": 2}}
THREE = {
    **SEVERAL,
    "model": {"candidates": [MODEL, SECOND["id"], PREFERRED["id"]], "max_candidates": 3},
}
SEARCH = {"gears": {"hpo": {}}}
TRAIN = {
    "workflow": {"intent": {"train": "training", "evaluate_after_train": True}},
    "roles": ("proxy", "training"),
}
B = {"model": "b", "settings": "s2"}  # the results of the second model


def why(desk, request, *runs, **prepared):
    """Why each of these gears may run."""
    found, work, facts = offers_after(desk, request, *runs, **prepared)
    return {one.gear: one.why for one in found.next(work, facts)}


# ---- one model after the other -----------------------------------------------------------------------------
def test_a_plan_begins_with_the_model_that_the_user_approved(desk):
    assert offers(desk, {}) == [("data", MODEL, None)]
    assert offers(desk, SEARCH) == [("data", MODEL, None)]  # there are no rows yet that a search could use
    assert why(desk, {})["data"].startswith("it does what the user has asked for: ")


def test_a_plan_with_one_model_has_no_second_gear(desk):
    assert offers(desk, {}, made(0.5, rows=True)) == []


def test_a_missed_target_lets_the_next_model_try(desk):
    desk.change(bindings=[SECOND])
    assert offers(desk, TWO, made(0.5), data=MODEL) == [("data-2", SECOND["id"], None)]
    assert offers(desk, TWO, ran(), data=MODEL) == [("data-2", SECOND["id"], None)]  # it has made nothing
    assert offers(desk, TWO, made(0.9), data=MODEL) == []
    both = {"data": MODEL, "data-2": SECOND["id"]}
    assert offers(desk, TWO, made(0.5), made(0.6, "data-2", 2, **B), **both) == []


def test_the_site_says_which_model_is_tried_first(desk):
    desk.change(bindings=[SECOND, PREFERRED])
    assert offers(desk, THREE) == [("data", PREFERRED["id"], None)]
    prepared = {"data": PREFERRED["id"]}
    [(gear, model, _)] = offers(desk, THREE, ran(), **prepared)
    assert gear == "data-2" and model in (MODEL, SECOND["id"])
    prepared["data-2"] = model
    [(gear, last, _)] = offers(desk, THREE, ran(), ran("data-2", 2), **prepared)
    assert gear == "data-3" and last not in prepared.values()


def test_a_gear_keeps_the_model_that_was_prepared_for_it(desk):
    desk.change(bindings=[SECOND, PREFERRED])
    # prepared before the site preferred another model
    prepared = {"data": MODEL, "data-2": SECOND["id"]}
    assert offers(desk, THREE, ran(), **prepared) == [("data-2", SECOND["id"], None)]


def test_only_the_loop_tries_another_model(desk):
    desk.change(bindings=[SECOND])
    score = {**TWO, "workflow": {"intent": {"evaluate": True}}}
    assert offers(desk, score, ran(), data=MODEL) == []


# ---- a search for better training settings -----------------------------------------------------------------
def test_a_search_goes_on_with_the_best_model_of_the_data_gear(desk):
    assert offers(desk, SEARCH, made(0.6, rows=True), data=MODEL) == [("hpo", MODEL, "data")]


@pytest.mark.parametrize(
    ("request_", "runs"),
    [
        ({}, [made(0.6, rows=True)]),
        (SEARCH, [made(0.9, rows=True)]),
        (SEARCH, [made(0.6)]),
        (SEARCH, [ran()]),
        (SEARCH, [made(0.6, rows=True), made(0.7, "hpo", 2, model="b")]),
        (SEARCH, [made(0.6, rows=True), made(0.6, "hpo", 2)]),
    ],
    ids=[
        "the plan has none",
        "the target is met",
        "there is no data to train on",
        "there is no model",
        "it has made the best model",
        "it has brought nothing",
    ],
)
def test_there_is_no_search_when(desk, request_, runs):
    assert offers(desk, request_, *runs, data=MODEL, hpo=MODEL) == []


def test_a_training_on_the_users_own_data_can_be_searched_too(desk):
    """That data is a folder of the plan, so no gear has to hand it on."""
    assert offers(desk, {**SEARCH, **TRAIN}, made(0.6), data=MODEL) == [("hpo", MODEL, "data")]
    assert offers(desk, {**SEARCH, **TRAIN}, made(0.9), data=MODEL) == []


def test_without_a_target_there_is_always_something_to_gain(desk):
    request = {**SEARCH, **TRAIN, "kpi": {"objectives": [{"metric": "retrieval_map"}]}}
    assert offers(desk, request, made(0.99), data=MODEL) == [("hpo", MODEL, "data")]


def test_the_supervisor_may_choose_between_a_search_and_another_model(desk):
    desk.change(bindings=[SECOND])
    request = {**TWO, **SEARCH}
    first = made(0.6, rows=True)
    models = {"data": MODEL, "hpo": MODEL, "data-2": SECOND["id"]}  # KHAI has prepared both
    another = ("data-2", SECOND["id"], None)
    assert offers(desk, request, first, **models) == [another, ("hpo", MODEL, "data")]

    # it has chosen the other model, which is better: a search goes on with that one now
    better = made(0.7, "data-2", 2, rows=True, **B)
    assert offers(desk, request, first, better, **models) == [("hpo", SECOND["id"], "data-2")]
    # which is worse: the search still goes on with the first one
    worse = made(0.5, "data-2", 2, rows=True, **B)
    assert offers(desk, request, first, worse, **models) == [("hpo", MODEL, "data")]


def test_each_best_model_gets_one_search(desk):
    desk.change(bindings=[SECOND])
    request = {**TWO, **SEARCH}
    first, search = made(0.6, rows=True), made(0.65, "hpo", 2)
    models = {"data": MODEL, "hpo": MODEL, "data-2": SECOND["id"]}
    assert offers(desk, request, first, search, **models) == [("data-2", SECOND["id"], None)]
    better = made(0.7, "data-2", 3, rows=True, **B)
    assert offers(desk, request, first, search, better, **models) == [("hpo-2", SECOND["id"], "data-2")]
    worse = made(0.62, "data-2", 3, rows=True, **B)
    assert offers(desk, request, first, search, worse, **models) == []


def test_a_model_without_these_settings_is_not_searched(desk, monkeypatch):
    monkeypatch.setattr(desk.requests.gears.of("hpo"), "space", lambda work, host: None)
    assert offers(desk, SEARCH, made(0.6, rows=True), data=MODEL) == []


# ---- which gear comes first --------------------------------------------------------------------------------
FAST = {"deployment": {"device": "rtx-pro-6000", "gpu_type": "RTX PRO 6000"}}


def test_no_code_says_which_gear_comes_first(desk):
    """The plan supervisor chooses, as the skill ``next-gear`` tells it. Each gear works once on a model."""
    request, of = {"gears": {"model": FAST}}, {"data": MODEL, "model": MODEL}
    assert offers(desk, request) == [("data", MODEL, None), ("model", MODEL, None)]
    # the loop is still to do after the start model was made faster, and its model needs the same again
    first = ran("model", 1)
    assert offers(desk, request, first, **of) == [("data", MODEL, None)]
    better = made(0.9, number=2, rows=True)
    assert offers(desk, request, first, better, **of) == [("model-2", MODEL, "data")]
