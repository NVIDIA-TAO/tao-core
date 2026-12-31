# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which gears of a CV plan may run next, and on which model."""

from dataclasses import replace

import pytest
from cv_plan_support import MODEL
from cv_request_support import copied, made, offers, offers_after, ran, small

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


# ---- small copies of the best model ------------------------------------------------------------------------
HERE = {"device": "rtx-pro-6000", "runtime": "trt"}  # the GPU of the desk's worker
LATENCY = {"task": "system", "metric": "latency_ms", "max": 5}
FAST = {"kpi": {"objectives": [{"target": 0.85}], "guards": [LATENCY]}, "deployment": HERE}
COPIES = {"gears": {"model": {}}, "deployment": HERE}
SLOW = small("fp16", 0.89, "latency_ms", latency_ms=8.0)
FITS = small("int8", 0.87, latency_ms=4.0)
GEARS_OF = {"data": MODEL, "model": MODEL, "hpo": MODEL}


def test_the_best_model_gets_small_copies_once(desk):
    good = made(0.9, rows=True)
    assert offers(desk, FAST, good, **GEARS_OF) == [("model", MODEL, "data")]
    assert offers(desk, FAST, good, copied(SLOW), **GEARS_OF) == []
    assert offers(desk, FAST, good, copied(SLOW, FITS), **GEARS_OF) == []
    # also when the gear has ended before it had judged any copy
    assert offers(desk, FAST, good, ran("model", 2), **GEARS_OF) == []


def test_no_code_says_which_gear_comes_first(desk):
    """The plan supervisor chooses, as the skill ``next-gear`` tells it."""
    assert offers(desk, FAST) == [("data", MODEL, None), ("model", MODEL, None)]
    assert why(desk, FAST)["model"] == (
        "only an engine of a small copy shows the latency_ms. No gear has made a model yet, so these would be"
        " copies of the start model"
    )
    # the loop is still to do after the copies of the start model, and then its model gets copies too
    slow = copied(SLOW, number=1)
    assert offers(desk, FAST, slow, **GEARS_OF) == [("data", MODEL, None)]
    assert offers(desk, FAST, copied(FITS, number=1), **GEARS_OF) == [("data", MODEL, None)]
    better = made(0.9, number=2, rows=True)
    assert offers(desk, FAST, slow, better, **GEARS_OF) == [("model-2", MODEL, "data")]


def test_a_plan_that_only_wants_copies_needs_no_other_gear(desk):
    """The Model Gear scores the start model itself, so nothing is left for the Data Gear."""
    request = {**FAST, "workflow": {"intent": {"evaluate": True}}}
    assert [gear for gear, _, _ in offers(desk, request)] == ["data", "model"]
    scored = {"baseline": made(0.88).delivered["best"]}
    for copy in (SLOW, FITS):
        run = copied(copy, number=1)
        run = replace(run, delivered={**run.delivered, **scored})
        assert offers(desk, request, run, **GEARS_OF) == []
    # a gap analysis is more than that
    both = {**FAST, "workflow": {"intent": {"analyze": True}}}
    assert offers(desk, both, run, **GEARS_OF) == [("data", MODEL, None)]


@pytest.mark.parametrize(
    ("request_", "run"),
    [
        ({"deployment": HERE}, made(0.9, rows=True)),
        ({**FAST, "gears": {"model": None}}, made(0.9, rows=True)),
    ],
    ids=["the user has no limit", "the user wants none"],
)
def test_there_are_no_small_copies_when(desk, request_, run):
    assert offers(desk, request_, run, data=MODEL) == []


def test_without_a_better_model_the_start_model_can_still_be_copied(desk):
    """The loop has ended before it had made anything."""
    assert offers(desk, FAST, ran(), data=MODEL) == [("model", MODEL, None)]


def test_the_supervisor_reads_why_small_copies_can_be_made(desk):
    good, two = made(0.9), [LATENCY, {"task": "system", "metric": "memory_mb", "max": 600}]
    assert why(desk, FAST, good, data=MODEL) == {
        "model": "only an engine of a small copy shows the latency_ms"
    }
    both = {**FAST, "kpi": {**FAST["kpi"], "guards": two}}
    assert why(desk, both, good, data=MODEL)["model"].endswith("shows the latency_ms and the memory_mb")
    named = why(desk, COPIES, good, data=MODEL)
    assert named == {"model": "the user wants a small copy of the best model"}
    missed = why(desk, FAST, made(0.6), data=MODEL)["model"]
    assert missed.endswith(". But the best model misses a target, and a small copy is never more accurate")


def test_small_copies_are_made_of_the_best_model_of_all_gears(desk):
    request = {**FAST, **SEARCH}
    runs = [made(0.6, rows=True), made(0.9, "hpo", 2, model="b")]
    assert offers(desk, request, *runs, **GEARS_OF) == [("model", MODEL, "hpo")]


def test_a_better_model_can_help_when_no_copy_fits(desk):
    """The model is good enough, but its copies are not: a more accurate one has more to lose."""
    desk.change(bindings=[SECOND])
    request, good = {**TWO, **FAST, "kpi": {**KPI, "guards": [LATENCY]}, **SEARCH}, made(0.9, rows=True)
    models = {**GEARS_OF, "data-2": SECOND["id"]}
    assert offers(desk, request, good, **models) == [("model", MODEL, "data")]
    missed = why(desk, request, good, copied(SLOW), **models)
    assert list(missed) == ["data-2", "hpo"]
    assert all(
        one.startswith("no small copy of the best model meets every target") for one in missed.values()
    )
    # a copy that fits is what the user wants
    assert offers(desk, request, good, copied(SLOW, FITS), **models) == []

    # the search has found a better model, which gets small copies of its own
    better = made(0.95, "hpo", 3, model="b")
    assert offers(desk, request, good, copied(SLOW), better, **models)[-1] == ("model-2", MODEL, "hpo")


def test_such_a_gear_looks_for_the_best_model_that_it_can_find(desk):
    request, good = {**FAST, **SEARCH}, made(0.9, rows=True)

    def beyond(gear, *runs):
        found, work, facts = offers_after(desk, request, *runs, **GEARS_OF)
        return found.beyond_target(work, facts, gear)

    assert not beyond("data")
    assert not beyond("hpo", made(0.6, rows=True))  # it goes on until the model meets its target
    assert not beyond("model", good)
    assert beyond("hpo", good, copied(SLOW))
    assert beyond("hpo", good, copied(SLOW), ran("hpo", 3))  # the same when it runs already
    assert not beyond("model-2", good, copied(SLOW), made(0.95, "hpo", 3, model="b"))


def test_without_a_target_the_copy_is_the_last_thing_that_is_missing(desk):
    request = {**COPIES, **TRAIN, "gears": {"model": {}, "hpo": {}}}
    request["kpi"] = {"objectives": [{"metric": "retrieval_map"}]}
    assert offers(desk, request, made(0.6), **GEARS_OF) == [("hpo", MODEL, "data"), ("model", MODEL, "data")]
    assert offers(desk, request, made(0.6), copied(FITS), **GEARS_OF) == []
