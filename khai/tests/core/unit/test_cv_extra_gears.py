# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a request says about the gears that a plan may run after its Data Gear, and what a site says for
everything that a request leaves out."""

from copy import deepcopy

import pytest

from khai.core.cv.defaults import check, load
from khai.core.cv.request import normalize
from khai.core.cv.schema.request import MAX_TRIALS

REQUEST = {
    "schema_version": 1,
    "workflow": "deft",
    "deft": {"iterations": 2},
    "task": "segmentation.semantic.v1",
    "data": {"proxy": "/v", "mining_pool": "/p"},
}
SPACE = {"params": {"train.optim.lr": {"low": 1e-5, "high": 1e-4}, "train.optim.weight_decay": None}}


def with_gears(gears):
    """The canonical form of a request with these extra gears."""
    return normalize({**REQUEST, "gears": gears})


def test_an_extra_gear_keeps_what_the_request_gives_and_nothing_else():
    assert with_gears({"hpo": {}})["gears"] == {"hpo": {}}
    given = {"trials": 4, "method": "grid", "seed": 7, "default_first": False}
    given |= {"gpus_per_trial": 1, "epochs": 3}
    assert with_gears({"hpo": given})["gears"] == {"hpo": given}
    assert with_gears({"hpo": {**given, "epochs": None}})["gears"]["hpo"].keys() == given.keys() - {"epochs"}


def test_none_in_a_search_space_stays_for_it_means_do_not_search_this():
    canonical = with_gears({"hpo": {"space": SPACE}})
    assert canonical["gears"] == {"hpo": {"space": SPACE}}
    assert normalize(canonical) == canonical


def test_the_model_gear_keeps_its_precisions():
    assert with_gears({"model": {}})["gears"] == {"model": {}}
    assert with_gears({"model": {"precisions": None}})["gears"] == {"model": {}}
    canonical = with_gears({"model": {"precisions": ["int8"]}, "hpo": {}})
    assert canonical["gears"] == {"model": {"precisions": ["int8"]}, "hpo": {}}
    assert normalize(canonical) == canonical


def test_a_user_can_say_that_no_model_gear_is_wanted():
    """A plan with a limit on speed has it by itself, so to leave it out is not the same as to refuse it."""
    canonical = with_gears({"model": None, "hpo": None})
    assert canonical["gears"] == {"model": None}
    assert normalize(canonical) == canonical


@pytest.mark.parametrize("gears", [None, {}, {"hpo": None}])
def test_a_request_without_an_extra_gear_has_no_such_block(gears):
    assert "gears" not in with_gears(gears) and "gears" not in normalize(REQUEST)


@pytest.mark.parametrize(
    ("gears", "problem"),
    [
        ({"hpo": {"trials": 0}}, "gears.hpo.trials"),
        ({"hpo": {"trials": MAX_TRIALS + 1}}, "gears.hpo.trials"),
        ({"hpo": {"method": "bayes"}}, "gears.hpo.method"),
        ({"hpo": {"seed": -1}}, "gears.hpo.seed"),
        ({"hpo": {"epochs": 0}}, "gears.hpo.epochs"),
        ({"hpo": {"gpus_per_trial": 0}}, "gears.hpo.gpus_per_trial"),
        ({"hpo": {"space": {"params": {}}}}, "gears.hpo.space.params"),
        ({"hpo": {"space": {"params": {"train.optim.lr": {"low": 1e-5}}}}}, "low and high together"),
        ({"hpo": {"when": "always"}}, "gears.hpo.when"),
        ({"model": {"precisions": []}}, "gears.model.precisions"),
        ({"model": {"precisions": ["fp4"]}}, "gears.model.precisions"),
        ({"model": {"precisions": ["fp32"]}}, "gears.model.precisions"),
        ({"model": {"precisions": ["fp16", "fp16"]}}, "precisions must name each precision once"),
        ({"tuning": {}}, "gears.tuning"),
    ],
)
def test_a_wrong_extra_gear_is_refused_with_its_place(gears, problem):
    with pytest.raises(ValueError, match=problem):
        with_gears(gears)


def test_a_site_can_change_what_an_extra_gear_does_when_the_request_does_not_say_it():
    shipped = load()["planner"]["gears"]
    values = {"trials": 8, "method": "random", "seed": 0, "default_first": True}
    assert shipped["hpo"] == {**values, "grid_points": 3, "sample_attempts": 20}
    assert shipped["model"] == {"precisions": ["fp16", "int8"]}
    own = {"hpo": {"trials": 3}, "model": {"precisions": ["fp16"]}}
    changed = load({"planner": {"gears": own}})["planner"]["gears"]
    assert changed == {"hpo": {**shipped["hpo"], "trials": 3}, "model": {"precisions": ["fp16"]}}
    with pytest.raises(ValueError, match="trials"):
        load({"planner": {"gears": {"hpo": {"trials": MAX_TRIALS + 1}}}})
    with pytest.raises(ValueError, match="precisions"):
        load({"planner": {"gears": {"model": {"precisions": []}}}})


def test_the_defaults_that_an_older_plan_was_saved_with_are_still_valid():
    older = deepcopy(load())
    del older["planner"]["gears"]
    assert check(older) == older
