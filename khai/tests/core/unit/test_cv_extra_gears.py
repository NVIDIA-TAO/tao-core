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
        ({"tuning": {}}, "gears.tuning"),
    ],
)
def test_a_wrong_extra_gear_is_refused_with_its_place(gears, problem):
    with pytest.raises(ValueError, match=problem):
        with_gears(gears)


def test_a_site_can_change_what_a_search_does_when_the_request_does_not_say_it():
    shipped = load()["planner"]["gears"]
    values = {"trials": 8, "method": "random", "seed": 0, "default_first": True}
    assert shipped == {"hpo": {**values, "grid_points": 3, "sample_attempts": 20}}
    own = load({"planner": {"gears": {"hpo": {"trials": 3}}}})["planner"]["gears"]
    assert own == {"hpo": {**shipped["hpo"], "trials": 3}}
    with pytest.raises(ValueError, match="trials"):
        load({"planner": {"gears": {"hpo": {"trials": MAX_TRIALS + 1}}}})


def test_the_defaults_that_an_older_plan_was_saved_with_are_still_valid():
    older = deepcopy(load())
    del older["planner"]["gears"]
    assert check(older) == older
