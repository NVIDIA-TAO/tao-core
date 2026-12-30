# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The settings of each trial of a search: always the same for the same search, and never the same twice."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from skill_support import skill_code

from khai.core.cv.config.search_space import grid_size, search_space
from khai.core.cv.defaults import load
from khai.harness.cv.registries.models import ModelRegistry, catalog_specs
from khai.harness.workflow.steps.code import RuleCall

grid = skill_code("hpo-gear/propose", "sampler.py:grid")
propose = skill_code("hpo-gear/propose", "propose.py:propose")

MODEL = "siglip2-pas"
SCHEDULER, WARMUP = "train.optim.scheduler", "train.optim.warmup_steps"
MODELS = ModelRegistry(catalog_specs(), defaults=load())
SPACE = search_space(MODELS.get(MODEL).manifest["config_schema"])["params"]


def search(*names, **changes):
    """A search over these settings of the model, all that it searches by default without names."""
    params = {name: SPACE[name] for name in names or SPACE}
    space = {"params": params, "grid_points": 3, "sample_attempts": 20}
    return {"method": "random", "seed": 0, "default_first": True, "space": space, **changes}


def proposed(search, trial, config=None, models=MODELS):
    """What the step gives for one trial."""
    request = {"search": search, "trial": trial, "model": MODEL, "config": config or {}}
    return propose(RuleCall({}, {}, request, trial, Path(), models=models))


def trials(search, count, **more):
    """The settings of the first trials; None after the last one."""
    return [proposed(search, number, **more)["hyperparameters"] for number in range(1, count + 1)]


def test_the_first_trial_has_the_settings_of_the_plan():
    assert proposed(search(), 1) == {"hyperparameters": None, "is_default": True, "found": True}
    other = proposed(search(default_first=False), 1)
    assert other["found"] and not other["is_default"] and other["hyperparameters"].keys() == SPACE.keys()


def test_a_trial_has_the_same_settings_each_time_whatever_other_trials_are_asked_for():
    in_order = trials(search(), 5)
    assert [proposed(search(), number)["hyperparameters"] for number in (4, 2, 5)] == [
        in_order[3],
        in_order[1],
        in_order[4],
    ]
    assert trials(search(seed=1), 5)[1:] != in_order[1:]


def test_all_values_are_inside_their_ranges_and_of_the_right_type():
    for settings in trials(search(default_first=False), 20):
        for name, value in settings.items():
            range = SPACE[name]
            assert value in range["choices"] if "choices" in range else range["low"] <= value <= range["high"]
        assert type(settings[WARMUP]) is int and settings[WARMUP] % 50 == 0


@pytest.mark.parametrize("method", ["random", "grid"])
def test_no_settings_are_tried_twice_and_the_search_ends_when_all_were_tried(method):
    """The model has three schedulers and trains with "cosine" when nobody says otherwise: trial 1 has it."""
    found = trials(search(SCHEDULER, method=method), 5)
    assert found[0] is None and found[3:] == [None, None]
    assert sorted(settings[SCHEDULER] for settings in found[1:3]) == ["constant", "linear"]
    over = proposed(search(SCHEDULER, method=method), 4)
    assert over == {"hyperparameters": None, "is_default": False, "found": False}


def test_settings_that_the_plan_has_already_are_no_new_trial():
    own = {"train": {"optim": {"scheduler": "linear"}}}
    found = trials(search(SCHEDULER, method="grid"), 4, config=own)
    assert [settings and settings[SCHEDULER] for settings in found] == [None, "cosine", "constant", None]


def test_a_grid_goes_through_all_combinations_in_order():
    space = search(SCHEDULER, WARMUP, method="grid", default_first=False)
    space["space"]["params"][WARMUP] = {"type": "integer", "low": 0, "high": 100, "scale": "linear"}
    assert [(one[SCHEDULER], one[WARMUP]) for one in trials(space, 4)] == [
        ("cosine", 0),
        ("cosine", 50),
        ("cosine", 100),
        ("constant", 0),
    ]
    assert proposed(space, 9)["found"] and not proposed(space, 10)["found"]


def test_settings_that_the_model_does_not_take_are_left_out():
    """A model may take a value only together with another one, which no single range can say."""

    def configure(config):
        if config["train"]["optim"][SCHEDULER.rpartition(".")[2]] == "constant":
            raise ValueError("not with this optimizer")
        return config

    models = SimpleNamespace(get=lambda id: SimpleNamespace(configure=configure))
    for method in ("random", "grid"):
        found = trials(search(SCHEDULER, method=method, default_first=False), 3, models=models)
        assert sorted(one[SCHEDULER] for one in found[:2]) == ["cosine", "linear"] and found[2] is None


def test_the_points_of_a_grid_never_leave_their_range():
    """0 + 3 x 0.1 is a little more than 0.3 for a computer."""
    stepped = {"type": "number", "low": 0.0, "high": 0.3, "step": 0.1}
    log = {"type": "number", "low": 0.001, "high": 0.3, "scale": "log"}
    space = {"params": {"a": stepped, "b": log}}
    points = list(grid(space, 4))
    assert len(points) == grid_size(space, 4) == 16
    assert max(point["a"] for point in points) == 0.3
    assert all(0.001 <= point["b"] <= 0.3 for point in points)
