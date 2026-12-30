# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which training settings a search tries: the model's own search space, with the changes of the request."""

import pytest

from khai.core.cv.config.search_space import MAX_ATTEMPTS, MAX_VALUES, search_space, searched_epochs
from khai.core.cv.config.tuning import default_space
from khai.harness.cv.registries.models import catalog_specs

LR, DECAY, WARMUP = "train.optim.lr", "train.optim.weight_decay", "train.optim.warmup_steps"
SCHEDULER, EPOCHS = "train.optim.scheduler", "train.num_epochs"
OPTIMIZER = {
    "lr": {"type": "number", "exclusiveMinimum": 0, "automl": {"low": 1e-6, "high": 1e-3, "scale": "log"}},
    "weight_decay": {"type": "number", "minimum": 0, "automl": {"low": 0.0, "high": 0.1}},
    "warmup_steps": {"type": "integer", "minimum": 0, "automl": {"low": 0, "high": 1000, "step": 50}},
    "scheduler": {"enum": ["cosine", "constant"], "automl": {}},
    "momentum": {"type": "number"},
}
EPOCHS_FIELD = {"low": 1, "high": 50, "default_search": False}
TRAIN = {
    "optim": {"type": "object", "properties": OPTIMIZER},
    "num_epochs": {"type": "integer", "minimum": 1, "automl": EPOCHS_FIELD},
}
SCHEMA = {"type": "object", "properties": {"train": {"type": "object", "properties": TRAIN}}}


def searched(changes=None, fixed=()):
    """The settings that are searched, by name."""
    return search_space(SCHEMA, changes, fixed)["params"]


def change(name, **range):
    """The change of one setting's range."""
    return {"params": {name: range}}


def test_without_changes_it_is_the_models_own_space():
    assert searched() == {
        LR: {"type": "number", "low": 1e-6, "high": 1e-3, "scale": "log"},
        DECAY: {"type": "number", "low": 0.0, "high": 0.1, "scale": "linear"},
        WARMUP: {"type": "integer", "low": 0, "high": 1000, "scale": "linear", "step": 50},
        SCHEDULER: {"type": "string", "scale": "linear", "choices": ["cosine", "constant"]},
    }


def test_a_request_can_narrow_add_and_leave_out_settings():
    changes = {
        "params": {LR: {"low": 1e-5, "high": 1e-4}, EPOCHS: {"low": 1, "high": 5}, DECAY: None},
        "grid_points": 4,
    }
    space = search_space(SCHEMA, changes)
    assert space["grid_points"] == 4 and "sample_attempts" not in space
    assert space["params"].keys() == {LR, WARMUP, SCHEDULER, EPOCHS}
    assert space["params"][EPOCHS] == {"type": "integer", "low": 1, "high": 5, "scale": "linear"}


def test_a_new_range_keeps_the_scale_of_the_model_unless_the_request_says_another_one():
    assert searched(change(LR, low=1e-5, high=1e-4))[LR]["scale"] == "log"
    assert searched(change(LR, low=1e-5, high=1e-4, scale="linear"))[LR]["scale"] == "linear"
    stepped = searched(change(LR, low=1e-5, high=1e-4, step=1e-5))[LR]
    assert (stepped["scale"], stepped["step"]) == ("linear", 1e-5)
    assert "step" not in searched(change(WARMUP, low=0, high=10))[WARMUP]
    assert searched(change(LR, choices=[1e-5, 1e-4]))[LR]["choices"] == [1e-5, 1e-4]


def test_a_value_that_the_user_gave_is_not_searched_unless_the_search_names_it():
    fixed = [LR, "train.optim.momentum"]
    assert LR not in searched(fixed=fixed)
    assert LR not in searched(change(DECAY, low=0, high=0.01), fixed)
    assert searched(change(LR, low=1e-5, high=1e-4), fixed)[LR]["low"] == 1e-5


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        (change("train.optim.momentum", low=0, high=1), "momentum is no setting that can be searched. .*lr"),
        (change("lr", low=1e-5, high=1e-4), "lr is no setting that can be searched"),
        (change(LR, low=-1, high=1e-4), "exclusiveMinimum 0"),
        (change(LR, low=1e-4, high=1e-5), "low < high"),
        (change(WARMUP, low=0.5, high=10), "integer low/high"),
        (change(SCHEDULER, choices=["cosine", "zigzag"]), "zigzag"),
        (change(LR, low="1e-5", high=1e-4), "Invalid search space"),
        (change(LR), "low and high together"),
        ({"params": {LR: None, DECAY: None, WARMUP: None, SCHEDULER: None}}, "no setting is left"),
    ],
)
def test_a_space_that_the_model_cannot_search_is_refused(changes, problem):
    with pytest.raises(ValueError, match=problem):
        search_space(SCHEMA, changes)


def test_nothing_is_left_when_the_user_fixed_everything():
    with pytest.raises(ValueError, match="no setting is left"):
        search_space(SCHEMA, None, [LR, DECAY, WARMUP, SCHEDULER])


def test_a_model_may_have_no_setting_for_a_search():
    with pytest.raises(ValueError, match="it has no setting for a search"):
        search_space({"type": "object", "properties": {"lr": {"type": "number"}}})


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({**change(DECAY, low=0, high=0.1), "sample_attempts": MAX_ATTEMPTS + 1}, "sample_attempts is 101"),
        ({**change(DECAY, low=0, high=0.1), "grid_points": MAX_VALUES + 1}, "grid_points gives 1001 values"),
        (change(DECAY, low=0, high=0.1, step=1e-9), "weight_decay gives 100000000 values"),
        (change(DECAY, choices=[n / 1e5 for n in range(MAX_VALUES + 1)]), "weight_decay gives 1001 values"),
    ],
)
def test_a_search_that_is_far_too_fine_is_refused(changes, problem):
    with pytest.raises(ValueError, match=problem):
        search_space(SCHEMA, changes)


def test_a_model_without_a_space_of_its_own_can_be_searched_when_the_request_names_the_settings():
    epochs = {"num_epochs": TRAIN["num_epochs"]}
    schema = {"type": "object", "properties": {"train": {"type": "object", "properties": epochs}}}
    with pytest.raises(ValueError, match="no setting is left"):
        search_space(schema)
    assert search_space(schema, change(EPOCHS, low=2, high=4))["params"].keys() == {EPOCHS}


def test_the_setting_that_says_how_long_a_training_is():
    assert searched_epochs(search_space(SCHEMA)) is None
    assert searched_epochs(search_space(SCHEMA, change(EPOCHS, low=1, high=5))) == EPOCHS


def test_the_shipped_model_can_be_searched_as_it_is():
    schema = next(spec for spec in catalog_specs() if spec.id == "siglip2-pas").manifest["config_schema"]
    assert search_space(schema)["params"].keys() == default_space(schema).params.keys()
    for name in search_space(schema)["params"]:
        assert name.startswith("train.optim.")
