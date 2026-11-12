# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tunable markers carry their search domain; ``tunable_fields`` resolves and checks them, and the
search-space helpers run against a schema double (the model schemas live in the gear repos)."""

from typing import Annotated, Literal

import pytest
from pydantic import Field

from khai.core.cv.config.tuning import (
    Tunable,
    as_config,
    check_overrides,
    check_space,
    default_space,
    merge_space,
    trial_config,
    tunable_fields,
)
from khai.core.cv.schema.common import (
    Document,
    Fraction,
    HyperparameterSpace,
    NonNegativeFloat,
    ParamRange,
    Positive,
    PositiveFloat,
)
from khai.core.cv.vocab import Name


class _Schedule(Name):
    """A test scheduler enum."""

    COSINE = "cosine"
    CONSTANT = "constant"


class _Train(Document):
    """A training section with tunable fields of each shape."""

    lr: Annotated[PositiveFloat, Tunable(1e-6, 1e-3, scale="log")] = 0.0001
    epochs: Annotated[Positive, Tunable(1, 50, default_search=False)] = 10
    weight_decay: Annotated[NonNegativeFloat, Tunable(1e-6, 0.1, scale="log")] = 0.05
    schedule: Annotated[_Schedule, Tunable()] = _Schedule.COSINE
    variant: Annotated[Literal["a", "b"], Tunable()] = "a"
    flag: Annotated[bool, Tunable(default_search=False)] = False
    dropout: Annotated[Fraction | None, Tunable(0.0, 0.5)] = None


class _Experiment(Document):
    """An experiment config nesting a training section."""

    train: _Train = Field(default_factory=_Train)
    device: str = "cuda"


EXPERIMENT_SCHEMA = _Experiment.model_json_schema()


def _domains(model=_Experiment):
    return tunable_fields(model.model_json_schema())


def test_each_marker_becomes_a_domain_of_the_field_type():
    fields = _domains()
    assert fields["train.lr"].low == 1e-6 and fields["train.lr"].scale == "log"
    assert fields["train.lr"].json_type == "number"
    assert fields["train.epochs"].json_type == "integer"
    assert fields["train.epochs"].default_search is False
    assert fields["train.schedule"].choices == ("cosine", "constant")
    assert fields["train.variant"].choices == ("a", "b")
    assert fields["train.flag"].choices == (True, False)
    # a nullable field's domain applies to its non-null branch
    assert fields["train.dropout"].low == 0.0 and fields["train.dropout"].json_type == "number"
    assert "train.device" not in fields and "device" not in fields


@pytest.mark.parametrize(
    "marker",
    [
        Tunable(),  # a numeric field needs low/high or choices
        Tunable(2, 1),  # low above high
        Tunable(1, 1e9),  # high above the field's bound (PositiveFloat has none; use Fraction below)
        Tunable(0, 1, scale="log"),  # log needs low > 0
        Tunable(1, 10, step=2, scale="log"),  # log takes no step
        Tunable(1.5, 10.5),  # integer field: integer low/high/step
    ],
)
def test_an_invalid_numeric_domain_is_rejected(marker):
    class Bad(Document):
        """One badly marked field."""

        value: Annotated[Fraction, marker] = 0.5

    with pytest.raises(ValueError, match="value"):
        tunable_fields(Bad.model_json_schema())


def test_an_integer_field_needs_integer_bounds():
    class Bad(Document):
        """An integer field with fractional bounds."""

        count: Annotated[Positive, Tunable(1.5, 10.5)] = 2

    with pytest.raises(ValueError, match="integer"):
        tunable_fields(Bad.model_json_schema())


def test_a_choice_must_fit_the_field():
    class Bad(Document):
        """A candidate whose choices fail the field's own bounds."""

        ratio: Annotated[Fraction, Tunable(choices=(0.5, 1.5))] = 0.5

    with pytest.raises(ValueError, match="choice"):
        tunable_fields(Bad.model_json_schema())


def test_a_non_scalar_field_cannot_be_tunable():
    class Bad(Document):
        """A list field cannot be searched."""

        sizes: Annotated[tuple[int, ...], Tunable(1, 4)] = ()

    with pytest.raises(ValueError, match="scalar"):
        tunable_fields(Bad.model_json_schema())


# ---- search spaces and trial configs ------------------------------------------------------------------
def test_the_default_space_holds_the_default_search_params_typed():
    space = default_space(EXPERIMENT_SCHEMA)
    params = space.params
    assert set(params) == {
        "train.lr",
        "train.weight_decay",
        "train.schedule",
        "train.variant",
        "train.dropout",
    }
    assert params["train.lr"].type == "number"
    assert params["train.schedule"].choices == ("cosine", "constant")


def test_merge_space_adds_replaces_and_removes_only_tunable_paths():
    base = default_space(EXPERIMENT_SCHEMA)
    override = HyperparameterSpace.parse(
        {"params": {"train.lr": {"low": 1e-5, "high": 1e-4}}}
    )
    merged = merge_space(base, override, EXPERIMENT_SCHEMA)
    assert merged.params["train.lr"].high == 1e-4
    assert merged.params["train.lr"].type == "number"
    removed = merge_space(
        base, HyperparameterSpace.parse({"params": {"train.schedule": None}}), EXPERIMENT_SCHEMA
    )
    assert "train.schedule" not in removed.params
    for bad in (
        {"params": {"train.device": {"low": 0, "high": 1}}},  # not tunable
        {"params": {"train.lr": {"low": 0, "high": 1}}},  # outside the field (lr must be > 0)
        {"params": {path: None for path in base.params}},  # empties the space
    ):
        with pytest.raises(ValueError):
            merge_space(base, HyperparameterSpace.parse(bad), EXPERIMENT_SCHEMA)


def test_check_space_rejects_untunable_paths_and_invalid_ranges():
    with pytest.raises(ValueError, match="tunable"):
        check_space(
            HyperparameterSpace.parse({"params": {"train.device": {"low": 0, "high": 1}}}),
            EXPERIMENT_SCHEMA,
        )


def test_overrides_apply_to_tunable_fields_and_validate_values():
    assert check_overrides({"train.epochs": 5, "train.variant": "b"}, EXPERIMENT_SCHEMA)
    for bad in (
        {"train.device": "cpu"},  # not tunable
        {"train.epochs": 0},  # fails the field
        {"train.schedule": "step"},  # not an enum value
        {"train.lr": -1},  # fails the field
    ):
        with pytest.raises(ValueError):
            check_overrides(bad, EXPERIMENT_SCHEMA)


def test_as_config_nests_dot_paths():
    assert as_config({"train.epochs": 5, "train.variant": "b"}) == {
        "train": {"epochs": 5, "variant": "b"},
    }


def test_trial_config_merges_and_validates_against_a_schema():
    manifest = {
        "defaults": {"train": {"epochs": 10}},
        "config_schema": EXPERIMENT_SCHEMA,
    }
    config = trial_config(manifest, {}, {"train.epochs": 3, "train.lr": 1e-4})
    assert config["train"]["epochs"] == 3
    assert config["train"]["lr"] == 1e-4
    with pytest.raises(ValueError):
        trial_config(manifest, {}, {"train.epochs": 0})
    with pytest.raises(ValueError):
        trial_config(manifest, {}, {"train.device": "cpu"})


def test_a_param_range_needs_bounds_or_choices():
    with pytest.raises(ValueError, match="low and high"):
        ParamRange(low=0)
    with pytest.raises(ValueError):
        ParamRange()
    ParamRange(low=1e-6, high=1e-3, scale="log")
    ParamRange(choices=(1, 2))
    with pytest.raises(ValueError):
        HyperparameterSpace.parse({"params": {}})


def test_default_space_needs_a_default_search_param():
    class Bare(Document):
        """A config with only out-of-default-search or unmarked fields."""

        epochs: Annotated[Positive, Tunable(1, 50, default_search=False)] = 10
        device: str = "cuda"

    with pytest.raises(ValueError, match="default search space"):
        default_space(Bare.model_json_schema())
