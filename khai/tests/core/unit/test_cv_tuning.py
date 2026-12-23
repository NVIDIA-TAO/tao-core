# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tunable markers carry their search domain; ``tunable_fields`` resolves and checks them, and the
search-space helpers run against a schema double (the model schemas live in the gear repos)."""

from typing import Annotated, Literal

import pytest
from pydantic import Field

from khai.core.cv.config.tuning import (
    Tunable,
    _default_space,
    as_config,
    check_configuration_overrides,
    check_overrides,
    configuration_fields,
    configuration_space,
    merge_configuration_space,
    tunable_fields,
    tunable_map,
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


def test_a_param_range_needs_bounds_or_choices():
    with pytest.raises(ValueError, match="low and high"):
        ParamRange(low=0)
    with pytest.raises(ValueError):
        ParamRange()
    ParamRange(low=1e-6, high=1e-3, scale="log")
    ParamRange(choices=(1, 2))
    with pytest.raises(ValueError):
        HyperparameterSpace.parse({"params": {}})


# ---- describe-document configurations -----------------------------------------------------------------
def _configuration() -> dict:
    """A describe document's configuration entry for ``_Experiment``: its schema, resolved defaults
    and the ``tunable`` ranges ``tunable_map`` publishes (what ``Offers.configuration`` returns)."""
    return {
        "schema": EXPERIMENT_SCHEMA,
        "defaults": _Experiment().model_dump(mode="json"),
        "tunable": tunable_map(EXPERIMENT_SCHEMA),
    }


def test_tunable_map_carries_each_fields_resolved_range():
    tunable = tunable_map(EXPERIMENT_SCHEMA)
    assert set(tunable) == set(_domains())
    assert tunable["train.lr"] == {
        "low": 1e-6,
        "high": 1e-3,
        "scale": "log",
        "step": None,
        "choices": None,
        "default_search": True,
    }
    assert tunable["train.epochs"]["default_search"] is False
    assert tunable["train.schedule"]["choices"] == ["cosine", "constant"]
    assert tunable["train.flag"]["choices"] == [True, False]


def test_configuration_fields_match_the_schema_fields():
    assert configuration_fields(_configuration()) == _domains()


def test_configuration_space_matches_the_schema_space():
    configuration = _configuration()
    space = configuration_space(configuration)
    assert space == _default_space(tunable_fields(EXPERIMENT_SCHEMA))
    merged = merge_configuration_space(
        space,
        HyperparameterSpace.parse({"params": {"train.epochs": {"low": 5, "high": 20}}}),
        configuration,
    )
    assert merged.params["train.epochs"].low == 5
    for bad in (
        {"params": {"train.device": {"low": 0, "high": 1}}},  # not tunable
        {"params": {"train.lr": {"low": 0, "high": 1}}},  # outside the field (lr must be > 0)
    ):
        with pytest.raises(ValueError):
            merge_configuration_space(space, HyperparameterSpace.parse(bad), configuration)


def test_configuration_overrides_are_checked_against_the_declared_ranges():
    configuration = _configuration()
    values = {"train.lr": 5e-4, "train.epochs": 30, "train.variant": "b"}
    assert check_configuration_overrides(values, configuration) == values
    for bad in ({"train.device": "cpu"}, {"train.epochs": 0}, {"train.lr": -1}):
        with pytest.raises(ValueError):
            check_configuration_overrides(bad, configuration)


def test_a_configuration_rejects_a_tunable_path_the_schema_lacks():
    configuration = _configuration()
    configuration["tunable"] = {
        **configuration["tunable"],
        "train.missing": {"low": 1, "high": 2},
    }
    with pytest.raises(ValueError, match="no config field"):
        configuration_fields(configuration)


def test_a_configuration_rejects_an_invalid_range():
    configuration = _configuration()
    configuration["tunable"] = {
        **configuration["tunable"],
        "train.lr": {**configuration["tunable"]["train.lr"], "low": 0.5, "high": 0.1},
    }
    with pytest.raises(ValueError, match="low < high"):
        configuration_fields(configuration)
