# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which training settings a search tries, and between which values.

Each model of the catalog says which of its settings can be searched, and which of them are searched when
nobody says otherwise (``khai.core.cv.config.tuning``). A request can narrow a range, add a setting or leave
one out. A setting whose value the user has given keeps that value, unless the request names it in the search
itself.
"""

import math
from collections.abc import Collection, Mapping
from typing import Any

from khai.core.cv.config.tuning import Domain, check_space, default_space, tunable_fields
from khai.core.cv.schema.common import HyperparameterSpace, ParamRange

_EPOCHS = ("epochs", "num_epochs")  # how a model's configuration names the length of a training
# The settings of a trial are worked out by the gateway itself, so a request must not make that long
MAX_VALUES = 1000  # of one setting: its choices, its steps, or its points in a grid
MAX_ATTEMPTS = 100  # until a trial has settings that no other trial had


def search_space(
    schema: Mapping[str, Any], changes: Mapping[str, Any] | None = None, fixed: Collection[str] = ()
) -> dict[str, Any]:
    """The search space of a model, a ``HyperparameterSpace`` as JSON. ``schema``: the schema of the model's
    configuration. ``changes``: what the request says, in the same form; None for a setting means "do not
    search it". ``fixed``: the settings whose value the user has given, by dotted name. ``ValueError`` says
    what cannot be searched."""
    fields, params, limits = tunable_fields(schema), {}, {}
    if any(field.default_search for field in fields.values()):
        params = {name: range for name, range in default_space(schema).params.items() if name not in fixed}
    if changes:
        changed = HyperparameterSpace.parse(changes, "search space")
        limits = {"grid_points": changed.grid_points, "sample_attempts": changed.sample_attempts}
        for name, range in changed.params.items():
            if name not in fields:
                known = ", ".join(sorted(fields)) or "none"
                raise ValueError(f"{name} is no setting that can be searched. This model has {known}")
            params[name] = range and _with_own_scale(range, fields[name])
    params = {name: range for name, range in params.items() if range is not None}
    if not params:
        raise ValueError("no setting is left to search" if fields else "it has no setting for a search")
    space = check_space(HyperparameterSpace(params=params, **limits), schema)
    _check_size(space)
    return space.model_dump(mode="json", exclude_unset=True, exclude_none=True)


def searchable(schema: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The settings of a model that a search can try out, by dotted name: the values that make sense for each,
    and whether it is searched when nobody says otherwise (``by_default``)."""
    shown = ("low", "high", "scale", "step", "choices")
    found = {}
    for name, field in sorted(tunable_fields(schema).items()):
        values = {one: getattr(field, one) for one in shown if getattr(field, one) is not None}
        found[name] = {**values, "by_default": field.default_search}
    return found


def _check_size(space: HyperparameterSpace) -> None:
    """``ValueError`` for a search that is far too fine."""
    if (space.sample_attempts or 0) > MAX_ATTEMPTS:
        raise ValueError(f"sample_attempts is {space.sample_attempts}, the most is {MAX_ATTEMPTS}")
    values = {"grid_points": space.grid_points or 0}
    for name, range in space.params.items():
        values[name] = len(range.choices or ()) or (range.step and (range.high - range.low) / range.step) or 0
    for name, count in values.items():
        if count > MAX_VALUES:
            raise ValueError(f"{name} gives {count:.0f} values of one setting, the most is {MAX_VALUES}")


def _with_own_scale(range: ParamRange, field: Domain) -> ParamRange:
    """A range that says nothing of its scale has the one of the model: a learning rate is searched by its
    order of magnitude."""
    says = "scale" in range.model_fields_set or range.step is not None or range.low is None
    return range if says or range.low <= 0 else range.model_copy(update={"scale": field.scale})


def is_epochs(name: str) -> bool:
    """Whether a setting, by its dotted name, says how long a training is."""
    return name.rpartition(".")[2] in _EPOCHS


def searched_epochs(space: Mapping[str, Any]) -> str | None:
    """The setting of ``space`` that says how long a training is; None without one."""
    return next(filter(is_epochs, space["params"]), None)


def grid_values(param: dict, grid_points: int) -> list:
    """``param``'s grid values: its choices; its step ladder; else ``grid_points`` linear or log
    points (integers rounded and deduplicated).
    """
    if param.get("choices") is not None:
        return list(param["choices"])
    low, high = param["low"], param["high"]
    if param.get("step") is not None:
        count = int((high - low) / param["step"] + 1e-9) + 1
        values = [low + i * param["step"] for i in range(count)]
    elif param.get("scale") == "log":
        start, stop = math.log(low), math.log(high)
        values = [
            math.exp(start + (stop - start) * i / (grid_points - 1)) for i in range(grid_points)
        ]
    else:
        values = [low + (high - low) * i / (grid_points - 1) for i in range(grid_points)]
    values = [min(max(value, low), high) for value in values]  # rounding alone can leave the range
    if param["type"] == "integer":
        values = [int(round(v)) for v in values]
        values = list(dict.fromkeys(values))
    return values


def grid_size(space: dict, grid_points: int) -> int:
    """How many configurations ``grid`` enumerates over ``space``."""
    size = 1
    for param in space["params"].values():
        size *= len(grid_values(param, grid_points))
    return size


__all__ = ["grid_size", "grid_values", "is_epochs", "search_space", "searchable", "searched_epochs"]
