# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trial sampler (pure, deterministic): ``random`` draws seeded by ``(seed, trial, attempt)`` and
``grid``'s cartesian enumeration, both in sorted path order and emitted in each param's ``type``.
"""

import hashlib
import math
import random
from collections.abc import Iterator
from itertools import islice, product
from typing import Any


def _rng(seed: int, trial: int, attempt: int) -> random.Random:
    """The proposal's stream: same ``(seed, trial, attempt)`` always draws the same values."""
    key = hashlib.sha256(f"{seed}:{trial}:{attempt}".encode()).digest()[:8]
    return random.Random(int.from_bytes(key, "big"))


def _quantized(param: dict, value: float) -> float:
    """``value`` snapped to the param's ``step`` grid, inside its bounds (which rounding alone can leave)."""
    step = param.get("step")
    if step is not None:
        value = param["low"] + round((value - param["low"]) / step) * step
    return min(max(value, param["low"]), param["high"])


def _draw(param: dict, rng: random.Random) -> Any:
    """One random value of ``param``."""
    if param.get("choices") is not None:
        return rng.choice(list(param["choices"]))
    low, high = param["low"], param["high"]
    if param.get("scale") == "log":
        value = math.exp(rng.uniform(math.log(low), math.log(high)))
    else:
        value = rng.uniform(low, high)
    value = _quantized(param, value)
    return int(round(value)) if param["type"] == "integer" else value


def draw(space: dict, seed: int, trial: int, attempt: int) -> dict:
    """Attempt ``attempt``'s random proposal for ``trial`` (paths in sorted order)."""
    rng = _rng(seed, trial, attempt)
    return {path: _draw(space["params"][path], rng) for path in sorted(space["params"])}


def _grid_values(param: dict, grid_points: int) -> list:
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
        size *= len(_grid_values(param, grid_points))
    return size


def grid(space: dict, grid_points: int) -> Iterator[dict]:
    """Every configuration of ``grid``'s cartesian product, in order (sorted path order)."""
    paths = sorted(space["params"])
    values = [_grid_values(space["params"][path], grid_points) for path in paths]
    return (dict(zip(paths, point)) for point in product(*values))


def grid_at(space: dict, grid_points: int, index: int) -> dict:
    """The ``index``-th configuration of ``grid``."""
    size = grid_size(space, grid_points)
    if not 0 <= index < size:
        raise ValueError(f"Trial {index + 1} is outside the {size}-point grid")
    return next(islice(grid(space, grid_points), index, None))


def check_values(space: dict, values: dict) -> None:
    """Reject a proposal whose values leave their param's type, choices or bounds (``ValueError``).
    Used when the model is not a built-in pydantic config."""
    for path, param in space["params"].items():
        value = values[path]
        if param["type"] == "integer" and type(value) is not int:
            raise ValueError(f"{path}: {value!r} is not an integer")
        if param["type"] == "number" and type(value) not in (int, float):
            raise ValueError(f"{path}: {value!r} is not a number")
        if param["type"] == "string" and type(value) is not str:
            raise ValueError(f"{path}: {value!r} is not a string")
        if param["type"] == "boolean" and type(value) is not bool:
            raise ValueError(f"{path}: {value!r} is not a boolean")
        if param.get("choices") is not None:
            if value not in param["choices"]:
                raise ValueError(f"{path}: {value!r} is not one of its choices")
        elif not param["low"] <= value <= param["high"]:
            raise ValueError(f"{path}: {value!r} is outside [{param['low']}, {param['high']}]")
