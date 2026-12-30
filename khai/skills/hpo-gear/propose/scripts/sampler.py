# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trial sampler (pure, deterministic): ``random`` draws seeded by ``(seed, trial, attempt)`` and
``grid``'s cartesian enumeration, both in sorted path order and emitted in each param's ``type``.
"""

import hashlib
import math
import random
from collections.abc import Iterator
from itertools import product
from typing import Any

from khai.core.cv.config.search_space import grid_values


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


def grid(space: dict, grid_points: int) -> Iterator[dict]:
    """Every configuration of ``grid``'s cartesian product, in order (sorted path order)."""
    paths = sorted(space["params"])
    values = [grid_values(space["params"][path], grid_points) for path in paths]
    return (dict(zip(paths, point)) for point in product(*values))


__all__ = ["draw", "grid"]
