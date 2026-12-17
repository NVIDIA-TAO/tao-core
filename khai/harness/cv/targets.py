# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The targets an agent judges a gear stage against, derived from a plan revision's gears.

A revision's ``kpi`` is the request's KPI (``khai.core.cv.kpi``): objectives plus guards. The first
objective is the accuracy target (``kpi``); every other objective with a target is named after its
metric. A guard on the deployment's latency (``latency_ms``) or memory (``memory_mb``) is a
performance target (``latency``, ``memory``); any other guard is named after its metric. The Data
Gear (the teacher) and the Model Gear (the student) are judged against the same targets. The service
reports these and the measured values; the agent judges each target, and the service checks that
every judged ``met`` agrees with ``meets``.
"""

from collections.abc import Mapping
from enum import Enum
from typing import Any

from khai.core.cv.kpi import Direction


class Gear(str, Enum):
    """A plan's stages: the Data Gear and the Model Gear, which the plan supervisor judges, and the one
    sealed benchmark scoring of the final checkpoint (``benchmark``), which nobody judges or decides on."""

    DATA = "data"
    MODEL = "model"
    BENCHMARK = "benchmark"


JUDGED_GEARS = (Gear.DATA, Gear.MODEL)  # the stages a plan supervisor judges and decides after


ACCURACY = "kpi"
LATENCY = "latency"
MEMORY = "memory"
PERFORMANCE = (LATENCY, MEMORY)

LATENCY_METRIC = "latency_ms"
MEMORY_METRIC = "memory_mb"
_GUARD_NAMES = {LATENCY_METRIC: LATENCY, MEMORY_METRIC: MEMORY}


def bound(direction: str) -> str:
    """The comparison a target's direction means: ``>=`` to maximize, ``<=`` to minimize."""
    return ">=" if direction == Direction.MAXIMIZE else "<="


def meets(value: float | None, target: Mapping[str, Any]) -> bool:
    """Whether ``value`` reaches ``target`` (``{target, direction}``); a missing value or target never
    does."""
    if value is None or target["target"] is None:
        return False
    if target["direction"] == Direction.MAXIMIZE:
        return value >= target["target"]
    return value <= target["target"]


def targets(gears: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Target name -> ``{metric, target, direction}`` for every gear stage of ``gears``. Without any target
    the first objective is still reported, its ``target`` None: what was measured, judged against nothing.
    """
    kpi = gears["kpi"]
    result = {}
    goals = [objective for objective in kpi["objectives"] if objective.get("target") is not None]
    goals = goals or kpi["objectives"][:1]
    for index, objective in enumerate(goals):
        name = ACCURACY if index == 0 else objective["metric"]
        result[name] = {
            "metric": objective["metric"],
            "target": objective.get("target"),
            "direction": objective.get("direction") or Direction.MAXIMIZE.value,
        }
    for guard in kpi.get("guards", []):
        result[_GUARD_NAMES.get(guard["metric"], guard["metric"])] = _guard_target(guard)
    return result


def _guard_target(guard: Mapping[str, Any]) -> dict[str, Any]:
    """A guard as a target: its ``max`` minimizes, otherwise its ``min`` maximizes."""
    if guard.get("max") is not None:
        return {"metric": guard["metric"], "target": guard["max"], "direction": "minimize"}
    return {"metric": guard["metric"], "target": guard["min"], "direction": "maximize"}
