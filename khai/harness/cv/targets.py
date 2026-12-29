# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The targets an agent judges a gear against, derived from a plan revision's gears.

A revision's ``kpi`` is the request's KPI (``khai.core.cv.kpi``): objectives plus guards. The first
objective is the accuracy target (``kpi``); every other objective with a target is named after its
metric. A guard on the deployment's latency (``latency_ms``) or memory (``memory_mb``) is a
performance target (``latency``, ``memory``); any other guard is named after its metric. A guard with a
``max`` and a ``min`` gives two targets, the second with its side in the name (``latency_min``). The Data
Gear (the teacher) and the Model Gear (the student) are judged against the same targets. KHAI
reports these and the measured values; the agent judges each target, and KHAI checks that
every judged ``met`` agrees with ``meets``.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from enum import Enum
from typing import Any

from khai.core.cv import kpi as rules
from khai.core.cv.kpi import SYSTEM_TASK, Direction
from khai.core.cv.schema.deploy import Measurement
from khai.harness.cv.registries.models import ModelBinding
from khai.harness.cv.registries.tasks import default_tasks


class Gear(str, Enum):
    """A plan's stages: the Data Gear and the Model Gear, which the plan supervisor judges, and the one
    sealed benchmark scoring of the final checkpoint (``benchmark``), which nobody judges or decides on."""

    DATA = "data"
    MODEL = "model"
    BENCHMARK = "benchmark"


ACCURACY = "kpi"
LATENCY = "latency"
MEMORY = "memory"

LATENCY_METRIC = "latency_ms"
MEMORY_METRIC = "memory_mb"
MEASURED = tuple(Measurement.model_fields)  # what is measured of a model where it is deployed
_GUARD_NAMES = {LATENCY_METRIC: LATENCY, MEMORY_METRIC: MEMORY}
_SIDES = {"max": Direction.MINIMIZE.value, "min": Direction.MAXIMIZE.value}  # what a guard's limits mean


def bound(direction: str) -> str:
    """The comparison a target's direction means: ``>=`` to maximize, ``<=`` to minimize."""
    return ">=" if direction == Direction.MAXIMIZE else "<="


def wanted(target: Mapping[str, Any]) -> str:
    """The value that a target (``{target, direction}``) asks for, in words: ``0.85 or more``."""
    return f"{target['target']:g} or {'more' if target['direction'] == Direction.MAXIMIZE else 'less'}"


def meets(value: float | None, target: Mapping[str, Any]) -> bool:
    """Whether ``value`` reaches ``target`` (``{target, direction}``); a missing value or target never
    does."""
    if value is None or target["target"] is None:
        return False
    if target["direction"] == Direction.MAXIMIZE:
        return value >= target["target"]
    return value <= target["target"]


def targets(gears: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Target name -> ``{metric, target, direction}`` for every gear of ``gears``. Without any target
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
        name = _GUARD_NAMES.get(guard["metric"], guard["metric"])
        for side, direction in _SIDES.items():
            if guard.get(side) is not None:
                key = name if name not in result else f"{name}_{side}"
                result[key] = {"metric": guard["metric"], "target": guard[side], "direction": direction}
    return result


def resolve_kpi(binding: ModelBinding, kpi: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The KPI on one model: its objectives with their task, direction and checked targets, and its guards.

    Without a KPI the primary metric is the only objective (it only ranks, it has no target). An objective
    names a metric of the model's task profile (``binding.profile``), because that is all an evaluation
    reports. ``ValueError`` for an objective of another task, a metric that the model does not report, another
    direction than the task profile's, a target outside the bounds of its metric, or a metric given twice.
    """
    spec, profile, tasks = binding.spec, binding.profile, default_tasks()
    resolved = []
    for goal in rules.objectives(kpi) or [{"metric": spec.metric["id"]}]:
        task = goal.get("task", profile)
        if task != profile:
            raise ValueError(
                f"KPI objective {task}/{goal['metric']}: model {binding.model} is evaluated on {profile}"
                " (objectives on its other tasks need the multi-task evaluator output, manifest v2)"
            )
        declared = tasks.metric(profile, goal["metric"])
        if declared is None or goal["metric"] not in spec.metrics:
            raise ValueError(
                f"KPI metric {goal['metric']} is not reported for {profile}; use one of {list(spec.metrics)}"
            )
        if goal.get("direction", declared["direction"]) != declared["direction"]:
            raise ValueError(f"KPI metric {goal['metric']} is {declared['direction']}d by the task profile")
        objective = {"task": profile, "metric": goal["metric"], "direction": declared["direction"]}
        if goal.get("target") is not None:
            _check_number(goal["target"], declared.get("bounds"), f"KPI target for {goal['metric']}")
            objective["target"] = goal["target"]
        resolved.append(objective)
    if len({objective["metric"] for objective in resolved}) != len(resolved):
        raise ValueError("Each KPI metric may appear once")
    guards = deepcopy((kpi or {}).get("guards") or [])
    return {"objectives": resolved, **({"guards": guards} if guards else {})}


def deployment_limits(kpi: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The guards of a KPI on what is measured where the model is deployed (``MEASURED``), such as how fast it
    is. ``own_kpi`` is the other part."""
    return [
        {**guard, "task": SYSTEM_TASK}
        for guard in kpi.get("guards") or ()
        if guard["metric"] in MEASURED and guard.get("task") in (None, SYSTEM_TASK)
    ]


def own_kpi(binding: ModelBinding, kpi: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a KPI that an evaluation of this model can judge (``resolve_kpi``): the objectives, and the
    guards on its own metrics. How fast a model is, or how much memory it takes, is only measured where it is
    deployed, so those guards are left out."""
    own = [
        {**guard, "task": binding.profile}
        for guard in kpi.get("guards") or ()
        if (guard.get("task") or binding.profile) == binding.profile
        and guard["metric"] in binding.spec.metrics
    ]
    return resolve_kpi(binding, {**kpi, "guards": own})


def _check_number(value: Any, bounds: Sequence[float | None] | None, what: str) -> None:
    """``ValueError`` that names ``what`` unless ``value`` is a number within ``bounds`` (``[low, high]``,
    None for an open end)."""
    low, high = bounds or (None, None)
    inside = type(value) in (int, float) and (low is None or value >= low) and (high is None or value <= high)
    if not inside:
        raise ValueError(f"{what} must be a number within the metric bounds {[low, high]}")


def engine_numbers(measurement: Mapping[str, Any]) -> dict[str, float]:
    """What was measured of the engines of a copy as a whole, such as ``latency_ms``."""
    numbers = measurement.get("measured") or {}
    return {name: numbers[name] for name in MEASURED if numbers.get(name) is not None}
