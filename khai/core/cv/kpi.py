# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CV metric and KPI convention: plain dicts, the same shape in every CV package.

    metrics = {"<task_id>": {"<metric_id>": <number>, ...}, ...}

- ``task_id`` is a task profile id (e.g. ``segmentation.semantic.v1``); a model serving several tasks reports
  one inner dict per task from the same forward pass. ``SYSTEM_TASK`` holds measurements on the deployment
  target (latency, memory).
- ``metric_id`` is defined by the task profile, which also owns direction, unit, bounds and protocol version.

A KPI is one or more objectives plus optional guards:

    kpi = {"objectives": [{"task": t, "metric": "mIoU", "target": 0.45, "direction": "maximize"}],
           "guards": [{"task": "system", "metric": "latency_ms", "max": 40}]}

- **met**: every objective with a target reaches it (at least one has a target) and every guard holds;
- **better**: more objectives met wins; with as many met, the first objective's value decides; ties keep the
  incumbent;
- an objective without a target only ranks; a missing or ``null`` direction means maximize;
- a guard is a hard limit on ``max`` and / or ``min`` (``null`` leaves that side open); a missing value fails
it.

The single form ``{"task", "metric", "target", "direction", "guards"}`` is read as one objective.
"""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from enum import Enum
from typing import Any, Optional

from pydantic import Field, model_validator

from khai.core.cv.document import Document

SYSTEM_TASK = "system"
# The sealed benchmark's payload field holding the winner's ``SYSTEM_TASK`` metrics, measured where it deploys
# by its run: the sealed run scores the task, and its KPI's deployment guards read these.
SEALED_SYSTEM_METRICS = "system_metrics"
_OBJECTIVE_KEYS = ("task", "metric", "target", "direction")


class Direction(str, Enum):
    """Which way an objective's metric improves (a missing or ``null`` direction means maximize)."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class Objective(Document):
    """One KPI objective: a task's metric, with an optional target and direction (without a target it only
    ranks).
    """

    task: Optional[str] = Field(None, min_length=1)
    metric: str = Field(min_length=1)
    target: Optional[float] = None
    direction: Optional[Direction] = None


class Guard(Document):
    """A hard limit on a task's metric: ``max`` and / or ``min``; a missing value fails it."""

    task: Optional[str] = Field(None, min_length=1)
    metric: str = Field(min_length=1)
    max: Optional[float] = None
    min: Optional[float] = None

    @model_validator(mode="after")
    def _a_limit(self):
        """A guard sets ``max``, ``min`` or both; ``ValueError`` when it sets neither."""
        if self.max is None and self.min is None:
            raise ValueError("a guard needs max or min")
        return self


class Kpi(Document):
    """A KPI: one or more objectives (the first ranks) plus optional guards."""

    objectives: list[Objective] = Field(min_length=1)
    guards: list[Guard] = []


Metrics = Mapping[str, Mapping[str, float]]
KpiDict = Mapping[str, Any]


def objectives(kpi: KpiDict | None) -> list[dict[str, Any]]:
    """The objectives of ``kpi`` (either form); the first one ranks."""
    if not kpi:
        return []
    if "objectives" in kpi:
        return list(kpi["objectives"])
    return [{key: kpi[key] for key in _OBJECTIVE_KEYS if key in kpi}]


def normalize(kpi: KpiDict | None) -> dict[str, Any] | None:
    """``kpi`` in the objectives form (a copy), or ``None``."""
    if not kpi:
        return None
    guards = {"guards": deepcopy(kpi["guards"])} if kpi.get("guards") else {}
    return {"objectives": deepcopy(objectives(kpi)), **guards}


def value(metrics: Metrics, task: str | None, metric: str) -> float | None:
    """The value of ``task/metric``, or ``None``."""
    return metrics.get(task, {}).get(metric)


def _maximizes(objective: Mapping[str, Any]) -> bool:
    """Whether ``objective`` maximizes (a missing or ``null`` direction does)."""
    return objective.get("direction") in (None, Direction.MAXIMIZE)


def reached(metrics: Metrics, objective: Mapping[str, Any]) -> bool:
    """Whether one objective reaches its target (a missing value or no target: False)."""
    observed = value(metrics, objective.get("task"), objective["metric"])
    target = objective.get("target")
    if observed is None or target is None:
        return False
    return observed >= target if _maximizes(objective) else observed <= target


def guards_hold(metrics: Metrics, guards: Iterable[Mapping[str, Any]] | None) -> bool:
    """Every guard ``{task, metric, max?, min?}`` holds; a missing value fails its guard."""
    for guard in guards or ():
        observed = value(metrics, guard.get("task"), guard["metric"])
        upper, lower = guard.get("max"), guard.get("min")
        if observed is None:
            return False
        if (upper is not None and observed > upper) or (lower is not None and observed < lower):
            return False
    return True


def meets(metrics: Metrics, kpi: KpiDict | None) -> bool:
    """Every objective with a target (at least one) is reached and every guard holds."""
    goals = [goal for goal in objectives(kpi) if goal.get("target") is not None]
    guards = (kpi or {}).get("guards")
    return bool(goals) and all(reached(metrics, goal) for goal in goals) and guards_hold(metrics, guards)


def score(metrics: Metrics, kpi: KpiDict | None) -> tuple[int, float | None]:
    """Ranking key: (objectives met, the first objective's value signed so that larger is better)."""
    goals = objectives(kpi)
    if not goals:
        return (0, None)
    first = goals[0]
    observed = value(metrics, first.get("task"), first["metric"])
    signed = None if observed is None else (observed if _maximizes(first) else -observed)
    return (sum(reached(metrics, goal) for goal in goals), signed)


def better(candidate: Metrics, incumbent: Metrics, kpi: KpiDict | None) -> bool:
    """Strictly better under ``kpi``: more objectives met, then the first objective; ties keep the
    incumbent.
    """
    (new_met, new_value), (old_met, old_value) = score(candidate, kpi), score(incumbent, kpi)
    if new_met != old_met:
        return new_met > old_met
    if new_value is None:
        return False
    return old_value is None or new_value > old_value
