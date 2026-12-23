# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The targets an agent judges a stage against, derived from a plan revision's gears, and what a
stage's values leave unmet.

A revision's ``kpi`` is the request's KPI (``khai.core.cv.kpi``): objectives plus guards. The first
objective is the accuracy target (``kpi``); every other objective with a target is named after its
metric. A guard on the deployment's latency (``latency_ms``) or memory (``memory_mb``) is a
performance target (``latency``, ``memory``); any other guard is named after its metric. Every
stage of an attempt is judged against the same targets. The service reports these and the measured
values; the agent judges each target, and the service checks that every judged ``met`` agrees with
``meets``.

A stage's verdict says what is unmet by concern — ``{met, unmet: [{target, metric, concern,
value, bound}], reasons}`` — never which gear fixes it: a gear addresses concerns (its ``gear.yaml``
``addresses``). A ``system`` concern is a deployment guard's (``task: system``); every other unmet
target takes the concern its metric's task profile declares (default ``task``, e.g.
``data_quality``). A stage whose run had a KPI & Config checker carries the checker's stored
verdict (``{branch, unmet: {objectives, guards}}``), which ``verdict_of`` reads into the same
shape; ``verdict_v2`` gives it for a stage whose run had none, from the stage's extracted values.
``Branch`` survives as the read view of the verdict (``branch_of``, and ``ADDRESSES`` mapping an
old record's branch to its concern).
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.kpi import SYSTEM_TASK, Direction
from khai.core.cv.vocab import Branch, Measurement
from khai.core.errors import KhaiError

ACCURACY = "kpi"
LATENCY = "latency"
MEMORY = "memory"

LATENCY_METRIC = Measurement.LATENCY_MS.value
MEMORY_METRIC = Measurement.MEMORY_MB.value
_GUARD_NAMES = {LATENCY_METRIC: LATENCY, MEMORY_METRIC: MEMORY}

# The concern a stored verdict's ``branch`` read as (``branch_of``'s inverse for old records); a
# gear addresses concerns (its ``gear.yaml`` ``addresses``), never branches.
ADDRESSES = {Branch.TASK_UNMET: "task", Branch.SYSTEM_UNMET: SYSTEM_TASK}


def bound(direction: str) -> str:
    """The comparison a target's direction means: ``>=`` to maximize, ``<=`` to minimize."""
    return ">=" if direction == Direction.MAXIMIZE else "<="


def meets(value: float | None, target: Mapping[str, Any]) -> bool:
    """Whether ``value`` reaches ``target`` (``{target, direction}``); a missing value or target
    never does."""
    if value is None or target["target"] is None:
        return False
    if target["direction"] == Direction.MAXIMIZE:
        return value >= target["target"]
    return value <= target["target"]


def targets(gears: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Target name -> ``{metric, target, direction}`` for every stage of ``gears`` (none when the
    plan runs no optimize loop: a task plan's ``gears`` keep no KPI). Without any target the first
    objective is still reported, its ``target`` None: what was measured, judged against nothing."""
    kpi = gears.get("kpi") or {}
    result = {}
    goals = [objective for objective in kpi.get("objectives", []) if objective.get("target") is not None]
    goals = goals or kpi.get("objectives", [])[:1]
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


def concern_of(entry: Mapping[str, Any], tasks: Any = None) -> str:
    """The concern of a KPI objective or guard entry (``{task, metric, ...}``): ``system`` for a
    guard on the deployment (``task: system``); otherwise the ``concern`` the metric's own task
    profile declares (``Metric.concern``, read from the declared task profiles), ``task`` when it
    names none.
    """
    if entry.get("task") == SYSTEM_TASK:
        return "system"
    task, metric = entry.get("task"), entry.get("metric")
    declared = None
    if tasks is not None and task and metric:
        try:
            declared = tasks.metric(task, metric)  # unknown_task for a task no profile declares
        except KhaiError:
            declared = None
    return (declared or {}).get("concern") or "task"


def verdict_v2(
    gears: Mapping[str, Any], measured: Mapping[str, Mapping[str, Any]], tasks: Any = None
) -> dict[str, Any]:
    """The verdict a stage's extracted target values (``measured``: a stage outcome's ``targets``)
    give, as ``{met, unmet: [{target, metric, concern, value, bound}], reasons}``: every missed
    target is unmet under its metric's concern (``concern_of``). A ``system`` miss is a limit to
    meet only when the plan names a deployment; without one it is recorded in the reason, not the
    unmet list. ``tasks`` resolves declared metric concerns (``TaskRegistry``).
    """
    kpi = gears.get("kpi") or {}
    declared = {
        entry["metric"]: entry
        for entry in (*kpi.get("objectives", []), *kpi.get("guards", []))
    }
    unmet, unjudged = [], []
    for name, target in measured.items():
        if meets(target.get("value"), target):
            continue
        entry = {
            "target": name,
            "metric": target["metric"],
            "concern": concern_of(declared.get(target["metric"], {}), tasks),
            "value": target.get("value"),
            "bound": target.get("target"),
        }
        (unjudged if entry["concern"] == "system" and "deployment" not in gears else unmet).append(
            entry
        )
    on_task = [item["metric"] for item in unmet if item["concern"] != "system"]
    limits = [item["metric"] for item in unmet if item["concern"] == "system"]
    if on_task:
        reasons = [f"the stage's values miss {', '.join(on_task)}"]
    elif limits:
        reasons = [f"the task's KPI is met; {', '.join(limits)} is not"]
    elif unjudged:
        reasons = [
            "the request names no deployment, so"
            f" {', '.join(item['metric'] for item in unjudged)} is no limit to meet"
        ]
    else:
        reasons = ["every target is met"]
    return {"met": not unmet, "unmet": unmet, "reasons": reasons}


def verdict_of(carried: Mapping[str, Any], gears: Mapping[str, Any]) -> dict[str, Any] | None:
    """A stored checker verdict (``{branch, unmet: {objectives, guards}, reasons}`` — what a KPI &
    Config checker's result carries) as the verdict the loop reads
    (``{met, unmet: [{target, ...}], reasons}``); the unmet entries name metric and concern only —
    a stored verdict keeps no values — objectives read as concern ``task``, a guard as ``system``
    when its KPI entry guards the deployment, ``task`` otherwise. ``None`` when ``carried`` is no
    stored verdict; one already in the read shape (``unmet`` a list) passes through.
    """
    if not carried:
        return None
    if isinstance(carried.get("unmet"), list):
        return dict(carried)
    if not isinstance(carried.get("unmet"), Mapping):
        return None
    kpi = (gears or {}).get("kpi") or {}
    named = {target["metric"]: (name, target) for name, target in targets(gears or {}).items()}
    guards = {guard["metric"]: guard for guard in kpi.get("guards", [])}
    unmet = []
    for metric in carried["unmet"].get("objectives", []):
        name, target = named.get(metric, (metric, {}))
        unmet.append(
            {
                "target": name,
                "metric": metric,
                "concern": "task",
                "value": None,
                "bound": target.get("target"),
            }
        )
    for metric in carried["unmet"].get("guards", []):
        name, target = named.get(metric, (metric, {}))
        concern = "system" if guards.get(metric, {}).get("task") == SYSTEM_TASK else "task"
        unmet.append(
            {
                "target": name,
                "metric": metric,
                "concern": concern,
                "value": None,
                "bound": target.get("target"),
            }
        )
    return {"met": not unmet, "unmet": unmet, "reasons": list(carried.get("reasons") or [])}


def concerns(found: Mapping[str, Any] | None) -> set[str]:
    """The concerns a verdict leaves unmet (``optimize`` matches a gear's ``addresses`` to them)."""
    return {item["concern"] for item in (found or {}).get("unmet") or []}


def branch_of(found: Mapping[str, Any] | None) -> Branch:
    """A verdict's ``Branch`` (the read view of stored records, ``vocab.Branch``): ``stop`` when
    nothing is unmet, ``system_unmet`` when only ``system`` concerns are, ``task_unmet``
    otherwise (an unmet target outside the deployment, ``task`` or another concern).
    """
    unmet = (found or {}).get("unmet") or []
    if not unmet:
        return Branch.STOP
    if concerns(found) <= {"system"}:
        return Branch.SYSTEM_UNMET
    return Branch.TASK_UNMET


def unmet_text(found: Mapping[str, Any]) -> str:
    """The metrics a verdict leaves unmet, as text."""
    names = [item["metric"] for item in found.get("unmet") or []]
    return ", ".join(names) or str(branch_of(found).value)


__all__ = [
    "ACCURACY",
    "ADDRESSES",
    "LATENCY",
    "LATENCY_METRIC",
    "MEMORY",
    "MEMORY_METRIC",
    "bound",
    "branch_of",
    "concern_of",
    "concerns",
    "meets",
    "targets",
    "unmet_text",
    "verdict_of",
    "verdict_v2",
]
