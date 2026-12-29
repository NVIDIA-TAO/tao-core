# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The limits of a plan: what a request may ask for, and what the user is told about them.

``budget`` is always the block of a request: the GPU-hours that a plan may use (GPUs times the hours that they
work), and perhaps its maximum runtime, the seconds from its start after which it is stopped.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from khai.harness.cv.approval import duration_text
from khai.harness.workflow.words import listed

# A maximum runtime must be more than ``MIN_RUNTIME_S``. One of at most ``SHORT_RUNTIME_S`` is kept, with a
# warning (``SHORT_RUNTIME``) that it may be too short for the plan and a suggestion of at least
# ``SUGGESTED_RUNTIME_S``.
MIN_RUNTIME_S = 60.0
SHORT_RUNTIME_S = 1800.0
SUGGESTED_RUNTIME_S = 3600.0
SHORT_RUNTIME = "short_runtime"
# Whose a plan's maximum runtime is (``execution_constraints.runtime.source``): the request's, or a
# default's (the site's task defaults, else the CV defaults' ``planner.budget``).
FROM_REQUEST, FROM_DEFAULT = "request", "default"


def budget_issues(budget: Mapping[str, Any], limits: Mapping[str, Any]) -> list[str]:
    """Why a plan cannot have this budget: it needs GPU-hours, at most the site's ``limits.max_gpu_hours``,
    and a maximum runtime, when it has one, of more than ``MIN_RUNTIME_S`` and at most
    ``limits.max_wall_clock_s``."""
    issues, gpu_hours, wall_clock_s = [], budget.get("gpu_hours"), budget.get("wall_clock_s")
    if not gpu_hours:
        issues.append("budget/gpu_hours: the plan needs a GPU-hour budget")
    elif gpu_hours > limits["max_gpu_hours"]:
        issues.append(
            f"budget/gpu_hours: the plan's GPU-hour budget (GPUs x hours) must be at most "
            f"{limits['max_gpu_hours']:g} GPU-hours (this site's maximum); it is {gpu_hours:g}"
        )
    if wall_clock_s is not None and wall_clock_s <= MIN_RUNTIME_S:
        issues.append(
            f"budget/wall_clock_s: the plan's maximum runtime must be more than "
            f"{duration_text(MIN_RUNTIME_S)}; it is {duration_text(wall_clock_s)}"
        )
    elif wall_clock_s is not None and wall_clock_s > limits["max_wall_clock_s"]:
        issues.append(
            f"budget/wall_clock_s: the plan's maximum runtime must be at most "
            f"{duration_text(limits['max_wall_clock_s'])} (this site's maximum); it is "
            f"{duration_text(wall_clock_s)}"
        )
    return issues


def runtime_warnings(budget: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A maximum runtime of at most ``SHORT_RUNTIME_S`` may be too short to run the plan
    (``SHORT_RUNTIME``), with at least ``SUGGESTED_RUNTIME_S`` suggested."""
    wall_clock_s = budget.get("wall_clock_s")
    if wall_clock_s is None or wall_clock_s > SHORT_RUNTIME_S:
        return []
    return [
        {
            "code": SHORT_RUNTIME,
            "message": (
                f"The maximum runtime of {duration_text(wall_clock_s)} may be too short to run the plan:"
                " it is stopped when the time is up, whatever it has reached by then. A maximum runtime"
                f" of at least {duration_text(SUGGESTED_RUNTIME_S)} is suggested."
            ),
            "details": {"wall_clock_s": wall_clock_s, "suggested_wall_clock_s": SUGGESTED_RUNTIME_S},
        }
    ]


def budget_facts(budget: Mapping[str, Any], gpus: Mapping[str, Any]) -> dict[str, Any]:
    """What a proposal says of the GPU-hours (``execution_constraints.budget``). They count active Job time
    times the GPUs that the plan's containers get. ``gpus``: their ``count``, None when not known yet, and its
    ``basis`` (``khai.harness.cv.gpus.gpu_count``)."""
    return {
        "limit_hours": budget["gpu_hours"],
        "accounting": "active_job_elapsed_time_x_gpu_count",
        "multiplied_by_gpu_count": True,
        "gpu_count": gpus["count"],
        "gpu_count_basis": gpus["basis"],
        "idle_between_jobs_counted": False,
        "action_at_limit": "request_stop_and_block_new_jobs",
        "enforcement_status": "unverified",
        "enforcement_reason": "worker_enforcement_not_observed",
        "exact_cutoff_guaranteed": False,
        "stop_latency": "Detection and confirmed worker shutdown can overshoot the limit.",
    }


def runtime_facts(budget: Mapping[str, Any], source: str = FROM_REQUEST) -> dict[str, Any]:
    """What a proposal says of the maximum runtime (``execution_constraints.runtime``), which is counted from
    the plan's start and stops the plan once used up. ``source``: whose it is (``FROM_REQUEST``,
    ``FROM_DEFAULT``)."""
    seconds = budget["wall_clock_s"]
    return {
        "limit_seconds": seconds,
        "limit_hours": seconds / 3600,
        "source": source,
        "counted_from": "plan_start",
        "action_at_limit": "request_stop_and_block_new_jobs",
        "exact_cutoff_guaranteed": False,
        "stop_latency": "Detection and confirmed worker shutdown can overshoot the limit.",
    }


def most_text(constraints: Mapping[str, Any], of_a_step: str = "", more: Sequence[str] = ()) -> str:
    """How much a plan may use, and what happens then. ``constraints``: its ``budget`` and perhaps its
    ``runtime``, as the proposal shows them. ``of_a_step``: what to say of the GPUs of a step. ``more``: what
    else has a limit."""
    budget, runtime = constraints["budget"], constraints.get("runtime")
    limits = [f"{budget['limit_hours']:g} GPU-hours ({'; '.join(filter(None, ('hours x GPUs', of_a_step)))})"]
    if runtime:
        limits.append(f"{duration_text(runtime['limit_seconds'])} from its start")
    return (
        f"The plan may use at most {listed([*limits, *more])}. When a limit is reached, KHAI stops what runs."
        " That takes a moment, so it can use a little more."
    )


def budget_differences(before: Mapping[str, Any], after: Mapping[str, Any]) -> Iterator[tuple[bool, str]]:
    """What the budget ``after`` of a changed plan says in another way than the one ``before``: each in words,
    after whether the plan may use more than it could."""
    was, now = before["gpu_hours"], after["gpu_hours"]
    if was != now:
        yield now > was, f"the GPU budget goes from {was:g} to {now:g} GPU-hours"
    was, now = before.get("wall_clock_s"), after.get("wall_clock_s")
    if was != now:
        said = ["no limit" if one is None else duration_text(one) for one in (was, now)]
        longer = was is not None and (now is None or now > was)
        yield longer, f"the longest run time goes from {said[0]} to {said[1]}"


def budget_text(budget: Mapping[str, Any]) -> str:
    """The limits in a few words."""
    parts = [f"{budget['gpu_hours']} GPU hours (GPUs x hours)"]
    if budget.get("wall_clock_s"):
        parts.append(f"a maximum runtime of {duration_text(budget['wall_clock_s'])}")
    return ", ".join(parts)


__all__ = [
    "FROM_DEFAULT",
    "FROM_REQUEST",
    "MIN_RUNTIME_S",
    "SHORT_RUNTIME",
    "SHORT_RUNTIME_S",
    "SUGGESTED_RUNTIME_S",
    "budget_differences",
    "budget_facts",
    "budget_issues",
    "budget_text",
    "most_text",
    "runtime_facts",
    "runtime_warnings",
]
