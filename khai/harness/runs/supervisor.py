# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RunSupervisor rules: the deterministic stop rules a run is held to, decided from numbers only.

A run stops when its wall-time deadline has passed, or when the GPU time charged to it (the whole
plan, or the current attempt) reached its budget. The caller persists the stop intent and drains
the running stage; these rules never decide anything else.
"""

WALL_TIME_REASON = "wall-time budget exhausted"
PLAN_GPU_REASON = "plan GPU budget exhausted"
ATTEMPT_GPU_REASON = "attempt GPU budget exhausted"


def past_deadline(deadline: float | None, now: float) -> bool:
    """Whether the run's wall-time deadline (none: no limit) has passed at ``now``."""
    return deadline is not None and now >= deadline


def budget_spent(spent_seconds: float, budget_seconds: float) -> bool:
    """Whether the GPU time charged has reached its budget."""
    return spent_seconds >= budget_seconds


def gpu_stop_reason(plan: tuple[float, float], attempt: tuple[float, float]) -> str | None:
    """Why GPU time stops the run: the plan's ``(spent, budget)`` first, then the attempt's;
    None while both have time left."""
    if budget_spent(*plan):
        return PLAN_GPU_REASON
    if budget_spent(*attempt):
        return ATTEMPT_GPU_REASON
    return None
