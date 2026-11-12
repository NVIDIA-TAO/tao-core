# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data-gear decisions: the failure modes read from the gap report (``failure_modes``) and which path and
fix (component + configuration) each failure kind gets, within what the plan allows (``routing``),
and each iteration's mining params and epochs (``iteration``).

Mining and the pool check read data, so they are khai.cv's (``data_gear/mining``,
``core/runtime``).
"""

from khai.harness.cv.runner.decisions.data_gear.failure_modes import (
    check_answer,
    failure_modes,
)
from khai.harness.cv.runner.decisions.data_gear.iteration import (
    ITERATION_SETTINGS,
    IterationSettings,
)
from khai.harness.cv.runner.decisions.data_gear.routing import (
    PATHS,
    FailureRouter,
    check_routes,
    configured_paths,
    default_routes,
    gap_shares,
    route_failures,
)

__all__ = [
    "ITERATION_SETTINGS",
    "PATHS",
    "FailureRouter",
    "IterationSettings",
    "check_answer",
    "check_routes",
    "configured_paths",
    "default_routes",
    "failure_modes",
    "gap_shares",
    "route_failures",
]
