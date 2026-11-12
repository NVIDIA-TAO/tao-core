# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Common: the code the engine and several gears share (base plan types, the common step builders,
the KPI & Config checker, keep-best checkpoints, root cause, decision parking). ``GEAR`` is ``None``:
these step types run in every gear's workflow.
"""

from khai.core.cv.vocab import DecisionPoint
from khai.harness.cv.runner.gears.common.decisions import register_checkers
from khai.harness.cv.runner.gears.common.decisions.checker import next_branch
from khai.harness.cv.runner.gears.common.steps import (
    evaluate,
    keep_best,
    predict,
    prepare_train,
    train,
)

GEAR = None
STEPS = {"evaluate": evaluate, "predict": predict, "train": train, "keep_best": keep_best}
PREPARE = {"train": prepare_train}
DEFAULTS = {DecisionPoint.NEXT_BRANCH: next_branch}


def register(registry) -> None:
    """Register the common in-process components (the KPI & Config checkers)."""
    register_checkers(registry)


__all__ = ["DEFAULTS", "GEAR", "PREPARE", "STEPS", "register"]
