# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rules of the steps ``data-gear/keep-best/check`` and ``data-gear/keep-best/keep``."""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.comparison import is_better, meets_target
from khai.harness.workflow.steps.code import RuleCall


def check_target(call: RuleCall) -> dict[str, Any]:
    """Whether the evaluation reaches the approved target (``request.target``)."""
    return {"target_met": meets_target(call.inputs["evaluation"], call.request["target"])}


def keep_best(call: RuleCall) -> dict[str, Any]:
    """The better one of the evaluations ``best`` and ``candidate`` under the approved target
    (``request.target``), with its model. ``accepted``: it is the candidate."""
    best, candidate, target = call.inputs["best"], call.inputs["candidate"], call.request["target"]
    accepted = is_better(best, candidate, target)
    kept: Mapping[str, Any] = candidate if accepted else best
    return {"best": dict(kept), "accepted": accepted, "target_met": meets_target(kept, target)}


__all__ = ["check_target", "keep_best"]
