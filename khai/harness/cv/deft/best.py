# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which of two models is the better one: a decision on numbers, never a judgement."""

from collections.abc import Mapping
from typing import Any

from khai.core.cv import kpi as rules
from khai.core.cv.schema.components import COMPARABLE_PROVENANCE

_SETTINGS = "binding_digest"  # the part of an evaluation's provenance that names the model and its settings


def is_better(
    previous: Mapping[str, Any],
    candidate: Mapping[str, Any],
    kpi: Mapping[str, Any],
    *,
    across_models: bool = False,
) -> bool:
    """Whether the evaluation ``candidate`` is strictly better than ``previous`` under the KPI: more
    objectives met, then the first one's value; a tie keeps the model there was. ``ValueError`` when the two
    cannot be compared: they must score the same data in the same role with the same model settings
    (``COMPARABLE_PROVENANCE``) and by the same protocol. ``across_models``: they are the best ones of two
    gears, whose models or settings may differ."""
    for key in COMPARABLE_PROVENANCE:
        if across_models and key == _SETTINGS:
            continue
        if _identity(previous["provenance"][key]) != _identity(candidate["provenance"][key]):
            raise ValueError(f"Checkpoint comparison requires matching {key}")
    if previous["protocol"] != candidate["protocol"]:
        raise ValueError("Checkpoint comparison requires the same evaluation protocol")
    return rules.better(by_task(candidate, kpi), by_task(previous, kpi), kpi)


def meets_target(evaluation: Mapping[str, Any], kpi: Mapping[str, Any]) -> bool:
    """Whether the evaluation reaches every target of the KPI; False for a KPI without a target."""
    return rules.meets(by_task(evaluation, kpi), kpi)


def _identity(value: Any) -> Any:
    """What makes two values the same: for a stored file its checksum, wherever it is kept."""
    return value.get("sha256", value) if isinstance(value, Mapping) else value


def by_task(evaluation: Mapping[str, Any], kpi: Mapping[str, Any]) -> dict[str, Any]:
    """The metrics as a KPI names them: by the task that they belong to."""
    return {rules.objectives(kpi)[0].get("task"): evaluation["metrics"]}


__all__ = ["by_task", "is_better", "meets_target"]
