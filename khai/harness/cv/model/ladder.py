# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which small copy of a model is made next, and which one is taken: what a step card gets when it names
``model.next_precision`` or ``model.judge_precision``.

A copy at a lower precision is smaller and faster, and it loses some accuracy. So KHAI begins with the
precision that loses the least, and takes the first copy that meets the target and every limit. It goes on to
the next precision only when the copy was accurate enough: one that is not would lose even more there.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from khai.core.cv import kpi
from khai.core.cv.schema.export import CALIBRATED_PRECISIONS
from khai.core.cv.vocab import QuantizedPrecision
from khai.harness.cv.deft.best import by_task
from khai.harness.cv.targets import MEASURED
from khai.harness.workflow.steps.code import Rule, RuleCall

NEXT_PRECISION, JUDGE_PRECISION = "model.next_precision", "model.judge_precision"
# The precisions that KHAI can make a copy at, from the most accurate one on
LADDER = (QuantizedPrecision.FP16.value, QuantizedPrecision.INT8.value)


def ladder_rules() -> dict[str, Rule]:
    """The rules, by the name that a step card uses."""
    return {NEXT_PRECISION: next_precision, JUDGE_PRECISION: judge_precision}


def next_precision(call: RuleCall) -> dict[str, Any]:
    """The first of the approved precisions (``request.allowed``) that no round has tried. ``calibration``,
    the data that shows which values are usual inside the model, goes on only to a copy that needs it."""
    left = _left(call.request["allowed"], _copies(call))
    if not left:
        raise ValueError("every precision of the plan has been tried")
    data = call.inputs["calibration"] if left[0] in CALIBRATED_PRECISIONS else None
    return {"precision": left[0], "calibration": data}


def judge_precision(call: RuleCall) -> dict[str, Any]:
    """Whether the copy of this round meets everything that the user has approved: ``request.target``, which
    its score has to reach, and ``request.limits``, which its engine has to keep. ``best`` is that copy, and
    empty when it misses something. ``tried``: every copy so far, with its numbers. ``go_on``: whether the
    next precision is worth a try.

    ``ValueError`` when the score, the engine and the measurement are not of one copy."""
    given, target = call.inputs, call.request["target"]
    evaluation = given["evaluation"]
    for name in ("engine", "measurement"):
        made_from = given[name].get("checkpoint")
        if made_from and made_from["sha256"] != evaluation["checkpoint"]["sha256"]:
            raise ValueError(f"the {name} belongs to another model than the evaluation")
    measured = engine_numbers(given["measurement"])
    numbers = {**by_task(evaluation, target), kpi.SYSTEM_TASK: measured}
    goals = [goal for goal in kpi.objectives(target) if goal.get("target") is not None]
    inaccurate = [goal["metric"] for goal in goals if not kpi.reached(numbers, goal)]
    inaccurate += _broken(numbers, target.get("guards") or ())
    misses = [*inaccurate, *_broken(numbers, call.request.get("limits") or ())]
    copy = {"precision": given["precision"], "checkpoint": evaluation["checkpoint"]}
    tried = [
        *_copies(call),
        {**copy, "metrics": dict(evaluation["metrics"]), "measured": measured, "misses": misses},
    ]
    made = {name: given[name] for name in ("evaluation", "graphs", "engine", "measurement")}
    return {
        "tried": {"copies": tried},
        "best": None if misses else {**copy, **made},
        "fits": not misses,
        "go_on": bool(misses) and not inaccurate and bool(_left(call.request["allowed"], tried)),
    }


def engine_numbers(measurement: Mapping[str, Any]) -> dict[str, float]:
    """What was measured of the engines of a copy as a whole, such as ``latency_ms``."""
    numbers = measurement.get("measured") or {}
    return {name: numbers[name] for name in MEASURED if numbers.get(name) is not None}


def _copies(call: RuleCall) -> list[Mapping[str, Any]]:
    """The copies of the rounds before."""
    return list((call.inputs["tried"] or {}).get("copies") or ())


def _left(allowed: Iterable[str], tried: Iterable[Mapping[str, Any]]) -> list[str]:
    """The approved precisions that no copy has had."""
    had = {one["precision"] for one in tried}
    return [precision for precision in allowed if precision not in had]


def _broken(numbers: Mapping[str, Mapping[str, float]], guards: Iterable[Mapping[str, Any]]) -> Iterator[str]:
    """The metrics whose limit is not kept. One that nobody has measured is not."""
    return (guard["metric"] for guard in guards if not kpi.guards_hold(numbers, [guard]))


__all__ = [
    "JUDGE_PRECISION",
    "LADDER",
    "NEXT_PRECISION",
    "engine_numbers",
    "judge_precision",
    "ladder_rules",
    "next_precision",
]
