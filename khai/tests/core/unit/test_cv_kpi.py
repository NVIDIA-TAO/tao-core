# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CV metric and KPI convention, including the review regressions."""

import pytest

from khai.core.cv import kpi

SEG = "segmentation.semantic.v1"
LATENCY_GUARD = {"task": kpi.SYSTEM_TASK, "metric": "latency_ms", "max": 40}
TWO_OBJECTIVES = {
    "objectives": [
        {"task": SEG, "metric": "mIoU", "target": 0.45, "direction": "maximize"},
        {"task": SEG, "metric": "mAcc", "target": 0.60, "direction": "maximize"},
    ],
    "guards": [LATENCY_GUARD],
}


def test_the_single_form_is_one_objective():
    single = {"task": SEG, "metric": "mIoU", "target": 0.45, "direction": "maximize"}
    observed = {SEG: {"mIoU": 0.47}, "system": {"latency_ms": 31.0}}
    assert kpi.meets(observed, single)
    assert kpi.normalize({"task": SEG, "metric": "mIoU", "target": 0.4}) == {
        "objectives": [{"task": SEG, "metric": "mIoU", "target": 0.4}]
    }
    assert kpi.normalize(None) is None
    assert not kpi.better({SEG: {"mIoU": 0.47}}, observed, single)


def test_every_objective_must_be_reached_and_every_guard_hold():
    kpi.Kpi.check(TWO_OBJECTIVES)
    both = {SEG: {"mIoU": 0.46, "mAcc": 0.61}, "system": {"latency_ms": 30}}
    one = {SEG: {"mIoU": 0.50, "mAcc": 0.55}, "system": {"latency_ms": 30}}
    assert kpi.meets(both, TWO_OBJECTIVES)
    assert not kpi.meets(one, TWO_OBJECTIVES)
    assert not kpi.meets({**both, "system": {"latency_ms": 50}}, TWO_OBJECTIVES)


def test_more_objectives_met_wins_then_the_first_objective_then_the_incumbent():
    both = {SEG: {"mIoU": 0.46, "mAcc": 0.61}}
    one = {SEG: {"mIoU": 0.50, "mAcc": 0.55}}
    assert kpi.better(both, one, TWO_OBJECTIVES)
    assert not kpi.better(one, both, TWO_OBJECTIVES)
    assert kpi.better({SEG: {"mIoU": 0.51, "mAcc": 0.55}}, one, TWO_OBJECTIVES)
    assert not kpi.better(one, one, TWO_OBJECTIVES)


def test_more_objectives_met_wins_even_without_a_first_objective_value():
    """Regression: a candidate missing the first metric but meeting more objectives used to lose."""
    candidate = {SEG: {"mAcc": 0.61}}
    incumbent = {SEG: {"mIoU": 0.40, "mAcc": 0.50}}
    assert kpi.better(candidate, incumbent, TWO_OBJECTIVES)


@pytest.mark.parametrize("direction", [None, "maximize"])
def test_a_missing_or_null_direction_maximizes(direction):
    """Regression: ``direction: None`` used to be read as minimize."""
    objective = {"task": SEG, "metric": "mIoU", "target": 0.45, "direction": direction}
    assert kpi.reached({SEG: {"mIoU": 0.5}}, objective)
    assert not kpi.reached({SEG: {"mIoU": 0.4}}, objective)
    assert kpi.better({SEG: {"mIoU": 0.5}}, {SEG: {"mIoU": 0.4}}, {"objectives": [objective]})


def test_an_open_guard_side_does_not_raise():
    """Regression: ``max: None`` or ``min: None`` used to raise TypeError."""
    guard = {"task": kpi.SYSTEM_TASK, "metric": "latency_ms", "max": 40, "min": None}
    assert kpi.guards_hold({"system": {"latency_ms": 30}}, [guard])
    assert kpi.guards_hold({"system": {"latency_ms": 30}}, [{**guard, "max": None, "min": 10}])
    assert not kpi.guards_hold({"system": {"latency_ms": 5}}, [{**guard, "max": None, "min": 10}])


def test_targets_and_guard_limits_are_inclusive():
    at_limit = {SEG: {"mIoU": 0.45, "err": 0.1}, "system": {"latency_ms": 40}}
    assert kpi.reached(at_limit, {"task": SEG, "metric": "mIoU", "target": 0.45})
    assert kpi.reached(at_limit, {"task": SEG, "metric": "err", "target": 0.1, "direction": "minimize"})
    assert kpi.guards_hold(at_limit, [LATENCY_GUARD])
    assert not kpi.guards_hold({"system": {"latency_ms": 40.01}}, [LATENCY_GUARD])


def test_a_missing_value_reaches_nothing_and_breaks_every_guard():
    assert not kpi.reached({}, {"task": SEG, "metric": "mIoU", "target": 0.0})
    assert not kpi.guards_hold({}, [LATENCY_GUARD])
    assert kpi.guards_hold({}, None)


def test_a_kpi_without_targets_is_never_met_but_still_ranks():
    errors = {"task": SEG, "metric": "err", "direction": "minimize"}
    assert not kpi.meets({SEG: {"err": 0.0}}, errors)
    assert kpi.better({SEG: {"err": 0.1}}, {SEG: {"err": 0.2}}, errors)
    assert kpi.better({SEG: {"err": 0.9}}, {}, errors)
    assert not kpi.better({}, {SEG: {"err": 0.9}}, errors)


def test_a_guard_needs_a_limit():
    with pytest.raises(ValueError):
        kpi.Guard.check({"metric": "latency_ms"})
