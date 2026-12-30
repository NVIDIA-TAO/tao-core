# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which small copy of a model KHAI makes next, and which one it takes."""

from pathlib import Path

import pytest
from cv_plan_support import METRIC, at_most
from skill_support import skill_code

from khai.core.cv.schema.export import PRECISIONS_BY_ACCURACY as LADDER
from khai.core.cv.vocab import ArtifactSchema
from khai.harness.workflow.steps.code import RuleCall

next_precision = skill_code("model-gear/ladder", "ladder.py:next_precision")
judge_precision = skill_code("model-gear/ladder", "ladder.py:judge_precision")

PROFILE = "embedding.retrieval.v1"
DATA = {"uri": "file:///pool.json", "sha256": "d" * 64, "schema": ArtifactSchema.DATASET.value}


def model(precision):
    """The file of a copy: another one for each precision."""
    sha256 = {"fp16": "1", "int8": "8"}[precision] * 64
    return {"uri": f"file:///{sha256}", "sha256": sha256, "schema": ArtifactSchema.QUANTIZED_CHECKPOINT.value}


def goal(target, *guards):
    """The target of a plan: a score, and limits on the scores themselves."""
    return {
        "objectives": [{"task": PROFILE, "metric": METRIC, "direction": "maximize", "target": target}]
    } | ({"guards": list(guards)} if guards else {})


def pick(allowed, *tried, calibration=DATA):
    """What the step ``pick`` gives after these copies."""
    copies = {"copies": [{"precision": precision} for precision in tried]} if tried else None
    inputs = {"tried": copies, "calibration": calibration}
    call = RuleCall(inputs, {}, {"allowed": list(allowed)}, len(tried) + 1, Path())
    return next_precision(call)


def judge(precision="fp16", score=0.9, *, target=0.85, limits=(), tried=None, allowed=LADDER, **numbers):
    """What the step ``judge`` gives for one copy. ``numbers``: what was measured of its engine, or the parts
    of the copy themselves."""
    checkpoint = model(precision)
    measured = {"latency_ms": 8.0, "memory_mb": 900.0, "graphs": {"vision": {"latency_ms": 5.0}}}
    parts = {
        "evaluation": {"metrics": {METRIC: score, "recall_at_1": 0.7}, "checkpoint": checkpoint},
        "graphs": {"files": []},
        "engine": {"engines": [], "checkpoint": checkpoint},
        "measurement": {"holds": True, "measured": measured, "checkpoint": checkpoint},
    }
    parts |= {name: numbers.pop(name) for name in list(numbers) if name in parts}
    if numbers:
        parts["measurement"] = {**parts["measurement"], "measured": {**measured, **numbers}}
    asked = {"allowed": list(allowed), "target": goal(target) if type(target) is float else target}
    call = RuleCall(
        {"tried": tried, "precision": precision, **parts}, {}, {**asked, "limits": limits}, 1, Path()
    )
    return judge_precision(call)


# ---- the next copy -----------------------------------------------------------------------------------------
def test_the_copy_that_loses_the_least_comes_first():
    assert LADDER == ("fp16", "int8")
    assert pick(LADDER)["precision"] == "fp16"
    assert pick(LADDER, "fp16")["precision"] == "int8"
    assert pick(["int8"])["precision"] == "int8"  # the plan has only this one


def test_only_a_copy_that_needs_data_gets_it():
    """The program that makes an FP16 copy refuses a request with calibration data."""
    assert pick(LADDER)["calibration"] is None
    assert pick(LADDER, "fp16")["calibration"] == DATA


def test_no_precision_is_tried_twice():
    with pytest.raises(ValueError, match="every precision of the plan has been tried"):
        pick(LADDER, "fp16", "int8")


# ---- the copy that is taken --------------------------------------------------------------------------------
def test_the_first_copy_that_meets_everything_is_taken():
    found = judge(limits=[at_most("latency_ms", 10), at_most("memory_mb", 1000)])
    assert (found["fits"], found["go_on"]) == (True, False)
    copy = found["best"]
    assert (copy["precision"], copy["checkpoint"]) == ("fp16", model("fp16"))
    assert copy["evaluation"]["metrics"][METRIC] == 0.9
    assert {"graphs", "engine", "measurement"} < copy.keys()  # the user gets them too
    assert found["tried"]["copies"] == [
        {
            "precision": "fp16",
            "checkpoint": model("fp16"),
            "metrics": {METRIC: 0.9, "recall_at_1": 0.7},
            "measured": {"latency_ms": 8.0, "memory_mb": 900.0},
            "misses": [],
        }
    ]


def test_a_copy_that_is_too_slow_is_followed_by_the_next_one():
    slow = judge(limits=[at_most("latency_ms", 5)])
    assert (slow["fits"], slow["go_on"], slow["best"]) == (False, True, None)
    assert slow["tried"]["copies"][0]["misses"] == ["latency_ms"]
    # the last one has nothing after it
    last = judge("int8", tried=slow["tried"], limits=[at_most("latency_ms", 5)])
    assert (last["fits"], last["go_on"], last["best"]) == (False, False, None)
    assert [one["precision"] for one in last["tried"]["copies"]] == ["fp16", "int8"]


@pytest.mark.parametrize(
    ("target", "misses"),
    [
        (0.95, [METRIC]),
        (goal(0.85, {"task": PROFILE, "metric": "recall_at_1", "min": 0.8}), ["recall_at_1"]),
    ],
    ids=["the target", "a limit on another score"],
)
def test_after_a_copy_that_is_not_accurate_enough_no_smaller_one_is_tried(target, misses):
    """It would lose even more, whatever its engine is like."""
    found = judge(target=target, limits=[at_most("latency_ms", 5)])
    assert (found["fits"], found["go_on"]) == (False, False)
    assert found["tried"]["copies"][0]["misses"] == [*misses, "latency_ms"]


def test_a_limit_on_something_that_nobody_measured_is_not_kept():
    found = judge(limits=[at_most("engine_mb", 100)])
    assert not found["fits"] and found["tried"]["copies"][0]["misses"] == ["engine_mb"]


def test_without_a_target_and_without_limits_the_first_copy_is_taken():
    """The user has asked for the copy itself."""
    wants_nothing = {"objectives": [{"task": PROFILE, "metric": METRIC, "direction": "maximize"}]}
    assert judge(score=0.1, target=wants_nothing)["fits"]


@pytest.mark.parametrize("part", ["engine", "measurement"])
def test_the_parts_of_two_copies_are_never_judged_as_one(part):
    with pytest.raises(ValueError, match=f"the {part} belongs to another model than the evaluation"):
        judge(**{part: {"checkpoint": model("int8"), "measured": {}}})
