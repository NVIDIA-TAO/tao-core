# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic comparison through the same validation and dispatch as an Intake call."""

import asyncio
import json
import logging

import pytest

from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.harness.tools.comparison import COMPARE_RESULTS, comparison_binding, reported_metrics
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolEffect, ToolRegistry


def invoke(args, *, on_tool=None, linked=False, reports=None):
    binding = comparison_binding(linked=linked)
    assert binding.effect is ToolEffect.READ_ONLY
    dispatcher = ToolDispatcher(ToolRegistry((binding,)))
    context = DispatchContext(
        allowed_tools=(binding.ref,), tool_timeout_seconds=1,
        tool_context=ToolContext(owner="owner", on_tool=on_tool),
    )
    if reports:
        context.tool_context.script_metrics.update(reports)
    raw = args if isinstance(args, str) else json.dumps(args)
    call = ToolCall.from_raw_arguments("call", COMPARE_RESULTS, raw)
    return asyncio.run(dispatcher.invoke(call, context))


def test_combined_verdict_uses_explicit_bounds_and_exact_defaults(caplog):
    reference = {"mAP": 0.2888933238, "recall@1": 535, "recall@5": 814}
    actual = {"mAP": 0.287412, "recall@1": 531, "recall@5": 814}
    events = []
    with caplog.at_level(logging.INFO):
        result = invoke({
            "reference": reference, "actual": actual,
            "tolerances": {"mAP": {"absolute": 0.000001}, "recall@1": {"absolute": 0}},
        }, on_tool=lambda name, summary: events.append((name, summary)))
    assert result.ok and result.output["match"] is False
    assert not result.output["missing"] and not result.output["unexpected"]
    metrics = result.output["metrics"]
    assert metrics["mAP"] == {
        "reference": reference["mAP"], "actual": actual["mAP"],
        "match": False, "absolute_error": 0.0014813238, "allowed_error": 0.000001,
    }
    assert metrics["recall@1"]["absolute_error"] == 4 and not metrics["recall@1"]["match"]
    assert metrics["recall@5"]["match"] and metrics["recall@5"]["allowed_error"] == 0
    assert events == [(COMPARE_RESULTS, "3 reference metrics")]
    assert all(value not in caplog.text for value in ("recall@1", "0.2888933238", "0.287412"))


@pytest.mark.parametrize("baseline, measured, tolerance, allowed, matched", [
    (1, 1.0, None, 0, True),
    (2**53, 2**53 + 1, None, 0, False),
    (0.3, 0.4, {"absolute": 0.1}, 0.1, True),
    (0.3, 0.4000000000000001, {"absolute": 0.1}, 0.1, False),
    (-50, -55, {"relative": 0.1}, 5, True),
    (100, 111, {"relative": 0.1}, 10, False),
    (0, 0.01, {"relative": 0.5}, 0, False),
    (0, 0.01, {"relative": 0.5, "absolute": 0.01}, 0.01, True),
    (100, 111, {"absolute": 2, "relative": 0.1}, 10, False),
    (100, 112, {"absolute": 12, "relative": 0.1}, 12, True),
])
def test_inclusive_reference_relative_bounds(baseline, measured, tolerance, allowed, matched):
    args = {"reference": {"score": baseline}, "actual": {"score": measured}}
    if tolerance is not None:
        args["tolerances"] = {"score": tolerance}
    result = invoke(args)
    assert result.ok and result.output["match"] is matched
    assert result.output["metrics"]["score"]["match"] is matched
    assert result.output["metrics"]["score"]["allowed_error"] == allowed
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize("actual, missing, unexpected", [
    ({}, ["a", "b"], []),
    ({"a": 1}, ["b"], []),
    ({"a": 1, "b": 2, "c": 3}, [], ["c"]),
    ({"A": 1, "z": 2}, ["a", "b"], ["A", "z"]),
])
def test_different_metric_sets_never_pass(actual, missing, unexpected):
    result = invoke({"reference": {"b": 2, "a": 1}, "actual": actual})
    assert result.ok and not result.output["match"]
    assert list(result.output["missing"]) == missing
    assert list(result.output["unexpected"]) == unexpected
    assert set(result.output["metrics"]) == actual.keys() & {"a", "b"}


@pytest.mark.parametrize("change", [
    {"reference": {}}, {"reference": {"x": True}}, {"actual": {"x": "3.14"}}, {"actual": {"x": None}},
    {"actual": {"x": [1, 2]}}, {"reference": {"x": 10**400}}, {"actual": {"x": float("inf")}},
    {"actual": {"x": float("nan")}}, {"reference": {"": 1}}, {"actual": {" x": 2}},
    {"actual": {"x\nname": 2}}, {"reference": {"x" * 65: 1}},
    {"actual": {str(i): i for i in range(17)}},
    {"tolerances": {"y": {"absolute": 1}}}, {"tolerances": {"x": {}}},
    {"tolerances": {"x": {"absolute": -0.1}}}, {"tolerances": {"x": {"relative": True}}},
    {"tolerances": {"x": {"epsilon": 1}}}, {"tool": "exec_python"},
    {"reference": {"x": -1e308}, "actual": {"x": 1e308}},
    {"reference": {"x": 1e300}, "tolerances": {"x": {"relative": 1e100}}},
    {"reference": {"x": 1e-300}, "tolerances": {"x": {"relative": 1e-100}}},
])
def test_invalid_or_unrepresentable_values_are_never_a_verdict(change):
    result = invoke({"reference": {"x": 1}, "actual": {"x": 1}, **change})
    assert not result.ok and result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
    assert result.output is None and "outcome" not in result.failure.details


def test_ambiguous_raw_arguments_are_rejected_before_the_handler():
    result = invoke('{"reference":{"x":1,"x":2},"actual":{"x":2}}')
    assert not result.ok and result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
    assert result.failure.details["code"] == "invalid_arguments_json"


_REFERENCE_ID = "1" * 20 + "-" + "a" * 32
_ACTUAL_ID = "2" * 20 + "-" + "b" * 32


def test_reported_metrics_accept_only_an_explicit_bounded_map():
    fields = {"loss": -0.25, "samples": 2**53 + 1}
    marker = "KHAI_METRICS=" + json.dumps(fields)
    assert reported_metrics(marker) == fields
    assert reported_metrics('KHAI_SETTINGS={"precision":"float32"}\n' + marker + "\nextra output") == fields
    assert reported_metrics("KHAI_METRICS=" + json.dumps({str(i): i for i in range(16)})) is not None


@pytest.mark.parametrize("output", [
    "", '{"x":1}', 'log\nKHAI_METRICS={"x":1}', 'KHAI_SETTINGS={}\nlog\nKHAI_METRICS={"x":1}',
    'KHAI_METRICS={"x":1}\nKHAI_METRICS={"x":2}', 'KHAI_METRICS={"x":1,"x":2}',
    'KHAI_METRICS={}', 'KHAI_METRICS=[]', 'KHAI_METRICS={"x":true}', 'KHAI_METRICS={"x":"3"}',
    'KHAI_METRICS={"x":null}', 'KHAI_METRICS={"x":{"y":2}}', 'KHAI_METRICS={"x":NaN}',
    'KHAI_METRICS={"x":Infinity}', 'KHAI_METRICS={"x":1e400}', 'KHAI_METRICS={" x":1}',
    'KHAI_METRICS={"x":1} trailing', 'KHAI_METRICS={"x":1}' + ' ' * 2048,
    'KHAI_METRICS=' + json.dumps({"x": 10**400}), 'KHAI_METRICS=' + json.dumps({"x" * 65: 0}),
    'KHAI_METRICS=' + json.dumps({str(i): i for i in range(17)}),
])
def test_invalid_reported_metrics_never_create_a_source(output):
    assert reported_metrics(output) is None


@pytest.mark.parametrize("linked_reference", [False, True])
@pytest.mark.parametrize("linked_actual", [False, True])
def test_linked_comparison_supports_independent_sources(linked_reference, linked_actual):
    reports = {_REFERENCE_ID: {"mean": 0.3, "count": 4}, _ACTUAL_ID: {"mean": 0.4, "count": 5}}
    args = {"tolerances": {"mean": {"absolute": 0.1}}}
    for side, linked, identifier in (
        ("reference", linked_reference, _REFERENCE_ID), ("actual", linked_actual, _ACTUAL_ID),
    ):
        if linked:
            args[f"{side}_record_id"] = identifier
        else:
            args[side] = reports[identifier]
    result = invoke(args, linked=True, reports=reports)
    assert result.ok and not result.output["match"]
    assert result.output["metrics"]["mean"]["match"]
    assert result.output["metrics"]["count"]["absolute_error"] == 1
    assert result.output.get("reference_record_id") == (_REFERENCE_ID if linked_reference else None)
    assert result.output.get("actual_record_id") == (_ACTUAL_ID if linked_actual else None)


def test_record_ids_are_turn_local_and_require_an_unambiguous_source():
    args = {"reference": {"count": 4}, "actual_record_id": _ACTUAL_ID}
    reports = {_ACTUAL_ID: {"count": 4}}
    assert invoke(args, linked=True, reports=reports).output["match"]
    for result in (
        invoke(args, linked=True),
        invoke(args, reports=reports),
        invoke({**args, "actual": {"count": 4}}, linked=True, reports=reports),
        invoke({**args, "reference_record_id": _ACTUAL_ID}, linked=True, reports=reports),
        invoke({**args, "actual_record_id": "partial"}, linked=True, reports={"partial": {"count": 4}}),
        invoke({"reference": {"count": 4}}, linked=True),
    ):
        assert result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS and result.output is None
        assert _ACTUAL_ID not in result.failure.message
