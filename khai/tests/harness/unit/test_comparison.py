# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the run-code metric template as ordinary isolated Python and check history digests."""

import asyncio
import json
import logging
import subprocess
import sys
from types import SimpleNamespace

import pytest

from khai.core.contracts.tools import ToolCall
from khai.core.validation import digest
from khai.harness.skills import load_skills
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import execution_bindings
from khai.harness.tools.script_provenance import reported_metrics


@pytest.fixture(scope="module")
def compare_script():
    skills = load_skills(names=("run-code",))
    binding = skills.binding()
    turn = ToolContext(owner="owner", allowed_skills=("run-code",))
    request = {"name": "run-code", "file": "compare/metrics.py"}
    assert "compare/metrics.py" in asyncio.run(binding.handler({"name": "run-code"}, turn))["files"]
    return asyncio.run(binding.handler(request, turn))["content"]


def invoke(source, args, *, on_tool=None):
    async def run(owner, interpreter, script, timeout):
        assert interpreter == "python"
        result = await asyncio.to_thread(
            subprocess.run, [sys.executable, "-I", "-B", "-"], input=script, text=True,
            capture_output=True, timeout=5,
        )
        return {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}

    tools = execution_bindings(SimpleNamespace(writable=(), run=run))
    dispatcher = ToolDispatcher(ToolRegistry(tools))
    context = DispatchContext(
        allowed_tools=tuple(tool.ref for tool in tools), tool_timeout_seconds=10,
        tool_context=ToolContext(owner="owner", on_tool=on_tool),
    )
    program = source + f"\nprint(json.dumps(compare(**json.loads({json.dumps(args)!r})), allow_nan=False))"
    call = ToolCall(call_id="call", name="exec_python", arguments={"script": program})
    result = asyncio.run(dispatcher.invoke(call, context))
    assert result.ok
    if result.output["exit_code"]:
        assert result.output["stderr"] and not result.output["stdout"]
        return None
    return json.loads(result.output["stdout"])


def test_combined_verdict_uses_explicit_bounds_and_exact_defaults(compare_script, caplog):
    reference = {"mAP": 0.2888933238, "recall@1": 535, "recall@5": 814}
    actual = {"mAP": 0.287412, "recall@1": 531, "recall@5": 814}
    events = []
    with caplog.at_level(logging.INFO):
        result = invoke(compare_script, {
            "reference": reference, "actual": actual,
            "tolerances": {"mAP": {"absolute": 0.000001}, "recall@1": {"absolute": 0}},
        }, on_tool=lambda name, summary: events.append((name, summary)))
    assert result["match"] is False
    assert not result["missing"] and not result["unexpected"]
    metrics = result["metrics"]
    assert metrics["mAP"] == {
        "reference": reference["mAP"], "actual": actual["mAP"],
        "match": False, "absolute_error": 0.0014813238, "allowed_error": 0.000001,
    }
    assert metrics["recall@1"]["absolute_error"] == 4 and not metrics["recall@1"]["match"]
    assert metrics["recall@5"]["match"] and metrics["recall@5"]["allowed_error"] == 0
    assert len(events) == 1 and events[0][0] == "exec_python"
    assert "recall" not in str(events)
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
def test_inclusive_reference_relative_bounds(compare_script, baseline, measured, tolerance, allowed, matched):
    args = {"reference": {"score": baseline}, "actual": {"score": measured}}
    if tolerance is not None:
        args["tolerances"] = {"score": tolerance}
    result = invoke(compare_script, args)
    assert result["match"] is matched
    assert result["metrics"]["score"]["match"] is matched
    assert result["metrics"]["score"]["allowed_error"] == allowed
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("actual, missing, unexpected", [
    ({}, ["a", "b"], []),
    ({"a": 1}, ["b"], []),
    ({"a": 1, "b": 2, "c": 3}, [], ["c"]),
    ({"A": 1, "z": 2}, ["a", "b"], ["A", "z"]),
])
def test_different_metric_sets_never_pass(compare_script, actual, missing, unexpected):
    result = invoke(compare_script, {"reference": {"b": 2, "a": 1}, "actual": actual})
    assert result["match"] is False
    assert list(result["missing"]) == missing
    assert list(result["unexpected"]) == unexpected
    assert set(result["metrics"]) == actual.keys() & {"a", "b"}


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
def test_invalid_or_unrepresentable_values_are_never_a_verdict(compare_script, change):
    result = invoke(compare_script, {"reference": {"x": 1}, "actual": {"x": 1}, **change})
    assert result is None


def test_raw_metrics_reject_duplicate_keys(compare_script):
    assert invoke(compare_script, {"reference": '{"x":1,"x":2}', "actual": {"x": 2}}) is None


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
def test_metric_evidence_accepts_each_source_independently(compare_script, linked_reference, linked_actual):
    reference, actual = {"mean": 0.3, "count": 4}, {"mean": 0.4, "count": 5}
    args = {"reference": reference, "actual": json.dumps(actual), "tolerances": {"mean": {"absolute": 0.1}}}
    if linked_reference:
        args["reference_sha256"] = digest(reference)
    if linked_actual:
        args["actual_sha256"] = digest(actual)
    result = invoke(compare_script, args)
    assert not result["match"] and result["metrics"]["mean"]["match"]
    assert result["metrics"]["count"]["absolute_error"] == 1


@pytest.mark.parametrize("side", ["reference", "actual"])
def test_digest_mismatch_rejects_changed_or_retyped_measurements(compare_script, side):
    values = {"count": 2**53 + 1, "métrique": 0.3}
    args = {"reference": values, "actual": dict(reversed(values.items())), f"{side}_sha256": digest(values)}
    assert invoke(compare_script, args)["match"]
    args[side] = {**values, "count": float(values["count"])}
    assert invoke(compare_script, args) is None
