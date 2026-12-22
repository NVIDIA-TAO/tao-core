# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution policy and metric evidence through the Intake dispatcher and script journal."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ProviderError
from khai.core.validation import digest
from khai.harness.tools.comparison import comparison_binding
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import sandbox_bindings

_SESSION = SessionKey(scope=AccessScope(user_id="user", workspace_id="workspace"), session_id="session")
_SUCCESS = {"exit_code": 0, "cleanup": "confirmed", "stdout": ""}


def _turn(gpu_seconds=None):
    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock())
    scratch = SimpleNamespace(writable=(), describe=lambda _: {}, run=AsyncMock(return_value=_SUCCESS))
    gpu = None
    if gpu_seconds is not None:
        gpu = SimpleNamespace(
            describe=lambda _: {"available": True, "seconds_remaining": gpu_seconds},
            run=AsyncMock(return_value=_SUCCESS),
        )
    scripts = sandbox_bindings(scratch, gpu, provenance=store, managed=True)
    bindings = (*scripts, comparison_binding(linked=True))
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    context = DispatchContext(
        allowed_tools=tuple(binding.ref for binding in bindings), tool_timeout_seconds=5,
        tool_context=ToolContext(owner="user", session=_SESSION),
    )

    def invoke(tool="exec_python", **args):
        if tool in ("exec_python", "exec_bash"):
            args.setdefault("script", "echo 1")
        call = ToolCall(call_id=f"call-{store.start.await_count}", name=tool, arguments=args)
        return asyncio.run(dispatcher.invoke(call, context))

    return SimpleNamespace(store=store, scratch=scratch, gpu=gpu, invoke=invoke)


@pytest.mark.parametrize("args, source, seconds", [
    ({}, "default", 120),
    ({"mode": "reproduce"}, "default", 300),
    ({"estimated_seconds": 151}, "estimate", 189),
    ({"estimated_seconds": 550}, "estimate", 600),
    ({"estimated_seconds": 400, "timeout_seconds": 17}, "explicit", 17),
])
def test_deadline_agrees_across_intent_provider_and_receipt(args, source, seconds):
    turn = _turn()
    result = turn.invoke(**args)
    policy = {"mode": args.get("mode", "balanced"), "timeout_source": source, "timeout_seconds": seconds}
    assert turn.store.start.await_args.args[1].request["execution"] == policy
    assert turn.scratch.run.await_args.args[3] == seconds
    assert result.output["execution"] == turn.store.finish.await_args.args[1].result["execution"]
    assert all(result.output["execution"][key] == value for key, value in policy.items())


@pytest.mark.parametrize("args", [
    {"mode": "fast"}, {"expected_settings": {"batch_size": False}}, {"expected_settings": {"token": "x"}},
    {"estimated_seconds": 0}, {"timeout_seconds": 601}, {"_policy": {"timeout_seconds": 10000}},
])
def test_invalid_policy_never_reaches_storage_or_provider(args):
    turn = _turn()
    assert turn.invoke(**args).failure.kind == ToolFailureKind.INVALID_ARGUMENTS
    turn.store.start.assert_not_awaited()
    turn.scratch.run.assert_not_awaited()


def test_adaptation_affects_only_later_calls_to_the_same_script_in_this_turn():
    turn = _turn()
    turn.scratch.run.return_value = {**_SUCCESS, "exit_code": None, "stopped": "timeout"}
    assert turn.invoke().output["stopped"] == "timeout"
    turn.scratch.run.assert_awaited_once()
    turn.scratch.run.return_value = {**_SUCCESS, "duration_ms": 151000}
    assert turn.invoke("exec_bash").output["execution"]["timeout_seconds"] == 120
    assert turn.invoke(script="echo 2").output["execution"]["timeout_seconds"] == 120
    observed = turn.invoke().output["execution"]
    assert observed["timeout_source"] == "observed" and observed["timeout_seconds"] == 240
    assert turn.invoke().output["execution"]["timeout_seconds"] == 189
    assert turn.invoke(timeout_seconds=9).output["execution"]["timeout_seconds"] == 9
    assert _turn().invoke().output["execution"]["timeout_seconds"] == 120


def test_gpu_grant_limits_the_effective_timeout_without_scratch_fallback():
    turn = _turn(gpu_seconds=45)
    result = turn.invoke(environment="pytorch")
    request = turn.store.start.await_args.args[1].request
    assert request["requested_timeout_seconds"] == 300 and request["runtime"]["timeout_seconds"] == 45
    assert result.output["execution"] == {
        "mode": "balanced", "timeout_source": "default", "timeout_seconds": 45, "grant_limited": True,
    }
    turn.gpu.run.assert_awaited_once()
    turn.scratch.run.assert_not_awaited()


@pytest.mark.parametrize("mode, reported, check, missing, different", [
    ("reproduce", {"precision": "float32", "batch_size": 1}, "matched", [], []),
    ("reproduce", {"precision": "float32"}, "unverified", ["batch_size"], []),
    ("optimized", {"precision": "float16", "batch_size": 16}, "different", [], ["batch_size", "precision"]),
])
def test_expected_and_reported_settings_are_distinct(mode, reported, check, missing, different):
    turn = _turn()
    expected = {"precision": "float32", "batch_size": 1}
    turn.scratch.run.return_value = {**_SUCCESS, "stdout": "KHAI_SETTINGS=" + json.dumps(reported)}
    result = turn.invoke(mode=mode, expected_settings=expected)
    record = turn.store.finish.await_args.args[1].to_dict()
    assert record["request"]["expected_settings"] == expected
    assert record["result"]["script_reported"] == reported
    policy = record["result"]["execution"]
    assert policy["settings_check"] == check and policy["mode"] == mode
    assert policy["missing"] == missing and policy["different"] == different
    assert result.output["execution"] == turn.store.finish.await_args.args[1].result["execution"]


def test_linked_comparison_reads_both_script_reports_in_this_turn_only():
    turn = _turn(gpu_seconds=450)
    reference = {"private_metric": 23}
    turn.scratch.run.return_value = {**_SUCCESS, "stdout": "KHAI_METRICS=" + json.dumps(reference)}
    first = turn.invoke()
    record = turn.store.finish.await_args.args[1]
    assert first.output["metrics_sha256"] == record.result["metrics_sha256"] == digest(reference)
    assert "private_metric" not in json.dumps(record.to_dict())
    report = 'KHAI_SETTINGS={"precision":"float32"}\nKHAI_METRICS={"private_metric":21}'
    turn.gpu.run.return_value = {**_SUCCESS, "stdout": report}
    second = turn.invoke(environment="pytorch")
    links = {
        "reference_record_id": first.output["provenance_id"],
        "actual_record_id": second.output["provenance_id"],
    }
    verdict = turn.invoke("compare_results", **links)
    assert not verdict.output["match"] and verdict.output["metrics"]["private_metric"]["absolute_error"] == 2
    assert _turn().invoke("compare_results", **links).failure.kind == ToolFailureKind.INVALID_ARGUMENTS


@pytest.mark.parametrize("change", [
    {"truncated": True}, {"exit_code": 7}, {"stopped": "timeout"},
    {"cleanup": "uncertain"}, {"cleanup": None}, {"save_error": True},
])
def test_only_confirmed_complete_and_recorded_results_can_supply_metrics(change):
    turn = _turn()
    if change.get("save_error"):
        turn.store.finish.side_effect = ProviderError("sqlite_error", "private detail")
        change = {}
    turn.scratch.run.return_value = {**_SUCCESS, "stdout": 'KHAI_METRICS={"score":7}', **change}
    result = turn.invoke()
    assert "metrics_sha256" not in (result.output or {})
    identifier = turn.store.finish.await_args.args[1].record_id
    comparison = turn.invoke("compare_results", actual_record_id=identifier, reference={"score": 7})
    assert comparison.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
    turn.scratch.run.assert_awaited_once()
