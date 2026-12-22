# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the script history boundary through real tool dispatch, without hardware."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ProviderError
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import SANDBOX_TOOL_REFS, execution_bindings

SESSION = SessionKey(scope=AccessScope(user_id="u", workspace_id="w"), session_id="s")
SCRIPT = "print('secret source 🐍')"


@pytest.fixture
def execution():
    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock())
    sandbox = SimpleNamespace(
        writable=(), describe=Mock(return_value={
            "backend": "openshell", "image": "https://reader@registry.example/image", "private": "secret",
            "inputs_at_grant": [{"index": 0, "status": "unsupported"}],
        }), run=AsyncMock(),
    )
    dispatcher = ToolDispatcher(ToolRegistry(execution_bindings(sandbox, provenance=store)))
    context = DispatchContext(
        allowed_tools=SANDBOX_TOOL_REFS, tool_timeout_seconds=5,
        tool_context=ToolContext(owner="wrong", session=SESSION),
    )

    async def invoke(script=SCRIPT):
        call = ToolCall(call_id="secret provider id", name="exec_python", arguments={"script": script})
        return await dispatcher.invoke(call, context)

    return store, sandbox, invoke


def test_only_validated_scripts_have_intents_and_only_safe_fields_are_retained(execution):
    store, sandbox, invoke = execution
    assert not asyncio.run(invoke("")).ok
    store.start.assert_not_awaited()
    settings = {"precision": "bfloat16", "batch_size": 32, "scoring_precision": "float64",
                "cudnn_tf32": False, "matmul_tf32": True, "seed": 0}

    async def script(*args):
        session, pending = store.start.await_args.args
        assert session == SESSION and pending.state == "pending" and not pending.result
        assert args[2] == SCRIPT
        store.finish.assert_not_awaited()
        return {
            "exit_code": 0, "duration_ms": 21, "cleanup": "confirmed", "truncated": True,
            "stdout": "KHAI_SETTINGS=" + json.dumps(settings) + "\nsecret data", "stderr": "secret error",
            "environment": "secret", "artifact_error": "secret details",
        }

    sandbox.run.side_effect = script
    result = asyncio.run(invoke())
    session, done = store.finish.await_args.args
    assert result.ok and session == SESSION and done.state == "succeeded"
    assert done.record_id == result.output["provenance_id"] == store.start.await_args.args[1].record_id
    assert done.request == store.start.await_args.args[1].request
    assert done.request["runtime"]["backend"] == "openshell"
    assert "image" not in done.request["runtime"]
    assert done.request["script_sha256"] == hashlib.sha256(SCRIPT.encode()).hexdigest()
    assert done.request["inputs_at_grant"][0]["status"] == "unsupported"
    assert done.result["duration_ms"] == 21 and done.result["wall_ms"] >= 0
    assert done.result["artifact_error"] is True and done.result["script_reported"] == settings
    assert "secret" not in json.dumps(done.to_dict())


@pytest.mark.parametrize("line", [
    "not-json", "[]", "{}", '{"precision":"secret"}', '{"batch_size":false}',
    '{"batch_size":0}', '{"seed":-1}', '{"cudnn_tf32":1}', '{"seed":0,"path":"secret"}',
    '{"batch_size":1}' + " " * 513, '{"seed":5,"seed":6}',
])
def test_untrusted_settings_are_bounded_and_cannot_add_arbitrary_fields(execution, line):
    store, sandbox, invoke = execution
    sandbox.run.return_value = {"exit_code": 0, "stdout": f"KHAI_SETTINGS={line}\nsecret"}
    assert asyncio.run(invoke()).ok
    record = store.finish.await_args.args[1]
    assert record.result["settings_invalid"] is True and "script_reported" not in record.result
    assert "secret" not in json.dumps(record.to_dict())


@pytest.mark.parametrize(("outcome", "state"), [
    ({"exit_code": 8}, "failed"),
    ({"stopped": "timeout"}, "stopped"),
    ({"stopped": "output_limit"}, "stopped"),
    ({"stopped": "cancelled"}, "stopped"),
    ({"exit_code": 0, "cleanup": "uncertain"}, "unknown"),
    (ProviderError("sandbox_unavailable", "before launch"), "rejected"),
    (ProviderError("cleanup_uncertain", "private"), "unknown"),
    (RuntimeError("private"), "unknown"),
])
def test_non_successful_attempts_are_recorded_without_output(execution, outcome, state):
    store, sandbox, invoke = execution
    if isinstance(outcome, Exception):
        sandbox.run.side_effect = outcome
    else:
        sandbox.run.return_value = {**outcome, "stdout": "private\nKHAI_SETTINGS={}"}
    asyncio.run(invoke())
    record = store.finish.await_args.args[1]
    assert record.state == state
    assert "private" not in json.dumps(record.to_dict()) and "script_reported" not in record.result
    if state == "stopped":
        assert record.result["stopped"] == outcome["stopped"]


def test_cancelled_dispatch_preserves_interruption_and_unknown_state(execution):
    store, sandbox, invoke = execution

    async def scenario():
        started = asyncio.Event()

        async def wait(*args):
            started.set()
            await asyncio.Event().wait()

        sandbox.run.side_effect = wait
        task = asyncio.create_task(invoke())
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        record = store.finish.await_args.args[1]
        assert record.state == "unknown" and record.result["interrupted"] is True

    asyncio.run(scenario())


def test_unrecorded_intent_prevents_launch_and_failed_finish_never_repeats_script(execution, caplog):
    store, sandbox, invoke = execution
    store.start.side_effect = ProviderError("sqlite_error", "secret")
    result = asyncio.run(invoke())
    assert not result.ok and "did not run" in result.failure.message
    sandbox.run.assert_not_awaited()
    store.finish.assert_not_awaited()

    store.start.side_effect = None
    store.finish.side_effect = ProviderError("sqlite_error", "secret")
    sandbox.run.return_value = {"exit_code": 0, "stdout": "ok"}
    result = asyncio.run(invoke())
    sandbox.run.assert_awaited_once()
    assert result.ok and result.output["stdout"] == "ok" and result.output["provenance_error"]
    assert "secret" not in caplog.text


def test_unknown_gpu_failure_keeps_only_this_jobs_id_and_forwards_progress():
    from khai.harness.agents.definitions import ToolRef

    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock())
    sandbox = SimpleNamespace(writable=(), describe=lambda _: {"inputs_at_grant": []})
    job = "script-" + "a" * 32
    events = []

    async def run(owner, interpreter, script, timeout, artifacts, progress):
        progress({"job_id": job, "output": "private"})
        raise ProviderError("cleanup_uncertain", "private error")

    gpu = SimpleNamespace(describe=lambda _: {"job": {"job_id": "stale"}}, run=run)
    dispatcher = ToolDispatcher(ToolRegistry(execution_bindings(sandbox, gpu, provenance=store)))
    context = DispatchContext(
        allowed_tools=(ToolRef(name="exec_python", version="2"),), tool_timeout_seconds=5,
        tool_context=ToolContext(owner="s", session=SESSION, on_script_progress=events.append),
    )
    call = ToolCall(call_id="c", name="exec_python", arguments={"environment": "pytorch", "script": SCRIPT})
    assert not asyncio.run(dispatcher.invoke(call, context)).ok
    assert events == [{"job_id": job, "output": "private"}]
    record = store.finish.await_args.args[1]
    assert record.state == "unknown" and record.result["job_id"] == job
    assert record.result["cleanup"] == "uncertain"
    assert "private" not in str(record) and "stale" not in str(record)
