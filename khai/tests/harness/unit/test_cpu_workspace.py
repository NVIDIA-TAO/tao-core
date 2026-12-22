# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intake tools on an OpenShell worker with a trusted session workspace."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ProviderError
from khai.core.interfaces.sandbox import MAX_SESSION_ARGV_BYTES
from khai.core.validation import digest
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry, execution_owner
from khai.harness.tools.sandbox import execution_bindings

_SESSION = SessionKey(scope=AccessScope(user_id="user", workspace_id="ws"), session_id="one")
_OK = {"exit_code": 0, "cleanup": "confirmed"}
_ARGV = ["python3", "project/private.py", "$HOME", "a b", "", ";", "🍎"]


@pytest.fixture
def turn():
    worker = SimpleNamespace(
        session_workspace=True, disposable=False, writable=(),
        run=AsyncMock(return_value=_OK), run_argv=AsyncMock(return_value=_OK), run_process=AsyncMock(),
        describe=lambda _: {
            "backend": "openshell", "persistent": True, "inputs_at_grant": [{"index": 0}],
            "work_id": "a" * 64, "project_ids": ["b" * 64],
        },
    )
    store = SimpleNamespace(
        start=AsyncMock(), finish=AsyncMock(), reserve_process=AsyncMock(return_value=None),
    )
    bindings = execution_bindings(worker, managed=True, provenance=store)
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    events = []
    context = ToolContext(owner="untrusted", session=_SESSION, on_tool=lambda *args: events.append(args))
    dispatch = DispatchContext(
        allowed_tools=tuple(t.ref for t in bindings), tool_timeout_seconds=5, tool_context=context,
    )

    async def invoke(name, **args):
        return await dispatcher.invoke(ToolCall(call_id="test", name=name, arguments=args), dispatch)

    return SimpleNamespace(
        context=context, invoke=invoke, worker=worker, store=store, events=events,
        tools={tool.ref.name: tool for tool in bindings},
    )


def test_worker_session_requires_an_exclusive_managed_provider_and_provenance(turn):
    assert set(turn.tools) == {
        "exec_python", "exec_bash", "list_files", "search_files", "read_file",
    }
    for name in ("exec_python", "exec_bash"):
        assert "persists" in turn.tools[name].definition.description
        fields = turn.tools[name].definition.input_schema["properties"]
        assert {"request_id", "yield_ms"} <= fields.keys()
        assert ("process" in fields) is (name == "exec_bash")
        assert "interpreter" not in fields
    with pytest.raises(ValueError):
        execution_bindings(turn.worker, managed=True)
    with pytest.raises(ValueError):
        execution_bindings(turn.worker, provenance=turn.store)
    for extra in ({"gpu": AsyncMock()}, {"targets": AsyncMock()}):
        with pytest.raises(ValueError):
            execution_bindings(turn.worker, managed=True, provenance=turn.store, **extra)
    turn.worker.disposable = True
    with pytest.raises(ValueError):
        execution_bindings(turn.worker, managed=True, provenance=turn.store)


def test_argv_is_literal_scoped_recorded_and_adapts_only_identical_vectors(turn):
    turn.worker.run_argv.return_value = {"exit_code": None, "cleanup": "confirmed", "stopped": "timeout"}
    first = asyncio.run(turn.invoke("exec_bash", argv=_ARGV, estimated_seconds=100))
    assert first.output["execution"]["timeout_seconds"] == 125
    turn.worker.run_argv.assert_awaited_once_with(execution_owner(_SESSION), tuple(_ARGV), 125)
    assert turn.events == [("exec_bash", "private arguments")]
    session, pending = turn.store.start.await_args.args
    assert session == _SESSION and pending.request["interpreter"] == "argv"
    assert pending.request["script_sha256"] == digest(_ARGV)
    assert pending.request["runtime"] == {"backend": "openshell", "timeout_seconds": 125}
    assert pending.request["inputs_at_grant"][0]["index"] == 0
    assert "private.py" not in str(turn.store.finish.await_args)
    turn.worker.run_argv.return_value = {**_OK, "stdout": 'KHAI_METRICS={"score":2}'}
    different = asyncio.run(turn.invoke("exec_bash", argv=[*_ARGV[:3], "a", "b", *_ARGV[4:]]))
    assert different.output["execution"]["timeout_seconds"] == 120
    again = asyncio.run(turn.invoke("exec_bash", argv=_ARGV))
    assert again.output["execution"]["timeout_seconds"] == 250
    assert again.output["metrics_sha256"] == digest({"score": 2})
    assert turn.store.finish.await_args.args[1].result["metrics_sha256"] == again.output["metrics_sha256"]
    turn.worker.run.assert_not_awaited()
    turn.worker.run_process.assert_not_awaited()


@pytest.mark.parametrize("name, args", [
    ("exec_bash", {"script": "echo x"}), ("exec_python", {"script": "pass"}),
    ("exec_bash", {"argv": _ARGV}),
    ("list_files", {}), ("exec_bash", {"project": {"input_index": 0}}),
    ("exec_python", {"script": "pass", "request_id": "r"}),
    ("exec_bash", {"process": {}}),
])
def test_sessionless_calls_never_dispatch(turn, name, args):
    turn.context.session = None
    assert not asyncio.run(turn.invoke(name, **args)).ok
    turn.store.start.assert_not_awaited()
    turn.store.reserve_process.assert_not_awaited()
    turn.worker.run.assert_not_awaited()
    turn.worker.run_argv.assert_not_awaited()
    turn.worker.run_process.assert_not_awaited()


@pytest.mark.parametrize("args", [
    {"argv": []}, {"argv": ["  "]}, {"argv": ["cat", "a\0b"]},
    {"argv": ["x", "é" * (MAX_SESSION_ARGV_BYTES // 2)]},
    {"argv": ["ls"], "approval_id": "a" * 32}, {"argv": ["ls"], "target": "host_cpu"},
    {"argv": ["ls"], "cwd": "/tmp"}, {"argv": ["ls"], "script": "echo surprise"},
])
def test_refuse_invalid_commands_before_reserving(turn, args):
    assert not asyncio.run(turn.invoke("exec_bash", **args)).ok
    assert not asyncio.run(turn.invoke("exec_bash", request_id="r", **args)).ok
    turn.store.reserve_process.assert_not_awaited()
    turn.store.start.assert_not_awaited()
    turn.worker.run_argv.assert_not_awaited()


def test_session_limits_measure_utf8_and_escaped_bytes_for_scripts_and_processes(turn):
    for script in ("\0", "🍎" * 140_000, "\x01" * 190_000):
        assert not asyncio.run(turn.invoke("exec_python", script=script)).ok
        assert not asyncio.run(turn.invoke(
            "exec_python", script=script, request_id="r",
        )).ok
    turn.store.start.assert_not_awaited()
    turn.store.reserve_process.assert_not_awaited()
    script = "#" * 200_000
    assert asyncio.run(turn.invoke("exec_python", script=script)).ok
    turn.worker.run.assert_awaited_once_with(execution_owner(_SESSION), "python", script, 120)


def test_missing_cleanup_is_unknown_and_never_publishes_output(turn):
    turn.worker.run_argv.return_value = {"exit_code": 0, "stdout": "unsafe"}
    result = asyncio.run(turn.invoke("exec_bash", argv=_ARGV))
    assert result.failure.details["outcome"] == "unknown" and "unsafe" not in str(result)
    record = turn.store.finish.await_args.args[1]
    assert record.state == "unknown" and record.result["cleanup"] == "uncertain"
    turn.worker.run.side_effect = ProviderError("sandbox_quarantined", "Session quarantined")
    result = asyncio.run(turn.invoke("exec_bash", script="pwd"))
    assert result.failure.details == {"code": "sandbox_quarantined"}
    assert turn.store.finish.await_args.args[1].state == "rejected"


@pytest.mark.parametrize("code", ["cleanup_uncertain", "cpu_execution_unknown"])
def test_worker_loss_is_unknown_even_for_a_read_and_never_leaks_provider_details(turn, code):
    turn.worker.run_process.side_effect = ProviderError(code, "private worker details")
    read = asyncio.run(turn.invoke("list_files"))
    assert read.failure.details["outcome"] == "unknown" and read.failure.details["code"] == code
    assert "private worker" not in str(read)
    assert not asyncio.run(turn.invoke("exec_bash", project={"input_index": 0})).ok
    record = turn.store.finish.await_args.args[1]
    assert record.state == "unknown"
    if code == "cleanup_uncertain":
        assert record.result["cleanup"] == "uncertain"
    else:
        assert read.failure.details["workspace_reset"] is True
        assert record.result["workspace_reset"] is True


def test_stopped_import_has_unknown_outcome_after_workspace_reset(turn):
    turn.worker.run_process.return_value = {
        "stopped": "timeout", "workspace_reset": True, "cleanup": "confirmed",
    }
    result = asyncio.run(turn.invoke("exec_bash", project={"input_index": 0}))
    assert result.failure.details == {"outcome": "unknown", "workspace_reset": True}
    assert turn.store.finish.await_args.args[1].result["workspace_reset"] is True
    assert not turn.store.finish.await_args.kwargs


def test_process_owns_session_until_stopped_and_reports_reset(turn):
    async def run(owner, interpreter, script, timeout, emit, stop):
        assert owner == execution_owner(_SESSION)
        emit("stdout", b"running")
        await stop.wait()
        return {"stopped": "cancelled", "cleanup": "confirmed", "workspace_reset": True}

    async def scenario():
        turn.worker.run_process.side_effect = run
        started = await turn.invoke("exec_bash", script="echo", request_id="start")
        assert started.output["events"][0]["text"] == "running"
        assert not (await turn.invoke("exec_bash", argv=_ARGV)).ok
        assert not (await turn.invoke("list_files")).ok
        stopped = await turn.invoke(
            "exec_bash", process={"handle": started.output["handle"], "stop_request_id": "stop"},
        )
        assert stopped.output["state"] == "stopped" and stopped.output["workspace_reset"]
        assert turn.store.finish.await_args.args[1].result["workspace_reset"]
        assert (await turn.invoke("exec_python", script="import ast")).ok
        assert turn.worker.run.await_args.args[:2] == (execution_owner(_SESSION), "python")
        turn.worker.run_argv.assert_not_awaited()

    asyncio.run(scenario())


def test_managed_argv_keeps_literal_arguments_and_forwards_stop_to_cpu_worker(turn):
    async def run(owner, argv, timeout, *, output, stop):
        assert owner == execution_owner(_SESSION) and argv == tuple(_ARGV) and timeout == 120
        output("stdout", b"ready")
        await stop.wait()
        return {"cleanup": "confirmed", "stopped": "cancelled", "workspace_reset": True}

    async def scenario():
        turn.worker.run_argv.side_effect = run
        start = await turn.invoke("exec_bash", argv=_ARGV, request_id="literal")
        handle = start.output["handle"]
        try:
            assert start.output["state"] == "running"
            assert start.output["events"][0] == {"stream": "stdout", "text": "ready"}
            repeat = await turn.invoke("exec_bash", argv=_ARGV, request_id="literal", yield_ms=0)
            assert repeat.output["handle"] == handle
            stop = await turn.invoke("exec_bash", process={"handle": handle, "stop_request_id": "end"})
            assert stop.output["state"] == "stopped" and stop.output["workspace_reset"]
            assert stop.output["cleanup"] == "confirmed"
            turn.worker.run_argv.assert_awaited_once()
            turn.worker.run_process.assert_not_awaited()
            turn.worker.run.assert_not_awaited()
            record = turn.store.finish.await_args.args[1]
            assert record.request["interpreter"] == "argv" and record.request["tool"] == "exec_bash"
            assert record.request["script_sha256"] == digest(_ARGV)
            assert "private.py" not in str(record) and "private.py" not in str(turn.events)
        finally:
            await turn.context.processes.close()

    asyncio.run(scenario())
