# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Permission and failure boundaries for disposable CPU commands."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ProviderError
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import execution_bindings


@pytest.fixture
def cpu():
    provider = SimpleNamespace(
        disposable=True,
        writable=(),
        run=AsyncMock(),
        run_argv=AsyncMock(),
        describe=lambda _: {"backend": "openshell", "persistent": False},
    )
    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock())
    tools = execution_bindings(provider, managed=True, provenance=store)
    assert {t.ref.name for t in tools} == {"exec_bash", "exec_python"}
    for tool in tools:
        assert tool.private_arguments and "fresh offline sandbox" in tool.definition.description
        assert {"request_id", "yield_ms", "process"}.isdisjoint(tool.definition.input_schema["properties"])
        assert "persists" not in tool.definition.description
    dispatcher = ToolDispatcher(ToolRegistry(tools))
    session = SessionKey(scope=AccessScope(user_id="user", workspace_id="ws"), session_id="s")

    def invoke(name, *, owner=session, **args):
        context = DispatchContext(
            allowed_tools=tuple(t.ref for t in tools),
            tool_timeout_seconds=5,
            tool_context=ToolContext(owner="user", session=owner),
        )
        return asyncio.run(dispatcher.invoke(ToolCall(call_id="c", name=name, arguments=args), context))

    return provider, store, invoke


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("exec_bash", {"approval_id": "a" * 32}),
        ("exec_bash", {"project": {"input_index": 0}}),
        ("exec_bash", {"argv": []}),
        ("exec_bash", {"argv": [""]}),
        ("exec_bash", {"argv": ["x" * 12289]}),
        ("exec_bash", {"argv": ["pwd"], "target": "host_cpu"}),
        ("exec_bash", {"argv": ["pwd"], "cwd": "/etc"}),
        ("exec_bash", {"argv": ["pwd"], "timeout_seconds": 601}),
        ("exec_bash", {"script": "pwd", "environment": "scratch"}),
        ("exec_python", {"script": "pass", "artifacts": ["file"]}),
        ("exec_python", {"script": "x" * 12289}),
        ("exec_python", {"script": "pass", "owner": None}),
        ("exec_bash", {"process": {}}),
        ("exec_bash", {"argv": ["ls"], "request_id": "r", "yield_ms": 0}),
        ("exec_bash", {"script": "pwd", "request_id": "r"}),
        ("exec_python", {"script": "pass", "request_id": "r"}),
        ("inspect_reference", {"files": ["test"]}),
        ("list_files", {}),
    ],
)
def test_disallowed_routes_are_refused_before_execution(cpu, tool, arguments):
    provider, store, invoke = cpu
    assert not invoke(tool, **arguments).ok
    store.start.assert_not_awaited()
    provider.run.assert_not_awaited()
    provider.run_argv.assert_not_awaited()


def test_no_mixed_provider_or_unrecorded_commands(cpu):
    provider, store, _ = cpu
    with pytest.raises(ValueError):
        execution_bindings(provider)
    with pytest.raises(ValueError):
        execution_bindings(provider, gpu=AsyncMock(), managed=True, provenance=store)
    with pytest.raises(ValueError):
        execution_bindings(provider, targets=AsyncMock(), managed=True, provenance=store)


def test_worker_unavailable_is_a_rejection_and_lost_execution_stays_unknown(cpu):
    provider, store, invoke = cpu
    provider.run_argv.side_effect = ProviderError("sandbox_unavailable", "The worker is unavailable")
    first = invoke("exec_bash", argv=["echo", "$literal"])
    assert first.failure.details == {"code": "sandbox_unavailable"}
    assert store.finish.await_args.args[1].state == "rejected"
    provider.run_argv.side_effect = ProviderError("execution_uncertain", "The stream was lost")
    second = invoke("exec_bash", argv=["echo", "$literal"])
    assert second.failure.details["outcome"] == "unknown"
    assert store.finish.await_args.args[1].state == "unknown"
    assert provider.run_argv.await_count == 2
    provider.run.assert_not_awaited()


def test_disposable_workspace_cannot_supply_later_calls(cpu):
    provider, _, invoke = cpu
    provider.run.return_value = {"exit_code": 0, "stdout": "out", "truncated": True, "cleanup": "confirmed"}
    result = invoke("exec_bash", script="echo out")
    assert result.ok and "discarded" in result.output["note"]
    assert "file" not in result.output["note"]


def test_missing_worker_cleanup_never_publishes_output(cpu):
    provider, store, invoke = cpu
    provider.run.return_value = {"exit_code": 0, "stdout": "unconfirmed result"}
    result = invoke("exec_python", script="pass")
    assert result.failure.details["outcome"] == "unknown"
    assert result.failure.details["code"] == "cleanup_uncertain"
    assert store.finish.await_args.args[1].state == "unknown"
    assert "unconfirmed result" not in str(result)
