# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``exec_bash`` and ``exec_python``: an agent's script runs in its owner's sandbox, through the
dispatcher as an agent's tool call does."""

import asyncio

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall, ToolFailureKind, ToolResult
from khai.core.errors import ProviderError
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import (
    EXEC_BASH,
    EXEC_PYTHON,
    SANDBOX_TOOL_REFS,
    STOPPED,
    TRUNCATED,
    command_preview,
    execution_bindings,
)


def output(stdout, stopped=None, truncated=False):
    code = None if stopped else 0
    return {"exit_code": code, "stopped": stopped, "stdout": stdout, "stderr": "", "truncated": truncated}


class FakeSandbox:
    writable = ()

    def __init__(self, result=None, error=None):
        self.result = result or output("")
        self.error = error
        self.calls = []

    async def run(self, owner, interpreter, script, timeout_seconds):
        self.calls.append((owner, interpreter, script, timeout_seconds))
        if self.error is not None:
            raise self.error
        return self.result

    async def close(self):
        pass


def test_the_tool_says_which_folder_a_script_may_change():
    plain, writable = FakeSandbox(), FakeSandbox()
    writable.writable = ("/data/derived",)

    bash = next(tool for tool in execution_bindings(plain) if tool.ref.name == EXEC_BASH)
    bash_writable = next(tool for tool in execution_bindings(writable) if tool.ref.name == EXEC_BASH)

    assert "private working folder" in bash.definition.description
    assert "datasets" not in bash.definition.description
    assert "Also writable: /data/derived" in bash_writable.definition.description


def test_command_observer_only_receives_validated_attempts_and_actual_results():
    sandbox = FakeSandbox({**output(""), "exit_code": 7, "stderr": "failed", "duration_ms": 23})
    events = []
    dispatcher = ToolDispatcher(ToolRegistry(execution_bindings(sandbox)))
    context = DispatchContext(
        allowed_tools=(SANDBOX_TOOL_REFS[0],), tool_timeout_seconds=5,
        tool_context=ToolContext(
            owner="s", on_tool_activity=lambda c, r: events.append(command_preview(c, r)),
        ),
    )
    for name, script in [(EXEC_PYTHON, "denied"), (EXEC_BASH, ""), (EXEC_BASH, "exit 7")]:
        command = ToolCall(call_id="t", name=name, arguments={"script": script})
        asyncio.run(dispatcher.invoke(command, context))
    assert events == [
        {"tool": EXEC_BASH, "script": "exit 7"},
        {"tool": EXEC_BASH, "exit_code": 7, "stderr": "failed", "duration_ms": 23},
    ]


def test_command_preview_is_bounded_and_excludes_credentials_and_unrelated_fields():
    command = ToolCall(call_id="t", name=EXEC_PYTHON, arguments={"script": "print(1)\n" * 2000})
    script = command_preview(command, None)["script"]
    assert script.count("print(1)") == 40 and script.endswith("[preview clipped]")
    result = ToolResult.succeeded("t", {
        "stdout": "https://example.org/file?signature=PRIVATE",
        "stderr": "password='PRIVATE VALUE'", "other": "PRIVATE", "cleanup": "PRIVATE",
    })
    preview = command_preview(command, result)
    assert "PRIVATE" not in str(preview) and "[redacted]" in preview["stdout"]
    assert preview["stderr"] == "[redacted]"
    secret = ToolCall(call_id="t", name=EXEC_BASH, arguments={"script": "curl --token PRIVATE"})
    assert command_preview(secret, None)["script"] == "[redacted]"
    assert command_preview(ToolCall(call_id="t", name="other", arguments={}), result) is None


def call(sandbox, name, **arguments):
    dispatcher = ToolDispatcher(ToolRegistry(execution_bindings(sandbox)))
    context = DispatchContext(
        allowed_tools=SANDBOX_TOOL_REFS, tool_timeout_seconds=5, tool_context=ToolContext(owner="alice")
    )
    return asyncio.run(dispatcher.invoke(ToolCall(call_id="c1", name=name, arguments=arguments), context))


def test_each_tool_runs_its_interpreter_in_the_owners_sandbox_with_a_default_timeout():
    sandbox = FakeSandbox(output("3\n"))

    python = call(sandbox, EXEC_PYTHON, script="print(1 + 2)")
    call(sandbox, EXEC_BASH, script="ls /sandbox", timeout_seconds=600)

    assert python.ok and python.output["stdout"] == "3\n" and "note" not in python.output
    owner = ToolContext(owner="alice").execution_owner
    assert sandbox.calls == [(owner, "python", "print(1 + 2)", 120), (owner, "bash", "ls /sandbox", 600)]


def test_the_binding_uses_trusted_session_scope_across_invocations():
    sandbox = FakeSandbox()
    dispatcher = ToolDispatcher(ToolRegistry(execution_bindings(sandbox)))
    request = ToolCall(call_id="1", name=EXEC_BASH, arguments={"script": "pwd"})
    for workspace in ("a", "a", "b"):
        session = SessionKey(session_id="same", scope=AccessScope(user_id="u", workspace_id=workspace))
        context = DispatchContext(
            allowed_tools=SANDBOX_TOOL_REFS, tool_timeout_seconds=5,
            tool_context=ToolContext(owner="same", session=session),
        )
        assert asyncio.run(dispatcher.invoke(request, context)).ok
    first, second, other = (item[0] for item in sandbox.calls)
    assert first == second and first != other
    assert first != ToolContext(owner=first).execution_owner


def test_unknown_cleanup_is_a_non_retryable_failure_with_no_output():
    result = call(
        FakeSandbox({**output("sensitive", stopped="timeout"), "cleanup": "uncertain"}),
        EXEC_BASH, script="run",
    )
    assert not result.ok and not result.failure.retryable
    assert result.failure.details["outcome"] == "unknown"
    assert result.failure.details["stopped"] == "timeout"
    assert "sensitive" not in str(result)
    command = ToolCall(call_id="c1", name=EXEC_BASH, arguments={"script": "run"})
    assert command_preview(command, result) == {
        "tool": EXEC_BASH, "failure": "tool_error", "unknown": True, "cleanup": "uncertain",
    }


@pytest.mark.parametrize("tool", [EXEC_BASH, EXEC_PYTHON])
def test_json_escaping_cannot_hide_the_exit_status_of_a_completed_script(tool):
    streams = {
        "stdout": "out" + "\x01" * 8185 + "done",
        "stderr": "err" + "\x02" * 8185 + "done",
    }
    sandbox = FakeSandbox({
        **output(""), **streams, "exit_code": 7, "stdout_bytes": 8192, "stderr_bytes": 8192,
        "cleanup": "confirmed",
    })
    result = call(sandbox, tool, script="test")
    assert result.ok and result.output["exit_code"] == 7
    assert result.output["truncated"] and result.output["note"] == TRUNCATED
    for name, text in streams.items():
        assert result.output[name].startswith(text[:3]) and result.output[name].endswith("done")
        assert result.output[name + "_bytes"] == len(text)
    assert len(sandbox.calls) == 1


def test_startup_policy_failure_is_a_rejection_before_the_script_runs():
    error = ProviderError("sandbox_policy_failed", "The sandbox failed its runtime checks")
    result = call(FakeSandbox(error=error), EXEC_BASH, script="never runs")
    assert not result.ok and result.failure.details == {"code": error.code}


def test_a_provider_error_after_launch_cannot_claim_a_definite_outcome():
    error = ProviderError("sandbox_failed", "Lost connection")
    result = call(FakeSandbox(error=error), EXEC_BASH, script="ls")
    assert not result.ok and result.failure.details["outcome"] == "unknown"


@pytest.mark.parametrize(
    "arguments", [{}, {"script": ""}, {"script": "ls", "timeout_seconds": 601}, {"script": "ls", "cwd": "/"}]
)
def test_invalid_arguments_are_refused_before_the_sandbox(arguments):
    sandbox = FakeSandbox()
    result = call(sandbox, EXEC_BASH, **arguments)
    assert not result.ok and sandbox.calls == []


@pytest.mark.parametrize(
    ("stopped", "truncated", "note"),
    [
        ("timeout", True, STOPPED["timeout"]),
        ("output_limit", True, STOPPED["output_limit"]),
        (None, True, TRUNCATED),
    ],
)
def test_a_stopped_or_truncated_result_says_what_to_do(stopped, truncated, note):
    result = call(FakeSandbox(output("x", stopped, truncated)), EXEC_PYTHON, script="print('x' * 10**9)")
    assert result.output["note"] == note and result.output["stopped"] == stopped


def test_a_sandbox_that_cannot_run_the_script_is_a_tool_error():
    error = ProviderError("sandbox_unavailable", "No sandbox could be started: image not found")
    result = call(FakeSandbox(error=error), EXEC_BASH, script="ls")
    assert result.failure.kind is ToolFailureKind.TOOL_ERROR
    assert result.failure.message == "No sandbox could be started: image not found"
