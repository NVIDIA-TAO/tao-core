# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``exec_bash`` and ``exec_python``: an agent's script runs in its owner's sandbox, through the
dispatcher as an agent's tool call does."""

import asyncio

import pytest

from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ProviderError
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import (
    EXEC_BASH,
    EXEC_PYTHON,
    SANDBOX_TOOL_REFS,
    STOPPED,
    TRUNCATED,
    sandbox_bindings,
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

    [bash, _] = sandbox_bindings(plain)
    [bash_writable, _] = sandbox_bindings(writable)

    assert "the datasets read-only, the files" in bash.definition.description
    assert "except /data/derived, which the script may change" in bash_writable.definition.description


def call(sandbox, name, **arguments):
    dispatcher = ToolDispatcher(ToolRegistry(sandbox_bindings(sandbox)))
    context = DispatchContext(
        allowed_tools=SANDBOX_TOOL_REFS, tool_timeout_seconds=5, tool_context=ToolContext(owner="alice")
    )
    return asyncio.run(dispatcher.invoke(ToolCall(call_id="c1", name=name, arguments=arguments), context))


def test_each_tool_runs_its_interpreter_in_the_owners_sandbox_with_a_default_timeout():
    sandbox = FakeSandbox(output("3\n"))

    python = call(sandbox, EXEC_PYTHON, script="print(1 + 2)")
    call(sandbox, EXEC_BASH, script="ls /sandbox", timeout_seconds=600)

    assert python.ok and python.output["stdout"] == "3\n" and "note" not in python.output
    assert sandbox.calls == [("alice", "python", "print(1 + 2)", 120), ("alice", "bash", "ls /sandbox", 600)]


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
