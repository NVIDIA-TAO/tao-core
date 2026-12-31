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
    CUT_OFF,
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


def call(sandbox, name, *, after_a_restart=False, **arguments):
    """The result of an agent's call. ``after_a_restart``: the gateway stopped while the call ran, and the
    next one asks how it ended."""
    dispatcher = ToolDispatcher(ToolRegistry(sandbox_bindings(sandbox)))
    context = DispatchContext(
        allowed_tools=SANDBOX_TOOL_REFS, tool_timeout_seconds=5, tool_context=ToolContext(owner="alice")
    )
    run = dispatcher.reconcile if after_a_restart else dispatcher.invoke
    return asyncio.run(run(ToolCall(call_id="c1", name=name, arguments=arguments), context))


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


@pytest.mark.parametrize("name", [EXEC_BASH, EXEC_PYTHON])
def test_a_script_that_a_restart_cut_off_does_not_run_again_and_does_not_block_its_agent(name):
    """Its processes ended with the gateway, so how it ended is known: it was cut off. Without this answer
    the agent's run stayed open for ever, and no new run could start for its plan."""
    sandbox = FakeSandbox()
    result = call(sandbox, name, after_a_restart=True, script="echo half")
    assert (result.call_id, result.failure, sandbox.calls) == ("c1", CUT_OFF, [])


def test_script_output_and_failures_reuse_the_harness_secret_mask():
    sandbox = FakeSandbox({**output("token=sensitive"), "stderr": "password=sensitive"})
    result = call(sandbox, EXEC_BASH, script="ls")
    assert result.output["stdout"] == "token=[redacted]"
    assert result.output["stderr"] == "password=[redacted]"
    error = ProviderError("sandbox_failed", "password=sensitive")
    result = call(FakeSandbox(error=error), EXEC_BASH, script="ls")
    assert result.failure.message == "password=[redacted]"


def test_bad_worker_arguments_never_fall_back_to_local_execution():
    sandbox = FakeSandbox()

    async def unexpected(*args):
        pytest.fail("A malformed request reached a worker")

    bindings = sandbox_bindings(sandbox, gpu=unexpected)
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    context = DispatchContext(
        allowed_tools=tuple(binding.ref for binding in bindings), tool_timeout_seconds=5,
        tool_context=ToolContext(owner="alice"),
    )
    for args in ({"device": 0}, {"worker": " "}, {"worker": "gpu", "device": -1}):
        request = ToolCall(call_id="test", name=EXEC_PYTHON, arguments={"script": "print(3)", **args})
        result = asyncio.run(dispatcher.invoke(request, context))
        assert result.failure.kind is ToolFailureKind.INVALID_ARGUMENTS
    assert not sandbox.calls
