# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise process handles through the dispatcher, including races and loss of a reply."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ProviderError
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import command_preview, execution_bindings

SESSION = SessionKey(scope=AccessScope(user_id="user", workspace_id="ws"), session_id="one")
START = {"script": "private code", "request_id": "request", "yield_ms": 0}


class Turn:
    def __init__(self, run, gpu=None):
        self.store = SimpleNamespace(reserve_process=AsyncMock(return_value=None), finish=AsyncMock())
        self.scratch = SimpleNamespace(
            writable=(), describe=lambda _: {}, run_process=AsyncMock(side_effect=run),
        )
        bindings = execution_bindings(self.scratch, gpu, provenance=self.store, managed=True)
        self.dispatcher = ToolDispatcher(ToolRegistry(bindings))
        self.events = []
        self.context = DispatchContext(
            allowed_tools=tuple(b.ref for b in bindings), tool_timeout_seconds=5,
            tool_context=ToolContext(
                owner="other", session=SESSION,
                on_tool_activity=lambda call, result: self.events.append(command_preview(call, result)),
            ),
        )

    async def call(self, name="exec_python", *, context=None, **args):
        call = ToolCall(call_id="c", name=name, arguments=args)
        return await self.dispatcher.invoke(call, context or self.context)


def test_yield_dual_stream_replay_cross_session_denial_and_nonzero_exit():
    async def scenario():
        complete = asyncio.Event()

        async def run(owner, interpreter, source, timeout, emit, stop):
            assert turn.store.reserve_process.await_count == 1
            assert owner == turn.context.tool_context.execution_owner and interpreter == "python"
            assert source == START["script"] and timeout == 120
            emit("stdout", b"first")
            await complete.wait()
            emit("stderr", b"second")
            return {"cleanup": "confirmed", "exit_code": 7}

        turn = Turn(run)
        a, b = await asyncio.gather(turn.call(**START), turn.call(**START))
        handle = a.output["handle"]
        assert a.output["state"] == "running" and b.output["handle"] == handle
        assert not (await turn.call(**{**START, "script": "other"})).ok
        assert not (await turn.call("exec_bash", **START)).ok
        same = await turn.call(**{**START, "yield_ms": 100})
        assert same.output["handle"] == handle
        assert not (await turn.call(**{**START, "request_id": "other"})).ok
        assert not (await turn.call("exec_bash", script="echo other")).ok
        assert not (await turn.call("exec_python", script="import ast")).ok
        first = await turn.call("exec_bash", process={"handle": handle})
        again = await turn.call("exec_bash", process={"handle": handle})
        assert first.output == again.output and first.output["next_cursor"] == 5
        assert turn.events[-2] == {"tool": "exec_bash", "script": "Read process output"}
        assert turn.events[-1]["handle"] == handle and turn.events[-1]["stdout"] == "first"
        assert first.output["events"][0] == {"stream": "stdout", "text": "first"}
        assert not (await turn.call("exec_bash", process={"handle": handle, "cursor": 100})).ok
        foreign = replace(turn.context, tool_context=ToolContext(
            owner="other", session=replace(SESSION, session_id="two"),
        ))
        assert not (await turn.call("exec_bash", context=foreign, process={"handle": handle})).ok
        assert not (await turn.call(
            "exec_bash", context=foreign, process={"handle": handle, "stop_request_id": "stop"},
        )).ok
        assert not (await turn.call("exec_bash", process={}, context=foreign)).output["processes"]
        complete.set()
        last = await turn.call("exec_bash", process={"handle": handle, "cursor": 5})
        assert last.output["events"][0] == {"stream": "stderr", "text": "second"}
        done = await turn.call("exec_bash", process={"handle": handle, "cursor": 11})
        assert done.output["state"] == "failed" and done.output["exit_code"] == 7
        assert done.output["provenance_id"] == handle and done.output["cleanup"] == "confirmed"
        assert (await turn.call(**START)).output["state"] == "failed"
        turn.scratch.run_process.assert_awaited_once()
        record = turn.store.finish.await_args.args[1]
        assert record.state == "failed" and record.request["tool"] == "exec_python"
        assert record.request["interpreter"] == "python"
        assert "private code" not in str(turn.store.reserve_process.await_args)

    asyncio.run(scenario())


def test_stopping_is_idempotent_and_waits_for_provider_cleanup():
    async def scenario():
        async def run(owner, interpreter, source, timeout, emit, stop):
            await stop.wait()
            return {
                "stopped": "cancelled", "exit_code": None, "cleanup": "confirmed", "workspace_reset": True,
            }

        gpu = SimpleNamespace(release=AsyncMock())
        turn = Turn(run, gpu)
        handle = (await turn.call(**START)).output["handle"]
        for _ in range(2):
            result = await turn.call(
                "exec_bash", process={"handle": handle, "stop_request_id": "private-key-for-stop"},
            )
            assert result.output["state"] == "stopped" and result.output["stop_requested"]
            assert result.output["workspace_reset"] and result.output["cleanup"] == "confirmed"
        turn.scratch.run_process.assert_awaited_once()
        gpu.release.assert_awaited_once_with(turn.context.tool_context.execution_owner)
        assert turn.store.finish.await_args.args[1].state == "stopped"
        assert turn.events[-2] == {"tool": "exec_bash", "script": "Request process termination"}
        assert "private-key-for-stop" not in str(turn.events)
        assert "private code" not in str(turn.events[2:])

    asyncio.run(scenario())


def test_recovered_pending_or_final_intent_never_relaunches():
    async def scenario():
        turn = Turn(None)
        turn.store.reserve_process.side_effect = lambda session, request, action, intent: intent
        lost = await turn.call(**START)
        assert lost.output["state"] == "unknown" and lost.output["output_unavailable"]
        assert "Do not repeat" in lost.output["note"]
        turn.store.reserve_process.side_effect = lambda session, request, action, intent: replace(
            intent, state="succeeded", result={"exit_code": 0, "cleanup": "confirmed"},
        )
        recovered = replace(turn.context, tool_context=ToolContext(owner="other", session=SESSION))
        done = await turn.call(context=recovered, **START)
        assert done.output["state"] == "succeeded" and done.output["output_unavailable"]
        turn.scratch.run_process.assert_not_awaited()

    asyncio.run(scenario())


def test_start_with_failed_persistence_never_dispatches():
    async def scenario():
        turn = Turn(None)
        turn.store.reserve_process.side_effect = ProviderError("failed", "private data")
        result = await turn.call(**START)
        assert not result.ok and "private data" not in str(result)
        turn.scratch.run_process.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("uncertain", [True, False])
def test_gpu_progress_and_terminal_output_or_unconfirmed_stop(uncertain):
    async def scenario():
        async def run(owner, interpreter, source, timeout, artifacts, progress, stop):
            progress({"job_id": "script-" + "a" * 32, "output": "sample"})
            assert artifacts == ("a.txt",)
            if uncertain:
                return {"cleanup": "uncertain"}
            return {"exit_code": 0, "cleanup": "confirmed", "stdout": "final"}

        gpu = SimpleNamespace(
            describe=lambda _: {"seconds_remaining": 200}, run_process=AsyncMock(side_effect=run),
        )
        turn = Turn(None, gpu)
        result = await turn.call(**START, environment="pytorch", artifacts=["a.txt"])
        handle = result.output["handle"]
        await turn.context.tool_context.processes.close()
        receipt = (await turn.call("exec_bash", process={"handle": handle})).output
        assert receipt["events"][0] == {"stream": "progress", "text": "sample"}
        assert receipt["timeout_seconds"] == 200 and receipt["job_id"].startswith("script-")
        if uncertain:
            assert receipt["state"] == "unknown" and receipt["cleanup"] == "uncertain"
        else:
            assert receipt["state"] == "succeeded"
            assert receipt["events"][1] == {"stream": "stdout", "text": "final"}
        gpu.run_process.assert_awaited_once()
        turn.scratch.run_process.assert_not_awaited()

    asyncio.run(scenario())


def test_gpu_rejection_is_discoverable_without_an_active_grant():
    async def scenario():
        gpu = SimpleNamespace(
            describe=lambda _: {"available": False},
            run_process=AsyncMock(side_effect=ProviderError("gpu_unavailable", "No grant.")),
        )
        turn = Turn(None, gpu)
        result = await turn.call(**{**START, "yield_ms": 500}, environment="pytorch")
        assert result.output["state"] == "rejected"
        listed = await turn.call("exec_bash", process={})
        assert turn.events[-2:] == [None, None]
        assert listed.output["processes"][0]["handle"] == result.output["handle"]
        turn.scratch.run_process.assert_not_awaited()

    asyncio.run(scenario())


def test_close_during_start_reservation_prevents_late_launch_and_waits_for_receipt():
    async def scenario():
        reserving, release = asyncio.Event(), asyncio.Event()

        async def reserve(*args):
            reserving.set()
            await release.wait()

        turn = Turn(None)
        turn.store.reserve_process.side_effect = reserve
        start = asyncio.create_task(turn.call(**START))
        await asyncio.wait_for(reserving.wait(), 1)
        group = turn.context.tool_context.processes
        closing = asyncio.create_task(group.close())
        await asyncio.sleep(0)
        assert not closing.done()
        closing.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert turn.store.finish.await_args.args[1].state == "stopped"
        result = await turn.call("exec_bash", process={"handle": (await start).output["handle"]})
        assert result.output["state"] == "stopped" and result.output["cleanup"] == "confirmed"
        assert not (await turn.call(**{**START, "request_id": "new"})).ok
        turn.store.reserve_process.assert_awaited_once()
        turn.scratch.run_process.assert_not_awaited()
        assert not group.active

    asyncio.run(scenario())


def test_repeated_cancellation_cannot_interrupt_process_cleanup():
    async def scenario():
        draining = asyncio.Event()
        finish = asyncio.Event()

        async def run(owner, interpreter, source, timeout, emit, stop):
            await stop.wait()
            draining.set()
            await finish.wait()
            return {"stopped": "cancelled", "cleanup": "confirmed"}

        turn = Turn(run)
        await turn.call(**START)
        close = asyncio.create_task(turn.context.tool_context.processes.close())
        await asyncio.wait_for(draining.wait(), 1)
        for _ in range(2):
            close.cancel()
            await asyncio.sleep(0)
            assert not close.done()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await close
        assert turn.store.finish.await_args.args[1].state == "stopped"

    asyncio.run(scenario())


def test_invalid_cursor_fails_before_waiting_for_exit():
    async def scenario():
        running = asyncio.Event()

        async def run(owner, interpreter, source, timeout, emit, stop):
            emit("stdout", "🐍".encode())
            running.set()
            await stop.wait()
            return {"stopped": "cancelled", "cleanup": "confirmed"}

        turn = Turn(run)
        handle = (await turn.call(**START)).output["handle"]
        try:
            await asyncio.wait_for(running.wait(), 1)
            for cursor in (5, 2):
                poll = turn.call(
                    "exec_bash", process={"handle": handle, "cursor": cursor, "wait_for_exit": True},
                )
                response = await asyncio.wait_for(poll, 1)
                assert not response.ok and "Invalid cursor" in response.failure.message
                assert turn.context.tool_context.processes.active
        finally:
            await turn.context.tool_context.processes.close()

    asyncio.run(scenario())


def test_wait_for_exit_survives_early_output_and_a_cancelled_poll():
    async def scenario():
        running, finish = asyncio.Event(), asyncio.Event()

        async def run(owner, interpreter, source, timeout, emit, stop):
            emit("stdout", b"started")
            running.set()
            await finish.wait()
            return {"cleanup": "confirmed", "exit_code": 0}

        turn = Turn(run)
        handle = (await turn.call(**START)).output["handle"]
        await asyncio.wait_for(running.wait(), 1)
        poll = asyncio.create_task(turn.call("exec_bash", process={"handle": handle, "wait_for_exit": True}))
        await asyncio.sleep(0.02)
        assert not poll.done()
        poll.cancel()
        with pytest.raises(asyncio.CancelledError):
            await poll
        assert turn.context.tool_context.processes.active
        finish.set()
        result = await turn.call(
            "exec_bash", process={"handle": handle, "wait_for_exit": True, "wait_ms": 1000},
        )
        assert result.output["state"] == "succeeded"
        assert result.output["events"][0]["text"] == "started"
        turn.scratch.run_process.assert_awaited_once()

    asyncio.run(scenario())


def test_terminal_gpu_streams_respect_the_page_budget_even_after_json_escaping():
    async def scenario():
        async def run(*args):
            return {"exit_code": 0, "cleanup": "confirmed", "stdout": "\x01" * 8192, "stderr": "\x02" * 8192}

        gpu = SimpleNamespace(describe=lambda _: {"seconds_remaining": 60}, run_process=run)
        turn = Turn(None, gpu)
        handle = (await turn.call(**START, environment="pytorch")).output["handle"]
        first = await turn.call(
            "exec_bash", process={"handle": handle, "wait_for_exit": True, "max_bytes": 128},
        )
        assert first.ok and first.output["state"] == "succeeded"
        assert first.output["next_cursor"] == 128 and first.output["end_cursor"] == 16384
        assert first.output["events"][0]["text"] == "\x01" * 128
        assert "stdout" not in first.output and "stderr" not in first.output

    asyncio.run(scenario())


def test_malformed_process_calls_do_not_reserve_or_dispatch():
    async def scenario():
        turn = Turn(None)
        handle = "1" * 20 + "-" + "b" * 32
        for args in (
            {"process": None}, {"process": {"handle": "invalid"}},
            {"process": {"cursor": 0}}, {"process": {"stop_request_id": "s"}},
            {"process": {"handle": handle, "stop_request_id": ""}},
            {"process": {"handle": handle, "cursor": 1, "stop_request_id": "s"}},
            {"process": {"handle": handle, "wait_ms": 100, "stop_request_id": "s"}},
            {"process": {"handle": handle, "wait_ms": 600001}},
            {"process": {"handle": handle, "cursor": -1}},
            {"process": {"handle": handle, "max_bytes": 4097}},
            {"process": {"handle": handle, "request_id": "s"}},
            {"process": {}, "script": "x"}, {"process": {}, "request_id": "s"},
            {"process": {}, "yield_ms": 0}, {"process": {}, "project": {"input_index": 0}},
            {"request_id": "x"}, {"yield_ms": 0, "script": "x"},
            {**START, "interpreter": "bash"}, {**START, "yield_ms": 30001},
            {**START, "request_id": ""}, {**START, "request_id": "r" * 97},
        ):
            result = await turn.call("exec_bash", **args)
            assert result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS, args
        for args in ({"process": {}}, {**START, "process": {}}, {"yield_ms": 0, "script": "pass"}):
            result = await turn.call("exec_python", **args)
            assert result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS, args
        assert not turn.events
        turn.store.reserve_process.assert_not_awaited()
        turn.scratch.run_process.assert_not_awaited()

    asyncio.run(scenario())


def test_stop_reservation_failure_leaves_process_running_without_relaunch():
    async def scenario():
        stopped = asyncio.Event()

        async def run(owner, interpreter, source, timeout, emit, stop):
            await stop.wait()
            stopped.set()
            return {"cleanup": "confirmed", "stopped": "cancelled"}

        turn = Turn(run)
        handle = (await turn.call(**START)).output["handle"]
        control = {"handle": handle, "stop_request_id": "stop"}
        try:
            turn.store.reserve_process.side_effect = ProviderError("failure", "private detail")
            failed = await turn.call("exec_bash", process=control)
            assert not failed.ok and "private detail" not in str(failed)
            listed = (await turn.call("exec_bash", process={})).output["processes"]
            assert len(listed) == 1 and listed[0]["handle"] == handle
            assert listed[0]["state"] == "running" and not listed[0]["stop_requested"]
            assert not stopped.is_set()
            turn.store.reserve_process.side_effect = None
            done = await turn.call("exec_bash", process=control)
            assert done.output["state"] == "stopped" and stopped.is_set()
            turn.scratch.run_process.assert_awaited_once()
        finally:
            await turn.context.tool_context.processes.close()

    asyncio.run(scenario())


def test_standalone_roles_cannot_dispatch_process_actions_without_managed_history():
    provider = SimpleNamespace(writable=(), describe=lambda _: {}, run=AsyncMock(), run_process=AsyncMock())
    store = SimpleNamespace(start=AsyncMock(), reserve_process=AsyncMock())
    for options in ({}, {"managed": True}, {"provenance": store}):
        tools = execution_bindings(provider, **options)
        for tool in tools:
            fields = tool.definition.input_schema["properties"]
            assert {"request_id", "yield_ms", "process"}.isdisjoint(fields)
        dispatcher = ToolDispatcher(ToolRegistry(tools))
        context = DispatchContext(
            allowed_tools=tuple(tool.ref for tool in tools), tool_timeout_seconds=5,
            tool_context=ToolContext(owner="user", session=SESSION),
        )
        for name, args in (("exec_python", START), ("exec_bash", START), ("exec_bash", {"process": {}})):
            call = ToolCall(call_id="one", name=name, arguments=args)
            result = asyncio.run(dispatcher.invoke(call, context))
            assert result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
        assert context.tool_context.processes is None
    provider.run.assert_not_awaited()
    provider.run_process.assert_not_awaited()
    store.start.assert_not_awaited()
    store.reserve_process.assert_not_awaited()
