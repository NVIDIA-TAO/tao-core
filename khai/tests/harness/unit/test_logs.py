# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Log records carry the bound ids and the event's facts, never tool arguments or results."""

import asyncio
import json
import logging

import pytest

from khai.core.contracts.tools import ToolCall, ToolDefinition
from khai.harness.logs import CorrelationFilter, JsonFormatter, TextFormatter, bind, log_event
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import BoundTool, ToolContext, ToolRef, ToolRegistry

LOGGER = logging.getLogger("khai.harness.test")


@pytest.fixture
def records():
    """The records logged during the test, after the correlation filter."""
    captured: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            captured.append(record)

    handler = Capture(logging.DEBUG)
    handler.addFilter(CorrelationFilter())
    root = logging.getLogger("khai.harness")
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    yield captured
    root.removeHandler(handler)
    root.setLevel(level)


def test_bound_ids_reach_every_record_inside_the_block_only(records):
    with bind(session_id="s1", plan_id=None):
        with bind(agent="cv-agent"):
            log_event(LOGGER, "agent.start")
        log_event(LOGGER, "turn.end", ok=True, error_code=None)
    log_event(LOGGER, "outside")

    assert [record.khai_fields for record in records] == [
        {"session_id": "s1", "agent": "cv-agent"},
        {"session_id": "s1", "ok": True},
        {},
    ]


def test_bound_ids_follow_the_work_into_tasks_and_worker_threads(records):
    async def in_task():
        log_event(LOGGER, "in.task")

    async def work():
        with bind(plan_id="p1"):
            task = asyncio.create_task(in_task())
            await asyncio.to_thread(log_event, LOGGER, "in.thread")
        await task

    asyncio.run(work())
    assert {record.getMessage(): record.khai_fields["plan_id"] for record in records} == {
        "in.task": "p1",
        "in.thread": "p1",
    }


def test_formatters_render_the_event_and_its_fields(records):
    with bind(session_id="s1"):
        log_event(LOGGER, "tool.call", tool="status", error_code="unknown plan")
    record = records[0]

    entry = json.loads(JsonFormatter().format(record))
    assert entry["message"] == "tool.call"
    assert entry["session_id"] == "s1" and entry["tool"] == "status"
    assert entry["level"] == "INFO" and entry["logger"] == "khai.harness.test"
    assert (
        TextFormatter()
        .format(record)
        .endswith('tool.call session_id=s1 tool=status error_code="unknown plan"')
    )


def test_a_tool_call_is_logged_without_its_arguments_or_result(records):
    async def echo(arguments, context):
        return {"answer": "secret-result"}

    definition = ToolDefinition(
        name="echo", version="1", description="Echo", input_schema={"type": "object"}
    )
    dispatcher = ToolDispatcher(ToolRegistry((BoundTool(definition=definition, handler=echo),)))
    context = DispatchContext(
        allowed_tools=(ToolRef(name="echo", version="1"),),
        tool_timeout_seconds=1.0,
        tool_context=ToolContext(owner="s"),
    )
    call = ToolCall(call_id="c1", name="echo", arguments={"x": "secret-argument"})
    asyncio.run(dispatcher.invoke(call, context))
    asyncio.run(dispatcher.invoke(ToolCall(call_id="c2", name="other"), context))

    ok, refused = (record.khai_fields for record in records if record.getMessage() == "tool.call")
    assert ok.keys() == {"tool", "call_id", "duration_ms", "ok"} and ok["ok"] is True
    assert refused["ok"] is False and refused["failure"] == "not_allowed"
    assert "secret" not in json.dumps([record.khai_fields for record in records])
