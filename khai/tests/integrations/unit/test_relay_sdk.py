# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-process NeMo Relay tracing (KHAI_NEMO_RELAY_MODE=sdk): the tracer against a stand-in for the
``nemo_relay`` package, and once against the real package when it is installed."""

import asyncio
import contextlib
import contextvars
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.telemetry import TelemetryRecorder, tracer_of
from khai.core.tracing import NO_TRACER, create_child_task
from khai.integrations.llm.relay import plugin_configuration
from khai.integrations.llm.relay_sdk import RelayTracer, _report_problem

GOOD_REPORT = {
    "config": {"diagnostics": []},
    "resolved_config": {"components": [{"kind": "observability", "enabled": True}]},
}


class _Activation:
    def __init__(self, report):
        self.report = report
        self.closed = False

    async def close(self):
        self.closed = True


class _FakeRelay(types.ModuleType):
    """What RelayTracer uses of ``nemo_relay``, recording each scope, tool and model span."""

    def __init__(self, report=GOOD_REPORT):
        super().__init__("nemo_relay")
        self.spans = []  # (kind, name, data) in the order they end
        self.pushed = []
        self.activation = _Activation(report)
        self.initialize_error = None
        self.tool_error_before_call = None
        self.invoke_twice = False
        self.flushed = False
        relay = self

        async def initialize(config, additional_plugins_toml=None):
            if relay.initialize_error is not None:
                raise relay.initialize_error
            relay.plugins_toml = additional_plugins_toml
            return relay.activation

        async def flush_async():
            relay.flushed = True

        def push(name, scope_type, metadata=None, input=None):
            relay.pushed.append((name, metadata))
            return name

        def pop(handle, output=None, metadata=None):
            relay.spans.append(("agent", handle, {"output": output, "end": metadata}))

        async def execute_tool(name, args, invoke, tool_call_id=None, metadata=None):
            if relay.tool_error_before_call is not None:
                raise relay.tool_error_before_call
            try:
                result = await invoke(args)
                if relay.invoke_twice:
                    result = await invoke(args)
            except Exception as error:
                relay.spans.append(("tool", name, {"error": type(error).__name__, "id": tool_call_id}))
                raise
            data = {"result": result.payload, "id": tool_call_id, "meta": metadata}
            relay.spans.append(("tool", name, data))
            return result

        async def execute_llm(name, request, invoke, model_name=None, codec=None, response_codec=None,
                              metadata=None):
            try:
                response = await invoke(request)
            except Exception as error:
                relay.spans.append(("llm", name, {"error": str(error)}))
                raise
            relay.spans.append(("llm", name, {
                "headers": request.headers, "payload": request.payload, "model": model_name,
                "codec": type(codec).__name__, "response": response, "meta": metadata,
            }))
            return response

        self.plugin = types.SimpleNamespace(initialize=initialize)
        self.subscribers = types.SimpleNamespace(flush_async=flush_async)
        self.scope = types.SimpleNamespace(push=push, pop=pop)
        self.tools = types.SimpleNamespace(execute=execute_tool)
        self.llm = types.SimpleNamespace(execute=execute_llm)
        self.ScopeType = types.SimpleNamespace(Agent="agent")
        self.ToolExecutionResult = lambda payload: types.SimpleNamespace(payload=payload)
        self.LLMRequest = lambda headers, payload: types.SimpleNamespace(headers=headers, payload=payload)
        self.codecs = types.SimpleNamespace(
            OpenAIChatCodec=type("OpenAIChatCodec", (), {}),
            OpenAIResponsesCodec=type("OpenAIResponsesCodec", (), {}),
        )
        self.create_scope_stack = object
        self.use_scope_stack = lambda stack: contextlib.nullcontext()
        self.fork_asyncio_context = contextvars.copy_context


@pytest.fixture
def relay(monkeypatch):
    fake = _FakeRelay()
    monkeypatch.setitem(sys.modules, "nemo_relay", fake)
    return fake


def _started(relay, tmp_path):
    tracer = RelayTracer()
    assert asyncio.run(tracer.start(tmp_path / "plugins.toml"))
    return tracer


class _Result:
    """A ToolResult's wire shape."""

    def __init__(self, output=None, failure=None):
        self.output, self.failure = output, failure

    def to_dict(self):
        return {"output": self.output, "failure": self.failure}


def test_without_a_tracer_the_work_runs_unchanged():
    recorder = TelemetryRecorder(None, AccessScope(user_id="u", workspace_id="w"))
    assert recorder.tracer is NO_TRACER and tracer_of(None) is NO_TRACER

    async def scenario():
        async def run():
            return "result"

        async def read():
            return b"body"

        with NO_TRACER.agent_scope("turn", session_id="s") as status:
            status.fail("ignored")
        tool = await NO_TRACER.tool_call("status", {}, "call-1", run, session_id="s")
        body = await NO_TRACER.llm_call({}, {}, read, responses_api=False, session_id="s")
        child = await create_child_task(NO_TRACER, run())
        return tool, body, child

    assert asyncio.run(scenario()) == ("result", b"body", "result")


@pytest.mark.parametrize(
    ("report", "problem"),
    [
        (GOOD_REPORT, None),
        (None, "no activation report"),
        ({"config": {"diagnostics": [{"level": "warning", "code": "plugins_toml_missing"}]}},
         "plugins_toml_missing"),
        ({"config": {"diagnostics": []}, "resolved_config": {"components": []}},
         "no observability component enabled"),
    ],
)
def test_an_activation_report_must_show_a_working_export(report, problem):
    assert _report_problem(report) == problem


def test_a_start_without_a_working_export_closes_relay_and_leaves_tracing_off(monkeypatch, tmp_path, caplog):
    fake = _FakeRelay(report={"config": {"diagnostics": [{"level": "error", "code": "bad_sink"}]}})
    monkeypatch.setitem(sys.modules, "nemo_relay", fake)
    tracer = RelayTracer()
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(tracer.start(tmp_path / "plugins.toml")) is False
    assert not tracer.active and fake.activation.closed
    assert "bad_sink" in caplog.text


def test_a_relay_that_does_not_start_leaves_tracing_off(relay, tmp_path, caplog):
    relay.initialize_error = RuntimeError("no runtime")
    tracer = RelayTracer()
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(tracer.start(tmp_path / "plugins.toml")) is False
    assert not tracer.active and "no runtime" in caplog.text


def test_stop_flushes_and_closes_once(relay, tmp_path):
    tracer = _started(relay, tmp_path)
    assert relay.plugins_toml == str(tmp_path / "plugins.toml")
    asyncio.run(tracer.stop())
    asyncio.run(tracer.stop())
    assert relay.flushed and relay.activation.closed and not tracer.active


def test_scopes_nest_and_end_with_the_outcome(relay, tmp_path):
    tracer = _started(relay, tmp_path)
    with tracer.agent_scope("khai chat turn", input={"text": "hi"}, session_id="s1", plan_id=None):
        with tracer.agent_scope("intake", session_id="s1"):
            pass
    with tracer.agent_scope("khai chat turn", session_id="s1") as status:
        status.fail("model_timeout")
    with pytest.raises(ValueError):
        with tracer.agent_scope("khai chat turn", session_id="s1"):
            raise ValueError("boom")
    assert relay.pushed[0] == ("khai chat turn", {"session_id": "s1"})  # None metadata is dropped
    assert [(name, data["output"]) for _, name, data in relay.spans] == [
        ("intake", {"status": "ok"}),
        ("khai chat turn", {"status": "ok"}),
        ("khai chat turn", {"status": "error", "error": "model_timeout"}),
        ("khai chat turn", {"status": "error", "error": "ValueError"}),
    ]
    assert relay.spans[2][2]["end"] == {"otel.status_code": "ERROR", "error.type": "model_timeout"}


def test_a_tool_runs_once_even_when_relay_calls_back_twice(relay, tmp_path):
    tracer = _started(relay, tmp_path)
    relay.invoke_twice = True
    runs = []

    async def run():
        runs.append(1)
        return _Result(output={"plans": 2})

    result = asyncio.run(tracer.tool_call("status", {"plan": "p1"}, "call-1", run, session_id="s1"))
    assert result.output == {"plans": 2} and len(runs) == 1
    data = {"result": {"plans": 2}, "id": "call-1", "meta": {"session_id": "s1"}}
    assert relay.spans == [("tool", "status", data)]


def test_a_failed_tool_result_is_returned_and_its_span_is_an_error(relay, tmp_path):
    tracer = _started(relay, tmp_path)
    failure = {"kind": "invalid_arguments", "message": "instruction is required"}

    async def run():
        return _Result(failure=failure)

    result = asyncio.run(tracer.tool_call("cv_agent", {}, "call-2", run, session_id="s1"))
    assert result.failure == failure
    assert relay.spans == [("tool", "cv_agent", {"error": "_ToolFailed", "id": "call-2"})]


def test_a_tool_error_reaches_the_caller_unchanged(relay, tmp_path):
    tracer = _started(relay, tmp_path)

    async def run():
        raise KeyError("missing")

    with pytest.raises(KeyError):
        asyncio.run(tracer.tool_call("status", {}, "call-3", run, session_id=None))


def test_a_relay_failure_before_the_call_runs_the_tool_untraced(relay, tmp_path, caplog):
    tracer = _started(relay, tmp_path)
    relay.tool_error_before_call = RuntimeError("relay down")
    runs = []

    async def run():
        runs.append(1)
        return _Result(output="ok")

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(tracer.tool_call("status", {}, "call-4", run, session_id=None))
    assert result.output == "ok" and len(runs) == 1 and "relay down" in caplog.text


@pytest.mark.parametrize("responses_api", [False, True])
def test_a_model_call_is_recorded_without_its_credential(relay, tmp_path, responses_api):
    tracer = _started(relay, tmp_path)
    body = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode()

    async def read():
        return bytearray(body)

    headers = {"Authorization": "Bearer secret-key", "x-khai-session-id": "s1"}
    payload = {"model": "chat-model", "messages": [{"role": "user", "content": "hi"}]}
    returned = asyncio.run(
        tracer.llm_call(payload, headers, read, responses_api=responses_api, session_id="s1")
    )
    assert returned == body
    (kind, name, data), = relay.spans
    assert name == ("openai.responses" if responses_api else "openai.chat_completions")
    assert data["codec"] == ("OpenAIResponsesCodec" if responses_api else "OpenAIChatCodec")
    assert data["headers"] == {"x-khai-session-id": "s1"}
    assert data["model"] == "chat-model" and data["meta"] == {"session_id": "s1"}
    assert "secret-key" not in json.dumps(data, default=str)


def test_a_model_request_error_reaches_the_caller_unchanged(relay, tmp_path):
    tracer = _started(relay, tmp_path)

    class Timeout(Exception):
        pass

    async def read():
        raise Timeout("https://internal.example/v1 timed out")

    with pytest.raises(Timeout):
        asyncio.run(tracer.llm_call({"model": "m"}, {}, read, responses_api=False, session_id=None))
    (_, _, data), = relay.spans
    assert data == {"error": "Timeout"}  # the type only: the error's text can name the endpoint


def test_an_inactive_tracer_runs_the_work_untraced(relay):
    tracer = RelayTracer()

    async def run():
        return "ran"

    async def read():
        return b"read"

    with tracer.agent_scope("turn"):
        pass
    assert asyncio.run(tracer.tool_call("status", {}, "c", run, session_id=None)) == "ran"
    assert asyncio.run(tracer.llm_call({}, {}, read, responses_api=False, session_id=None)) == b"read"
    assert relay.pushed == [] and relay.spans == []


@pytest.mark.skipif(importlib.util.find_spec("nemo_relay") is None, reason="needs the relay-sdk extra")
def test_the_real_package_records_a_turn_as_one_tree(tmp_path):
    """One chat turn with an agent, a tool and a model call, through the installed nemo_relay package,
    read back from Relay's ATOF event file."""
    logs = tmp_path / "logs"
    plugins = tmp_path / "plugins.toml"
    plugins.write_text(plugin_configuration(logs, None, "khai-test"), encoding="utf-8")

    async def scenario():
        tracer = RelayTracer()
        assert await tracer.start(plugins)

        async def run():
            return _Result(output={"plans": 0})

        async def read():
            return json.dumps({
                "id": "c1", "object": "chat.completion", "model": "m",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"},
                ],
            }).encode()

        with tracer.agent_scope("khai chat turn", session_id="s1"):
            with tracer.agent_scope("intake", session_id="s1"):
                await tracer.llm_call(
                    {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    {"Authorization": "Bearer secret-key"}, read, responses_api=False, session_id="s1",
                )
                await tracer.tool_call("status", {}, "call-1", run, session_id="s1")
        await tracer.stop()

    asyncio.run(scenario())
    events = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines() if line.strip()]
    starts = {e["uuid"]: e for e in events if e.get("scope_category") == "start"}
    names = {e["name"]: e for e in starts.values()}
    assert {"khai chat turn", "intake", "openai.chat_completions", "status"} <= set(names)
    assert names["intake"]["parent_uuid"] == names["khai chat turn"]["uuid"]
    assert names["status"]["parent_uuid"] == names["intake"]["uuid"]
    assert names["openai.chat_completions"]["parent_uuid"] == names["intake"]["uuid"]
    assert names["khai chat turn"]["metadata"]["session_id"] == "s1"
    assert "secret-key" not in Path(logs / "events.jsonl").read_text()
