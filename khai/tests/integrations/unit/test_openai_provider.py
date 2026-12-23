# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protocol and resource tests without network calls or real credentials."""

import asyncio
import datetime
import email.utils
import json
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMRequest,
    Message,
    ModelCapabilities,
    ModelRef,
    ProviderContinuation,
    Role,
)
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.tools import (
    ToolCall,
    ToolDefinition,
    ToolFailure,
    ToolFailureKind,
    ToolResult,
)
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.interfaces.llm import LLMPort
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.llm.openai import (
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
    OutputTokenParameter,
)


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> OpenAICompatibleConfig:
    monkeypatch.setenv("KHAI_TEST_MODEL_KEY", "test-only-credential")
    return OpenAICompatibleConfig(
        model=ModelRef(
            provider="explicit-provider", name="explicit-model", endpoint_ref="configured-endpoint"
        ),
        capabilities=ModelCapabilities(
            max_context_tokens=8192,
            max_output_tokens=2048,
            supports_tools=True,
            supports_structured_output=True,
            reasoning_efforts=frozenset({"low"}),
            supported_roles=frozenset(Role),
        ),
        base_url="https://model.example.invalid/v1",
        api_key_env_var="KHAI_TEST_MODEL_KEY",
        timeout_seconds=1,
        max_response_bytes=65536,
        output_token_parameter=OutputTokenParameter.MAX_COMPLETION_TOKENS,
    )


@pytest.fixture
def model_request(config: OpenAICompatibleConfig) -> LLMRequest:
    return LLMRequest(
        request_id="model-model_request-1",
        model=AgentModelConfig(model=config.model, max_output_tokens=256, reasoning_effort="low"),
        messages=(
            Message(role=Role.DEVELOPER, content="Use configured tools."),
            Message(role=Role.USER, content="Go"),
        ),
    )


def _completion(message: dict | None = None, reason: str = "stop") -> dict:
    return {
        "model": "reported-resolved-model",
        "choices": [
            {"message": message or {"role": "assistant", "content": "Finished"}, "finish_reason": reason}
        ],
    }


def _tool_call(arguments: str = "{}") -> dict:
    return {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": arguments}}


async def _generate(config: OpenAICompatibleConfig, model_request: LLMRequest, response: dict):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response))
    ) as client:
        return await OpenAICompatibleProvider(config, client).generate(model_request)


def test_explicit_binding_roles_settings_and_unknown_usage(config, model_request) -> None:
    captured = []

    def handle(submitted: httpx.Request) -> httpx.Response:
        captured.append(submitted)
        return httpx.Response(200, json=_completion())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = OpenAICompatibleProvider(config, client)
            assert isinstance(provider, LLMPort)
            assert provider.capabilities(config.model) is config.capabilities
            result = await provider.generate(model_request)
            assert not client.is_closed
            return result

    turn = asyncio.run(run())
    assert captured[0].url == "https://model.example.invalid/v1/chat/completions"
    assert captured[0].headers["Authorization"] == "Bearer test-only-credential"
    payload = json.loads(captured[0].content)
    assert payload["model"] == "explicit-model"
    assert [message["role"] for message in payload["messages"]] == ["developer", "user"]
    assert payload["max_completion_tokens"] == 256
    assert payload["reasoning_effort"] == "low"
    assert payload["stream"] is False
    assert "n" not in payload  # redundant optional fields can be rejected by compatible endpoints
    assert "chat_template_kwargs" not in payload  # thinking left to the server's default
    assert turn.finish_reason is FinishReason.END_TURN
    assert turn.effective_model.name == "reported-resolved-model"
    assert turn.effective_model.endpoint_ref is None
    assert turn.effective_reasoning_effort is None
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (None, None)


def test_tools_and_structured_failure_are_preserved(config, model_request) -> None:
    captured = []
    call = ToolCall(call_id="call-previous", name="lookup", arguments={"value": 1})
    result = ToolResult.failed(call.call_id, ToolFailure(kind=ToolFailureKind.NOT_ALLOWED, message="Denied"))
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    configured_request = replace(
        model_request,
        messages=model_request.messages
        + (
            Message(role=Role.ASSISTANT, tool_calls=(call,)),
            Message.from_tool_result(result),
        ),
        tools=(
            ToolDefinition(name="lookup", version="1", description="Lookup", input_schema={"type": "object"}),
        ),
        response_schema=schema,
    )

    def handle(submitted):
        captured.append(json.loads(submitted.content))
        return httpx.Response(200, json=_completion())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await OpenAICompatibleProvider(config, client).generate(configured_request)

    asyncio.run(run())
    payload = captured[0]
    assert payload["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert payload["response_format"]["json_schema"]["schema"] == schema
    assert payload["messages"][-2]["tool_calls"][0]["id"] == "call-previous"
    encoded_result = json.loads(payload["messages"][-1]["content"])
    assert encoded_result["ok"] is False
    assert encoded_result["result"] == result.to_dict()
    assert payload["messages"][-1]["tool_call_id"] == call.call_id


def test_tool_choice_is_sent_verbatim(config, model_request) -> None:
    captured = []
    forced = {"type": "function", "function": {"name": "cv_agent"}}
    request = replace(model_request, tool_choice=forced)

    def handle(submitted):
        captured.append(json.loads(submitted.content))
        return httpx.Response(200, json=_completion())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await OpenAICompatibleProvider(config, client).generate(request)

    asyncio.run(run())
    assert captured[0]["tool_choice"] == forced


def test_legacy_output_token_parameter_is_explicit(config, model_request) -> None:
    captured = []

    def handle(submitted):
        captured.append(json.loads(submitted.content))
        return httpx.Response(200, json=_completion())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            provider = OpenAICompatibleProvider(
                replace(config, output_token_parameter=OutputTokenParameter.MAX_TOKENS), client
            )
            await provider.generate(
                replace(model_request, model=replace(model_request.model, reasoning_effort=None))
            )

    asyncio.run(run())
    assert captured[0]["max_tokens"] == 256
    assert "max_completion_tokens" not in captured[0]
    assert "reasoning_effort" not in captured[0]


@pytest.mark.parametrize("arguments", ["{", "", "null", "[]", '{"x":1,"x":2}', '{"x":NaN}'])
def test_malformed_tool_arguments_get_one_corrective_turn(config, model_request, arguments) -> None:
    """Invalid arguments are returned to the model once; still invalid fails llm_tool_call_invalid."""
    response = _completion(
        {"role": "assistant", "content": None, "tool_calls": [_tool_call(arguments)]}, "tool_calls"
    )
    captured = []

    def handle(submitted: httpx.Request) -> httpx.Response:
        captured.append(json.loads(submitted.content))
        return httpx.Response(200, json=response)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as failure:
        asyncio.run(run())
    assert failure.value.code == "llm_tool_call_invalid"
    assert failure.value.detail["tool"] == "lookup"
    assert len(captured) == 2
    correction = captured[1]["messages"][-2:]
    assert correction[0]["role"] == "assistant"
    assert correction[0]["tool_calls"][0]["function"]["arguments"] == arguments
    assert correction[1]["role"] == "tool"
    assert correction[1]["tool_call_id"] == "call-1"


def test_corrective_turn_accepts_the_fixed_call(config, model_request) -> None:
    responses = iter(
        [
            _completion(
                {"role": "assistant", "tool_calls": [_tool_call("{")], "content": None}, "tool_calls"
            ),
            _completion(
                {"role": "assistant", "tool_calls": [_tool_call('{"x":1}')], "content": None},
                "tool_calls",
            ),
        ]
    )

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(responses)))
        ) as client:
            return await OpenAICompatibleProvider(config, client).generate(model_request)

    turn = asyncio.run(run())
    assert turn.finish_reason is FinishReason.TOOL_USE
    assert turn.tool_calls[0].arguments == {"x": 1}


def test_schema_violating_tool_arguments_are_corrected_then_refused(config, model_request) -> None:
    tool = ToolDefinition(
        name="lookup",
        version="1",
        description="Lookup",
        input_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
    )
    request = replace(model_request, tools=(tool,))
    response = _completion(
        {"role": "assistant", "tool_calls": [_tool_call('{"x":"high"}')], "content": None},
        "tool_calls",
    )
    with pytest.raises(ProviderError) as failure:
        asyncio.run(_generate(config, request, response))
    assert failure.value.code == "llm_tool_call_invalid"
    assert "x" in failure.value.detail["error"]


def test_partial_tool_call_is_never_executable_and_gets_one_correction(
    config, model_request
) -> None:
    response = _completion({"role": "assistant", "tool_calls": [_tool_call("{}")], "content": None}, "length")
    with pytest.raises(ProviderError) as failure:
        asyncio.run(_generate(config, model_request, response))
    assert failure.value.code == "llm_tool_call_invalid"


def test_completed_tool_arguments_and_reported_usage(config, model_request) -> None:
    response = _completion(
        {"role": "assistant", "tool_calls": [_tool_call('{"x":1}')], "content": None}, "tool_calls"
    )
    response["usage"] = {
        "prompt_tokens": 21,
        "completion_tokens": 8,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 3},
    }
    response["reasoning_effort"] = "low"
    turn = asyncio.run(_generate(config, model_request, response))
    assert turn.tool_calls[0].arguments == {"x": 1}
    assert turn.usage.input_tokens + turn.usage.output_tokens == 29
    assert turn.usage.cached_input_tokens == 4
    assert turn.usage.reasoning_output_tokens == 3
    assert turn.effective_reasoning_effort is None


@pytest.mark.parametrize(
    "case",
    [
        ("stop", FinishReason.END_TURN),
        ("length", FinishReason.MAX_TOKENS),
        ("content_filter", FinishReason.CONTENT_FILTER),
        ("stop_sequence", FinishReason.STOP_SEQUENCE),
        ("new_vendor_reason", FinishReason.OTHER),
    ],
)
def test_empty_finish_outcomes_remain_representable(config, model_request, case) -> None:
    reason, expected = case
    turn = asyncio.run(
        _generate(config, model_request, _completion({"role": "assistant", "content": ""}, reason))
    )
    assert turn.finish_reason is expected
    assert turn.provider_finish_reason == reason
    assert turn.as_message().content == ""


def test_refusal_preserves_safe_provider_text(config, model_request) -> None:
    turn = asyncio.run(
        _generate(
            config,
            model_request,
            _completion({"role": "assistant", "content": None, "refusal": "Cannot comply"}),
        )
    )
    assert turn.finish_reason is FinishReason.REFUSAL
    assert turn.text == "Cannot comply"


@pytest.mark.parametrize(
    "case", [(302, False), (400, False), (401, False), (408, True), (429, True), (503, True)]
)
def test_http_errors_are_redacted_and_never_retried(config, model_request, case) -> None:
    status, retryable = case
    calls = []

    def handle(submitted):
        calls.append(submitted)
        return httpx.Response(
            status, headers={"Location": "https://elsewhere.invalid"}, content=b"secret-provider-body"
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), follow_redirects=True) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as failure:
        asyncio.run(run())
    assert len(calls) == 1
    assert failure.value.info.retryable is retryable
    assert failure.value.info.details == {
        "status_code": status,
        "phase": "response_headers",
        "outcome": "unknown" if status == 408 or status >= 500 else "rejected",
    }
    assert "secret-provider-body" not in repr(failure.value)
    assert "test-only-credential" not in repr(failure.value)


@pytest.mark.parametrize(
    "error", [httpx.ReadTimeout("secret timeout"), httpx.ConnectError("secret transport")]
)
def test_transport_errors_are_redacted(config, model_request, error) -> None:
    def handle(_):
        raise error

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as failure:
        asyncio.run(run())
    assert failure.value.info.retryable is True
    assert "secret" not in str(failure.value)
    assert failure.value.__cause__ is None
    assert failure.value.__context__ is None


def test_response_size_is_bounded(config, model_request) -> None:
    with pytest.raises(ProviderError) as failure:
        asyncio.run(_generate(replace(config, max_response_bytes=8), model_request, _completion()))
    assert failure.value.code == "provider_response_too_large"


@pytest.mark.parametrize(
    "document",
    [
        [],
        {},
        {"choices": []},
        {"choices": [None]},
        {"choices": [{"message": []}]},
        _completion({"role": "user", "content": "bad"}),
        _completion({"role": "assistant", "content": []}),
        _completion({"role": "assistant", "tool_calls": []}, "tool_calls"),
    ],
)
def test_invalid_responses_are_normalized(config, model_request, document) -> None:
    with pytest.raises(ProviderError) as failure:
        asyncio.run(_generate(config, model_request, document))
    assert failure.value.code == "invalid_provider_response"


@pytest.mark.parametrize("thinking", [False, True])
def test_a_thinking_setting_is_sent_as_the_chat_templates_enable_thinking(
    config, model_request, thinking
) -> None:
    captured = []

    def handle(submitted: httpx.Request) -> httpx.Response:
        captured.append(json.loads(submitted.content))
        return httpx.Response(200, json=_completion())

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            request = replace(model_request, model=replace(model_request.model, thinking=thinking))
            return await OpenAICompatibleProvider(config, client).generate(request)

    asyncio.run(run())
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": thinking}


def test_unsupported_legacy_function_calls_are_refused(config, model_request) -> None:
    response = _completion(
        {"role": "assistant", "content": "answer", "function_call": {"name": "lookup"}}
    )
    with pytest.raises(CapabilityError) as failure:
        asyncio.run(_generate(config, model_request, response))
    assert failure.value.code == "unsupported_legacy_function"


@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
def test_reasoning_fields_are_dropped_by_default(config, model_request, field) -> None:
    """History is sent without provider reasoning instead of failing (QAA-208/211)."""
    response = _completion(
        {"role": "assistant", "content": "answer", field: "private-replay-data"}
    )
    turn = asyncio.run(_generate(config, model_request, response))
    assert turn.text == "answer"
    assert "private-replay-data" not in turn.text


@pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
def test_required_replay_refuses_reasoning_fields(config, model_request, field) -> None:
    strict = replace(config, requires_reasoning_replay=True)
    response = _completion(
        {"role": "assistant", "content": "answer", field: "private-replay-data"}
    )
    with pytest.raises(CapabilityError) as failure:
        asyncio.run(_generate(strict, model_request, response))
    assert failure.value.code == "unsupported_reasoning_payload"
    assert "private-replay-data" not in str(failure.value)


def test_think_blocks_never_reach_the_reply_or_stored_message(config, model_request) -> None:
    response = _completion(
        {
            "role": "assistant",
            "content": "<think>private step one\nstep two</think>answer<think>tail",
        }
    )
    turn = asyncio.run(_generate(config, model_request, response))
    assert turn.text == "answer"
    assert "<think>" not in turn.as_message().content
    assert "private step" not in turn.as_message().content


def test_a_written_tool_call_becomes_the_call_when_it_matches_a_declared_tool(
    config, model_request
) -> None:
    """Models that write calls as text (`{"name","arguments"}` or <tool_call>) still run them."""
    tool = ToolDefinition(
        name="lookup",
        version="1",
        description="Lookup",
        input_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
    )
    request = replace(model_request, tools=(tool,))
    for content in (
        '{"name":"lookup","arguments":{"x":1}}',
        '<tool_call>{"name": "lookup", "arguments": {"x": 1}}</tool_call>',
        '[{"name":"lookup","arguments":"{\\"x\\":1}"}]',
    ):
        turn = asyncio.run(
            _generate(config, request, _completion({"role": "assistant", "content": content}))
        )
        assert turn.finish_reason is FinishReason.TOOL_USE, content
        assert turn.tool_calls[0].name == "lookup"
        assert turn.tool_calls[0].arguments == {"x": 1}
        assert turn.text == ""


def test_text_looking_like_a_call_but_invalid_stays_text(config, model_request) -> None:
    """Undeclared names, schema-violating or unparseable written calls are text, never calls."""
    tool = ToolDefinition(
        name="lookup",
        version="1",
        description="Lookup",
        input_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
    )
    request = replace(model_request, tools=(tool,))
    for content in (
        '{"name":"other_tool","arguments":{"x":1}}',
        '{"name":"lookup","arguments":{"x":"high"}}',
        '{"name":"lookup","arguments":',
        'let me think... {"name":"lookup","arguments":{"x":1}}',
        '{"name":"lookup","arguments":{"x":1}} extra text',
    ):
        turn = asyncio.run(
            _generate(config, request, _completion({"role": "assistant", "content": content}))
        )
        assert turn.finish_reason is FinishReason.END_TURN, content
        assert turn.tool_calls == ()
        assert turn.text == content


def test_written_calls_without_declared_tools_stay_text(config, model_request) -> None:
    turn = asyncio.run(
        _generate(
            config,
            model_request,
            _completion({"role": "assistant", "content": '{"name":"lookup","arguments":{"x":1}}'}),
        )
    )
    assert turn.finish_reason is FinishReason.END_TURN
    assert turn.tool_calls == ()


def test_bound_continuation_is_sent_without_replay_by_default(config, model_request) -> None:
    messages = model_request.messages + (
        Message(
            role=Role.ASSISTANT,
            content="prior",
            continuation=ProviderContinuation(model=config.model, payload={"opaque": "state"}),
        ),
    )
    turn = asyncio.run(
        _generate(config, replace(model_request, messages=messages), _completion())
    )
    assert turn.text == "Finished"


def test_bound_continuation_is_rejected_when_replay_is_required(config, model_request) -> None:
    strict = replace(config, requires_reasoning_replay=True)
    messages = model_request.messages + (
        Message(
            role=Role.ASSISTANT,
            content="prior",
            continuation=ProviderContinuation(model=config.model, payload={"opaque": "state"}),
        ),
    )
    with pytest.raises(CapabilityError) as failure:
        asyncio.run(
            OpenAICompatibleProvider(strict).generate(replace(model_request, messages=messages))
        )
    assert failure.value.code == "unsupported_continuation"


def test_unsupported_role_or_model_does_not_dispatch(config, model_request) -> None:
    provider = OpenAICompatibleProvider(
        replace(config, capabilities=replace(config.capabilities, supported_roles=frozenset({Role.USER})))
    )
    with pytest.raises(CapabilityError) as failure:
        asyncio.run(provider.generate(model_request))
    assert failure.value.code == "unsupported_message_role"
    with pytest.raises(CapabilityError) as failure:
        provider.capabilities(replace(config.model, name="other"))
    assert failure.value.code == "unknown_model_binding"


def test_missing_credential_is_safe(config, model_request, monkeypatch) -> None:
    monkeypatch.delenv(config.api_key_env_var)
    with pytest.raises(ProviderError) as failure:
        asyncio.run(OpenAICompatibleProvider(config).generate(model_request))
    assert failure.value.code == "credential_unavailable"


@pytest.mark.parametrize(
    "field,value",
    [
        ("base_url", f"https://test-user:{uuid4().hex}@model.invalid/v1"),
        ("base_url", "https://model.invalid/v1?key=secret"),
        ("base_url", "file:///tmp/model"),
        ("base_url", "http://127.0.0.1:8000/v1"),
        ("api_key_env_var", "bad-env-name"),
        ("timeout_seconds", 0),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", True),
        ("max_response_bytes", False),
        ("max_response_bytes", 0),
        ("allow_http", "yes"),
        ("output_token_parameter", "max_tokens"),
        ("model", {}),
    ],
)
def test_invalid_config_fails_without_network(config, field, value) -> None:
    with pytest.raises(ValidationError):
        replace(config, **{field: value})


def test_http_requires_explicit_opt_in_and_images_are_rejected(config) -> None:
    assert replace(config, base_url="http://127.0.0.1:8000/v1", allow_http=True).allow_http
    with pytest.raises(CapabilityError, match="image"):
        replace(config, capabilities=replace(config.capabilities, supports_images=True))


def test_owned_client_is_closed_after_success(config, model_request, monkeypatch) -> None:
    original_client = httpx.AsyncClient
    clients = []

    def create_client(**options):
        client = original_client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=_completion())), **options
        )
        clients.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", create_client)
    turn = asyncio.run(OpenAICompatibleProvider(config).generate(model_request))
    assert turn.text == "Finished"
    assert clients[0].is_closed


@pytest.mark.parametrize("secret", ["", "contains\nnewline", "contains space", "nonascii-α"])
def test_invalid_credential_is_rejected_without_echo(config, model_request, secret) -> None:
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv(config.api_key_env_var, secret)
        with pytest.raises(ProviderError) as failure:
            asyncio.run(OpenAICompatibleProvider(config).generate(model_request))
    assert failure.value.code == "credential_unavailable"


@pytest.mark.parametrize("body", [b"not json", b'{"choices":[],"choices":[]}', b'{"choices":NaN}'])
def test_invalid_wire_json_is_safely_rejected(config, model_request, body) -> None:
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
        ) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as failure:
        asyncio.run(run())
    assert failure.value.code == "invalid_provider_response"


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "tool_calls": [1]},
        {"role": "assistant", "tool_calls": "wrong"},
        {"role": "assistant", "tool_calls": [{"type": "custom"}]},
        {"role": "assistant", "tool_calls": [_tool_call()], "refusal": "No"},
    ],
)
def test_invalid_tool_protocol_is_rejected(config, model_request, message) -> None:
    with pytest.raises(ProviderError) as failure:
        asyncio.run(_generate(config, model_request, _completion(message, "tool_calls")))
    assert failure.value.code == "invalid_provider_response"


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "tool_calls": [{"type": "function", "function": None}]},
        {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "lookup"}}]},
        {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function"}]},
    ],
)
def test_malformed_tool_call_records_are_corrected_then_refused(config, model_request, message) -> None:
    with pytest.raises(ProviderError) as failure:
        asyncio.run(_generate(config, model_request, _completion(message, "tool_calls")))
    assert failure.value.code == "llm_tool_call_invalid"


@pytest.mark.parametrize("usage", [[], {"prompt_tokens_details": []}, {"completion_tokens": True}])
def test_invalid_usage_is_not_reported_as_known(config, model_request, usage) -> None:
    document = _completion()
    document["usage"] = usage
    turn = asyncio.run(_generate(config, model_request, document))
    assert turn.text == "Finished"
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (None, None)


class _BlockedResponse(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        self.started.set()
        await asyncio.Event().wait()
        yield b""

    async def aclose(self):
        self.closed = True


def test_cancellation_closes_the_response_without_owning_injected_client(config, model_request) -> None:
    async def run():
        stream = _BlockedResponse()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
        ) as client:
            task = asyncio.create_task(OpenAICompatibleProvider(config, client).generate(model_request))
            await stream.started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stream.closed
            assert not client.is_closed

    asyncio.run(run())


def test_total_deadline_cancels_and_closes_response(config, model_request) -> None:
    async def run():
        stream = _BlockedResponse()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
        ) as client:
            with pytest.raises(ProviderError) as failure:
                await OpenAICompatibleProvider(replace(config, timeout_seconds=0.005), client).generate(
                    model_request
                )
            assert failure.value.code == "provider_timeout"
            assert stream.closed

    asyncio.run(run())


@pytest.mark.parametrize(
    "code,retryable",
    [
        ("insufficient_quota", False),
        ("credit_balance_exhausted", False),
        ("organization_spend_limit_exceeded", False),
        ("project_spend_limit_exceeded", False),
        ("organization_usage_limit_exceeded", False),
        ("rate_limit_exceeded", True),
        ("slow_down", True),
    ],
)
def test_429_semantic_codes_preserve_safe_retry_distinction(config, model_request, code, retryable):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(429, json={"error": {"code": code, "message": "private user data"}})
            )
        ) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    assert caught.value.info.retryable is retryable
    assert caught.value.info.details["provider_code"] == code
    assert caught.value.info.details["outcome"] == "rejected"
    assert "private user data" not in repr(caught.value.info.to_dict())
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "error,expected",
    [
        ({"code": "context_length_exceeded", "message": "private"}, "context_length_exceeded"),
        ({"code": "private-url-or-key", "type": "insufficient_quota"}, "insufficient_quota"),
        ({"code": "private-url-or-key", "message": "private"}, None),
    ],
)
def test_error_code_allowlist_never_echoes_arbitrary_server_values(config, model_request, error, expected):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(400, json={"error": error}))
        ) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    assert caught.value.info.details.get("provider_code") == expected
    assert caught.value.info.retryable is False
    assert "private" not in repr(caught.value.info.to_dict())


@pytest.mark.parametrize(
    "usage,expected",
    [
        (
            {"prompt_tokens": 20, "completion_tokens": 4, "prompt_tokens_details": []},
            (20, 4, None, None),
        ),
        (
            {
                "prompt_tokens": 20,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 21},
                "completion_tokens_details": {"reasoning_tokens": 5},
            },
            (20, 4, None, None),
        ),
        ({"prompt_tokens": True, "completion_tokens": 4.0}, (None, None, None, None)),
        ({"prompt_tokens": -1, "completion_tokens": 0}, (None, 0, None, None)),
    ],
)
def test_malformed_optional_usage_preserves_valid_completion(config, model_request, usage, expected):
    document = _completion()
    document["usage"] = usage
    turn = asyncio.run(_generate(config, model_request, document))
    assert turn.text == "Finished"
    assert (
        turn.usage.input_tokens,
        turn.usage.output_tokens,
        turn.usage.cached_input_tokens,
        turn.usage.reasoning_output_tokens,
    ) == expected


def test_json_redaction_drops_exception_context_containing_the_body(config, model_request):
    body = b'{"private":"secret", malformed}'

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
        ) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    assert caught.value.info.details == {"phase": "response_decode", "outcome": "response_received"}


def test_missing_optional_http_dependency_is_safe_before_dispatch(config, model_request, monkeypatch):
    import builtins

    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "httpx":
            raise ImportError("private installation path")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(ProviderError) as caught:
        asyncio.run(OpenAICompatibleProvider(config).generate(model_request))
    assert caught.value.code == "provider_dependency_unavailable"
    assert caught.value.info.details == {"phase": "before_dispatch", "outcome": "not_started"}
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "header,seconds",
    [
        ("0.5", 0.5),
        ("12", 12),
        ("NaN", None),
        ("-1", None),
        ("999999999999", None),
        ("private arbitrary text", None),
        ("Fri, 16 Oct 2026 00:00:00 GMT", 0.0),  # an HTTP date already past: retry now
        ("Fri, 16 Oct 2026 00:00:00", None),  # a date without its zone is not one
    ],
)
def test_retry_after_is_bounded_advisory_metadata(config, model_request, header, seconds):
    assert _retry_after_of(config, model_request, header) == seconds


def test_retry_after_as_a_future_http_date_is_the_seconds_until_then(config, model_request):
    header = email.utils.format_datetime(
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=90), usegmt=True
    )
    assert 85 <= _retry_after_of(config, model_request, header) <= 90


def _retry_after_of(config, model_request, header):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    429, headers={"Retry-After": header}, json={"error": {"code": "slow_down"}}
                )
            )
        ) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    return caught.value.info.details.get("retry_after_seconds")


def test_telemetry_records_usage_and_failure_without_prompt_or_credential(config, model_request):
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )
    response = _completion({"role": "assistant", "content": "PRIVATE_RESPONSE"})
    response["usage"] = {
        "prompt_tokens": 12,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 3},
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    secret_request = replace(model_request, messages=(Message(role=Role.USER, content="PRIVATE_PROMPT"),))

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response))
        ) as client:
            with recorder.bind(session_id="session", invocation_id="invocation"):
                turn = await OpenAICompatibleProvider(config, client, telemetry=recorder).generate(
                    secret_request
                )
                assert turn.text == "PRIVATE_RESPONSE"
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(429, text="PRIVATE_BODY"))
        ) as client:
            with pytest.raises(ProviderError):
                await OpenAICompatibleProvider(config, client, telemetry=recorder).generate(secret_request)

    asyncio.run(scenario())
    assert recorder.failed_events == 0
    assert len(events) == 2
    success, failure = events
    assert success.session_id == "session" and success.invocation_id == "invocation"
    assert success.measurements["input_tokens"] == 12
    assert success.measurements["output_tokens"] == 7
    assert success.measurements["cached_input_tokens"] == 3
    assert success.measurements["reasoning_output_tokens"] == 2
    assert success.measurements["ttft_ms"] is None
    assert failure.outcome == "error" and failure.attributes["error_code"]
    assert failure.measurements["input_tokens"] is None
    serialized = json.dumps([event.to_dict() for event in events])
    assert all(
        value not in serialized
        for value in ("PRIVATE_PROMPT", "PRIVATE_RESPONSE", "PRIVATE_BODY", "test-only-credential")
    )


def test_telemetry_keeps_cancelled_model_calls_visible(config, model_request):
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )

    async def scenario():
        entered = asyncio.Event()

        async def handle(request):
            entered.set()
            await asyncio.sleep(60)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            pending = asyncio.create_task(
                OpenAICompatibleProvider(config, client, telemetry=recorder).generate(model_request)
            )
            await entered.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending

    asyncio.run(scenario())
    assert recorder.failed_events == 0
    assert len(events) == 1 and events[0].outcome == "cancelled"
    assert events[0].measurements["duration_ms"] >= 0


def test_turn_usage_accumulates_actual_provider_attempts_with_partial_usage(config, model_request):
    events = []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )
    first = _completion()
    first["usage"] = {
        "prompt_tokens": 12,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 3},
        "completion_tokens_details": {"reasoning_tokens": 2},
    }
    third = _completion()
    third["usage"] = {"prompt_tokens": 4}
    responses = iter(
        [
            httpx.Response(200, json=first),
            httpx.Response(429, text="provider error body"),
            httpx.Response(200, json=third),
        ]
    )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: next(responses))) as client:
            provider = OpenAICompatibleProvider(config, client, telemetry=recorder)
            with recorder.collect_model_usage() as usage:
                await provider.generate(model_request)
                with pytest.raises(ProviderError):
                    await provider.generate(model_request)
                await provider.generate(model_request)
            return usage.finish()

    values, complete = asyncio.run(scenario())
    assert values["input_tokens"] is None and values["output_tokens"] is None
    assert values["known_input_tokens"] == 16 and values["known_output_tokens"] == 7
    assert values["llm_calls"] == len(events) == 3
    assert values["llm_calls_missing_input_tokens"] == 1
    assert values["llm_calls_missing_output_tokens"] == 2
    assert not complete and recorder.failed_events == 0


@pytest.mark.parametrize("value", ["PRIVATE_KEY", {"body": "PRIVATE_PROMPT"}, ["n"]])
def test_rejection_metadata_only_keeps_known_parameter_and_type(config, model_request, value):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    400,
                    json={
                        "error": {"type": value, "param": value, "message": "PRIVATE_PROMPT PRIVATE_KEY"},
                    },
                )
            )
        ) as client:
            await OpenAICompatibleProvider(config, client).generate(model_request)

    with pytest.raises(ProviderError) as caught:
        asyncio.run(run())
    assert "provider_parameter" not in caught.value.detail and "provider_type" not in caught.value.detail
    assert "PRIVATE_" not in repr(caught.value.info.to_dict())
