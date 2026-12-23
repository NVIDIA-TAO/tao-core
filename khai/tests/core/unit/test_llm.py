# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capabilities, model responses and conversation tool-call integrity."""

from dataclasses import replace

import pytest

from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    ImageContent,
    LLMRequest,
    LLMTurn,
    Message,
    ModelCapabilities,
    Role,
    TokenUsage,
)
from khai.core.contracts.tools import ToolCall
from khai.core.errors import CapabilityError, ValidationError


def capabilities(**changes):
    base = {"max_context_tokens": 2048, "max_output_tokens": 128}
    return ModelCapabilities(**(base | changes))


def test_reasoning_effort_is_provider_defined(model):
    configured = replace(model, reasoning_effort="vendor_deliberate")
    configured.require_supported_by(capabilities(reasoning_efforts={"vendor_deliberate"}))
    with pytest.raises(CapabilityError):
        configured.require_supported_by(capabilities(reasoning_efforts={"high"}))
    assert model.reasoning_effort is None
    model.require_supported_by(capabilities())


def test_output_limit_exceeds_capability(model):
    with pytest.raises(CapabilityError):
        replace(model, max_output_tokens=129).require_supported_by(capabilities())


@pytest.mark.parametrize("setting", ["supports_tools", "supports_images", "supports_structured_output"])
def test_request_features_require_provider_capabilities(harness_values, artifact, setting):
    model = harness_values.model
    tool = harness_values.tool
    message = Message(
        role=Role.USER, content="Review", images=(ImageContent(artifact=artifact, media_type="image/png"),)
    )
    request = LLMRequest(
        request_id="request",
        model=model,
        messages=(message,),
        tools=(tool,),
        response_schema={"type": "object"},
    )
    features = dict.fromkeys(("supports_tools", "supports_images", "supports_structured_output"), True)
    request.require_supported_by(capabilities(**features))
    features[setting] = False
    with pytest.raises(CapabilityError):
        request.require_supported_by(capabilities(**features))


def test_complete_tool_exchange_is_accepted(model, tool):
    call = ToolCall(call_id="call", name=tool.name, arguments={"name": "proxy"})
    assistant = Message(role=Role.ASSISTANT, tool_calls=(call,))
    result = Message(role=Role.TOOL, content='{"ok": true}', tool_call_id="call")
    LLMRequest(request_id="request", model=model, messages=(assistant, result), tools=(tool,))


def test_unresolved_or_orphan_tool_results_are_rejected(model):
    call = ToolCall(call_id="call", name="inspect")
    assistant = Message(role=Role.ASSISTANT, tool_calls=(call,))
    result = Message(role=Role.TOOL, content="result", tool_call_id="other")
    for messages in (
        (assistant,),
        (result,),
        (assistant, result),
        (assistant, Message(role=Role.USER, content="continue")),
    ):
        with pytest.raises(ValidationError):
            LLMRequest(request_id="request", model=model, messages=messages)


def test_duplicate_results_and_call_ids_are_rejected(model):
    call = ToolCall(call_id="call", name="inspect")
    assistant = Message(role=Role.ASSISTANT, tool_calls=(call,))
    result = Message(role=Role.TOOL, content="result", tool_call_id="call")
    for messages in ((assistant, result, result), (assistant, result, assistant, result)):
        with pytest.raises(ValidationError):
            LLMRequest(request_id="request", model=model, messages=messages)
    with pytest.raises(ValidationError):
        Message(role=Role.ASSISTANT, tool_calls=(call, call))


@pytest.mark.parametrize(
    "message",
    [
        {"role": Role.USER, "tool_calls": (ToolCall(call_id="call", name="tool"),)},
        {"role": Role.TOOL, "content": "output"},
        {"role": Role.USER, "content": "text", "tool_call_id": "call"},
        {"role": Role.USER, "content": " "},
    ],
)
def test_invalid_message_shapes(message):
    with pytest.raises(ValidationError):
        Message(**message)


def test_image_only_input_is_valid(artifact):
    image = ImageContent(artifact=artifact, media_type="image/jpeg")
    assert Message(role=Role.USER, images=(image,)).images == (image,)
    with pytest.raises(ValidationError):
        Message(role=Role.SYSTEM, content="instructions", images=(image,))
    with pytest.raises(ValidationError):
        ImageContent(artifact=artifact, media_type="application/octet-stream")


def test_unknown_usage_stays_none():
    assert (TokenUsage().input_tokens, TokenUsage().output_tokens) == (None, None)
    partial = TokenUsage(input_tokens=10)
    assert (partial.input_tokens, partial.output_tokens) == (10, None)
    zero = TokenUsage(input_tokens=0, output_tokens=0)
    assert (zero.input_tokens, zero.output_tokens) == (0, 0)
    usage = TokenUsage(input_tokens=10, output_tokens=5, cached_input_tokens=4, reasoning_output_tokens=3)
    assert (usage.input_tokens, usage.output_tokens) == (10, 5)


@pytest.mark.parametrize(
    "counts",
    [
        {"input_tokens": -1},
        {"output_tokens": True},
        {"input_tokens": 3, "cached_input_tokens": 4},
        {"output_tokens": 2, "reasoning_output_tokens": 3},
    ],
)
def test_invalid_token_counts(counts):
    with pytest.raises(ValidationError):
        TokenUsage(**counts)


def test_finish_reason_matches_response_shape():
    call = ToolCall(call_id="call", name="tool")
    for values in (
        {"text": "", "finish_reason": FinishReason.TOOL_USE},
        {"text": "", "finish_reason": FinishReason.MAX_TOKENS, "tool_calls": (call,)},
    ):
        with pytest.raises(ValidationError):
            LLMTurn(**values)
    reply = LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,))
    assert reply.as_message().tool_calls == (call,)
    assert (
        LLMTurn(text="partial", finish_reason=FinishReason.MAX_TOKENS).finish_reason
        is FinishReason.MAX_TOKENS
    )


def test_model_and_request_limits(model, user_message, tool):
    for limit in (0, -1, True):
        with pytest.raises(ValidationError):
            ModelCapabilities(max_context_tokens=limit, max_output_tokens=128)
        with pytest.raises(ValidationError):
            AgentModelConfig(model=model.model, max_output_tokens=limit)
    with pytest.raises(ValidationError):
        LLMRequest(request_id="request", model=model, messages=())
    with pytest.raises(ValidationError):
        LLMRequest(request_id="request", model=model, messages=(user_message,), tools=(tool, tool))


def test_endpoint_is_an_explicit_provider_binding_reference(model):
    configured = replace(model.model, endpoint_ref="primary-model-endpoint")
    assert type(configured).from_dict(configured.to_dict()).endpoint_ref == "primary-model-endpoint"
    with pytest.raises(ValidationError):
        replace(configured, endpoint_ref=" ")
