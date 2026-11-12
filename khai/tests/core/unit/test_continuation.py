# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay, recovery and provider-boundary contracts without running an agent."""

import json
from dataclasses import dataclass, replace

import pytest

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.invocations import AgentCheckpoint, AgentPhase, InvocationState
from khai.core.contracts.llm import (
    FinishReason,
    ImageContent,
    LLMRequest,
    LLMTurn,
    Message,
    ModelCapabilities,
    ProviderContinuation,
    Role,
)
from khai.core.contracts.sessions import SessionState, SessionSummary
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolResult
from khai.core.errors import (
    CapabilityError,
    ErrorCategory,
    ErrorInfo,
    ProviderError,
    ValidationError,
)


def test_provider_replay_payload_preserves_order_and_is_detached(model):
    payload = {"blocks": [{"kind": "opaque", "signature": "test-signature"}, {"kind": "text", "text": "ok"}]}
    continuation = ProviderContinuation(model=model.model, payload=payload)
    payload["blocks"].reverse()
    turn = LLMTurn(text="ok", finish_reason=FinishReason.END_TURN, continuation=continuation)
    message = turn.as_message()
    restored = Message.from_dict(json.loads(json.dumps(message.to_dict())))
    assert restored.continuation.payload["blocks"][0]["signature"] == "test-signature"
    with pytest.raises(TypeError):
        restored.continuation.payload["blocks"][0]["signature"] = "modified"
    assert "test-signature" not in repr(restored)


@pytest.mark.parametrize("change", [{"provider": "other"}, {"name": "other"}, {"endpoint_ref": "other"}])
def test_replay_cannot_cross_model_or_endpoint_bindings(model, change):
    continuation = ProviderContinuation(model=model.model, payload={"blocks": ["opaque"]})
    message = LLMTurn(text="", finish_reason=FinishReason.END_TURN, continuation=continuation).as_message()
    configured = replace(model, model=replace(model.model, **change))
    with pytest.raises(CapabilityError, match="another model"):
        LLMRequest(request_id="request", model=configured, messages=(message,))


def test_replay_validates_effective_identity_and_assistant_role(model):
    continuation = ProviderContinuation(model=model.model, payload={"opaque": "test"})
    turn = LLMTurn(
        text="ok",
        finish_reason=FinishReason.END_TURN,
        continuation=continuation,
        effective_model=replace(model.model, name="resolved-snapshot"),
    )
    assert turn.continuation is continuation
    with pytest.raises(ValidationError):
        Message(role=Role.USER, content="text", continuation=continuation)
    with pytest.raises(ValidationError):
        ProviderContinuation(model=model.model, payload={})


def test_unknown_provider_finish_reason_is_preserved(model):
    turn = LLMTurn(text="", finish_reason=FinishReason.OTHER, provider_finish_reason="vendor_pause")
    restored = LLMTurn.from_dict(turn.to_dict())
    message = restored.as_message()
    assert message.provider_finish_reason == "vendor_pause"
    LLMRequest(request_id="request", model=model, messages=(message,))
    with pytest.raises(ValidationError):
        replace(turn, provider_finish_reason=" ")


def test_message_rejects_contradictory_tool_outcomes():
    result = ToolResult.succeeded("call", {"ok": True})
    message = Message.from_tool_result(result)
    for changes in ({"content": "second output"}, {"tool_call_id": "other"}, {"role": Role.ASSISTANT}):
        with pytest.raises(ValidationError):
            replace(message, **changes)
    with pytest.raises(ValidationError):
        Message(role=Role.ASSISTANT, content="ok", provider_finish_reason="vendor_pause")
    with pytest.raises(ValidationError):
        Message(role=Role.ASSISTANT, content="ok", finish_reason=FinishReason.TOOL_USE)


def test_valid_arguments_and_duplicate_keys_have_unambiguous_outcomes():
    call = ToolCall.from_raw_arguments("call", "inspect", '{"items": [1, 2]}')
    assert call.arguments == {"items": (1, 2)}
    assert call.raw_arguments is None
    duplicate = ToolCall.from_raw_arguments("call", "inspect", '{"value": 1, "value": 2}')
    assert duplicate.arguments is None
    assert duplicate.parse_error == "invalid_arguments_json"
    assert "value" not in repr(duplicate)


@pytest.mark.parametrize(
    "changes",
    [
        {"arguments": None},
        {"raw_arguments": "{}"},
        {"parse_error": "bad"},
        {"arguments": None, "raw_arguments": "{}"},
        {"arguments": None, "raw_arguments": "{}", "parse_error": " "},
    ],
)
def test_malformed_call_fields_cannot_disagree(changes):
    with pytest.raises(ValidationError):
        ToolCall(call_id="call", name="inspect", **changes)


def test_malformed_call_can_receive_a_correlated_correction(model):
    from khai.core.contracts.tools import ToolFailure, ToolFailureKind

    call = ToolCall.from_raw_arguments("call", "bad tool name", "{")
    failure = ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="Provide a JSON object")
    messages = (
        LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,)).as_message(),
        Message.from_tool_result(ToolResult.failed("call", failure)),
    )
    request = LLMRequest(request_id="request", model=model, messages=messages)
    assert request.messages[-1].is_error
    with pytest.raises(ValidationError):
        ToolCall.from_raw_arguments("call", "tool", {})


@pytest.mark.parametrize("name", ["bad name", "a.b", "a" * 65, "☃"])
def test_registered_tool_names_obey_portability_policy(tool, name):
    with pytest.raises(ValidationError, match="portability"):
        replace(tool, name=name)


def test_tool_name_policy_does_not_reject_model_emitted_names(tool):
    assert replace(tool, name="a" * 64).name == "a" * 64
    assert ToolCall(call_id="call", name="unknown.tool").name == "unknown.tool"


def test_media_syntax_and_provider_support_are_separate(model, artifact):
    image = ImageContent(artifact=artifact, media_type="image/tiff")
    request = LLMRequest(
        request_id="request", model=model, messages=(Message(role=Role.USER, images=(image,)),)
    )
    capabilities = ModelCapabilities(
        max_context_tokens=1024, max_output_tokens=128, supports_images=True, image_media_types={"image/tiff"}
    )
    request.require_supported_by(capabilities)
    with pytest.raises(CapabilityError):
        request.require_supported_by(replace(capabilities, image_media_types={"image/png"}))
    with pytest.raises(ValidationError):
        replace(capabilities, supports_images=False)
    with pytest.raises(ValidationError):
        replace(capabilities, image_media_types={"text/plain"})


def test_checkpoint_restores_exact_agent_and_unresolved_calls(invocation_state):
    call = ToolCall(call_id="pending", name="inspect")
    message = LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,)).as_message()
    checkpoint = AgentCheckpoint(
        active_agent=AgentRef(name="cv", version="2"),
        phase=AgentPhase.AWAITING_TOOLS,
        pending_calls=(call,),
        state={"request_id": "request"},
    )
    session = replace(invocation_state, messages=(message,), checkpoint=checkpoint)
    restored = InvocationState.from_dict(json.loads(json.dumps(session.to_dict())))
    assert restored.checkpoint.active_agent == AgentRef(name="cv", version="2")
    assert restored.checkpoint.pending_calls == (call,)
    assert restored.checkpoint.state["request_id"] == "request"
    with pytest.raises(ValidationError):
        replace(session, messages=())


def test_checkpoint_rejects_duplicate_or_wrong_phase_calls():
    agent = AgentRef(name="cv", version="2")
    call = ToolCall(call_id="call", name="inspect")
    for changes in (
        {"phase": AgentPhase.AWAITING_TOOLS},
        {"phase": AgentPhase.READY, "pending_calls": (call,)},
        {"phase": AgentPhase.AWAITING_TOOLS, "pending_calls": (call, call)},
    ):
        with pytest.raises(ValidationError):
            AgentCheckpoint(active_agent=agent, **changes)
    with pytest.raises(ValidationError):
        AgentRef(name="cv", version=" ")


def test_timestamps_preserve_chronology_and_require_gateway_binding(session_state):
    state = replace(session_state, created_at="2026-10-15T00:00:00Z", updated_at="2026-10-15T01:00:00Z")
    assert SessionState.from_dict(state.to_dict()) == state
    assert SessionSummary(
        key=state.key, version=1, created_at=state.created_at, updated_at=state.updated_at
    ).updated_at
    incomplete = {"schema_version": 1, "key": state.key.to_dict()}
    with pytest.raises(ValidationError):
        SessionState.from_dict(incomplete)
    for changes in (
        {"updated_at": None},
        {"created_at": None},
        {"updated_at": "2026-10-14T00:00:00Z"},
        {"updated_at": "2026-10-15T01:00:00"},
    ):
        with pytest.raises(ValidationError):
            replace(state, **changes)


def test_complex_unions_fail_explicitly_instead_of_returning_raw_json():
    @dataclass(frozen=True, kw_only=True)
    class Ambiguous(WireRecord):
        value: ToolCall | ToolDefinition

    with pytest.raises(ValidationError, match="discriminator"):
        Ambiguous(value=ToolCall(call_id="call", name="tool"))
    data = {"schema_version": 1, "value": ToolCall(call_id="call", name="tool").to_dict()}
    with pytest.raises(ValidationError, match="discriminator"):
        Ambiguous.from_dict(data)


def test_errors_reject_bad_inputs_without_recursive_failure():
    for changes in (
        {"code": ""},
        {"message": ""},
        {"category": "provider"},
        {"retryable": 1},
        {"details": []},
        {"details": {"bad": float("inf")}},
    ):
        values = {"code": "bad", "message": "Bad", "category": ErrorCategory.PROVIDER} | changes
        with pytest.raises(ValidationError):
            ErrorInfo(**values)
    with pytest.raises(ValidationError):
        ProviderError("bad", "Bad", retryable="true")


def test_immutable_mapping_records_do_not_promise_hashability():
    call = ToolCall(call_id="call", name="tool", arguments={"x": 1})
    with pytest.raises(TypeError):
        hash(call)


def test_initial_wire_values_without_new_optional_fields_remain_readable():
    message = Message.from_dict({"schema_version": 1, "role": "assistant", "content": "ok"})
    turn = LLMTurn.from_dict({"schema_version": 1, "text": "ok", "finish_reason": "end_turn"})
    call = ToolCall.from_dict({"schema_version": 1, "call_id": "call", "name": "inspect"})
    assert message.continuation is None and message.tool_result is None
    assert turn.provider_finish_reason is None
    assert turn.as_message().content == "ok"
    assert call.arguments == {} and call.parse_error is None
