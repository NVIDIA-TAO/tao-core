# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Instruction roles remain explicit in private context and provider capabilities."""

from dataclasses import replace

import pytest

from khai.core.contracts.llm import (
    FinishReason,
    ImageContent,
    LLMRequest,
    Message,
    ModelCapabilities,
    Role,
)
from khai.core.contracts.tools import ToolCall
from khai.core.errors import CapabilityError, ValidationError


def test_developer_instructions_round_trip_and_require_explicit_model_support(model, user_message):
    instruction = Message(role=Role.DEVELOPER, content="Use only the approved tool set")
    request = LLMRequest(request_id="llm-1", model=model, messages=(instruction, user_message))
    restored = LLMRequest.from_dict(request.to_dict())
    assert restored == request and restored.messages[0].role is Role.DEVELOPER
    capabilities = ModelCapabilities(max_context_tokens=2048, max_output_tokens=128)
    with pytest.raises(CapabilityError) as rejected:
        restored.require_supported_by(capabilities)
    assert rejected.value.code == "unsupported_message_role"
    assert rejected.value.detail["roles"] == ("developer",)
    supported = replace(capabilities, supported_roles=capabilities.supported_roles | {Role.DEVELOPER})
    restored.require_supported_by(ModelCapabilities.from_dict(supported.to_dict()))
    assert restored.messages == (instruction, user_message)


def test_system_and_developer_roles_keep_their_order_and_identity(model):
    messages = (
        Message(role=Role.SYSTEM, content="System constraints"),
        Message(role=Role.DEVELOPER, content="Application instructions"),
        Message(role=Role.USER, content="User task"),
    )
    request = LLMRequest(request_id="llm-1", model=model, messages=messages)
    capabilities = ModelCapabilities(
        max_context_tokens=2048, max_output_tokens=128, supported_roles=frozenset(Role)
    )
    request.require_supported_by(capabilities)
    assert LLMRequest.from_dict(request.to_dict()).messages == messages
    with pytest.raises(CapabilityError):
        request.require_supported_by(replace(capabilities, supported_roles={Role.USER}))


@pytest.mark.parametrize(
    "extra",
    [
        {"tool_calls": (ToolCall(call_id="call", name="tool"),)},
        {"tool_call_id": "call"},
        {"finish_reason": FinishReason.END_TURN},
    ],
)
def test_developer_messages_cannot_impersonate_assistant_or_tool_outcomes(extra):
    with pytest.raises(ValidationError):
        Message(role=Role.DEVELOPER, content="Instructions", **extra)


def test_developer_messages_are_text_instructions_not_public_dialogue(artifact, public_message):
    with pytest.raises(ValidationError):
        Message(
            role=Role.DEVELOPER,
            content="Instructions",
            images=(ImageContent(artifact=artifact, media_type="image/png"),),
        )
    with pytest.raises(ValidationError):
        replace(public_message, role=Role.DEVELOPER)


def test_legacy_function_role_is_not_silently_treated_as_a_tool_result():
    payload = Message(role=Role.USER, content="Legacy output").to_dict()
    payload["role"] = "function"
    with pytest.raises(ValidationError):
        Message.from_dict(payload)


def test_role_capabilities_are_strict_and_keep_the_existing_default_profile():
    capabilities = ModelCapabilities(max_context_tokens=2048, max_output_tokens=128)
    assert capabilities.supported_roles == {Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.TOOL}
    data = capabilities.to_dict()
    data.pop("supported_roles")
    assert ModelCapabilities.from_dict(data).supported_roles == capabilities.supported_roles
    with pytest.raises(ValidationError):
        replace(capabilities, supported_roles=frozenset())
    data["supported_roles"] = ["function"]
    with pytest.raises(ValidationError):
        ModelCapabilities.from_dict(data)


def test_supported_developer_role_does_not_bypass_reasoning_effort_checks(model):
    request = LLMRequest(
        request_id="llm-1",
        model=replace(model, reasoning_effort="vendor-effort"),
        messages=(Message(role=Role.DEVELOPER, content="Instructions"),),
    )
    capabilities = ModelCapabilities(
        max_context_tokens=2048, max_output_tokens=128, supported_roles={Role.DEVELOPER}
    )
    with pytest.raises(CapabilityError) as rejected:
        request.require_supported_by(capabilities)
    assert rejected.value.code == "unsupported_model_setting"
