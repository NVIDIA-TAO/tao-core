# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression cases identified before consumers adopt the agent contracts."""

import json

import pytest

from khai.core.contracts.events import HarnessEvent, HarnessEventKind
from khai.core.contracts.llm import FinishReason, LLMTurn, Message, Role
from khai.core.contracts.tools import ToolCall, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import ErrorCategory, ErrorInfo, ProviderError, SchemaVersionError, ValidationError


@pytest.mark.parametrize("reason", [reason for reason in FinishReason if reason is not FinishReason.TOOL_USE])
def test_empty_non_tool_outcomes_can_be_preserved(reason):
    turn = LLMTurn(text="", finish_reason=reason)
    message = turn.as_message()
    assert message.content == ""
    assert message.finish_reason is reason
    assert Message.from_dict(message.to_dict()) == message


def test_error_defaults_follow_other_wire_records():
    restored = ErrorInfo.from_dict(
        {"schema_version": 1, "code": "unavailable", "message": "Unavailable", "category": "provider"}
    )
    assert restored.details == {}
    assert restored.retryable is False


@pytest.mark.parametrize("version", [2, True, None, "1"])
def test_error_versions_preserve_typed_failure(version):
    data = ErrorInfo(code="failure", message="Failure", category=ErrorCategory.PROVIDER).to_dict()
    data["schema_version"] = version
    with pytest.raises(SchemaVersionError):
        ErrorInfo.from_dict(data)


def test_nested_error_version_is_not_downgraded(session_key):
    event = HarnessEvent(
        task_id="task-1",
        event_id="event",
        request_id="request",
        session=session_key,
        agent="intake",
        sequence=1,
        time="2026-10-15T00:00:00Z",
        kind=HarnessEventKind.ERROR,
        error=ErrorInfo(code="failure", message="Failure", category=ErrorCategory.PROVIDER),
    )
    data = event.to_dict()
    data["error"]["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        HarnessEvent.from_dict(data)


def test_unknown_error_category_is_typed():
    data = ErrorInfo(code="failure", message="Failure", category=ErrorCategory.PROVIDER).to_dict()
    data["category"] = "invented"
    with pytest.raises(ValidationError):
        ErrorInfo.from_dict(data)


def test_provider_errors_can_explicitly_signal_retryability():
    error = ProviderError("rate_limit", "Retry later", retryable=True)
    assert error.info.retryable is True
    assert ProviderError("invalid_credentials", "Credentials rejected").info.retryable is False


@pytest.mark.parametrize("failed", [False, True])
def test_tool_result_has_one_lossless_conversation_encoding(failed):
    failure = ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="Expected an object")
    result = ToolResult.failed("call", failure) if failed else ToolResult.succeeded("call", {"items": []})
    message = Message.from_tool_result(result)
    assert message.role is Role.TOOL
    assert message.tool_call_id == "call"
    assert message.tool_result == result
    assert message.is_error is failed
    assert Message.from_dict(json.loads(json.dumps(message.to_dict()))) == message


@pytest.mark.parametrize("arguments", ['{"broken":', "[]", "null", '{"value": NaN}'])
def test_malformed_arguments_retain_call_identity_for_correction(arguments):
    call = ToolCall.from_raw_arguments("call", "inspect", arguments)
    assert call.call_id == "call"
    assert call.arguments is None
    assert call.raw_arguments == arguments
    assert call.parse_error
    assert ToolCall.from_dict(call.to_dict()) == call
