# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialization must preserve identity and reject ambiguous data."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from khai.core.contracts.events import HarnessEvent, HarnessEventKind
from khai.core.contracts.llm import (
    FinishReason,
    ImageContent,
    LLMRequest,
    LLMTurn,
    Message,
    ModelCapabilities,
    TokenUsage,
)
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.script_provenance import ScriptRecord
from khai.core.contracts.sessions import SessionPage, SessionQuery, SessionSummary
from khai.core.contracts.tools import ToolCall, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import ErrorCategory, ErrorInfo, SchemaVersionError, ValidationError


def test_every_shared_carrier_round_trips(session_state, harness_values, artifact):
    session_key = session_state.key
    model = harness_values.model
    user_message = harness_values.message
    tool = harness_values.tool
    call = ToolCall(call_id="call-1", name=tool.name, arguments={"name": "proxy"})
    failure = ToolFailure(kind=ToolFailureKind.TIMEOUT, message="Tool timed out")
    error = ErrorInfo(code="model_unavailable", message="Model unavailable", category=ErrorCategory.PROVIDER)
    records = [
        session_key.scope,
        session_key,
        artifact,
        model.model,
        model,
        tool,
        call,
        failure,
        ToolResult.succeeded("call-1", {"names": ["a", "b"]}),
        ScriptRecord(
            record_id="1" * 20 + "-" + "a" * 32, state="succeeded",
            request={"inputs_at_grant": [{"index": 0, "status": "limit"}]}, result={"exit_code": 0},
        ),
        ToolResult.failed("call-1", failure),
        ModelCapabilities(
            max_context_tokens=2048, max_output_tokens=128, reasoning_efforts={"vendor_effort"}
        ),
        user_message,
        ImageContent(artifact=artifact, media_type="image/png"),
        LLMRequest(request_id="request-1", model=model, messages=(user_message,), tools=(tool,)),
        TokenUsage(input_tokens=10, output_tokens=20, cached_input_tokens=5, reasoning_output_tokens=4),
        LLMTurn(text="Complete", finish_reason=FinishReason.END_TURN),
        UserRequest(
            task_id="task-1",
            request_id="request-1",
            session=session_key,
            text="Inspect",
            attachments=(artifact,),
        ),
        session_state,
        SessionSummary(key=session_key, version=1),
        SessionQuery(scope=session_key.scope),
        SessionPage(items=(SessionSummary(key=session_key, version=1),)),
        HarnessEvent(
            task_id="task-1",
            event_id="event-1",
            request_id="request-1",
            session=session_key,
            agent="intake",
            sequence=1,
            time="2026-10-15T00:00:00Z",
            kind=HarnessEventKind.OUTPUT,
        ),
        HarnessEvent(
            task_id="task-1",
            event_id="event-2",
            request_id="request-1",
            session=session_key,
            agent="intake",
            sequence=2,
            time="2026-10-15T00:00:00+00:00",
            kind=HarnessEventKind.ERROR,
            error=error,
        ),
        error,
    ]
    for record in records:
        encoded = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        assert type(record).from_dict(encoded) == record


@pytest.mark.parametrize("version", [None, True, "1", 0, 2])
def test_rejects_missing_or_unsupported_schema_versions(scope, version):
    data = scope.to_dict()
    data["schema_version"] = version
    with pytest.raises(SchemaVersionError):
        AccessScope.from_dict(data)


def test_rejects_unknown_fields_and_missing_required_fields(scope):
    data = scope.to_dict()
    data["credential"] = "must-not-be-ignored"
    with pytest.raises(ValidationError, match="Unknown"):
        AccessScope.from_dict(data)
    del data["credential"]
    del data["user_id"]
    with pytest.raises(ValidationError, match="Missing"):
        AccessScope.from_dict(data)


@pytest.mark.parametrize("value", [True, "1", 1.0, None])
def test_integer_fields_do_not_coerce_types(session_state, value):
    with pytest.raises(ValidationError):
        replace(session_state, version=value)


def test_nested_metadata_is_copied_and_frozen():
    source = {"nested": [{"value": 1}]}
    call = ToolCall(call_id="call", name="tool", arguments=source)
    source["nested"][0]["value"] = 2
    assert call.arguments["nested"][0]["value"] == 1
    with pytest.raises(TypeError):
        call.arguments["nested"][0]["value"] = 3
    encoded = call.to_dict()
    encoded["arguments"]["nested"][0]["value"] = 4
    assert call.arguments["nested"][0]["value"] == 1


@pytest.mark.parametrize("value", [float("nan"), float("inf"), object(), {1: "bad-key"}])
def test_opaque_metadata_rejects_non_json_values(value):
    with pytest.raises(ValidationError):
        ToolCall(call_id="call", name="tool", arguments={"value": value})


def test_records_are_frozen(scope):
    with pytest.raises(FrozenInstanceError):
        scope.user_id = "other"


def test_nested_versions_are_checked(session_key):
    data = session_key.to_dict()
    data["scope"]["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        SessionKey.from_dict(data)


def test_scope_is_required_and_not_inferred():
    with pytest.raises(ValidationError):
        AccessScope(user_id=" ", workspace_id="workspace")
    with pytest.raises(ValidationError):
        SessionKey.from_dict({"schema_version": 1, "session_id": "session"})


def test_unknown_enum_is_a_validation_error(user_message):
    data = user_message.to_dict()
    data["role"] = "invented-role"
    with pytest.raises(ValidationError):
        Message.from_dict(data)


def test_ordered_conversation_rejects_unordered_collections(session_state, public_message):
    with pytest.raises(ValidationError):
        replace(session_state, transcript={public_message})


def test_wire_input_rejects_python_only_collections():
    data = ModelCapabilities(max_context_tokens=1000, max_output_tokens=128).to_dict()
    data["reasoning_efforts"] = {"high"}
    with pytest.raises(ValidationError):
        ModelCapabilities.from_dict(data)


def test_cyclic_metadata_is_a_validation_error():
    cycle = {}
    cycle["self"] = cycle
    with pytest.raises(ValidationError):
        ToolCall(call_id="call", name="tool", arguments=cycle)


def test_script_records_reject_invalid_id_state_and_premature_outcome():
    record = ScriptRecord(record_id="1" * 20 + "-" + "a" * 32, state="pending", request={})
    for change in ({"record_id": "invalid"}, {"state": "unrecognized"}, {"result": {"exit_code": 0}}):
        with pytest.raises(ValidationError):
            replace(record, **change)
