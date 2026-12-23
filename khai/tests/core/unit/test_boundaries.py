# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Failure cases at tool, request, event, session and schema boundaries."""

from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.events import HarnessEvent, HarnessEventKind
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.sessions import SessionPage, SessionQuery, SessionState, SessionSummary
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import ErrorCategory, ErrorInfo, ValidationError
from khai.core.validation import validate_json, validate_schema


def test_tool_result_requires_exactly_one_outcome():
    failure = ToolFailure(kind=ToolFailureKind.NOT_ALLOWED, message="Denied")
    with pytest.raises(ValidationError):
        ToolResult(call_id="call")
    with pytest.raises(ValidationError):
        ToolResult(call_id="call", output={}, failure=failure)
    assert ToolResult.succeeded("call", {}).ok
    assert not ToolResult.failed("call", failure).ok
    with pytest.raises(ValidationError):
        ToolResult.succeeded(" ", {})


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "invented"},
        {"type": "string"},
        {},
        {"type": "object", "$ref": "https://example.invalid/schema"},
        {"type": "object", "$defs": {"secret": {"$dynamicRef": "file:///private/schema"}}},
    ],
)
def test_invalid_or_remote_tool_schemas_are_rejected(schema):
    with pytest.raises(ValidationError):
        ToolDefinition(name="tool", version="1", description="Read", input_schema=schema)


def test_local_schema_references_and_full_json_schema_validation():
    schema = {
        "type": "object",
        "$defs": {"name": {"type": "string", "minLength": 2}},
        "properties": {"name": {"$ref": "#/$defs/name"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    validate_json({"name": "ok"}, schema)
    with pytest.raises(ValidationError) as captured:
        validate_json({"name": "x"}, schema)
    assert captured.value.detail["path"] == ("name",)
    for value in ({}, {"name": 42}, {"name": "ok", "extra": True}):
        with pytest.raises(ValidationError):
            validate_json(value, schema)


def test_schema_errors_and_rejected_data_are_not_copied_into_diagnostics():
    secret = "test-sensitive-value"
    with pytest.raises(ValidationError) as captured:
        validate_json(secret, {"type": "integer"})
    assert secret not in str(captured.value)
    assert secret not in repr(captured.value.detail)
    with pytest.raises(ValidationError):
        validate_json(float("nan"), {})
    with pytest.raises(ValidationError):
        validate_schema({"type": 42})


def test_each_schema_is_checked_once_and_equal_schemas_share_the_entry(monkeypatch):
    """``check_schema`` runs once per canonical schema: a repeat, or the same schema with its
    keys in another order, hits the memoized check."""
    calls = []
    real = Draft202012Validator.check_schema.__func__
    monkeypatch.setattr(
        Draft202012Validator,
        "check_schema",
        classmethod(
            lambda cls, document: calls.append(document) or real(cls, document)
        ),
    )
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    validate_schema(schema)
    validate_schema(dict(schema))
    validate_schema({"properties": {"n": {"type": "integer"}}, "type": "object"})
    assert len(calls) == 1


def test_an_invalid_schema_raises_identically_on_every_call():
    """Errors are not cached: each call runs the checks and raises ``invalid_schema`` again."""
    for _ in range(2):
        with pytest.raises(ValidationError) as captured:
            validate_schema({"type": 42, "properties": {"p": {"type": "string"}}})
        assert captured.value.code == "invalid_schema"


def test_an_unsupported_dialect_raises_identically_on_every_call():
    for _ in range(2):
        with pytest.raises(ValidationError) as captured:
            validate_schema({"$schema": "http://json-schema.org/draft-07/schema#", "type": "array"})
        assert captured.value.code == "unsupported_schema_dialect"


def test_request_allows_attachment_only_and_rejects_empty_input(session_key, artifact):
    request = UserRequest(
        task_id="task-1", request_id="request", session=session_key, text="", attachments=(artifact,)
    )
    assert request.attachments == (artifact,)
    with pytest.raises(ValidationError):
        replace(request, text=" ", attachments=())
    with pytest.raises(ValidationError):
        replace(request, request_id=" ")


def test_artifact_requires_valid_identity_size_and_checksum(artifact):
    for changes in (
        {"size_bytes": -1},
        {"size_bytes": True},
        {"sha256": "not-a-checksum"},
        {"storage_binding": ""},
        {"object_version": " "},
    ):
        with pytest.raises(ValidationError):
            replace(artifact, **changes)
    assert ArtifactRef.from_dict(artifact.to_dict()) == artifact


@pytest.mark.parametrize(
    "timestamp", ["2026-10-15", "2026-10-15T00:00:00", "2026-10-15T01:00:00+01:00", "invalid"]
)
def test_events_require_explicit_utc_time(session_key, timestamp):
    with pytest.raises(ValidationError):
        HarnessEvent(
            task_id="task-1",
            event_id="event",
            request_id="request",
            session=session_key,
            agent="intake",
            sequence=1,
            time=timestamp,
            kind=HarnessEventKind.OUTPUT,
        )


def test_error_event_requires_typed_error_and_request_correlation(session_key):
    event = HarnessEvent(
        task_id="task-1",
        event_id="event",
        request_id="request",
        session=session_key,
        agent="intake",
        sequence=1,
        time="2026-10-15T00:00:00Z",
        kind=HarnessEventKind.OUTPUT,
    )
    error = ErrorInfo(code="denied", message="Denied", category=ErrorCategory.CAPABILITY)
    for changes in ({"kind": HarnessEventKind.ERROR}, {"error": error}, {"sequence": 0}, {"request_id": ""}):
        with pytest.raises(ValidationError):
            replace(event, **changes)


def test_session_preserves_sequence_and_rejects_duplicate_references(session_state, public_message):
    state = replace(
        session_state,
        version=3,
        next_event_sequence=12,
        transcript=(public_message,),
        plan_ids=("plan-1",),
        project_ids=("project-1",),
    )
    restored = SessionState.from_dict(state.to_dict())
    assert restored.next_event_sequence == 12
    assert restored.key == session_state.key
    for changes in (
        {"version": -1},
        {"next_event_sequence": 0},
        {"plan_ids": ("plan", "plan")},
        {"project_ids": (" ",)},
    ):
        with pytest.raises(ValidationError):
            replace(state, **changes)


def test_session_pagination_is_scoped_and_bounded(session_key):
    query = SessionQuery(scope=session_key.scope)
    assert query.limit > 0
    summary = SessionSummary(key=session_key, version=1)
    assert SessionPage(items=(summary,)).next_cursor is None
    for changes in ({"limit": 0}, {"limit": True}, {"cursor": ""}):
        with pytest.raises(ValidationError):
            replace(query, **changes)
    with pytest.raises(ValidationError):
        SessionPage(items=(summary, summary))
    with pytest.raises(ValidationError):
        SessionSummary(key=session_key, version=0)


def test_error_details_are_detached_and_round_trip():
    details = {"checks": [{"name": "capabilities"}]}
    info = ErrorInfo(code="invalid", message="Invalid", category=ErrorCategory.VALIDATION, details=details)
    details["checks"][0]["name"] = "changed"
    assert info.details["checks"][0]["name"] == "capabilities"
    encoded = info.to_dict()
    encoded["details"]["checks"][0]["name"] = "changed"
    assert info.details["checks"][0]["name"] == "capabilities"
    assert ErrorInfo.from_dict(info.to_dict()) == info


def test_literal_reference_keys_are_not_treated_as_schema_references():
    schema = {"type": "object", "const": {"$ref": "https://literal-data.invalid/value"}}
    validate_json({"$ref": "https://literal-data.invalid/value"}, schema)


def test_unresolvable_schema_reference_is_a_typed_error():
    with pytest.raises(ValidationError):
        validate_json({}, {"$ref": "#/$defs/missing"})


def test_error_constructor_does_not_coerce_empty_non_mapping_details():
    with pytest.raises(ValueError):
        ValidationError("invalid", "Invalid", [])


def test_declared_schema_dialect_cannot_be_silently_reinterpreted():
    with pytest.raises(ValidationError):
        validate_schema({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object"})


def test_unproductive_recursive_schema_is_a_typed_error():
    with pytest.raises(ValidationError):
        validate_json({}, {"$ref": "#"})


def test_productive_recursive_schema_validates_finite_data():
    schema = {"type": "object", "properties": {"child": {"$ref": "#"}}, "additionalProperties": False}
    validate_json({"child": {"child": {}}}, schema)
