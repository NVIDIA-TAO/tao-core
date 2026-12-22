# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject invalid recovery/routing snapshots and incomplete provider arguments."""

import subprocess
import sys
from dataclasses import replace

import pytest

from khai.core.contracts.exchanges import (
    AgentExchange,
    AgentResult,
    AgentTask,
    ClarificationRequest,
    ClarificationResponse,
)
from khai.core.contracts.invocations import AgentPhase
from khai.core.contracts.llm import FinishReason, LLMTurn, Role
from khai.core.contracts.scope import ExchangeKey, InvocationKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.contracts.tools import ProviderToolInput, ToolCall, ToolDefinition, ToolInputStatus
from khai.core.errors import ProviderError, ValidationError
from khai.core.validation import schema_issues, validate_json

TIME = "2026-10-15T00:00:00Z"


@pytest.fixture
def assignment(invocation_state):
    other = replace(invocation_state.key, invocation_id="cv")
    return AgentExchange(
        task_id="task-1",
        key=ExchangeKey(session=other.session, exchange_id="task"),
        request_id=invocation_state.request_id,
        sender=invocation_state.key,
        recipient=other,
        time=TIME,
        task=AgentTask(name="plan"),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"task": None},
        {"result": AgentResult(output={})},
        {"time": "not-a-time"},
        {"request_id": ""},
    ],
)
def test_exchange_requires_exactly_one_body_and_valid_envelope(assignment, change):
    with pytest.raises(ValidationError):
        replace(assignment, **change)


def test_exchange_rejects_cross_session_routes_and_invalid_reply_keys(assignment):
    cross_session = replace(assignment.key.session, session_id="other")
    for changes in (
        {"recipient": assignment.sender},
        {"recipient": replace(assignment.recipient, session=cross_session)},
        {"reply_to": assignment.key},
        {"task": None, "result": AgentResult(output={})},
        {"task": None, "result": AgentResult(output={}), "reply_to": assignment.key},
        {
            "task": None,
            "result": AgentResult(output={}),
            "reply_to": replace(assignment.key, session=cross_session),
        },
    ):
        with pytest.raises(ValidationError):
            replace(assignment, **changes)


def test_reply_and_follow_up_check_route_request_kind_and_requested_fields(assignment, invocation_state):
    query = replace(
        assignment,
        key=replace(assignment.key, exchange_id="question"),
        task=None,
        sender=assignment.recipient,
        recipient=assignment.sender,
        reply_to=assignment.key,
        clarification_request=ClarificationRequest(question="Dataset?", requested_fields=("dataset",)),
    )
    query.require_reply_to(assignment)
    for changed in (
        replace(query, request_id="wrong"),
        replace(query, sender=assignment.sender, recipient=assignment.recipient),
    ):
        with pytest.raises(ValidationError):
            changed.require_reply_to(assignment)
    follow_up = replace(
        assignment,
        key=replace(assignment.key, exchange_id="new-task"),
        recipient=replace(assignment.recipient, invocation_id="new-cv"),
        caused_by=query.key,
        task=AgentTask(
            name="plan",
            input={"dataset": "proxy"},
            clarification_response=ClarificationResponse(values={"dataset": "proxy"}),
        ),
    )
    recipient = replace(
        invocation_state,
        key=follow_up.recipient,
        parent=follow_up.sender,
        previous=query.sender,
        task=follow_up.task,
    )
    follow_up.require_follow_up_to(query, recipient)
    for changed in (
        replace(follow_up, request_id="wrong"),
        replace(follow_up, recipient=query.sender),
        replace(
            follow_up,
            task=replace(
                follow_up.task, clarification_response=ClarificationResponse(values={"other": "proxy"})
            ),
        ),
    ):
        with pytest.raises(ValidationError):
            changed.require_follow_up_to(query, recipient)
    with pytest.raises(ValidationError):
        ClarificationRequest(question="Dataset?", requested_fields=("dataset", "dataset"))
    with pytest.raises(ValidationError):
        ClarificationResponse(values={})


def test_pending_invocations_always_require_a_matching_checkpoint(invocation_state):
    call = ToolCall(call_id="pending", name="inspect")
    message = LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,)).as_message()
    for changes in (
        {"checkpoint": None},
        {"version": -1},
        {"messages": (message,)},
        {"parent": invocation_state.key},
        {
            "parent": replace(
                invocation_state.key, session=replace(invocation_state.key.session, session_id="other")
            )
        },
        {"clarification": ExchangeKey(session=invocation_state.key.session, exchange_id="question")},
    ):
        with pytest.raises(ValidationError):
            replace(invocation_state, **changes)


def test_terminal_clarification_must_match_its_exchange(invocation_state, assignment):
    query = replace(
        assignment,
        key=replace(assignment.key, exchange_id="question"),
        task=None,
        clarification_request=ClarificationRequest(question="Dataset?"),
        reply_to=assignment.key,
    )
    state = replace(
        invocation_state,
        checkpoint=replace(invocation_state.checkpoint, phase=AgentPhase.CLARIFICATION_REQUIRED),
        clarification=query.key,
    )
    state.require_clarification_exchange(query)
    for change in (
        {"key": assignment.key},
        {"request_id": "other"},
        {"clarification_request": None, "result": AgentResult(output={})},
    ):
        with pytest.raises(ValidationError):
            state.require_clarification_exchange(replace(query, **change))
    with pytest.raises(ValidationError):
        replace(
            state, clarification=replace(query.key, session=replace(query.key.session, session_id="other"))
        )


def test_gateway_restores_which_inbound_clarification_it_is_handling(invocation_state, assignment):
    query = replace(
        assignment,
        key=replace(assignment.key, exchange_id="question"),
        task=None,
        sender=assignment.recipient,
        recipient=assignment.sender,
        reply_to=assignment.key,
        clarification_request=ClarificationRequest(question="Dataset?"),
    )
    state = replace(
        invocation_state,
        handling=query.key,
        checkpoint=replace(invocation_state.checkpoint, phase=AgentPhase.AWAITING_INPUT),
    )
    state.require_handled_exchange(query)
    for change in (
        {"task_id": "other"},
        {"recipient": query.sender, "sender": query.recipient},
        {"clarification_request": None, "result": AgentResult(output={})},
    ):
        with pytest.raises(ValidationError):
            state.require_handled_exchange(replace(query, **change))
    with pytest.raises(ValidationError):
        replace(state, checkpoint=replace(state.checkpoint, phase=AgentPhase.COMPLETED))
    with pytest.raises(ValidationError):
        replace(state, handling=replace(query.key, session=replace(query.key.session, session_id="other")))


def test_public_transcript_cannot_hold_model_only_fields(session_state):
    for values in (
        {"role": Role.TOOL, "content": "result"},
        {"role": Role.USER},
        {"role": Role.ASSISTANT, "content": "result"},
        {"role": Role.USER, "content": "input", "source_agent": session_state.gateway_agent},
    ):
        with pytest.raises(ValidationError):
            ConversationMessage(task_id="task-1", message_id="message", request_id="request", **values)
    with pytest.raises(ValidationError):
        ConversationMessage.from_dict(
            {
                "schema_version": 1,
                "message_id": "message",
                "request_id": "request",
                "role": "user",
                "content": "hello",
                "continuation": {"opaque": "private"},
            }
        )


def test_session_references_reject_duplicates_and_foreign_sessions(session_state):
    key = InvocationKey(session=session_state.key, invocation_id="invocation")
    for keys in ((key, key), (replace(key, session=replace(key.session, session_id="other")),)):
        with pytest.raises(ValidationError):
            replace(session_state, invocations=keys)


def test_frozen_tool_schemas_enforce_types_for_dynamic_keys():
    schema = {"type": "object", "additionalProperties": {"type": "number"}}
    tool = ToolDefinition(name="measure", version="1", description="Measure", input_schema=schema)
    assert not schema_issues(tool.input_schema, {"value": 1.5})
    issues = schema_issues(tool.input_schema, {"value": True})
    assert issues and issues == schema_issues(schema, {"value": True})


def test_completed_empty_normalization_still_requires_tool_schema_validation():
    input = ProviderToolInput(call_id="call", name="inspect", raw_arguments="", status=ToolInputStatus.EMPTY)
    call = ToolCall.from_provider_input(input)
    validate_json(call.arguments, {"type": "object", "additionalProperties": False})
    with pytest.raises(ValidationError):
        validate_json(call.arguments, {"type": "object", "required": ["dataset"]})
    for status in (ToolInputStatus.COMPLETE, ToolInputStatus.INTERRUPTED):
        assert ToolCall.from_provider_input(replace(input, status=status)).arguments is None
    assert (
        ToolCall.from_provider_input(
            replace(input, status=ToolInputStatus.COMPLETE, raw_arguments="{}")
        ).arguments
        == {}
    )
    assert (
        ToolCall.from_provider_input(
            replace(input, status=ToolInputStatus.INTERRUPTED, raw_arguments="{}")
        ).arguments
        is None
    )
    with pytest.raises(ValidationError):
        replace(input, raw_arguments='{"dataset": "proxy"}')


def test_basic_error_construction_does_not_import_the_wire_layer():
    script = """
import sys
from khai.core._exceptions import ProviderError
error = ProviderError('rate_limit', 'Retry later', retryable=True)
assert not any(name.startswith('khai.core.contracts') for name in sys.modules)
assert error.code == 'rate_limit' and error.message == 'Retry later'
assert error.info.retryable
assert error.info.to_dict()['code'] == 'rate_limit'
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)


def test_basic_errors_reject_invalid_diagnostics_before_encoding():
    for args in (("", "Failure"), ("failure", "")):
        with pytest.raises(ValidationError):
            ProviderError(*args)
    with pytest.raises(ValidationError):
        ProviderError("failure", "Failure", {"bad": float("inf")})
