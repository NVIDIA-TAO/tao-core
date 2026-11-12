# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression expectations agreed for clarification and deterministic callbacks."""

from dataclasses import replace

import pytest

from khai.core.contracts import invocations
from khai.core.contracts.callbacks import CallbackKind, ExecutionRef, StatusCallback
from khai.core.contracts.exchanges import AgentTask
from khai.core.contracts.invocations import CompletionRef
from khai.core.contracts.llm import Message, Role
from khai.core.contracts.scope import ExchangeKey
from khai.core.errors import CapabilityError, ValidationError


def test_clarification_is_terminal_and_follow_up_has_a_new_identity(invocation_state):
    question = ExchangeKey(session=invocation_state.key.session, exchange_id="question")
    ended = replace(
        invocation_state,
        checkpoint=replace(invocation_state.checkpoint, phase=invocations.AgentPhase.CLARIFICATION_REQUIRED),
        clarification=question,
    )
    follow_up = replace(
        invocation_state,
        key=replace(invocation_state.key, invocation_id="follow-up"),
        previous=ended.key,
        task=AgentTask(name=ended.task.name, input={"dataset": "proxy"}),
    )
    follow_up.require_reinvocation_of(ended)
    assert ended.is_terminal
    assert follow_up.messages == ()
    with pytest.raises(ValidationError):
        replace(follow_up, key=ended.key)
    reopened = replace(
        ended, clarification=None, checkpoint=replace(ended.checkpoint, phase=invocations.AgentPhase.READY)
    )
    with pytest.raises(ValidationError, match="finished"):
        reopened.require_transition_from(ended)


def test_initial_schema_remains_one_without_dropping_session_fields(session_state):
    data = session_state.to_dict()
    assert data["schema_version"] == 1
    assert "transcript" in data and "invocations" in data and "gateway_agent" in data
    assert type(session_state).from_dict(data) == session_state


def test_execution_callbacks_bypass_intake_but_remain_scoped_and_non_conversational(session_state):
    session = replace(session_state, plan_ids=("plan-1",), project_ids=("project-1",))
    callback = StatusCallback(
        task_id="task-1",
        event_id="status-1",
        request_id="request-1",
        session=session.key,
        execution=ExecutionRef(plan_id="plan-1", project_id="project-1", run_id="run-1", job_id="job-1"),
        source_component="run_control_bridge",
        sequence=1,
        time="2026-10-15T00:00:00Z",
        kind=CallbackKind.STATUS,
        status="running",
        metrics={"iteration": 2},
    )
    session.require_status_callback(callback)
    assert callback.to_dict()["schema_version"] == 1
    assert type(callback).from_dict(callback.to_dict()) == callback
    with pytest.raises(CapabilityError):
        session.require_status_callback(
            replace(callback, execution=replace(callback.execution, plan_id="other"))
        )
    with pytest.raises(CapabilityError):
        session.require_status_callback(
            replace(callback, execution=replace(callback.execution, project_id="other"))
        )
    with pytest.raises(CapabilityError):
        session.require_status_callback(replace(callback, session=replace(session.key, session_id="other")))
    data = callback.to_dict()
    data["summary"] = "Agent-authored narrative is not a status callback field"
    with pytest.raises(ValidationError):
        StatusCallback.from_dict(data)


@pytest.mark.parametrize(
    "fields",
    [
        {"plan_id": ""},
        {"plan_id": "plan", "run_id": "run"},
        {"plan_id": "plan", "project_id": "project", "job_id": "job"},
    ],
)
def test_callbacks_keep_plan_project_run_job_hierarchy(fields):
    with pytest.raises(ValidationError):
        ExecutionRef(**fields)


@pytest.fixture
def callback(session_key):
    return StatusCallback(
        task_id="task-1",
        event_id="event",
        request_id="request",
        session=session_key,
        execution=ExecutionRef(plan_id="plan"),
        source_component="plan_manager",
        sequence=1,
        time="2026-10-15T00:00:00Z",
        kind=CallbackKind.STATUS,
        status="accepted",
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"sequence": 0},
        {"sequence": -1},
        {"time": "not-utc"},
        {"source_component": ""},
        {"kind": CallbackKind.COMMAND_RESULT},
        {"command_id": ""},
    ],
)
def test_callbacks_reject_missing_command_correlation_and_invalid_envelopes(callback, changes):
    with pytest.raises(ValidationError):
        replace(callback, **changes)


def test_command_callback_keeps_command_correlation_without_an_agent_identity(callback):
    result = replace(callback, kind=CallbackKind.COMMAND_RESULT, command_id="cancel-1", status="accepted")
    restored = StatusCallback.from_dict(result.to_dict())
    assert restored.command_id == "cancel-1"
    assert restored.status == "accepted"
    assert "agent" not in restored.to_dict()


def test_reinvocation_rejects_stale_tasks_copied_histories_and_changed_correlation(invocation_state):
    ended = replace(
        invocation_state,
        checkpoint=replace(invocation_state.checkpoint, phase=invocations.AgentPhase.CLARIFICATION_REQUIRED),
        clarification=ExchangeKey(session=invocation_state.key.session, exchange_id="question"),
    )
    new = replace(
        invocation_state,
        key=replace(invocation_state.key, invocation_id="new"),
        previous=ended.key,
        task=AgentTask(name=ended.task.name, input={"dataset": "proxy"}),
    )
    for changes in (
        {"previous": None},
        {"task": ended.task},
        {"task": replace(new.task, name="different-kind")},
        {"task_id": "other"},
        {"messages": (Message(role=Role.USER, content="old private history"),)},
        {"checkpoint": replace(new.checkpoint, phase=invocations.AgentPhase.AWAITING_MODEL)},
    ):
        with pytest.raises(ValidationError):
            replace(new, **changes).require_reinvocation_of(ended)
    completed = replace(
        ended,
        clarification=None,
        completion=CompletionRef(event_id="completed"),
        checkpoint=replace(ended.checkpoint, phase=invocations.AgentPhase.COMPLETED),
    )
    with pytest.raises(ValidationError):
        new.require_reinvocation_of(completed)


def test_invocation_updates_preserve_identity_and_task_binding(invocation_state):
    invocation_state.require_transition_from(invocation_state)
    for changes in (
        {"version": 1},
        {"key": replace(invocation_state.key, invocation_id="other")},
        {"task": AgentTask(name="different-task")},
    ):
        with pytest.raises(ValidationError):
            replace(invocation_state, **changes).require_transition_from(invocation_state)
