# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-turn correlation, confirmation, completion recovery and delivery ordering."""

import inspect
from dataclasses import replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.callbacks import CallbackKind, ExecutionRef, StatusCallback
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import (
    AgentExchange,
    AgentResult,
    AgentTask,
    ClarificationRequest,
    ClarificationResponse,
)
from khai.core.contracts.invocations import AgentPhase, CompletionRef, ExchangeParticipants, UserTurnContext
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import ExchangeKey
from khai.core.errors import CapabilityError, ValidationError
from khai.core.interfaces.user_requests import UserRequestStore

TIME = "2026-10-15T00:00:00Z"


@pytest.fixture
def answer_context(invocation_state):
    return UserTurnContext(
        invocation=invocation_state,
        request=UserRequest(
            request_id="request-2",
            task_id=invocation_state.task_id,
            session=invocation_state.key.session,
            text="Yes, as proposed",
            reply_to=ExchangeKey(session=invocation_state.key.session, exchange_id="question"),
        ),
    )


@pytest.fixture
def public_event(answer_context):
    source, request = answer_context.invocation, answer_context.request
    return HarnessEvent(
        event_id="reply",
        request_id=request.request_id,
        task_id=request.task_id,
        session=request.session,
        invocation=source.key,
        agent=source.agent.name,
        sequence=1,
        time=TIME,
        kind=HarnessEventKind.OUTPUT,
        audience=EventAudience.USER,
        payload={"text": "Confirmed"},
    )


def test_intake_can_reply_to_a_new_user_turn_in_the_same_task(session_state, answer_context, public_event):
    state = replace(session_state, invocations=(answer_context.invocation.key,))
    state.require_user_event(public_event, answer_context)
    assert public_event.request_id != answer_context.invocation.request_id
    for changed in (
        replace(public_event, request_id="unrelated-turn"),
        replace(public_event, task_id="unrelated-task"),
    ):
        with pytest.raises(CapabilityError):
            state.require_user_event(changed, answer_context)
    for changed in (
        replace(answer_context.request, task_id="unrelated-task"),
        replace(
            answer_context.request,
            reply_to=None,
            session=replace(answer_context.request.session, session_id="other"),
        ),
    ):
        with pytest.raises(CapabilityError):
            state.require_user_event(public_event, replace(answer_context, request=changed))


def test_confirmation_only_uses_a_new_cv_invocation_without_fabricating_input_changes(answer_context):
    source, request = answer_context.invocation, answer_context.request
    task = AgentTask(name="plan", input={"dataset_role": "proxy"})
    old = replace(
        source,
        key=replace(source.key, invocation_id="cv-1"),
        parent=source.key,
        task=task,
        clarification=request.reply_to,
        checkpoint=replace(
            source.checkpoint,
            active_agent=AgentRef(name="cv", version="1"),
            phase=AgentPhase.CLARIFICATION_REQUIRED,
        ),
    )
    new = replace(
        old,
        key=replace(old.key, invocation_id="cv-2"),
        previous=old.key,
        request_id=request.request_id,
        clarification=None,
        checkpoint=replace(old.checkpoint, phase=AgentPhase.READY),
        task=replace(task, clarification_response=ClarificationResponse(values={"confirmed": True})),
    )
    new.require_reinvocation_of(old)
    question = AgentExchange(
        key=request.reply_to,
        task_id=old.task_id,
        request_id=old.request_id,
        sender=old.key,
        recipient=source.key,
        time=TIME,
        reply_to=ExchangeKey(session=request.session, exchange_id="assignment"),
        clarification_request=ClarificationRequest(
            question="Use the proposed dataset role?", requested_fields=("confirmed",)
        ),
    )
    follow_up = AgentExchange(
        key=ExchangeKey(session=request.session, exchange_id="follow-up"),
        request_id=request.request_id,
        task_id=request.task_id,
        sender=source.key,
        recipient=new.key,
        time=TIME,
        task=new.task,
        caused_by=question.key,
    )
    follow_up.require_follow_up_to(question, new)
    follow_up.require_answer_request(request)
    assert new.task.input == old.task.input and new.messages == ()
    assert new.key != old.key and new.request_id != old.request_id
    for changed in (
        replace(request, request_id="wrong-turn"),
        replace(request, task_id="wrong-task"),
        replace(request, reply_to=None),
        replace(request, reply_to=replace(request.reply_to, exchange_id="wrong-question")),
    ):
        with pytest.raises(ValidationError):
            follow_up.require_answer_request(changed)
    incomplete = replace(
        follow_up,
        task=replace(new.task, clarification_response=ClarificationResponse(values={"other": True})),
    )
    with pytest.raises(ValidationError, match="omits requested"):
        incomplete.require_follow_up_to(question, replace(new, task=incomplete.task))
    with pytest.raises(ValidationError):
        question.require_answer_request(request)


def test_request_clarification_reference_cannot_cross_sessions(answer_context):
    with pytest.raises(ValidationError):
        replace(
            answer_context.request,
            reply_to=replace(
                answer_context.request.reply_to,
                session=replace(answer_context.request.session, session_id="other"),
            ),
        )


@pytest.mark.parametrize("fields", [{}, {"event_id": ""}])
def test_completion_requires_an_unambiguous_nonempty_outcome_reference(fields):
    with pytest.raises(ValidationError):
        CompletionRef(**fields)


def test_completion_references_are_scoped_and_only_allowed_when_completed(invocation_state):
    key = ExchangeKey(session=invocation_state.key.session, exchange_id="result")
    with pytest.raises(ValidationError):
        CompletionRef(exchange=key, event_id="public")
    with pytest.raises(ValidationError):
        replace(invocation_state, completion=CompletionRef(exchange=key))
    with pytest.raises(ValidationError):
        replace(invocation_state, checkpoint=replace(invocation_state.checkpoint, phase=AgentPhase.COMPLETED))
    with pytest.raises(ValidationError):
        replace(
            invocation_state,
            checkpoint=replace(invocation_state.checkpoint, phase=AgentPhase.COMPLETED),
            completion=CompletionRef(exchange=replace(key, session=replace(key.session, session_id="other"))),
        )


def test_gateway_completion_preserves_its_exact_public_outcome(session_state, answer_context, public_event):
    source = answer_context.invocation
    completed = replace(
        source,
        checkpoint=replace(source.checkpoint, phase=AgentPhase.COMPLETED),
        completion=CompletionRef(event_id=public_event.event_id),
    )
    completed = type(completed).from_dict(completed.to_dict())
    completed.require_completion_outcome(public_event)
    state = replace(session_state, invocations=(source.key,))
    state.require_user_event(public_event, replace(answer_context, invocation=completed))
    with pytest.raises(ValidationError):
        source.require_completion_outcome(public_event)
    for changed in (
        replace(public_event, event_id="different-event"),
        replace(public_event, kind=HarnessEventKind.NEEDS_INPUT),
        replace(public_event, task_id="different-task"),
    ):
        with pytest.raises(ValidationError):
            completed.require_completion_outcome(changed)
    with pytest.raises(ValidationError):
        replace(completed, completion=CompletionRef(event_id="rewritten")).require_transition_from(completed)
    with pytest.raises(CapabilityError):
        state.require_invocation(
            replace(
                completed,
                checkpoint=replace(completed.checkpoint, active_agent=AgentRef(name="cv", version="1")),
            )
        )


def test_events_and_callbacks_share_one_session_publication_sequence(session_state, public_event):
    session_state.require_next_publication(public_event)
    callback = StatusCallback(
        event_id="progress",
        request_id=public_event.request_id,
        task_id=public_event.task_id,
        session=session_state.key,
        execution=ExecutionRef(plan_id="plan"),
        source_component="bridge",
        sequence=2,
        time=TIME,
        kind=CallbackKind.STATUS,
        status="running",
    )
    next_state = replace(session_state, next_event_sequence=2)
    next_state.require_next_publication(callback)
    assert type(callback).from_dict(callback.to_dict()).event_id == callback.event_id
    with pytest.raises(ValidationError):
        next_state.require_next_publication(public_event)
    with pytest.raises(ValidationError):
        next_state.require_next_publication(
            replace(callback, session=replace(callback.session, session_id="other"))
        )


def test_internal_completion_verifies_the_persisted_result_and_return_route(invocation_state, session_state):
    source = replace(
        invocation_state,
        key=replace(invocation_state.key, invocation_id="cv"),
        parent=invocation_state.key,
        checkpoint=replace(invocation_state.checkpoint, active_agent=AgentRef(name="cv", version="1")),
    )
    result = AgentExchange(
        key=ExchangeKey(session=source.key.session, exchange_id="result"),
        request_id=source.request_id,
        task_id=source.task_id,
        sender=source.key,
        recipient=source.parent,
        time=TIME,
        reply_to=ExchangeKey(session=source.key.session, exchange_id="assignment"),
        result=AgentResult(output={"evidence_ref": "result-1"}),
    )
    completed = replace(
        source,
        checkpoint=replace(source.checkpoint, phase=AgentPhase.COMPLETED),
        completion=CompletionRef(exchange=result.key),
    )
    completed.require_completion_outcome(result)
    session = replace(session_state, invocations=(source.key, source.parent))
    session.require_exchange(result, ExchangeParticipants(sender=completed, recipient=invocation_state))
    for changed in (
        replace(result, request_id="other-turn"),
        replace(result, task_id="other-task"),
        replace(result, key=replace(result.key, exchange_id="other")),
        replace(result, recipient=replace(source.parent, invocation_id="wrong-parent")),
        replace(result, result=None, clarification_request=ClarificationRequest(question="Not a result")),
    ):
        with pytest.raises(ValidationError):
            completed.require_completion_outcome(changed)


def test_later_cv_clarification_returns_to_the_original_intake_invocation(answer_context, session_state):
    intake = answer_context.invocation
    question = AgentExchange(
        key=ExchangeKey(session=session_state.key, exchange_id="second-question"),
        request_id=answer_context.request.request_id,
        task_id=intake.task_id,
        sender=replace(intake.key, invocation_id="cv-2"),
        recipient=intake.key,
        time=TIME,
        reply_to=ExchangeKey(session=session_state.key, exchange_id="second-assignment"),
        clarification_request=ClarificationRequest(question="Confirm deployment target?"),
    )
    cv = replace(
        intake,
        key=question.sender,
        parent=intake.key,
        request_id=question.request_id,
        clarification=question.key,
        checkpoint=replace(
            intake.checkpoint,
            active_agent=AgentRef(name="cv", version="1"),
            phase=AgentPhase.CLARIFICATION_REQUIRED,
        ),
    )
    intake = replace(
        intake, handling=question.key, checkpoint=replace(intake.checkpoint, phase=AgentPhase.AWAITING_INPUT)
    )
    session = replace(session_state, invocations=(intake.key, cv.key))
    intake.require_handled_exchange(question)
    session.require_exchange(question, ExchangeParticipants(sender=cv, recipient=intake))
    assert intake.request_id != question.request_id


def test_user_turn_store_is_explicitly_scoped_and_async():
    assert inspect.iscoroutinefunction(UserRequestStore.get)
    assert inspect.iscoroutinefunction(UserRequestStore.put)
    assert tuple(inspect.signature(UserRequestStore.get).parameters) == ("self", "session", "request_id")
    assert tuple(inspect.signature(UserRequestStore.put).parameters) == ("self", "request")
