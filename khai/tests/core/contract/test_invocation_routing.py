# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract-only clarification round trip; no model, router or database implementation."""

import inspect
import json
from dataclasses import dataclass, replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import (
    AgentExchange,
    AgentResult,
    AgentTask,
    ClarificationRequest,
    ClarificationResponse,
)
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    ExchangeParticipants,
    InvocationState,
    UserTurnContext,
)
from khai.core.contracts.llm import FinishReason, LLMRequest, LLMTurn, Message, ProviderContinuation, Role
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import ExchangeKey, InvocationKey
from khai.core.contracts.sessions import ConversationMessage, SessionState
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.core.errors import CapabilityError, SchemaVersionError, ValidationError
from khai.core.interfaces.invocations import ExchangeStore, InvocationStore

TIME = "2026-10-15T00:00:00Z"


@dataclass(frozen=True)
class Flow:
    session: SessionState
    gateway: InvocationState
    cv: InvocationState
    task: AgentExchange


@pytest.fixture
def flow(session_state, invocation_state):
    gateway = invocation_state
    key = InvocationKey(session=session_state.key, invocation_id="cv-1")
    cv = replace(
        gateway,
        key=key,
        parent=gateway.key,
        task=AgentTask(name="cv_plan", input={"intent": "evaluate"}),
        model=replace(gateway.model, model=replace(gateway.model.model, name="cv-model")),
        checkpoint=AgentCheckpoint(active_agent=AgentRef(name="cv", version="2"), phase=AgentPhase.READY),
    )
    session = replace(session_state, invocations=(gateway.key, cv.key))
    task = AgentExchange(
        task_id="task-1",
        key=ExchangeKey(session=session.key, exchange_id="task-1"),
        request_id=cv.request_id,
        sender=gateway.key,
        recipient=cv.key,
        time=TIME,
        task=cv.task,
    )
    return Flow(session, gateway, cv, task)


def question(flow):
    return AgentExchange(
        task_id="task-1",
        key=ExchangeKey(session=flow.session.key, exchange_id="question-1"),
        request_id=flow.cv.request_id,
        sender=flow.cv.key,
        recipient=flow.gateway.key,
        time=TIME,
        reply_to=flow.task.key,
        clarification_request=ClarificationRequest(question="Which dataset?", requested_fields=("dataset",)),
    )


def round_trip(record):
    return type(record).from_dict(json.loads(json.dumps(record.to_dict())))


@pytest.fixture
def started_clarification(flow):
    flow.session.require_exchange(flow.task, ExchangeParticipants(sender=flow.gateway, recipient=flow.cv))
    clarification = question(flow)
    clarification.require_reply_to(flow.task)
    ended = replace(
        flow.cv,
        checkpoint=replace(flow.cv.checkpoint, phase=AgentPhase.CLARIFICATION_REQUIRED),
        clarification=clarification.key,
    )
    flow.session.require_exchange(clarification, ExchangeParticipants(sender=ended, recipient=flow.gateway))
    gateway = replace(
        flow.gateway,
        checkpoint=replace(flow.gateway.checkpoint, phase=AgentPhase.AWAITING_INPUT),
        handling=clarification.key,
    )
    ended, gateway = round_trip(ended), round_trip(gateway)
    assert ended.is_terminal
    ended.require_clarification_exchange(clarification)
    gateway.require_handled_exchange(clarification)
    flow.session.require_user_output(gateway)
    with pytest.raises(CapabilityError):
        flow.session.require_user_output(ended)
    prompt = ConversationMessage(
        task_id="task-1",
        message_id="question",
        request_id=gateway.request_id,
        role=Role.ASSISTANT,
        content="Which dataset should I use?",
        source_agent=gateway.agent,
        source_invocation=gateway.key,
    )
    return ended, gateway, clarification, prompt


def test_cv_finishes_then_intake_creates_a_new_invocation_with_updated_intent(flow, started_clarification):
    ended, gateway, clarification, prompt = started_clarification
    answer = ClarificationResponse(values={"dataset": "proxy"})
    user_answer = round_trip(
        UserRequest(
            request_id="request-2",
            task_id=flow.cv.task_id,
            session=flow.session.key,
            text="Use the proxy dataset",
            reply_to=clarification.key,
        )
    )
    answer_message = ConversationMessage(
        task_id=user_answer.task_id,
        request_id=user_answer.request_id,
        message_id="answer",
        role=Role.USER,
        content=user_answer.text,
    )
    updated_task = AgentTask(
        name="cv_plan", input={"intent": "evaluate", "dataset": "proxy"}, clarification_response=answer
    )
    follow_up = replace(
        flow.cv,
        key=replace(flow.cv.key, invocation_id="cv-2"),
        previous=ended.key,
        task=updated_task,
        request_id=user_answer.request_id,
    )
    follow_up = round_trip(follow_up)
    follow_up.require_reinvocation_of(ended)
    session = round_trip(
        replace(
            flow.session,
            transcript=(prompt, answer_message),
            invocations=(*flow.session.invocations, follow_up.key),
        )
    )
    new_assignment = AgentExchange(
        task_id="task-1",
        key=ExchangeKey(session=session.key, exchange_id="task-2"),
        request_id=follow_up.request_id,
        sender=gateway.key,
        recipient=follow_up.key,
        time=TIME,
        task=updated_task,
        caused_by=clarification.key,
    )
    new_assignment = round_trip(new_assignment)
    new_assignment.require_follow_up_to(clarification, follow_up)
    new_assignment.require_answer_request(user_answer)
    session.require_exchange(new_assignment, ExchangeParticipants(sender=gateway, recipient=follow_up))
    assert follow_up.key != ended.key
    assert follow_up.messages == ()
    assert follow_up.task.input["dataset"] == "proxy"
    assert session.transcript == (prompt, answer_message)
    assert gateway.request_id != user_answer.request_id
    assert follow_up.task_id == ended.task_id == user_answer.task_id
    outcome = AgentExchange(
        task_id="task-1",
        key=ExchangeKey(session=session.key, exchange_id="result-1"),
        request_id=follow_up.request_id,
        sender=follow_up.key,
        recipient=gateway.key,
        time=TIME,
        reply_to=new_assignment.key,
        result=AgentResult(output={"task_spec_ref": "task-spec-1"}),
    )
    outcome.require_reply_to(new_assignment)
    follow_up = replace(
        follow_up,
        checkpoint=replace(follow_up.checkpoint, phase=AgentPhase.COMPLETED),
        completion=CompletionRef(exchange=outcome.key),
    )
    session.require_exchange(outcome, ExchangeParticipants(sender=follow_up, recipient=gateway))
    assert round_trip(outcome).result.output["task_spec_ref"] == "task-spec-1"
    completed = round_trip(
        replace(
            follow_up,
            checkpoint=replace(follow_up.checkpoint, phase=AgentPhase.COMPLETED),
            completion=CompletionRef(exchange=outcome.key),
        )
    )
    completed.require_completion_outcome(outcome)
    public_result = HarnessEvent(
        event_id="reply-to-answer",
        request_id=user_answer.request_id,
        task_id=user_answer.task_id,
        session=session.key,
        invocation=gateway.key,
        agent=gateway.agent.name,
        sequence=1,
        time=TIME,
        kind=HarnessEventKind.OUTPUT,
        audience=EventAudience.USER,
        payload={"text": "The TaskSpec is ready for confirmation"},
    )
    session.require_user_event(public_result, UserTurnContext(invocation=gateway, request=user_answer))


def test_two_model_histories_never_need_to_strip_each_others_continuation(flow):
    states = []
    for source in (flow.gateway, flow.cv):
        continuation = ProviderContinuation(model=source.model.model, payload={"opaque": source.agent.name})
        turn = LLMTurn(text="private", finish_reason=FinishReason.END_TURN, continuation=continuation)
        states.append(round_trip(replace(source, messages=(turn.as_message(),))))
    for state in states:
        LLMRequest(request_id=state.request_id, model=state.model, messages=state.messages)
    with pytest.raises(CapabilityError):
        replace(states[0], messages=states[1].messages)
    assert flow.session.transcript == ()


def test_feedback_returns_evidence_internally_and_intake_authors_the_public_explanation(flow, turn_for):
    feedback = replace(
        flow.cv,
        key=replace(flow.cv.key, invocation_id="feedback-1"),
        task=AgentTask(name="query_results", input={"plan_id": "plan-1"}),
        checkpoint=AgentCheckpoint(
            active_agent=AgentRef(name="feedback", version="1"), phase=AgentPhase.READY
        ),
    )
    session = replace(flow.session, invocations=(*flow.session.invocations, feedback.key))
    assignment = replace(flow.task, recipient=feedback.key, task=feedback.task)
    session.require_exchange(assignment, ExchangeParticipants(sender=flow.gateway, recipient=feedback))
    result = AgentExchange(
        task_id="task-1",
        key=ExchangeKey(session=session.key, exchange_id="feedback-result"),
        request_id=feedback.request_id,
        sender=feedback.key,
        recipient=flow.gateway.key,
        time=TIME,
        reply_to=assignment.key,
        result=AgentResult(output={"status": "completed", "evidence_ref": "result-1"}),
    )
    result.require_reply_to(assignment)
    feedback = replace(
        feedback,
        checkpoint=replace(feedback.checkpoint, phase=AgentPhase.COMPLETED),
        completion=CompletionRef(exchange=result.key),
    )
    session.require_exchange(result, ExchangeParticipants(sender=feedback, recipient=flow.gateway))
    with pytest.raises(CapabilityError):
        session.require_user_output(feedback)
    public = HarnessEvent(
        task_id="task-1",
        event_id="public-result",
        request_id=flow.gateway.request_id,
        session=session.key,
        invocation=flow.gateway.key,
        agent=flow.gateway.agent.name,
        sequence=1,
        time=TIME,
        kind=HarnessEventKind.OUTPUT,
        audience=EventAudience.USER,
        payload={"text": "The project completed. Evidence: result-1"},
    )
    session.require_user_event(public, turn_for(flow.gateway))
    assert feedback.messages == () and session.transcript == ()


def test_terminal_clarification_cannot_leave_a_tool_call_pending(flow):
    clarification = question(flow)
    call = ToolCall(call_id="ask-user", name="request_clarification", arguments={"field": "dataset"})
    message = LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,)).as_message()
    checkpoint = replace(flow.cv.checkpoint, phase=AgentPhase.CLARIFICATION_REQUIRED)
    with pytest.raises(ValidationError):
        replace(flow.cv, messages=(message,), checkpoint=checkpoint, clarification=clarification.key)
    ack = Message.from_tool_result(
        ToolResult.succeeded(call.call_id, {"clarification_request": "question-1"})
    )
    ended = round_trip(
        replace(flow.cv, messages=(message, ack), checkpoint=checkpoint, clarification=clarification.key)
    )
    ended.require_clarification_exchange(clarification)
    assert ended.is_terminal and ended.checkpoint.pending_calls == ()


def test_public_transcript_rejects_internal_authors_and_unknown_sources(flow):
    message = ConversationMessage(
        task_id="task-1",
        message_id="message",
        request_id=flow.cv.request_id,
        role=Role.ASSISTANT,
        content="Internal result",
        source_agent=flow.cv.agent,
        source_invocation=flow.cv.key,
    )
    with pytest.raises(ValidationError):
        replace(flow.session, transcript=(message,))
    message = replace(message, source_agent=flow.gateway.agent, source_invocation=flow.gateway.key)
    assert replace(flow.session, transcript=(message,)).transcript == (message,)
    with pytest.raises(ValidationError):
        replace(flow.session, transcript=(message, message))
    with pytest.raises(ValidationError):
        replace(flow.session, invocations=(flow.cv.key,), transcript=(message,))


def test_only_gateway_public_events_reach_the_outbound_boundary(flow, turn_for):
    event = HarnessEvent(
        task_id="task-1",
        event_id="event",
        request_id=flow.gateway.request_id,
        session=flow.session.key,
        invocation=flow.gateway.key,
        agent=flow.gateway.agent.name,
        sequence=1,
        time=TIME,
        audience=EventAudience.USER,
        kind=HarnessEventKind.NEEDS_INPUT,
        payload={"text": "Which dataset?"},
    )
    flow.session.require_user_event(round_trip(event), turn_for(flow.gateway))
    for change in (
        {"agent": "cv"},
        {"invocation": flow.cv.key},
        {"request_id": "other"},
        {"audience": EventAudience.INTERNAL},
        {"kind": HarnessEventKind.TOOL_CALL},
    ):
        with pytest.raises(CapabilityError):
            flow.session.require_user_event(replace(event, **change), turn_for(flow.gateway))
    with pytest.raises(CapabilityError):
        flow.session.require_user_event(event, turn_for(flow.cv))
    with pytest.raises(ValidationError):
        replace(event, invocation=None)


def test_internal_agent_cannot_wait_for_direct_user_input(flow):
    cv = replace(flow.cv, checkpoint=replace(flow.cv.checkpoint, phase=AgentPhase.AWAITING_INPUT))
    with pytest.raises(CapabilityError):
        flow.session.require_invocation(cv)
    with pytest.raises(CapabilityError):
        flow.session.require_invocation(
            replace(flow.cv, key=replace(flow.cv.key, invocation_id="unregistered"))
        )


def test_exchange_routes_require_loaded_matching_participants_and_gateway(flow):
    clarification = question(flow)
    ended = replace(
        flow.cv,
        checkpoint=replace(flow.cv.checkpoint, phase=AgentPhase.CLARIFICATION_REQUIRED),
        clarification=clarification.key,
    )
    with pytest.raises(CapabilityError):
        flow.session.require_exchange(
            clarification, ExchangeParticipants(sender=flow.gateway, recipient=flow.cv)
        )
    with pytest.raises(CapabilityError):
        flow.session.require_exchange(
            clarification,
            ExchangeParticipants(sender=ended, recipient=replace(flow.gateway, task_id="other")),
        )
    peer = replace(flow.cv, key=replace(flow.cv.key, invocation_id="peer"))
    session = replace(flow.session, invocations=(*flow.session.invocations, peer.key))
    with pytest.raises(CapabilityError):
        session.require_exchange(
            replace(clarification, recipient=peer.key), ExchangeParticipants(sender=ended, recipient=peer)
        )


def test_schema_one_keeps_separate_histories_and_rejects_mixed_fields(flow):
    unsupported = flow.session.to_dict()
    unsupported["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        SessionState.from_dict(unsupported)
    data = flow.session.to_dict()
    assert data["schema_version"] == 1
    assert data["key"]["schema_version"] == 1
    data["messages"] = []
    with pytest.raises(ValidationError):
        SessionState.from_dict(data)


def test_new_storage_ports_are_async_with_explicit_scoped_keys():
    for port, operations in (
        (InvocationStore, {"load": ("self", "key"), "save": ("self", "state", "expected_version")}),
        (ExchangeStore, {"get": ("self", "key"), "put": ("self", "exchange")}),
    ):
        for name, parameters in operations.items():
            method = getattr(port, name)
            assert inspect.iscoroutinefunction(method)
            assert tuple(inspect.signature(method).parameters) == parameters


def test_nonterminal_result_requires_matching_terminal_source(flow):
    result = AgentExchange(
        key=ExchangeKey(session=flow.session.key, exchange_id="result"),
        request_id=flow.cv.request_id,
        task_id=flow.cv.task_id,
        sender=flow.cv.key,
        recipient=flow.gateway.key,
        time=TIME,
        reply_to=flow.task.key,
        result=AgentResult(output={"answer": "ready"}),
    )
    with pytest.raises(ValidationError, match="completion"):
        flow.session.require_exchange(result, ExchangeParticipants(sender=flow.cv, recipient=flow.gateway))
    terminal = replace(
        flow.cv,
        checkpoint=replace(flow.cv.checkpoint, phase=AgentPhase.COMPLETED),
        completion=CompletionRef(exchange=result.key),
    )
    flow.session.require_exchange(result, ExchangeParticipants(sender=terminal, recipient=flow.gateway))


def test_historical_gateway_retains_recorded_transcript_without_output_authority(flow):
    public = ConversationMessage(
        message_id="event:old",
        request_id=flow.gateway.request_id,
        task_id=flow.gateway.task_id,
        role=Role.ASSISTANT,
        content="Historical answer",
        source_agent=flow.gateway.agent,
        source_invocation=flow.gateway.key,
    )
    new = replace(
        flow.session,
        gateway_agent=replace(flow.gateway.agent, version="next"),
        historical_gateway_agents=(flow.gateway.agent,),
        transcript=(public,),
    )
    assert SessionState.from_dict(new.to_dict()) == new
    with pytest.raises(CapabilityError):
        new.require_user_output(flow.gateway)
    for history in ((new.gateway_agent,), (flow.gateway.agent, flow.gateway.agent)):
        with pytest.raises(ValidationError):
            replace(new, historical_gateway_agents=history)
