# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent definitions, the context builder and the tool loop: limits, budgets and context rules."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    Message,
    ModelCapabilities,
    ModelRef,
    Role,
    TokenUsage,
)
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolResult
from khai.core.errors import BudgetExceeded, CapabilityError, ProviderError, ValidationError
from khai.core.llm.retry import RetryPolicy
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.cv_agent import cv_task
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.agents.feedback_agent import feedback_task
from khai.harness.agents.retrieval import MemoryRetrieval, RetrievalPolicy, RetrievalQuery
from khai.harness.agents.task_agent import HANDOFFS_EXHAUSTED, SubAgent, SubAgentHandler, TaskAgent
from khai.harness.context.builder import ContextBuilder, ContextInput, next_window
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.loop import ToolLoopResult, run_tool_loop
from khai.harness.tools.registry import BoundTool, ToolContext, ToolRef, ToolRegistry

MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=100)
CAPABILITIES = ModelCapabilities(max_context_tokens=10_000, max_output_tokens=1_000, supports_tools=True)
ECHO = ToolRef(name="echo", version="1")
SESSION = SessionKey(scope=AccessScope(user_id="u", workspace_id="w"), session_id="s")
INVOCATION = InvocationKey(session=SESSION, invocation_id="i")


async def _echo(arguments, context):
    return {"answer": arguments["x"]}


def _builder():
    definition = ToolDefinition(
        name="echo",
        version="1",
        description="Echo",
        input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
    )
    dispatcher = ToolDispatcher(ToolRegistry((BoundTool(definition=definition, handler=_echo),)))
    return ContextBuilder(dispatcher, CAPABILITIES)


def _definition(gateway=False, history_messages=0, **limits):
    values = {
        "max_model_turns": 5,
        "max_tool_calls": 10,
        "max_handoffs": 0,
        "model_timeout_seconds": 5,
        "tool_timeout_seconds": 1,
        "invocation_timeout_seconds": 5,
        "max_context_tokens": 2_000,
        "context_reserve_tokens": 400,
        **limits,
    }
    return AgentDefinition(
        ref=AgentRef(name="agent", version="1"),
        task_name="task",
        instructions="Be brief.",
        instruction_role=Role.SYSTEM,
        model=MODEL,
        limits=ExecutionLimits(**values),
        allowed_tools=(ECHO,),
        gateway=gateway,
        history_messages=history_messages,
    )


class _Model:
    """Asks for two ``echo`` calls per turn, reporting ``input_tokens``; or sleeps."""

    def __init__(self, input_tokens=10, sleep=0.0):
        self.requests, self.input_tokens, self.sleep = [], input_tokens, sleep

    async def generate(self, request):
        self.requests.append(request)
        await asyncio.sleep(self.sleep)
        calls = tuple(
            ToolCall(call_id=f"c{len(self.requests)}-{index}", name="echo", arguments={"x": index})
            for index in range(2)
        )
        return LLMTurn(
            text="",
            finish_reason=FinishReason.TOOL_USE,
            tool_calls=calls,
            usage=TokenUsage(input_tokens=self.input_tokens, output_tokens=5),
        )


def _loop(model, definition):
    context = ContextInput(definition=definition, task={"instruction": "go"})
    return asyncio.run(run_tool_loop(model, _builder(), context, ToolContext(owner="s")))


@pytest.mark.parametrize(
    "limits,code,requests",
    [
        ({"max_model_turns": 5, "max_tool_calls": 3}, "tool_calls_exhausted", 2),
        ({"max_model_turns": 2, "max_tool_calls": 10}, "tool_rounds_exhausted", 2),
    ],
)
def test_the_tool_loop_stops_at_its_limits(limits, code, requests):
    model = _Model()
    with pytest.raises(ProviderError) as error:
        _loop(model, _definition(**limits))
    assert error.value.code == code and len(model.requests) == requests


def test_a_request_past_the_input_budget_stops_the_run_before_the_next_call():
    definition = _definition()  # input budget: 2000 - 100 output - 400 reserve = 1500
    model = _Model(input_tokens=1_501)
    with pytest.raises(BudgetExceeded) as error:
        _loop(model, definition)
    assert error.value.code == "context_budget_exceeded" and len(model.requests) == 1
    assert error.value.info.details == {"input_tokens": 1_501, "input_budget": 1_500}


def test_a_run_past_its_deadline_fails_with_run_timeout():
    with pytest.raises(BudgetExceeded) as error:
        _loop(_Model(sleep=1), _definition(invocation_timeout_seconds=0.05))
    assert error.value.code == "run_timeout"


FAST_RETRIES = RetryPolicy(max_retries=5, base_seconds=0.001, max_backoff_seconds=0.002)


def _rate_limited(**details):
    return ProviderError(
        "provider_http_error",
        "Model endpoint did not return a completion",
        {"status_code": 429, "phase": "response_headers", "outcome": "rejected", **details},
        retryable=True,
    )


class _RateLimitedModel:
    """Fails with the given errors in order, then answers without tool calls."""

    def __init__(self, *errors, sleep=0.0):
        self.errors, self.calls, self.sleep = list(errors), 0, sleep

    async def generate(self, request):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        await asyncio.sleep(self.sleep)
        usage = TokenUsage(input_tokens=10, output_tokens=2)
        return LLMTurn(text="done", finish_reason=FinishReason.END_TURN, usage=usage)


def _retrying_loop(model, definition, retries=FAST_RETRIES):
    builder = _builder()
    builder.retries = retries
    context = ContextInput(definition=definition, task={"instruction": "go"})
    return asyncio.run(run_tool_loop(model, builder, context, ToolContext(owner="s")))


def test_a_rate_limited_model_call_is_retried_and_each_retry_is_logged(caplog):
    model = _RateLimitedModel(_rate_limited(), _rate_limited(retry_after_seconds=0.001))
    with caplog.at_level(logging.INFO, logger="khai.harness.tools.loop"):
        result = _retrying_loop(model, _definition())
    assert result.turn.text == "done" and model.calls == 3
    retries = [record for record in caplog.records if record.getMessage() == "llm.retry"]
    assert [record.levelno for record in retries] == [logging.WARNING, logging.WARNING]
    assert [record.khai_event_fields["wait"] for record in retries] == ["backoff", "retry_after"]
    assert retries[0].khai_event_fields["status_code"] == 429
    attempts = [r.khai_event_fields for r in caplog.records if r.getMessage() == "llm.call"]
    assert [fields.get("status_code") for fields in attempts] == [429, 429, None]
    assert attempts[-1]["attempt"] == 3


def test_a_model_call_still_rate_limited_after_its_retries_fails_and_is_logged_as_an_error(caplog):
    model = _RateLimitedModel(*(_rate_limited() for _ in range(3)))
    policy = RetryPolicy(max_retries=2, base_seconds=0.001)
    logged = caplog.at_level(logging.INFO, logger="khai.harness.tools.loop")
    with logged, pytest.raises(ProviderError) as error:
        _retrying_loop(model, _definition(), policy)
    assert error.value.detail["status_code"] == 429 and model.calls == 3
    exhausted = [r for r in caplog.records if r.getMessage() == "llm.retries_exhausted"]
    assert len(exhausted) == 1 and exhausted[0].levelno == logging.ERROR
    assert exhausted[0].khai_event_fields["reason"] == "no retries left after 2"


def test_each_retry_of_a_model_call_gets_the_whole_model_timeout():
    # Two retries and the answer take longer than one model_timeout, but no attempt does.
    model = _RateLimitedModel(_rate_limited(), _rate_limited(), sleep=0.15)
    policy = RetryPolicy(max_retries=2, base_seconds=0.2, max_backoff_seconds=0.2)
    result = _retrying_loop(model, _definition(model_timeout_seconds=0.3), policy)
    assert result.turn.text == "done"


def test_a_model_timeout_is_not_retried():
    model = _RateLimitedModel(sleep=1)
    with pytest.raises(ProviderError) as error:
        _retrying_loop(model, _definition(model_timeout_seconds=0.05))
    assert error.value.code == "model_timeout" and model.calls == 1


def test_every_request_carries_instructions_task_and_the_whole_exchange():
    model = _Model()
    with pytest.raises(ProviderError):
        _loop(model, _definition(max_model_turns=2))
    first, second = model.requests
    assert [m.role for m in first.messages] == [Role.SYSTEM, Role.USER]
    assert first.messages[1].content == '{"instruction": "go"}'
    assert [m.role for m in second.messages[2:]] == [Role.ASSISTANT, Role.TOOL, Role.TOOL]
    assert [tool.name for tool in first.tools] == ["echo"]


def _message(role, content, index):
    source = (
        {"source_agent": AgentRef(name="intake", version="1"), "source_invocation": INVOCATION}
        if role is Role.ASSISTANT
        else {}
    )
    return ConversationMessage(
        message_id=f"m{index}",
        role=role,
        content=content,
        request_id=f"r{index // 2}",
        task_id="t",
        **source,
    )


def test_the_gateway_history_is_kept_as_whole_recent_exchanges():
    history = [
        _message(Role.USER if index % 2 == 0 else Role.ASSISTANT, f"text {index}", index)
        for index in range(6)
    ]
    definition = _definition(gateway=True, history_messages=3)
    request = _builder().build(
        ContextInput(definition=definition, task={"text": "new"}, history=history)
    )
    # the last 3 messages start with a reply: the cut moves to the next user message
    assert [m.content for m in request.messages] == ["Be brief.", "text 4", "text 5", "new"]


def test_internal_agents_never_receive_the_conversation_or_user_memory():
    history = [_message(Role.USER, "hi", 0)]
    with pytest.raises(CapabilityError) as error:
        _builder().build(ContextInput(definition=_definition(), task={"x": 1}, history=history))
    assert error.value.code == "internal_agent_context"
    with pytest.raises(ValidationError):
        _definition(history_messages=4)

    memory = RetrievalPolicy(
        timeout_seconds=1,
        max_content_chars=1_000,
        memory=MemoryRetrieval(query=RetrievalQuery(text="preferences")),
    )
    internal = AgentDefinition(**{**vars(_definition()), "retrieval": memory})
    with pytest.raises(CapabilityError):
        _builder().validate_agent(internal)


def test_a_definition_must_leave_room_for_input_and_allow_one_version_per_tool():
    with pytest.raises(ValidationError) as capacity:
        _definition(max_context_tokens=500, context_reserve_tokens=400)
    assert capacity.value.code == "invalid_context_capacity"
    with pytest.raises(ValidationError):
        AgentDefinition(
            **{**vars(_definition()), "allowed_tools": (ECHO, ToolRef(name="echo", version="2"))}
        )


@pytest.mark.parametrize(
    "input_tokens,window",
    [
        (None, 20),  # nothing reported: unchanged
        (1_000, 20),  # 67% of the 1500 budget: unchanged
        (1_260, 18),  # 84%: one exchange dropped
        (1_500, 16),  # 100%: two exchanges dropped
        (600, 22),  # 40%: one exchange back
    ],
)
def test_the_gateway_window_follows_the_previous_turns_reported_tokens(input_tokens, window):
    definition = _definition(gateway=True, history_messages=40)
    assert next_window(definition, 20, input_tokens) == window


def test_the_window_never_grows_past_the_definition_or_below_zero():
    definition = _definition(gateway=True, history_messages=20)
    assert next_window(definition, 20, 100) == 20
    assert next_window(definition, 2, 1_500) == 0


def test_a_sub_agent_tool_refuses_more_handoffs_than_the_run_allows():
    class _NeverRuns:
        async def run(self, task, context):
            raise AssertionError("no agent run past the limit")

    context = ToolContext(owner="s", max_handoffs=0)
    handovers = (
        ("CV agent", cv_task, {"instruction": "propose", "intent": "x"}),
        ("Feedback agent", feedback_task, {"question": "Why did it fail?"}),
    )
    for label, task, arguments in handovers:
        failure = asyncio.run(SubAgentHandler(_NeverRuns(), label, task)(arguments, context))
        assert failure.details == {"code": HANDOFFS_EXHAUSTED}
        assert failure.message == f"No more {label} runs in this turn (at most 0)"


def test_a_sub_agents_tools_see_the_turns_user_prompts_and_the_task_it_was_handed(monkeypatch):
    seen = []

    async def run(self, task, owner, earlier, session, context=None):
        seen.append(context)
        return SimpleNamespace(error=None, report="proposed", attachments={})

    monkeypatch.setattr(TaskAgent, "run", run)
    prompts = ({"message_id": "request:a", "text": "Improve my detector"},)
    turn = ToolContext(owner="s", max_handoffs=1, user_prompts=prompts)
    handed = {"instruction": "propose", "intent": "Goal: improve my detector"}

    agent = SubAgent(_definition(), _Model(), _builder())
    asyncio.run(SubAgentHandler(agent, "CV agent", cv_task)(handed, turn))

    [child] = seen
    assert (child.user_prompts, child.handoff) == (prompts, handed)
    assert child.parent_invocation_id == turn.invocation_id and child.reply_notices is turn.reply_notices
    assert turn.handoff is None  # the gateway agent's own turn was handed nothing


def test_the_feedback_agent_tool_hands_over_the_question_and_returns_the_report():
    class _Explains:
        def __init__(self):
            self.tasks = []

        async def run(self, task, context):
            self.tasks.append(task)
            return SimpleNamespace(error=None, report="The proposal was refused: …", attachments={})

    agent = _Explains()
    context = ToolContext(owner="s", max_handoffs=2)
    question = {"question": "Why could the plan not be proposed?", "report": "I couldn't save a proposal"}
    handler = SubAgentHandler(agent, "Feedback agent", feedback_task)
    result = asyncio.run(handler(question, context))
    planned = asyncio.run(handler({"question": "Why?", "plan_id": "p1"}, context))

    assert result == planned == {"report": "The proposal was refused: …"}
    assert [task.to_input() for task in agent.tasks] == [question, {"question": "Why?", "plan_id": "p1"}]
    assert [task.plan_id for task in agent.tasks] == [None, "p1"]
    assert len(context.agent_runs) == 2


def test_a_sub_agents_tool_result_merges_the_runs_attachments_next_to_the_report():
    class _Proposes:
        async def run(self, task, context):
            context.attachments["proposal"] = {
                "digest": "d1",
                "summary": {"budget": {"gpu_hours": 2}},
            }
            return SimpleNamespace(
                error=None,
                report="The plan is proposed: gpt62sol",
                attachments=dict(context.attachments),
            )

    context = ToolContext(owner="s", max_handoffs=1)
    handler = SubAgentHandler(_Proposes(), "CV agent", cv_task)

    result = asyncio.run(handler({"instruction": "propose", "intent": "x"}, context))

    assert result == {
        "report": "The plan is proposed: gpt62sol",
        "proposal": {"digest": "d1", "summary": {"budget": {"gpu_hours": 2}}},
    }


def test_agent_context_telemetry_keeps_correlation_and_budget_failures():
    events = []
    recorder = TelemetryRecorder(SimpleNamespace(emit=events.append), SESSION.scope)
    builder = _builder()
    builder.telemetry = recorder
    definition = _definition(max_model_turns=1)
    context = ContextInput(definition=definition, task={"instruction": "PRIVATE_TASK"}, session=SESSION)
    with pytest.raises(ProviderError):
        asyncio.run(
            run_tool_loop(
                _Model(),
                builder,
                context,
                ToolContext(owner="s", session=SESSION, invocation_id="test-invocation"),
            )
        )
    assert recorder.failed_events == 0
    agent = next(event for event in events if event.event_name == "agent.invocation")
    assert agent.outcome == "error" and agent.attributes["error_code"] == "tool_rounds_exhausted"
    assert agent.invocation_id == "test-invocation" and agent.session_id == "s"
    prepared = next(event for event in events if event.event_name == "context.prepared")
    assert prepared.measurements["input_budget_tokens"] == 1500
    assert prepared.attributes["memory_status"] == "disabled"
    assert all("PRIVATE_TASK" not in str(event.to_dict()) for event in events)


def _run_with_calls(*messages):
    """An agent run carrying its private messages (task, exchange, answer)."""
    return SimpleNamespace(messages=messages)


def _called(name, call_id, arguments=None):
    return Message(
        role=Role.ASSISTANT,
        content="calling",
        tool_calls=(ToolCall(call_id=call_id, name=name, arguments=arguments or {}),),
    )


def _tool_result(call_id, output=None, failure=None):
    return Message(
        role=Role.TOOL,
        tool_call_id=call_id,
        tool_result=ToolResult(
            call_id=call_id,
            output=output,
            failure=failure,
        ),
    )


ASK = (
    "Before I can draft the plan, I still need from you:\n"
    "- data.proxy: the proxy dataset's location\n"
    "- deployment: a deployment target (device and runtime), or 'no deployment target'\n"
    "- The device DGX H200 is not available (fields: deployment.device)"
)


def test_the_reply_carrying_an_unanswered_ask_user_gets_every_item():
    from khai.harness.runtime.reply_guards import _with_clarification

    draft = _tool_result("c1", output={"result": {"task": {}, "ask_user": ASK}})
    runs = (_run_with_calls(_called("task_draft", "c1"), draft),)
    # the model asked for the dataset only: the rest is appended verbatim
    reply = "Please give me the proxy dataset's location."
    completed = _with_clarification(reply, runs)
    assert completed.startswith(reply)
    assert f"\n\n{ASK}" in completed


def test_the_reply_naming_every_ask_user_item_stays_as_the_model_wrote_it():
    from khai.harness.runtime.reply_guards import _with_clarification

    draft = _tool_result("c1", output={"result": {"task": {}, "ask_user": ASK}})
    runs = (_run_with_calls(_called("task_draft", "c1"), draft),)
    reply = (
        "I still need data.proxy and a deployment target, and note: "
        "The device DGX H200 is not available."
    )
    assert _with_clarification(reply, runs) == reply


def test_a_draft_refusal_ask_user_counts_the_same_as_a_successful_one():
    from khai.core.contracts.tools import ToolFailure, ToolFailureKind
    from khai.harness.runtime.reply_guards import _with_clarification

    refused = _tool_result(
        "c1",
        failure=ToolFailure(
            kind=ToolFailureKind.TOOL_ERROR,
            message="resources_unavailable",
            details={"error": {"code": "resources_unavailable", "details": {"ask_user": ASK}}},
        ),
    )
    runs = (_run_with_calls(_called("task_draft", "c1"), refused),)
    completed = _with_clarification("The device is not available.", runs)
    assert f"\n\n{ASK}" in completed


OVERLAP_ISSUES = [
    {
        "code": "data_overlap",
        "path": ["data"],
        "message": "data: the benchmark and proxy roles overlap — 10 shared sample(s): "
        "pas-val-g-00001, pas-val-g-00002",
    },
    {
        "code": "dataset_not_found",
        "path": ["data", "val"],
        "message": "data/val: no dataset at /datasets/val: the path does not exist",
    },
]


def _refused(call_id, code, issues):
    from khai.core.contracts.tools import ToolFailure, ToolFailureKind

    return _tool_result(
        call_id,
        failure=ToolFailure(
            kind=ToolFailureKind.TOOL_ERROR,
            message=code,
            details={"error": {"code": code, "details": {"issues": issues}}},
        ),
    )


def test_a_dropped_issue_fact_is_appended_as_the_refusals_message():
    from khai.harness.runtime.reply_guards import _with_refusal

    refused = _refused("c1", "data_overlap", OVERLAP_ISSUES)
    runs = (_run_with_calls(_called("task_draft", "c1"), refused),)
    # the model kept the count but dropped the sample ids and the path
    reply = "The two datasets share 10 samples."
    completed = _with_refusal(reply, runs)
    assert completed.startswith(reply)
    assert "\n\n- " + OVERLAP_ISSUES[0]["message"] in completed
    assert "\n- " + OVERLAP_ISSUES[1]["message"] in completed


def test_a_reply_citing_every_issue_fact_is_left_alone():
    from khai.harness.runtime.reply_guards import _with_refusal

    refused = _refused("c1", "data_overlap", OVERLAP_ISSUES)
    runs = (_run_with_calls(_called("task_draft", "c1"), refused),)
    reply = (
        "The benchmark and proxy folders share 10 samples, for example "
        "pas-val-g-00001 and pas-val-g-00002; also data/val at /datasets/val does not exist."
    )
    assert _with_refusal(reply, runs) == reply


def test_a_propose_refusal_is_delivered_the_same_way():
    from khai.harness.runtime.reply_guards import _with_refusal

    refused = _refused("c1", "invalid_task", ["data/train: no dataset at /datasets/train"])
    runs = (_run_with_calls(_called("plan_propose", "c1"), refused),)
    completed = _with_refusal("The request cannot be planned.", runs)
    assert "\n\n- data/train: no dataset at /datasets/train" in completed


def test_a_successful_draft_or_proposal_after_the_refusal_leaves_the_reply_alone():
    from khai.harness.runtime.reply_guards import _with_refusal

    refused = _refused("c1", "data_overlap", OVERLAP_ISSUES)
    draft = _tool_result("c2", output={"result": {"task": {}, "ask_user": None}})
    proposed = _tool_result("c3", output={"result": {"plan_id": "plan-1"}})
    for calls in (
        (_called("task_draft", "c1"), refused, _called("task_draft", "c2"), draft),
        (_called("task_draft", "c1"), refused, _called("plan_propose", "c3"), proposed),
    ):
        reply = "All set."
        assert _with_refusal(reply, (_run_with_calls(*calls),)) == reply


def test_a_proposal_after_the_ask_user_leaves_the_reply_alone():
    from khai.harness.runtime.reply_guards import _with_clarification

    draft = _tool_result("c1", output={"result": {"task": {}, "ask_user": ASK}})
    proposed = _tool_result("c2", output={"result": {"plan_id": "plan-1", "proposal": {}}})
    runs = (
        _run_with_calls(
            _called("task_draft", "c1"),
            draft,
            _called("plan_propose", "c2"),
            proposed,
        ),
    )
    reply = "Here is the proposed plan."
    assert _with_clarification(reply, runs) == reply


def test_a_forced_tool_choice_reaches_only_the_runs_first_model_call():
    model = _Model()
    context = ContextInput(definition=_definition(), task={"instruction": "go"})
    forced = {"type": "function", "function": {"name": "cv_agent"}}
    with pytest.raises(ProviderError):  # the scripted model keeps asking for its echo tool
        asyncio.run(
            run_tool_loop(
                model, _builder(), context, ToolContext(owner="s"), tool_choice=forced
            )
        )
    assert model.requests[0].tool_choice == forced
    assert model.requests[1].tool_choice is None


def _turns(proposal_pending=None, allowed=("cv_agent",), reply=None):
    from types import SimpleNamespace

    from khai.harness.runtime.engine_turns import _Turns

    turns = _Turns.__new__(_Turns)
    turns._agent = SimpleNamespace(
        definition=SimpleNamespace(
            allowed_tools=tuple(ToolRef(name=name, version="1") for name in allowed)
        ),
        reply=reply,
    )
    turns._proposal_pending = proposal_pending
    return turns


def _ask_answer(question="Which metric should the model reach?", exchange=()):
    return ToolLoopResult(
        turn=LLMTurn(text=question, finish_reason=FinishReason.END_TURN), exchange=exchange
    )


def test_a_question_without_any_tool_call_reneeds_the_cv_agent():
    key = INVOCATION.session
    assert asyncio.run(
        _turns()._needs_cv_agent(key, _ask_answer(), ToolContext(owner="s"))
    )


def test_the_cv_agent_guard_stands_down_for_a_turn_that_used_tools():
    call = ToolCall(call_id="c1", name="echo", arguments={"x": 1})
    exchange = (Message(role=Role.ASSISTANT, tool_calls=(call,)),)
    key = INVOCATION.session
    assert not asyncio.run(
        _turns()._needs_cv_agent(key, _ask_answer(exchange=exchange), ToolContext(owner="s"))
    )


def test_the_cv_agent_guard_stands_down_when_no_question_is_asked():
    key = INVOCATION.session
    answer = _ask_answer(question="The plan is being proposed.")
    assert not asyncio.run(_turns()._needs_cv_agent(key, answer, ToolContext(owner="s")))


def test_the_cv_agent_guard_stands_down_for_a_plan_created_or_proposal_waiting():
    key = INVOCATION.session
    created = ToolContext(owner="s")
    created.created_plan_id = "plan-1"
    assert not asyncio.run(_turns()._needs_cv_agent(key, _ask_answer(), created))

    async def pending(owner):
        return True

    assert not asyncio.run(
        _turns(proposal_pending=pending)._needs_cv_agent(
            key, _ask_answer(), ToolContext(owner="s")
        )
    )


def test_the_cv_agent_guard_stands_down_when_intake_has_no_cv_agent_tool():
    key = INVOCATION.session
    assert not asyncio.run(
        _turns(allowed=("echo",))._needs_cv_agent(
            key, _ask_answer(), ToolContext(owner="s")
        )
    )


def test_the_forced_retry_uses_the_cv_agent_tool_choice_once():
    calls = []

    async def reply(context, history, text, window, *, summary, tool_choice):
        calls.append(tool_choice)
        return _ask_answer(question="From the CV agent: which metric?")

    turns = _turns(reply=reply)
    answer = _ask_answer()
    forced = asyncio.run(
        turns._answer_with_cv_agent(answer, ToolContext(owner="s"), (), "hi", None, None, "s")
    )
    assert calls == [{"type": "function", "function": {"name": "cv_agent"}}]
    assert forced.turn.text == "From the CV agent: which metric?"


def test_a_failed_forced_retry_delivers_the_original_reply():
    async def broken(*args, **kwargs):
        raise ProviderError("model_timeout", "timed out")

    turns = _turns(reply=broken)
    answer = _ask_answer()
    delivered = asyncio.run(
        turns._answer_with_cv_agent(answer, ToolContext(owner="s"), (), "hi", None, None, "s")
    )
    assert delivered is answer


def test_an_unusable_forced_retry_delivers_the_original_reply():
    async def unusable(*args, **kwargs):
        call = ToolCall(call_id="c9", name="echo", arguments={})
        return ToolLoopResult(
            turn=LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=(call,))
        )

    turns = _turns(reply=unusable)
    answer = _ask_answer()
    delivered = asyncio.run(
        turns._answer_with_cv_agent(answer, ToolContext(owner="s"), (), "hi", None, None, "s")
    )
    assert delivered is answer


def test_an_earlier_ask_user_followed_by_a_later_draft_still_applies():
    from khai.harness.runtime.reply_guards import _with_clarification

    first = _tool_result("c1", output={"result": {"task": {}, "ask_user": ASK}})
    later = _tool_result("c2", output={"result": {"task": {}, "ask_user": ASK}})
    runs = (
        _run_with_calls(
            _called("task_draft", "c1"),
            first,
            _called("task_draft", "c2"),
            later,
        ),
    )
    reply = "Which metric should the model reach?"
    assert f"\n\n{ASK}" in _with_clarification(reply, runs)
