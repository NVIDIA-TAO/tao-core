# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forced tool calls for models that answer in text (``ToolChoicePolicy``) and the CV agent's
``no_proposal`` check: what Cosmos needs to hand a request to the CV agent and propose a plan."""

import asyncio
from types import SimpleNamespace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import (
    REQUIRE_TOOL,
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    Message,
    ModelCapabilities,
    ModelRef,
    Role,
    TokenUsage,
)
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import ValidationError
from khai.harness.agents.cv_agent import (
    CV_TOOL_CHOICE,
    INTAKE_TOOL_CHOICE,
    NO_PROPOSAL,
    cv_task,
    require_proposal,
)
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolChoicePolicy, ToolRef
from khai.harness.agents.khai_cv_tool import TEXT_SCHEMA
from khai.harness.agents.task_agent import SubAgentHandler
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import BoundTool, ToolContext, ToolRegistry

MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=100)
CAPABILITIES = ModelCapabilities(max_context_tokens=10_000, max_output_tokens=1_000, supports_tools=True)
LIMITS = ExecutionLimits(
    max_model_turns=6,
    max_tool_calls=10,
    max_handoffs=0,
    model_timeout_seconds=5,
    tool_timeout_seconds=1,
    invocation_timeout_seconds=5,
    max_context_tokens=2_000,
    context_reserve_tokens=400,
)
SCHEMA = {"type": "object", "properties": {"x": {"type": "string"}}}


async def _ok(arguments, context):
    return {"ok": True}


async def _refused(arguments, context):
    return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="refused", details={"code": "nope"})


def _builder(lookup=_ok):
    bindings = (
        BoundTool(
            definition=ToolDefinition(name="lookup", version="1", description="Look up", input_schema=SCHEMA),
            handler=lookup,
        ),
        BoundTool(
            definition=ToolDefinition(
                name="propose", version="1", description="Propose", input_schema=SCHEMA
            ),
            handler=_ok,
        ),
    )
    return ContextBuilder(ToolDispatcher(ToolRegistry(bindings)), CAPABILITIES)


def _definition(policy):
    return AgentDefinition(
        ref=AgentRef(name="agent", version="1"),
        instructions="Be brief.",
        instruction_role=Role.SYSTEM,
        model=MODEL,
        limits=LIMITS,
        allowed_tools=(ToolRef(name="lookup", version="1"), ToolRef(name="propose", version="1")),
        tool_choice=policy,
    )


def _call(name, index):
    return LLMTurn(
        text="",
        finish_reason=FinishReason.TOOL_USE,
        tool_calls=(ToolCall(call_id=f"c{index}", name=name, arguments={"x": "y"}),),
        usage=TokenUsage(input_tokens=10, output_tokens=5),
    )


def _text(text):
    return LLMTurn(
        text=text, finish_reason=FinishReason.END_TURN, usage=TokenUsage(input_tokens=10, output_tokens=5)
    )


class _Scripted:
    """Answers each request with the next scripted turn; records each request's tool choice."""

    def __init__(self, *turns):
        self.turns, self.choices = list(turns), []

    async def generate(self, request):
        self.choices.append(request.tool_choice)
        return self.turns.pop(0)


def _run(model, policy, lookup=_ok):
    context = ContextInput(definition=_definition(policy), task={"instruction": "go"})
    return asyncio.run(run_tool_loop(model, _builder(lookup), context, ToolContext(owner="s")))


def test_tool_calls_are_required_until_the_release_tool_succeeded():
    model = _Scripted(_call("lookup", 1), _call("propose", 2), _text("Proposed."))
    result = _run(model, ToolChoicePolicy(require_until=("propose",)))
    assert model.choices == [REQUIRE_TOOL, REQUIRE_TOOL, None]
    assert result.turn.text == "Proposed."


def test_a_failed_tool_round_lets_the_model_report_without_a_tool():
    model = _Scripted(_call("lookup", 1), _text("The lookup was refused: nope."))
    result = _run(model, ToolChoicePolicy(require_until=("propose",)), lookup=_refused)
    assert model.choices == [REQUIRE_TOOL, None]
    assert result.turn.text.startswith("The lookup was refused")


def test_after_a_refused_call_the_model_chooses_for_the_rest_of_the_run():
    # Forcing past a refusal made Astra loop on status calls until tool_rounds_exhausted.
    model = _Scripted(_call("lookup", 1), _call("lookup", 2), _text("Refused twice."))
    _run(model, ToolChoicePolicy(require_until=("propose",)), lookup=_refused)
    assert model.choices == [REQUIRE_TOOL, None, None]


def test_without_a_policy_no_tool_choice_is_sent():
    model = _Scripted(_text("Hello."))
    _run(model, None)
    assert model.choices == [None]


REQUEST_TEXT = (
    "<think>I should call propose.</think>\n**Goal:** analyse the model\nWorkflow: gap analysis only"
)


def test_a_reply_that_wrote_the_request_instead_of_calling_the_tool_is_asked_again_forcing_it():
    policy = ToolChoicePolicy(retry_tool="propose", retry_markers=("Goal:", "Workflow:"))
    model = _Scripted(_text(REQUEST_TEXT), _call("propose", 1), _text("Here is the proposal."))
    result = _run(model, policy)
    assert model.choices == [None, "propose", None]
    assert [call.name for message in result.exchange for call in message.tool_calls] == ["propose"]
    assert REQUEST_TEXT not in [message.content for message in result.exchange]


@pytest.mark.parametrize(
    "text",
    [
        "Which dataset should I use?",
        "<think>Goal: x\nWorkflow: y</think>\nWhich dataset should I use?",  # markers only in reasoning
        "Goal: analyse the model",  # one marker of two
    ],
)
def test_replies_without_the_written_request_are_not_retried(text):
    policy = ToolChoicePolicy(retry_tool="propose", retry_markers=("Goal:", "Workflow:"))
    model = _Scripted(_text(text))
    assert _run(model, policy).turn.text == text
    assert model.choices == [None]


def test_the_retry_happens_at_most_once_per_run():
    policy = ToolChoicePolicy(retry_tool="propose", retry_markers=("Goal:", "Workflow:"))
    model = _Scripted(_text(REQUEST_TEXT), _call("propose", 1), _text(REQUEST_TEXT))
    assert _run(model, policy).turn.text == REQUEST_TEXT
    assert model.choices == [None, "propose", None]


def test_a_policy_must_name_allowed_tools():
    with pytest.raises(ValidationError):
        _definition(ToolChoicePolicy(require_until=("missing",)))
    with pytest.raises(ValidationError):
        ToolChoicePolicy(retry_tool="propose")


def test_the_khai_policies_and_text_schema():
    assert CV_TOOL_CHOICE.require_until == ("plan_propose",)
    assert INTAKE_TOOL_CHOICE.retry_tool == "cv_agent"
    # A pattern is read as the whole string by guided decoding: a forced call wrote intent "P".
    assert "pattern" not in TEXT_SCHEMA and TEXT_SCHEMA["minLength"] == 1


def _cv_run(report, *calls):
    """A CV agent run's messages: each (tool, ok) as an assistant call and its result."""
    messages = [Message(role=Role.USER, content="{}")]
    for index, (name, ok) in enumerate(calls):
        call = ToolCall(call_id=f"c{index}", name=name, arguments={})
        result = (
            ToolResult.succeeded(call.call_id, {"ok": True})
            if ok
            else ToolResult.failed(
                call.call_id, ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message="refused")
            )
        )
        messages += [Message(role=Role.ASSISTANT, tool_calls=(call,)), Message.from_tool_result(result)]
    return SimpleNamespace(error=None, report=report, messages=tuple(messages))


@pytest.mark.parametrize(
    "run",
    [
        _cv_run("The plan is proposed.", ("task_draft", True), ("plan_propose", True)),
        _cv_run("Needs from the user: the proxy set location."),
    ],
)
def test_a_cv_agent_run_that_proposed_or_asked_the_user_passes(run):
    assert require_proposal(run) is None


def test_a_cv_agent_report_that_claims_a_proposal_it_never_stored_fails():
    for run in (
        _cv_run("The plan is proposed and waits for approval."),
        _cv_run("Proposed.", ("catalog", True)),
        # Seen with Cosmos: task_draft refused, the report still said every detail was given.
        _cv_run("All required details are provided.", ("task_draft", False)),
    ):
        failure = require_proposal(run)
        assert failure is not None and failure.details["code"] == NO_PROPOSAL

    class _Claims:
        async def run(self, task, context):
            return _cv_run("The plan is proposed and waits for your approval.")

    context = ToolContext(owner="s", max_handoffs=2)
    handler = SubAgentHandler(_Claims(), "CV agent", cv_task, require_proposal)
    failure = asyncio.run(handler({"instruction": "propose", "intent": "Goal: x"}, context))
    assert isinstance(failure, ToolFailure) and failure.details["code"] == NO_PROPOSAL
    assert len(context.agent_runs) == 1
