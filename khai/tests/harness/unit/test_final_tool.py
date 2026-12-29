# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An agent with a final tool: its answer is a successful call of that tool, never a text."""

import asyncio
from unittest import mock

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    ModelCapabilities,
    ModelRef,
    Role,
    TokenUsage,
)
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import ProviderError, ValidationError
from khai.harness.agents import definitions
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import BoundTool, ToolContext, ToolRef, ToolRegistry

MODEL = AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=100)
CAPABILITIES = ModelCapabilities(max_context_tokens=20_000, max_output_tokens=1_000, supports_tools=True)
LOOK, ANSWER = ToolRef(name="look", version="1"), ToolRef(name="answer", version="1")


def call(name, **arguments):
    return name, arguments


class Agent:
    """Runs a model that follows ``script``: each turn is a text or a list of calls. ``answer`` takes an even
    number."""

    def __init__(self, *script, **limits):
        self.script, self.requests, self.looked = list(script), [], []
        integer = {"type": "object", "required": ["x"], "properties": {"x": {"type": "integer"}}}
        bindings = (
            BoundTool(
                definition=ToolDefinition(name="look", version="1", description="Look", input_schema=integer),
                handler=self.look,
            ),
            BoundTool(
                definition=ToolDefinition(
                    name="answer", version="1", description="Say", input_schema=integer
                ),
                handler=self.answer,
            ),
        )
        self.builder = ContextBuilder(ToolDispatcher(ToolRegistry(bindings)), CAPABILITIES)
        self.definition = definition(**limits)

    async def look(self, arguments, context):
        self.looked.append(arguments["x"])
        return {"seen": arguments["x"]}

    async def answer(self, arguments, context):
        if arguments["x"] % 2:
            message = f"{arguments['x']} is odd"
            return ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=message)
        return {"chosen": arguments["x"]}

    async def generate(self, request):
        self.requests.append(request)
        turn, usage = self.script.pop(0), TokenUsage(input_tokens=10, output_tokens=5)
        if isinstance(turn, LLMTurn):
            return turn
        if isinstance(turn, str):
            return LLMTurn(text=turn, finish_reason=FinishReason.END_TURN, usage=usage)
        calls = tuple(
            ToolCall(call_id=f"c{len(self.requests)}-{index}", name=name, arguments=arguments)
            for index, (name, arguments) in enumerate(turn)
        )
        return LLMTurn(text="", finish_reason=FinishReason.TOOL_USE, tool_calls=calls, usage=usage)

    def run(self):
        context = ContextInput(definition=self.definition, task={"instruction": "go"})
        return asyncio.run(run_tool_loop(self, self.builder, context, ToolContext(owner="s")))

    def told(self, turn):
        """What the request of this turn (counted from 1) says after the task."""
        said = []
        for message in self.requests[turn - 1].messages:
            if message.role is Role.TOOL:
                result = message.tool_result
                said.append(dict(result.output) if result.ok else result.failure.message)
            elif message.role in (Role.USER, Role.ASSISTANT) and message.content:
                said.append(message.content)
        return said[1:]


def definition(final_tool="answer", **limits):
    values = {
        "max_model_turns": 8,
        "max_tool_calls": 10,
        "max_handoffs": 0,
        "model_timeout_seconds": 5,
        "tool_timeout_seconds": 1,
        "invocation_timeout_seconds": 5,
        "max_context_tokens": 8_000,
        "context_reserve_tokens": 400,
        **limits,
    }
    return AgentDefinition(
        ref=AgentRef(name="agent", version="1"),
        instructions="Be brief.",
        instruction_role=Role.SYSTEM,
        model=MODEL,
        limits=ExecutionLimits(**values),
        allowed_tools=(LOOK, ANSWER),
        final_tool=final_tool,
    )


def test_a_successful_call_of_the_final_tool_is_the_answer_and_ends_the_run():
    agent = Agent([call("look", x=1)], [call("look", x=2), call("answer", x=4), call("look", x=3)])
    result = agent.run()
    assert dict(result.answer) == {"chosen": 4}
    assert agent.looked == [1, 2]  # what it asked for besides, nobody needs any more
    assert len(agent.requests) == 2


def test_a_text_is_no_answer():
    agent = Agent("I think it is 4.", "", [call("answer", x=4)])
    assert dict(agent.run().answer) == {"chosen": 4}
    assert agent.told(1) == []
    first, asked = agent.told(2)
    assert first == "I think it is 4." and "`answer`" in asked
    assert agent.told(3) == [first, asked, asked]  # an empty text is not repeated to the model


def test_a_wrong_answer_goes_back_with_the_reason():
    agent = Agent([call("answer", x=3)], [call("answer", y=3)], [call("answer", x=2)])
    assert dict(agent.run().answer) == {"chosen": 2}
    assert agent.told(2) == ["3 is odd"]
    assert "x" in agent.told(3)[1]


@pytest.mark.parametrize(
    "script, reason",
    [
        ([[call("answer", x=1)], [call("answer", x=3)], [call("answer", x=5)]], "5 is odd"),
        (["one", [call("look", x=1)], [call("answer", x=3)], "two"], "it did not call answer"),
    ],
)
def test_the_third_wrong_answer_ends_the_run(script, reason):
    agent = Agent(*script, [call("answer", x=2)])
    with pytest.raises(ProviderError) as failed:
        agent.run()
    assert failed.value.code == "no_valid_answer"
    assert failed.value.info.message == f"The agent gave no valid answer: {reason}"
    assert len(agent.requests) == len(script)


def test_the_agent_is_told_when_it_has_to_answer():
    agent = Agent([call("look", x=1)], [call("look", x=2)], [call("answer", x=2)], max_model_turns=3)
    assert dict(agent.run().answer) == {"chosen": 2}
    assert agent.told(2) == [{"seen": 1}]
    assert agent.told(3)[:2] == [{"seen": 1}, {"seen": 2}] and "last turn" in agent.told(3)[2]

    agent = Agent([call("look", x=1), call("look", x=2)], [call("answer", x=2)], max_tool_calls=2)
    assert dict(agent.run().answer) == {"chosen": 2}  # the answer itself is never one call too many
    assert "last turn" in agent.told(2)[2]


def test_an_agent_that_never_answers_ends_at_its_limits():
    looks = [[call("look", x=index)] for index in range(3)]
    with pytest.raises(ProviderError) as failed:
        Agent(*looks, max_model_turns=3).run()
    assert failed.value.code == "tool_rounds_exhausted"
    assert failed.value.info.message == "The agent gave no valid answer in its 3 turns"
    with pytest.raises(ProviderError) as failed:
        Agent(*looks, max_tool_calls=2).run()
    assert failed.value.code == "tool_calls_exhausted"


def test_a_text_that_the_output_limit_cut_off_is_not_continued():
    usage = TokenUsage(input_tokens=10, output_tokens=100)
    long = LLMTurn(text="First I look at", finish_reason=FinishReason.MAX_TOKENS, usage=usage)
    agent = Agent(long, [call("answer", x=2)])
    assert dict(agent.run().answer) == {"chosen": 2}
    assert "`answer`" in agent.told(2)[1] and "cut off" not in agent.told(2)[1]


def test_the_final_tool_is_one_of_the_agents_tools():
    with pytest.raises(ValidationError) as refused:
        definition(final_tool="submit")
    assert refused.value.code == "invalid_final_tool"


def test_an_agent_without_a_final_tool_is_the_same_agent_as_before():
    """A run that an older gateway left can go on only when its agent has not changed."""
    seen = []
    dispatcher = Agent().builder.dispatcher
    with mock.patch.object(definitions, "digest", seen.append):
        definition(final_tool=None).fingerprint(dispatcher)
        definition().fingerprint(dispatcher)
    without, with_one = seen
    assert "final_tool" not in without
    assert with_one == {**without, "final_tool": "answer"}
