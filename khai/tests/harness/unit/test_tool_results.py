# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Once a run's exchange passes a size, its requests carry only its newest tool results whole,
cleared in one go; ``skill_load`` results stay, and the stored exchange is never changed."""

from dataclasses import replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    Message,
    ModelCapabilities,
    ModelRef,
    ProviderContinuation,
    Role,
    pending_tool_calls,
)
from khai.core.contracts.tools import ToolCall, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import ValidationError
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.context import ContextBuilder, ContextInput
from khai.harness.context.tool_results import (
    CLEARED,
    LONG_ARGUMENT_CHARS,
    clear_old_tool_results,
    request_exchange,
)
from khai.harness.skills import SKILL_LOAD
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry

CODE = "x = 1\n" * 400  # generated code: longer than LONG_ARGUMENT_CHARS
STUB = {"cleared": CLEARED}


def turn(*calls: ToolCall, continuation: ProviderContinuation | None = None) -> Message:
    return Message(
        role=Role.ASSISTANT, tool_calls=calls, finish_reason=FinishReason.TOOL_USE, continuation=continuation
    )


def call(call_id: str, tool: str = "run_code", **arguments) -> ToolCall:
    return ToolCall(call_id=call_id, name=tool, arguments=arguments)


def ok(call_id: str, **output) -> Message:
    return Message.from_tool_result(ToolResult.succeeded(call_id, output or {"stdout": f"out {call_id}"}))


def runs(count: int) -> tuple[Message, ...]:
    """``count`` rounds of one ``run_code`` call each, with their results."""
    exchange: tuple[Message, ...] = ()
    for index in range(count):
        exchange += (turn(call(f"c{index}", code=CODE, label=f"step {index}")), ok(f"c{index}"))
    return exchange


def outputs(exchange: tuple[Message, ...]) -> dict[str, object]:
    """Each result's output as plain JSON (None for a failure), by call id."""
    return {
        message.tool_result.call_id: message.tool_result.to_dict()["output"]
        for message in exchange
        if message.tool_result is not None
    }


def test_no_limit_keeps_the_exchange_as_it_is():
    exchange = runs(8)

    assert clear_old_tool_results(exchange, None) is exchange


def test_only_the_newest_results_stay_whole_and_every_call_keeps_its_result():
    exchange = runs(7)

    seen = clear_old_tool_results(exchange, 5)

    assert len(seen) == len(exchange)
    assert pending_tool_calls(seen) == ()
    assert outputs(seen) == {
        "c0": STUB,
        "c1": STUB,
        **{f"c{index}": {"stdout": f"out c{index}"} for index in range(2, 7)},
    }


def test_a_cleared_call_loses_only_its_long_arguments():
    exchange = runs(3)

    seen = clear_old_tool_results(exchange, 1)

    cleared, kept = seen[0].tool_calls[0], seen[4].tool_calls[0]
    assert cleared.arguments == {"code": f"[cleared: {len(CODE)} characters]", "label": "step 0"}
    assert kept.arguments == {"code": CODE, "label": "step 2"}
    assert len(CODE) > LONG_ARGUMENT_CHARS


def test_long_strings_are_cleared_inside_nested_arguments():
    nested = call("w0", "write_files", files=[{"path": "a.py", "content": CODE}], options={"dry": True})
    exchange = (turn(nested), ok("w0"), *runs(1))

    seen = clear_old_tool_results(exchange, 1)

    assert seen[0].tool_calls[0].to_dict()["arguments"] == {
        "files": [{"path": "a.py", "content": f"[cleared: {len(CODE)} characters]"}],
        "options": {"dry": True},
    }


def test_an_old_failure_stays_a_failure_without_its_details():
    failure = ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR, message="exit 137", retryable=True, details={"stderr": "x" * 5000}
    )
    failed = Message.from_tool_result(ToolResult.failed("f0", failure))
    exchange = (turn(call("f0", code=CODE)), failed, *runs(1))

    seen = clear_old_tool_results(exchange, 1)

    assert seen[1].tool_result.failure == ToolFailure(
        kind=ToolFailureKind.TOOL_ERROR, message="exit 137", retryable=True
    )
    assert seen[1].is_error


def test_skill_results_are_neither_counted_nor_cleared():
    exchange = (turn(call("s0", SKILL_LOAD, name="mining")), ok("s0", instructions="Mine."), *runs(3))

    seen = clear_old_tool_results(exchange, 2)

    assert outputs(seen) == {
        "s0": {"instructions": "Mine."},
        "c0": STUB,
        "c1": {"stdout": "out c1"},
        "c2": {"stdout": "out c2"},
    }


def test_only_the_newest_successful_load_of_a_skill_file_stays():
    refused = ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="No skill is named 'minng'")
    exchange = (
        turn(call("s0", SKILL_LOAD, name="mining"), call("s1", SKILL_LOAD, name="mining", file="ref.md")),
        ok("s0", instructions="Mine v1."),
        ok("s1", content="ref"),
        turn(call("s2", SKILL_LOAD, name="mining")),
        ok("s2", instructions="Mine v1."),
        turn(call("s3", SKILL_LOAD, name="minng")),
        Message.from_tool_result(ToolResult.failed("s3", refused)),
    )

    seen = clear_old_tool_results(exchange, 5)

    assert outputs(seen) == {
        "s0": STUB, "s1": {"content": "ref"}, "s2": {"instructions": "Mine v1."}, "s3": None
    }
    assert seen[-1] == exchange[-1]


def load(call_id: str, name: str) -> tuple[Message, ...]:
    """One ``skill_load`` round of the skill ``name``, with its result."""
    return turn(call(call_id, SKILL_LOAD, name=name)), ok(call_id, instructions=name)


def code_run(call_id: str) -> tuple[Message, ...]:
    return turn(call(call_id, code=CODE)), ok(call_id)


def test_with_a_skill_limit_only_the_newest_skill_reads_stay():
    exchange = (
        *load("s0", "alpha"), *load("s1", "beta"), *runs(1), *load("s2", "gamma"), *load("s3", "beta")
    )

    seen = clear_old_tool_results(exchange, 5, keep_skills=2)

    assert outputs(seen) == {
        "s0": STUB,
        "s1": STUB,
        "c0": {"stdout": "out c0"},
        "s2": {"instructions": "gamma"},
        "s3": {"instructions": "beta"},
    }


def test_without_a_summary_the_request_keeps_every_skill_read():
    exchange = (*load("s0", "alpha"), *load("s1", "beta"), *load("s2", "gamma"), *runs(6))

    seen = request_exchange(exchange, 0, 5)

    assert seen == clear_old_tool_results(exchange, 5)
    assert [outputs(seen)[call_id] for call_id in ("s0", "s1", "s2")] == [
        {"instructions": "alpha"}, {"instructions": "beta"}, {"instructions": "gamma"}
    ]


def test_after_a_summary_the_two_newest_skill_reads_come_back_and_older_ones_go():
    summarized = (*load("s0", "alpha"), *load("s1", "beta"), *runs(2), *load("s2", "gamma"))
    exchange = (*summarized, *code_run("t0"))

    seen = request_exchange(exchange, len(summarized), 5)

    assert seen == (
        Message(role=Role.ASSISTANT, tool_calls=(call("s1", SKILL_LOAD, name="beta"),)),
        summarized[3],
        Message(role=Role.ASSISTANT, tool_calls=(call("s2", SKILL_LOAD, name="gamma"),)),
        summarized[-1],
        *exchange[len(summarized):],
    )
    assert pending_tool_calls(seen) == ()


def test_after_a_summary_a_newer_read_in_the_kept_exchange_replaces_the_summarized_one():
    summarized = (*load("s0", "alpha"), *load("s1", "beta"), *runs(1))
    tail = (*load("s2", "beta"), *code_run("t0"))

    seen = request_exchange((*summarized, *tail), len(summarized), 5)

    assert seen == (
        Message(role=Role.ASSISTANT, tool_calls=(call("s0", SKILL_LOAD, name="alpha"),)),
        summarized[1],
        *tail,
    )


def test_every_agent_keeps_five_tool_results_by_default():
    limits = ExecutionLimits(
        max_model_turns=1,
        max_tool_calls=1,
        max_handoffs=0,
        max_context_tokens=4096,
        context_reserve_tokens=64,
        model_timeout_seconds=5,
        tool_timeout_seconds=5,
        invocation_timeout_seconds=30,
    )

    assert limits.keep_tool_results == 5
    assert limits.clear_tool_results_at == 50_000
    with pytest.raises(ValidationError):
        replace(limits, clear_tool_results_at=-1)


def test_parallel_calls_in_one_turn_are_cleared_one_by_one():
    exchange = (
        turn(call("a", code=CODE), call("b", code="print(2)")),
        ok("a"),
        ok("b"),
        *runs(1),
    )

    seen = clear_old_tool_results(exchange, 2)

    assert outputs(seen) == {"a": STUB, "b": {"stdout": "out b"}, "c0": {"stdout": "out c0"}}
    assert [tool.arguments["code"] for tool in seen[0].tool_calls] == [
        f"[cleared: {len(CODE)} characters]",
        "print(2)",
    ]


def test_a_turn_with_a_provider_continuation_keeps_its_arguments():
    model = ModelRef(provider="test", name="model")
    continuation = ProviderContinuation(model=model, payload={"signed": "x"})
    exchange = (turn(call("k0", code=CODE), continuation=continuation), ok("k0"), *runs(1))

    seen = clear_old_tool_results(exchange, 1)

    assert seen[0] == exchange[0]
    assert outputs(seen)["k0"] == STUB


def test_unparsed_long_arguments_are_cleared_as_text():
    broken = ToolCall(
        call_id="b0",
        name="run_code",
        arguments=None,
        raw_arguments="{" + CODE,
        parse_error="invalid_arguments_json",
    )
    failure = ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="invalid_arguments_json")
    exchange = (turn(broken), Message.from_tool_result(ToolResult.failed("b0", failure)), *runs(1))

    seen = clear_old_tool_results(exchange, 1)

    assert seen[0].tool_calls[0].raw_arguments == f"[cleared: {len(CODE) + 1} characters]"


def test_the_builder_sends_the_cleared_view_and_leaves_the_stored_exchange_whole():
    limits = ExecutionLimits(
        max_model_turns=10,
        max_tool_calls=10,
        max_handoffs=0,
        max_context_tokens=4096,
        context_reserve_tokens=64,
        model_timeout_seconds=5,
        tool_timeout_seconds=5,
        invocation_timeout_seconds=30,
        keep_tool_results=1,
        clear_tool_results_at=0,
    )
    definition = AgentDefinition(
        ref=AgentRef(name="supervisor", version="1"),
        instructions="Supervise.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=256),
        limits=limits,
    )
    exchange = runs(2)
    context = ContextInput(definition=definition, task={"plan_id": "p1"}, exchange=exchange)
    builder = ContextBuilder(
        ToolDispatcher(ToolRegistry()), ModelCapabilities(max_context_tokens=4096, max_output_tokens=256)
    )

    request = builder.build(context)

    assert [message.role for message in request.messages[:2]] == [Role.SYSTEM, Role.USER]
    assert outputs(request.messages) == {"c0": STUB, "c1": {"stdout": "out c1"}}
    assert context.exchange == exchange
    unlimited = replace(definition, limits=replace(limits, keep_tool_results=None))
    whole = builder.build(replace(context, definition=unlimited))
    assert outputs(whole.messages) == outputs(exchange)


def whole(exchange: tuple[Message, ...]) -> list[str]:
    """The call ids whose results are whole, oldest first."""
    return [call_id for call_id, output in outputs(exchange).items() if output != STUB]


def test_results_stay_whole_until_the_exchange_passes_the_threshold():
    exchange = runs(8)

    assert clear_old_tool_results(exchange, 5, clear_at=10**9) is exchange


def test_past_the_threshold_every_result_but_the_newest_is_cleared_in_one_go():
    # a step is about 860 tokens, so the two kept whole and a new one soon pass 3,000 again
    requests = [clear_old_tool_results(runs(count), 2, clear_at=3000) for count in range(1, 15)]

    clears = []  # the steps whose request cleared: it does not extend the request before it
    for step, (previous, request) in enumerate(zip(requests, requests[1:]), start=2):
        if request[: len(previous)] != previous:  # past this prefix the provider's cache is lost
            clears.append(step)
            assert len(whole(request)) == 2  # one batch: only the newest two stay whole
    assert clears, "the threshold was passed"
    assert all(later - earlier >= 2 for earlier, later in zip(clears, clears[1:]))  # each clears two or more
    assert len(clears) <= len(requests) // 2


def test_the_builder_clears_at_the_agents_threshold_at_most_half_the_input_budget():
    limits = ExecutionLimits(
        max_model_turns=10,
        max_tool_calls=10,
        max_handoffs=0,
        max_context_tokens=4096,  # less 256 output and 64 reserved: half the input budget is 1888
        context_reserve_tokens=64,
        model_timeout_seconds=5,
        tool_timeout_seconds=5,
        invocation_timeout_seconds=30,
        keep_tool_results=1,
    )
    definition = AgentDefinition(
        ref=AgentRef(name="supervisor", version="1"),
        instructions="Supervise.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=256),
        limits=limits,
    )
    builder = ContextBuilder(
        ToolDispatcher(ToolRegistry()), ModelCapabilities(max_context_tokens=4096, max_output_tokens=256)
    )

    def sent(count: int) -> dict[str, object]:
        context = ContextInput(definition=definition, task={}, exchange=runs(count))
        return outputs(builder.build(context).messages)

    assert STUB not in sent(2).values()  # about 1,600 tokens: under the 50,000 default, capped at 1,888
    assert sent(3) == {"c0": STUB, "c1": STUB, "c2": {"stdout": "out c2"}}
