# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A run's requests carry a long tool result as its summary once the agent has read it whole,
keep every skill read until compaction and, after it, the skills its summary names; the run's
stored exchange is never changed."""

import asyncio
import json
import logging
from dataclasses import replace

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
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import ProviderError, ValidationError
from khai.core.llm.retry import RetryPolicy
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.context import ContextBuilder, ContextInput
from khai.harness.context.tool_results import (
    CLEARED,
    LONG_ARGUMENT_CHARS,
    RESULT_SUMMARY_INSTRUCTIONS,
    SUMMARIZED,
    loaded_skills,
    long_result,
    request_exchange,
    summarize_result,
    tokens,
)
from khai.harness.skills import SKILL_LOAD
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect, ToolRegistry

MODEL = ModelRef(provider="test", name="model")
LONG = "x" * 12_000  # about 3,000 tokens: over the 2,000 default
LIMITS = ExecutionLimits(
    max_model_turns=10,
    max_tool_calls=10,
    max_handoffs=0,
    max_context_tokens=64_000,
    context_reserve_tokens=64,
    model_timeout_seconds=5,
    tool_timeout_seconds=5,
    invocation_timeout_seconds=30,
)
DEFINITION = AgentDefinition(
    ref=AgentRef(name="supervisor", version="1"),
    instructions="Supervise.",
    instruction_role=Role.SYSTEM,
    model=AgentModelConfig(model=MODEL, max_output_tokens=256),
    limits=LIMITS,
    allowed_tools=(ToolRef(name="run_code", version="1"),),
)
CAPABILITIES = ModelCapabilities(max_context_tokens=64_000, max_output_tokens=256, supports_tools=True)
NO_RETRIES = RetryPolicy(max_retries=0)


def turn(*calls: ToolCall) -> Message:
    return Message(role=Role.ASSISTANT, tool_calls=calls, finish_reason=FinishReason.TOOL_USE)


def call(call_id: str, tool: str = "run_code", **arguments) -> ToolCall:
    return ToolCall(call_id=call_id, name=tool, arguments=arguments)


def ok(call_id: str, **output) -> Message:
    return Message.from_tool_result(ToolResult.succeeded(call_id, output or {"stdout": f"out {call_id}"}))


def skill(call_id: str, name: str, file: str | None = None) -> tuple[Message, Message]:
    arguments = {"name": name, **({"file": file} if file else {})}
    return turn(call(call_id, SKILL_LOAD, **arguments)), ok(call_id, skill=name, instructions=f"{name} steps")


def several(call_id: str, *names: str) -> tuple[Message, Message]:
    """A read of several skills in one call."""
    skills = [{"skill": name, "instructions": f"{name} steps"} for name in names]
    return turn(call(call_id, SKILL_LOAD, names=list(names))), ok(call_id, skills=skills)


def outputs(messages) -> dict[str, object]:
    """Each result's output as plain JSON (None for a failure), by call id."""
    return {
        message.tool_result.call_id: message.tool_result.to_dict()["output"]
        for message in messages
        if message.tool_result is not None
    }


def summary_of(text: str) -> dict[str, str]:
    return {"summary": text, "note": SUMMARIZED}


def logged(caplog, event: str):
    """The one record of ``event``."""
    (record,) = [record for record in caplog.records if record.getMessage() == event]
    return record


def test_results_without_a_summary_stay_whole_however_long():
    exchange = (turn(call("c0")), ok("c0", stdout=LONG), turn(call("c1")), ok("c1"))

    assert request_exchange(exchange) == exchange
    assert request_exchange(exchange, summaries={"other": "s"}) == exchange


def test_a_summarized_result_is_carried_as_its_summary_once_the_agent_has_read_it():
    exchange = (turn(call("c0")), ok("c0", stdout=LONG), turn(call("c1")), ok("c1", stdout=LONG))

    seen = request_exchange(exchange, summaries={"c0": "c0 printed 12 rows", "c1": "c1 printed 3 rows"})

    # c1 came after the last assistant message: the agent has not read it yet
    assert outputs(seen) == {"c0": summary_of("c0 printed 12 rows"), "c1": {"stdout": LONG}}
    assert seen[0] == exchange[0] and seen[2] == exchange[2]  # calls are unchanged


def test_process_summary_preserves_exact_receipt_and_cursor():
    handle = "1" * 20 + "-" + "a" * 32
    receipt = {
        "handle": handle, "next_cursor": 4096, "state": "running", "gap": True,
        "target": "a100-1", "environment": "deploy",
    }
    exchange = (
        turn(call("start", "exec_bash", approval_id="b" * 32, request_id="job")),
        ok("start", **receipt, events=[{"stream": "stdout", "text": LONG}]),
        turn(call("list", "exec_bash", process={})), ok("list"),
    )
    result = request_exchange(exchange, summaries={"start": "verbose output"})[1].tool_result.output
    assert result == {**receipt, "summary": "verbose output", "note": SUMMARIZED}


def test_summarized_discovery_retains_cursor_without_copying_probe_data():
    exchange = (
        turn(call("devices", "execution_environments")),
        ok("devices", targets={"thor": {"runtime": LONG}}, next_cursor=8),
        turn(call("more", "execution_environments", cursor=8)), ok("more"),
    )
    seen = outputs(request_exchange(exchange, summaries={"devices": "eight GPUs"}))
    assert seen["devices"] == {**summary_of("eight GPUs"), "next_cursor": 8}


def test_worker_summary_keeps_exact_approval_and_artifact_references_only():
    approval, manifest, artifact_id = "a" * 32, "b" * 64, "c" * 64
    exchange = (
        turn(call("a", "exec_bash", target="thor", argv=["check"])),
        ok("a", approval_id=approval, manifest_sha256=manifest, target="thor", environment="deploy"),
        turn(call("b", "exec_bash")), ok(
            "b", manifest_sha256=manifest, job_id="d" * 32, stdout=LONG,
            artifacts=[{"name": "weights.onnx", "artifact_id": artifact_id, "ignored": LONG}],
        ),
        turn(call("c", "execution_environments")), ok("c"),
    )
    seen = outputs(request_exchange(exchange, summaries={"a": "pending", "b": "published"}))
    assert seen["a"]["approval_id"] == approval
    assert seen["a"]["target"] == "thor" and seen["a"]["environment"] == "deploy"
    assert seen["b"]["manifest_sha256"] == manifest and seen["b"]["job_id"] == "d" * 32
    assert list(seen["b"]["artifacts"]) == [{"name": "weights.onnx", "artifact_id": artifact_id}]


def test_only_a_long_successful_result_that_is_not_a_skill_read_is_summarized():
    long, short = ToolResult.succeeded("c", {"stdout": LONG}), ToolResult.succeeded("c", {"stdout": "4"})
    failure = ToolResult.failed("c", ToolFailure(kind=ToolFailureKind.TOOL_ERROR, message=LONG))
    size = tokens(Message.from_tool_result(long))

    assert long_result(call("c"), long, 2_000)
    assert not long_result(call("c"), long, size)  # at the limit is not over it
    assert not long_result(call("c"), short, 2_000)
    assert not long_result(call("c"), failure, 2_000)
    assert not long_result(call("c", SKILL_LOAD, name="big"), long, 2_000)
    assert not long_result(call("c"), long, None)


def test_an_older_copy_of_a_skill_file_loaded_again_is_a_stub():
    exchange = (
        *skill("s1", "alpha"),
        *skill("s2", "beta"),
        *skill("s3", "alpha"),
        *skill("s4", "alpha", file="reference.md"),
    )

    seen = outputs(request_exchange(exchange))

    assert seen["s1"] == {"cleared": CLEARED}
    whole = [call_id for call_id, output in seen.items() if output != {"cleared": CLEARED}]
    assert whole == ["s2", "s3", "s4"]


def test_after_compaction_the_skills_the_summary_names_come_back_first_as_they_were_read():
    summarized = (
        *skill("s1", "alpha"),
        *skill("s2", "beta"),
        *skill("s3", "alpha", file="reference.md"),
        turn(call("c0")),
        ok("c0"),
        *skill("s5", "gamma"),
    )
    tail = (turn(call("c1")), ok("c1"), *skill("s7", "beta"))

    seen = request_exchange((*summarized, *tail), len(summarized), ("alpha", "beta"))

    # alpha's two files, oldest first; beta is read again after the summary; gamma is not named
    calls = [message.tool_calls[0].call_id for message in seen if message.tool_calls]
    assert calls == ["s1", "s3", "c1", "s7"]
    assert seen[0].role is Role.ASSISTANT and not seen[0].content
    assert seen[1] == summarized[1] and seen[3] == summarized[5]
    assert seen[4:] == tail
    assert request_exchange((*summarized, *tail), len(summarized)) == tail  # names nothing: nothing back


def test_a_read_of_several_skills_is_a_stub_once_all_of_them_are_loaded_again():
    exchange = (*several("s1", "alpha", "beta"), *skill("s2", "alpha"))

    assert outputs(request_exchange(exchange))["s1"] != {"cleared": CLEARED}  # beta is only there
    again = outputs(request_exchange((*exchange, *several("s3", "beta", "gamma"))))
    assert again["s1"] == {"cleared": CLEARED}
    assert again["s2"] == {"skill": "alpha", "instructions": "alpha steps"}


def test_after_compaction_a_read_of_several_skills_brings_back_the_needed_ones_alone():
    summarized = (*several("s1", "alpha", "beta", "gamma"), *skill("s2", "beta"), turn(call("c0")), ok("c0"))
    tail = (turn(call("c1")), ok("c1"))

    def back(*skills, tail=tail):
        seen = request_exchange((*summarized, *tail), len(summarized), skills)
        assert seen[len(seen) - len(tail) :] == tail
        return seen[: len(seen) - len(tail)]

    both = back("gamma", "alpha")
    assert dict(both[0].tool_calls[0].to_dict()["arguments"]) == {"names": ["alpha", "gamma"]}
    assert [one["skill"] for one in outputs(both)["s1"]["skills"]] == ["alpha", "gamma"]
    every = back("alpha", "beta", "gamma")
    assert outputs(every) == {**outputs(both), "s2": outputs(summarized)["s2"]}  # the newer copy of beta
    assert back("alpha", tail=(*tail, *skill("s9", "alpha"))) == ()


def test_after_compaction_a_read_of_several_skills_that_are_all_needed_comes_back_as_it_was():
    summarized = (*several("s1", "alpha", "beta"), turn(call("c0")), ok("c0"))
    tail = (turn(call("c1")), ok("c1"))
    seen = request_exchange((*summarized, *tail), len(summarized), ("beta", "alpha"))
    assert (seen[0].tool_calls, *seen[1:]) == (summarized[0].tool_calls, summarized[1], *tail)


def test_loaded_skills_are_named_once_in_the_order_first_read():
    failed = (
        turn(call("s4", SKILL_LOAD, name="gamma")),
        Message.from_tool_result(
            ToolResult.failed("s4", ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="no skill"))
        ),
    )
    messages = (*skill("s1", "beta"), *skill("s2", "alpha"), *skill("s3", "beta", file="ref.md"), *failed)

    assert loaded_skills(messages) == ("beta", "alpha")
    assert loaded_skills((*messages, *several("s5", "delta", "alpha"))) == ("beta", "alpha", "delta")


class SummaryModel:
    """Answers each summary request with ``reply`` (a turn, or an error to raise)."""

    def __init__(self, reply, delay: float = 0):
        self.reply, self.delay, self.requests = reply, delay, []

    async def generate(self, request):
        self.requests.append(request)
        await asyncio.sleep(self.delay)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_a_long_result_is_summarized_by_the_agents_own_model_and_logged_without_content(caplog):
    model = SummaryModel(
        LLMTurn(
            text="Counted 560 images in /data/px.",
            finish_reason=FinishReason.END_TURN,
            usage=TokenUsage(input_tokens=3_100, output_tokens=12),
        )
    )
    script = "print(1)\n" * 500
    result = ToolResult.succeeded("c1", {"exit_code": 0, "stdout": LONG})

    with caplog.at_level(logging.INFO, logger="khai.harness.context.tool_results"):
        summary = asyncio.run(
            summarize_result(model, DEFINITION, call("c1", script=script), result, NO_RETRIES)
        )

    assert summary == "Counted 560 images in /data/px."
    (request,) = model.requests
    assert request.model == replace(DEFINITION.model, thinking=False)  # a summary needs no reasoning
    assert request.messages[0].role is Role.SYSTEM
    assert request.messages[0].content == RESULT_SUMMARY_INSTRUCTIONS
    sent = json.loads(request.messages[1].content)
    assert sent["tool"] == "run_code" and sent["result"] == {"exit_code": 0, "stdout": LONG}
    assert sent["arguments"]["script"] == (
        script[:LONG_ARGUMENT_CHARS] + f"[... {len(script) - LONG_ARGUMENT_CHARS} more characters]"
    )
    fields = logged(caplog, "context.result_summarized").khai_event_fields
    assert fields["tool"] == "run_code" and fields["result_tokens"] > fields["summary_tokens"]
    assert fields["input_tokens"] == 3_100 and fields["output_tokens"] == 12
    assert "560" not in json.dumps(fields) and "xxxx" not in json.dumps(fields)


@pytest.mark.parametrize(
    "reply, code, ended",
    [
        (ProviderError("provider_http_error", "500"), "provider_http_error", None),
        (
            LLMTurn(text="Counted", finish_reason=FinishReason.MAX_TOKENS, provider_finish_reason="length"),
            "invalid_result_summary",
            {"finish_reason": "max_tokens", "provider_finish_reason": "length", "text_chars": 7},
        ),
        (
            LLMTurn(text=" ", finish_reason=FinishReason.END_TURN),
            "invalid_result_summary",
            {"finish_reason": "end_turn", "tool_calls": 0, "text_chars": 1},
        ),
        (
            LLMTurn(text="y" * 20_000, finish_reason=FinishReason.END_TURN),
            "invalid_result_summary",
            {"finish_reason": "end_turn", "text_chars": 20_000},
        ),
    ],
)
def test_a_failed_or_no_shorter_summary_leaves_the_result_whole_and_logs_why(caplog, reply, code, ended):
    result = ToolResult.succeeded("c1", {"stdout": LONG})

    with caplog.at_level(logging.WARNING, logger="khai.harness.context.tool_results"):
        summary = asyncio.run(
            summarize_result(SummaryModel(reply), DEFINITION, call("c1"), result, NO_RETRIES)
        )

    assert summary is None
    fields = logged(caplog, "context.result_summary_failed").khai_event_fields
    assert fields["error_code"] == code and fields["reason"]
    if ended is None:  # no reply came back: nothing to say about how it ended
        assert "finish_reason" not in fields
    else:
        assert ended.items() <= fields.items()
        assert "yyyy" not in json.dumps(fields)


def test_a_summary_call_past_the_agents_model_timeout_leaves_the_result_whole(caplog):
    definition = replace(DEFINITION, limits=replace(LIMITS, model_timeout_seconds=0.01))
    model = SummaryModel(LLMTurn(text="late", finish_reason=FinishReason.END_TURN), delay=1)
    result = ToolResult.succeeded("c1", {"stdout": LONG})

    with caplog.at_level(logging.WARNING, logger="khai.harness.context.tool_results"):
        summary = asyncio.run(summarize_result(model, definition, call("c1"), result, NO_RETRIES))

    assert summary is None
    failed = logged(caplog, "context.result_summary_failed")
    assert failed.khai_event_fields["error_code"] == "result_summary_timeout"


class AgentModel:
    """Asks for ``run_code`` ``calls`` times (step 1, 2, ...), then answers; each summary request
    gets ``summary``, once ``release`` is set when one is given."""

    def __init__(self, calls: int, release: asyncio.Event | None = None, step: int | None = None):
        self.calls, self.summary, self.release, self.step = calls, "c1 printed 12,000 x", release, step
        self.agent_requests, self.summary_requests, self.cancelled = [], [], False

    async def generate(self, request):
        if request.messages[0].content == RESULT_SUMMARY_INSTRUCTIONS:
            self.summary_requests.append(request)
            try:
                if self.release is not None:
                    await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            return LLMTurn(text=self.summary, finish_reason=FinishReason.END_TURN)
        self.agent_requests.append(request)
        if len(self.agent_requests) <= self.calls:
            number = len(self.agent_requests)
            return LLMTurn(
                text="",
                finish_reason=FinishReason.TOOL_USE,
                tool_calls=(
                    ToolCall(call_id=f"c{number}", name="run_code", arguments={"step": self.step or number}),
                ),
            )
        return LLMTurn(text="Done", finish_reason=FinishReason.END_TURN)


def run_code_builder(stdout_by_step: dict[int, str]) -> ContextBuilder:
    async def handler(arguments, context):
        return {"stdout": stdout_by_step.get(arguments["step"], "short")}

    binding = BoundTool(
        definition=ToolDefinition(
            name="run_code",
            version="1",
            description="Run code",
            input_schema={
                "type": "object",
                "properties": {"step": {"type": "integer"}},
                "required": ["step"],
                "additionalProperties": False,
            },
        ),
        handler=handler,
        effect=ToolEffect.READ_ONLY,
    )
    return ContextBuilder(ToolDispatcher(ToolRegistry((binding,))), CAPABILITIES)


def test_the_loop_shows_a_long_result_whole_once_then_carries_its_summary():
    model = AgentModel(calls=2)

    async def scenario():
        context = ContextInput(definition=DEFINITION, task={"plan_id": "p1"})
        builder = run_code_builder({1: LONG})
        return await run_tool_loop(model, builder, context, ToolContext(owner="o", invocation_id="i"))

    result = asyncio.run(scenario())

    assert len(model.summary_requests) == 1  # c2's result is short
    first_read, after = (outputs(request.messages) for request in model.agent_requests[1:])
    assert first_read == {"c1": {"stdout": LONG}}
    assert after == {"c1": summary_of("c1 printed 12,000 x"), "c2": {"stdout": "short"}}
    assert outputs(result.exchange) == {"c1": {"stdout": LONG}, "c2": {"stdout": "short"}}
    assert result.checkpoint.result_summaries == {"c1": "c1 printed 12,000 x"}
    assert result.checkpoint.to_state()["result_summaries"] == {"c1": "c1 printed 12,000 x"}


def test_the_same_long_result_returned_again_in_a_run_reuses_its_summary(caplog):
    """On Dec 13 the CV agent read the same 13k-token ``model`` result twice in one run and each was
    summarized again (34 s and 40 s on Qwen): the same call returning the same result in a run is
    summarized once."""
    model = AgentModel(calls=3, step=1)  # c1, c2 and c3 all run step 1

    async def scenario():
        context = ContextInput(definition=DEFINITION, task={"plan_id": "p1"})
        builder = run_code_builder({1: LONG})
        return await run_tool_loop(model, builder, context, ToolContext(owner="o", invocation_id="i"))

    with caplog.at_level(logging.INFO, logger="khai.harness.tools.loop"):
        result = asyncio.run(scenario())

    assert len(model.summary_requests) == 1
    summary = "c1 printed 12,000 x"
    assert result.checkpoint.result_summaries == {"c1": summary, "c2": summary}  # c3: read by the answer
    reused = [record for record in caplog.records if record.getMessage() == "context.result_summary_reused"]
    assert [record.khai_event_fields["tool"] for record in reused] == ["run_code", "run_code"]


def test_a_summary_still_running_when_the_run_ends_is_cancelled():
    async def scenario():
        model = AgentModel(calls=1, release=asyncio.Event())  # its summary never finishes
        context = ContextInput(definition=DEFINITION, task={"plan_id": "p1"})
        builder = run_code_builder({1: LONG})
        result = await run_tool_loop(model, builder, context, ToolContext(owner="o", invocation_id="i"))
        await asyncio.sleep(0)  # let the cancelled summary task run its cleanup
        return model, result

    model, result = asyncio.run(scenario())

    assert result.turn.text == "Done"
    assert len(model.summary_requests) == 1 and model.cancelled
    assert result.checkpoint.result_summaries == {}


def test_the_builder_sends_summaries_and_leaves_the_stored_exchange_whole():
    exchange = (turn(call("c0")), ok("c0", stdout=LONG), turn(call("c1")), ok("c1", stdout=LONG))
    context = ContextInput(
        definition=DEFINITION, task={"plan_id": "p1"}, exchange=exchange, result_summaries={"c0": "short"}
    )
    request = run_code_builder({}).build(context)

    assert [message.role for message in request.messages[:2]] == [Role.SYSTEM, Role.USER]
    assert outputs(request.messages) == {"c0": summary_of("short"), "c1": {"stdout": LONG}}
    assert context.exchange == exchange


def test_every_agent_summarizes_results_over_2000_tokens_by_default():
    assert LIMITS.long_tool_result_tokens == 2_000
    assert replace(LIMITS, long_tool_result_tokens=None).long_tool_result_tokens is None
    with pytest.raises(ValidationError):
        replace(LIMITS, long_tool_result_tokens=0)
