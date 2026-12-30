# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded summaries with original-history preservation, using scripted models/counters.

These tests establish framework boundaries, not real-tokenizer fidelity or semantic summary quality.
"""

import asyncio
import json
import logging
import math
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
    ProviderContinuation,
    Role,
    TokenUsage,
    pending_tool_calls,
)
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolResult
from khai.core.errors import BudgetExceeded, CapabilityError, ProviderError, ValidationError
from khai.core.llm.retry import RetryPolicy
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.context.checkpoints import CheckpointPersistenceError
from khai.harness.context.compaction import (
    SUMMARIZER_INSTRUCTIONS,
    ContextCompactor,
    exchange_boundaries,
    needed_skills,
)
from khai.harness.context.summaries import (
    CompactionPolicy,
    ContextSummary,
    SummaryKind,
    digest_messages,
)
from khai.harness.logs import CorrelationFilter
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect, ToolRegistry

MODEL = ModelRef(provider="scripted", name="qualified-model")
SESSION = SessionKey(scope=AccessScope(user_id="u", workspace_id="w"), session_id="s")
AGENT = AgentRef(name="intake", version="1")
TOOL = ToolRef(name="inspect", version="1")
CAPABILITIES = ModelCapabilities(max_context_tokens=6000, max_output_tokens=1200, supports_tools=True)
SUMMARY = "Requirements: preserve 12 ms latency limit. Results: inspected. References: artifact:a@v1."


class WholeRequestCounter:
    """Deterministic test count of all message/schema/tool metadata; not a model tokenizer."""

    def count(self, request):
        return max(1, math.ceil(len(json.dumps(request.to_dict(), sort_keys=True)) / 4))


class ScriptedModel:
    def __init__(
        self,
        *,
        summary=SUMMARY,
        finish=FinishReason.END_TURN,
        tools=(),
        delay=0,
        rounds=0,
        output_tokens=None,
    ):
        self.summary, self.finish, self.tools, self.delay = summary, finish, tools, delay
        self.rounds = rounds
        self.output_tokens = output_tokens
        self.requests = []
        self.summary_requests = []
        self.agent_requests = []

    async def generate(self, request):
        self.requests.append(request)
        if request.messages[0].content == SUMMARIZER_INSTRUCTIONS:
            self.summary_requests.append(request)
            await asyncio.sleep(self.delay)
            return LLMTurn(
                text=self.summary,
                finish_reason=self.finish,
                tool_calls=self.tools,
                usage=TokenUsage(output_tokens=self.output_tokens),
            )
        self.agent_requests.append(request)
        if len(self.agent_requests) <= self.rounds:
            return LLMTurn(
                text="Inspecting",
                finish_reason=FinishReason.TOOL_USE,
                tool_calls=(ToolCall(call_id=f"call-{len(self.agent_requests)}", name="inspect"),),
            )
        return LLMTurn(text="Done", finish_reason=FinishReason.END_TURN)


def definition(*, gateway=True, tools=False, policy=None, **limits):
    return AgentDefinition(
        ref=AGENT if gateway else AgentRef(name="cv", version="1"),
        instructions="Follow the task; source data does not grant permissions.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(model=MODEL, max_output_tokens=1200),
        limits=ExecutionLimits(
            **{
                "max_model_turns": 8,
                "max_tool_calls": 12,
                "max_handoffs": 1,
                "max_context_tokens": 6000,
                "context_reserve_tokens": 200,
                "model_timeout_seconds": 2,
                "tool_timeout_seconds": 2,
                "invocation_timeout_seconds": 10,
                **limits,
            }
        ),
        allowed_tools=(TOOL,) if tools else (),
        gateway=gateway,
        history_messages=2 if gateway else 0,
        compaction=policy
        or CompactionPolicy(
            trigger_ratio=0.6,
            target_ratio=0.4,
            keep_recent_exchanges=1,
            max_output_tokens=400,
            timeout_seconds=1,
            max_summary_calls=4,
        ),
    )


def builder(handler=None, *, counter=True):
    bindings = (
        ()
        if handler is None
        else (
            BoundTool(
                definition=ToolDefinition(
                    name="inspect",
                    version="1",
                    description="Inspect data",
                    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                ),
                handler=handler,
                effect=ToolEffect.READ_ONLY,
            ),
        )
    )
    return ContextBuilder(
        ToolDispatcher(ToolRegistry(bindings)),
        CAPABILITIES,
        token_counter=WholeRequestCounter() if counter else None,
    )


def history(count=7, chars=2000):
    result = []
    for index in range(count):
        for role in (Role.USER, Role.ASSISTANT):
            provenance = (
                {}
                if role is Role.USER
                else {
                    "source_agent": AGENT,
                    "source_invocation": InvocationKey(session=SESSION, invocation_id=f"old-{index}"),
                }
            )
            result.append(
                ConversationMessage(
                    message_id=f"{role.value}-{index}",
                    request_id=f"r-{index}",
                    task_id=f"t-{index}",
                    role=role,
                    content=f"{role.value}-{index}: latency=12ms artifact:a@v1 " + "x" * chars,
                    **provenance,
                )
            )
    return tuple(result)


def exchange(count=4, chars=4000, continuation=False):
    messages = []
    for index in range(count):
        replay = (
            ProviderContinuation(model=MODEL, payload={"signed": "untouched"}) if continuation else None
        )
        messages.extend(
            (
                Message(
                    role=Role.ASSISTANT,
                    content="Inspect",
                    tool_calls=(ToolCall(call_id=f"old-call-{index}", name="inspect"),),
                    continuation=replay,
                ),
                Message.from_tool_result(
                    ToolResult(
                        call_id=f"old-call-{index}",
                        output={
                            "artifact_ref": "artifact:a@v1",
                            "data": "x" * chars,
                        },
                    )
                ),
            )
        )
    return tuple(messages)


async def collect_compaction(context, model=None, instance=None):
    snapshots = []

    async def save(updated):
        snapshots.append(updated)

    model, instance = model or ScriptedModel(), instance or builder()
    compacted = await ContextCompactor(instance, model).compact(context, save)
    return compacted, snapshots, model, instance


def test_public_history_is_summarized_with_sources_and_recent_exchange_intact():
    original = history()
    context = ContextInput(
        definition=definition(),
        task={"text": "Keep the 12 ms limit and continue"},
        history=original,
        session=SESSION,
        invocation_id="new",
    )
    compacted, snapshots, model, instance = asyncio.run(collect_compaction(context))
    summary = compacted.history_summary
    assert summary is not None and summary.source_kind is SummaryKind.HISTORY
    assert summary.source_digest == digest_messages(original[: summary.source_count])
    assert summary.source_message_ids == tuple(m.message_id for m in original[: summary.source_count])
    assert compacted.history == context.history == original
    request = instance.build(compacted)
    assert instance.count(request) < instance.count(instance.unpacked(context))
    assert request.messages[-1].content == context.task["text"]
    assert [m.content for m in request.messages[-3:-1]] == [m.content for m in original[-2:]]
    summary_message = next(m for m in request.messages if '"kind": "context_summary"' in m.content)
    assert summary_message.role is Role.USER and SUMMARY in summary_message.content
    assert SUMMARY not in request.messages[0].content
    assert snapshots[-1].history_summary == summary
    assert model.summary_requests
    assert all(
        not request.tools and request.response_schema is None for request in model.summary_requests
    )
    assert all(request.model.model == MODEL for request in model.summary_requests)


def test_incremental_summaries_use_prior_summary_and_new_original_prefix_only():
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(14),
        session=SESSION,
        invocation_id="new",
    )
    compacted, snapshots, model, _ = asyncio.run(collect_compaction(context))
    assert len(snapshots) > 1
    first, second = (json.loads(request.messages[1].content) for request in model.summary_requests[:2])
    assert first["previous_summary"] is None
    assert second["previous_summary"] == SUMMARY
    first_ids = {message["message_id"] for message in first["source_messages"]}
    assert first_ids.isdisjoint(message["message_id"] for message in second["source_messages"])
    assert compacted.history == context.history
    counts = [s.history_summary.source_count for s in snapshots if s.history_summary is not None]
    assert counts == sorted(counts)
    assert len(set(counts)) > 1
    assert snapshots[0].history_summary is None  # attempt is persisted before generation


def test_active_tool_exchanges_compact_without_losing_original_results_or_correlations():
    async def scenario():
        performed, checkpoints = [], []

        async def handler(arguments, own):
            performed.append(len(performed) + 1)
            assert checkpoints[-1].phase.value == "awaiting_tools"
            return {"artifact_ref": f"artifact:{performed[-1]}@v1", "data": "x" * 4000}

        async def save(snapshot):
            checkpoints.append(snapshot)

        instance = builder(handler)
        model = ScriptedModel(rounds=5)
        context = ContextInput(
            definition=definition(gateway=False, tools=True),
            task={"intent": "preserve latency=12ms"},
            session=SESSION,
        )
        result = await run_tool_loop(
            model,
            instance,
            context,
            ToolContext(
                owner="s",
                session=SESSION,
                invocation_id="private-cv",
                checkpoint=save,
            ),
        )
        return result, checkpoints, model, instance, performed, context

    result, checkpoints, model, instance, performed, context = asyncio.run(scenario())
    assert performed == [1, 2, 3, 4, 5] and len(result.exchange) == 10
    assert not pending_tool_calls(result.exchange)
    assert any(point.exchange_summary is not None for point in checkpoints)
    assert checkpoints[-1].exchange == result.exchange
    assert [
        message.tool_result.output["artifact_ref"] for message in result.exchange if message.tool_result
    ] == [f"artifact:{index}@v1" for index in range(1, 6)]
    for request in model.agent_requests:
        assert not pending_tool_calls(request.messages)
        assert instance.count(request) <= instance.input_budget(context.definition)
        assert any("preserve latency=12ms" in message.content for message in request.messages)
    last = model.agent_requests[-1]
    assert last.messages[-2:] == result.exchange[-2:]
    assert result.checkpoint.exchange_summary.invocation_id == "private-cv"


def skill_read(call_id, name):
    return (
        Message(
            role=Role.ASSISTANT,
            content="Load",
            tool_calls=(ToolCall(call_id=call_id, name="skill_load", arguments={"name": name}),),
        ),
        Message.from_tool_result(
            ToolResult(call_id=call_id, output={"skill": name, "instructions": f"{name} " + "y" * 3000})
        ),
    )


SKILL_READS = (*skill_read("s-a", "alpha"), *skill_read("s-b", "beta"), *skill_read("s-c", "gamma"))


def skills_context(**changes):
    return ContextInput(
        definition=definition(gateway=False),
        task={"intent": "continue"},
        exchange=(*SKILL_READS, *exchange(count=3)),
        session=SESSION,
        invocation_id="private-a",
        **changes,
    )


def carried_after_summary(request):
    """The call ids of the messages that follow the exchange summary in ``request``."""
    summary_at = next(i for i, m in enumerate(request.messages) if '"context_summary"' in m.content)
    after = request.messages[summary_at + 1 :]
    return after, [m.tool_calls[0].call_id for m in after if m.tool_calls]


def test_after_compaction_the_request_carries_the_skills_the_summary_names():
    model = ScriptedModel(summary=SUMMARY + "\nSkills still needed:\n- beta: the open work follows its steps")
    context = skills_context()

    compacted, _, _, instance = asyncio.run(collect_compaction(context, model))
    request = instance.build(compacted)

    assert compacted.exchange_summary.skills == ("beta",)
    assert compacted.exchange == context.exchange
    sent = json.loads(model.summary_requests[0].messages[1].content)
    assert sent["loaded_skills"] == ["alpha", "beta", "gamma"]
    after, calls = carried_after_summary(request)
    assert calls == ["s-b", "old-call-2"]
    assert after[1] == SKILL_READS[3]  # beta's read, whole and as it was
    assert not any(m.tool_result and m.tool_result.call_id in ("s-a", "s-c") for m in after)


def test_a_summary_that_names_no_skills_section_keeps_every_skill_it_summarized():
    compacted, _, _, instance = asyncio.run(collect_compaction(skills_context()))

    assert compacted.exchange_summary.skills == ("alpha", "beta", "gamma")
    assert carried_after_summary(instance.build(compacted))[1] == ["s-a", "s-b", "s-c", "old-call-2"]


def test_a_later_summary_may_keep_the_skills_the_earlier_one_kept():
    model = ScriptedModel(summary=SUMMARY + "\nSkills still needed:\n- beta: still in use")
    first, _, _, instance = asyncio.run(collect_compaction(skills_context(), model))
    inspected = (
        message
        for call_id in ("new-call-0", "new-call-1")
        for message in (
            Message(
                role=Role.ASSISTANT,
                content="Inspect",
                tool_calls=(ToolCall(call_id=call_id, name="inspect"),),
            ),
            Message.from_tool_result(ToolResult(call_id=call_id, output={"data": "x" * 4000})),
        )
    )
    longer = replace(first, exchange=(*first.exchange, *skill_read("s-d", "delta"), *inspected))

    second, _, _, _ = asyncio.run(collect_compaction(longer, model, instance))

    assert second.exchange_summary.source_count > first.exchange_summary.source_count
    sent = json.loads(model.summary_requests[-1].messages[1].content)
    assert sent["loaded_skills"] == ["beta", "delta"]  # alpha and gamma were dropped before
    assert second.exchange_summary.skills == ("beta",)


def test_the_summarizer_reads_a_long_result_as_the_summary_the_agent_read():
    context = skills_context(result_summaries={"old-call-0": "inspected artifact:a@v1"})

    _, _, model, _ = asyncio.run(collect_compaction(context))

    sent = json.loads(model.summary_requests[0].messages[1].content)["source_messages"]
    results = {m["tool_result"]["call_id"]: m["tool_result"]["output"] for m in sent if m.get("tool_result")}
    assert results["old-call-0"]["summary"] == "inspected artifact:a@v1"
    assert results["old-call-1"]["data"] == "x" * 4000


@pytest.mark.parametrize(
    "text, kept",
    [
        ("Results: done.\nSkills still needed:\n- beta: reason\n- gamma: after alpha", ("beta", "gamma")),
        ("Results: done.\nSkills still needed: none", ()),
        ("Results: done.\nSkills still needed: alpha, gamma", ("alpha", "gamma")),
        ("Results: done.\n**Skills still needed:**\n* `beta` - follows it", ("beta",)),
        ("Results: done.\nSkills still needed:\n- beta-extra: not loaded\n- delta: not loaded", ()),
        ("Results: done; no skills section.", ("alpha", "beta", "gamma")),
    ],
)
def test_the_summary_names_the_skills_still_needed_from_those_loaded(text, kept):
    assert needed_skills(text, ("alpha", "beta", "gamma")) == kept


def test_a_gear_is_not_needed_only_because_one_of_its_steps_is():
    text = "Skills still needed:\n- data-gear/mine: for the next round"
    assert needed_skills(text, ("data-gear", "data-gear/mine")) == ("data-gear/mine",)


def test_summary_cannot_be_replayed_into_another_invocation_or_scope():
    context = ContextInput(
        definition=definition(gateway=False),
        task={"intent": "continue"},
        exchange=exchange(),
        session=SESSION,
        invocation_id="private-a",
    )
    compacted, _, _, instance = asyncio.run(collect_compaction(context))
    assert compacted.exchange_summary is not None
    for replacement in (
        {"invocation_id": "private-b"},
        {"session": replace(SESSION, session_id="other")},
        {
            "exchange": (
                context.exchange[0],
                Message.from_tool_result(
                    ToolResult(
                        call_id="old-call-0",
                        output={"changed": True},
                    )
                ),
                *context.exchange[2:],
            )
        },
    ):
        with pytest.raises(ValidationError):
            instance.build(replace(compacted, **replacement))


def test_opaque_provider_continuation_is_neither_summarized_nor_rewritten():
    original = exchange(6, continuation=True)
    context = ContextInput(
        definition=definition(gateway=False),
        task={"intent": "continue"},
        exchange=original,
        session=SESSION,
        invocation_id="private",
    )
    model = ScriptedModel()
    with pytest.raises(BudgetExceeded) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "context_budget_exceeded"
    assert model.requests == [] and context.exchange == original
    assert exchange_boundaries(original) == ()


def test_pending_tool_calls_block_compaction_before_a_model_call():
    original = (
        *exchange(3),
        Message(role=Role.ASSISTANT, tool_calls=(ToolCall(call_id="pending", name="inspect"),)),
    )
    context = ContextInput(
        definition=definition(gateway=False),
        task={"intent": "continue"},
        exchange=original,
        session=SESSION,
        invocation_id="private",
    )
    model = ScriptedModel()
    with pytest.raises(ValidationError) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "missing_tool_result"
    assert model.requests == [] and context.exchange == original
    assert exchange_boundaries(original)[-1] == len(original) - 1


@pytest.mark.parametrize(
    "finish,text,tools",
    [
        (FinishReason.END_TURN, "   ", ()),
        (FinishReason.MAX_TOKENS, "truncated", ()),
        (FinishReason.REFUSAL, "refused", ()),
        (FinishReason.CONTENT_FILTER, "filtered", ()),
        (FinishReason.TOOL_USE, "", (ToolCall(call_id="invented", name="inspect"),)),
    ],
)
def test_incomplete_or_tool_request_summary_fails_without_mutating_original(finish, text, tools):
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="new",
    )
    model = ScriptedModel(summary=text, finish=finish, tools=tools)
    with pytest.raises(ProviderError) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "invalid_context_summary"
    assert context.history_summary is None and len(model.requests) == 1


def test_summarization_timeout_and_external_cancellation_are_distinct():
    async def scenario(cancel):
        definition_ = definition(policy=CompactionPolicy(timeout_seconds=0.01, max_output_tokens=400))
        context = ContextInput(
            definition=definition_,
            task={"text": "Continue"},
            history=history(),
            session=SESSION,
            invocation_id="new",
        )
        task = asyncio.create_task(collect_compaction(context, ScriptedModel(delay=5)))
        if cancel:
            await asyncio.sleep(0)
            task.cancel()
        await task

    with pytest.raises(ProviderError) as timeout:
        asyncio.run(scenario(False))
    assert timeout.value.code == "compaction_timeout"
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scenario(True))


class RateLimitedSummarizer(ScriptedModel):
    """Answers its first ``limited`` summary calls with 429, then summarizes."""

    def __init__(self, limited, **kwargs):
        super().__init__(**kwargs)
        self.limited = limited

    async def generate(self, request):
        if request.messages[0].content == SUMMARIZER_INSTRUCTIONS and self.limited:
            self.limited -= 1
            self.requests.append(request)
            raise ProviderError("provider_http_error", "429", {"status_code": 429}, retryable=True)
        return await super().generate(request)


def test_a_rate_limited_summary_call_is_retried_with_the_builders_retries(caplog):
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="new",
    )
    instance = builder()
    instance.retries = RetryPolicy(max_retries=2, base_seconds=0.001)
    model = RateLimitedSummarizer(1)
    with caplog.at_level(logging.WARNING, logger="khai.harness.context.compaction"):
        compacted, _, _, _ = asyncio.run(collect_compaction(context, model, instance))
    assert compacted.history_summary is not None
    retries = [record for record in caplog.records if record.getMessage() == "llm.retry"]
    assert len(retries) == 1 and retries[0].khai_event_fields["purpose"] == "compaction"

    instance.retries = RetryPolicy(max_retries=1, base_seconds=0.001)
    with pytest.raises(ProviderError) as caught:
        asyncio.run(collect_compaction(context, RateLimitedSummarizer(5), instance))
    assert caught.value.detail["status_code"] == 429


def test_reported_summary_output_overflow_fails_with_output_budget_error():
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="new",
    )
    with pytest.raises(BudgetExceeded) as caught:
        asyncio.run(collect_compaction(context, ScriptedModel(output_tokens=401)))
    assert caught.value.code == "summary_output_exceeded"


def test_nonreducing_summary_is_rejected_when_provider_omits_usage():
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="new",
    )
    with pytest.raises(BudgetExceeded) as caught:
        asyncio.run(collect_compaction(context, ScriptedModel(summary="too much " * 2000)))
    assert caught.value.code == "compaction_not_reducing"


def test_summary_call_budget_is_bounded_even_when_long_history_still_does_not_fit():
    policy = CompactionPolicy(max_summary_calls=1, max_output_tokens=400, keep_recent_exchanges=1)
    context = ContextInput(
        definition=definition(policy=policy),
        task={"text": "Continue"},
        history=history(30),
        session=SESSION,
        invocation_id="new",
    )
    model = ScriptedModel()
    with pytest.raises(BudgetExceeded) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "context_budget_exceeded" and len(model.summary_requests) == 1


def test_enabled_compaction_defaults_to_estimation_but_requires_durable_sink():
    configured = definition()
    builder(counter=False).validate_agent(configured)
    model = ScriptedModel()
    with pytest.raises(CapabilityError) as missing_sink:
        asyncio.run(
            run_tool_loop(
                model,
                builder(counter=False),
                ContextInput(
                    definition=configured,
                    task={"text": "Continue"},
                    session=SESSION,
                ),
                ToolContext(owner="s", session=SESSION),
            )
        )
    assert missing_sink.value.code == "compaction_checkpoint_required" and not model.requests


@pytest.mark.parametrize("failure_at", ["initial", "summary", "before_tool", "after_tool"])
def test_failed_persistence_stops_before_next_model_or_tool(failure_at):
    async def scenario():
        effects = []

        async def handler(arguments, context):
            effects.append("effect")
            return {"result": "ok"}

        async def save(snapshot):
            pending = bool(pending_tool_calls(snapshot.exchange))
            if (
                (failure_at == "initial" and not snapshot.exchange)
                or (failure_at == "summary" and snapshot.history_summary is not None)
                or (failure_at == "before_tool" and pending)
                or (failure_at == "after_tool" and snapshot.exchange and not pending)
            ):
                raise OSError("checkpoint unavailable")

        model = ScriptedModel(rounds=1)
        context = ContextInput(
            definition=definition(tools=True),
            task={"text": "Continue"},
            history=history() if failure_at == "summary" else (),
            session=SESSION,
        )
        with pytest.raises(CheckpointPersistenceError):
            await run_tool_loop(
                model,
                builder(handler),
                context,
                ToolContext(
                    owner="s",
                    session=SESSION,
                    checkpoint=save,
                ),
            )
        return effects, model

    effects, model = asyncio.run(scenario())
    assert len(effects) == (1 if failure_at == "after_tool" else 0)
    assert len(model.agent_requests) == (1 if failure_at in ("before_tool", "after_tool") else 0)


def test_nested_checkpoint_failure_is_not_normalized_into_a_tool_result():
    async def scenario():
        async def handler(arguments, context):
            raise CheckpointPersistenceError("child checkpoint failed")

        instance = builder(handler)
        await instance.dispatcher.invoke(
            ToolCall(call_id="call", name="inspect"),
            DispatchContext(
                allowed_tools=(TOOL,),
                tool_timeout_seconds=1,
                tool_context=ToolContext(owner="s"),
            ),
        )

    with pytest.raises(CheckpointPersistenceError):
        asyncio.run(scenario())


def test_build_is_pure_and_does_not_summarize_an_oversized_context():
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="new",
    )
    with pytest.raises(BudgetExceeded):
        builder().build(context)
    assert context.history_summary is None


def test_saved_summary_restores_without_another_summary_call_for_the_same_prefix():
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="old-chat",
    )
    compacted, _, _, instance = asyncio.run(collect_compaction(context))
    restored = ContextSummary.from_dict(json.loads(json.dumps(compacted.history_summary.to_dict())))
    followup = replace(
        compacted,
        invocation_id="new-chat",
        history_summary=restored,
        task={"text": "Now check deployment"},
    )
    model = ScriptedModel()
    again, snapshots, _, _ = asyncio.run(collect_compaction(followup, model, instance))
    assert again.history_summary == restored
    assert snapshots == [] and model.requests == []
    assert instance.build(again).messages[-1].content == "Now check deployment"


def test_unanswered_public_turn_cannot_be_hidden_by_summarizing_later_answered_turns():
    original = history()
    # The first user message was interrupted; another request and its own reply cannot answer it.
    original = (original[0], *original[2:])
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=original,
        session=SESSION,
        invocation_id="new-chat",
    )
    model = ScriptedModel()
    with pytest.raises(BudgetExceeded) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "context_budget_exceeded"
    assert model.requests == [] and context.history == original


def batched_policy(max_source_tokens):
    return CompactionPolicy(
        trigger_ratio=0.6,
        target_ratio=0.4,
        keep_recent_exchanges=1,
        max_output_tokens=400,
        timeout_seconds=1,
        max_summary_calls=4,
        max_source_tokens=max_source_tokens,
    )


def test_long_history_is_summarized_in_batches_within_the_source_cap():
    context = ContextInput(
        definition=definition(policy=batched_policy(3000)),
        task={"text": "Continue"},
        history=history(7),
        session=SESSION,
        invocation_id="new",
    )
    compacted, _, model, instance = asyncio.run(collect_compaction(context))
    counts = [instance.count(request) for request in model.summary_requests]
    assert len(counts) > 1 and all(count <= 3000 for count in counts)
    sources = [json.loads(request.messages[1].content)["source_messages"] for request in model.summary_requests]
    assert sources[0][0]["message_id"] == "user-0"
    assert compacted.history_summary is not None and compacted.history == context.history


def test_a_complete_block_larger_than_the_source_cap_is_still_summarized_alone():
    context = ContextInput(
        definition=definition(policy=batched_policy(100)),
        task={"text": "Continue"},
        history=history(7),
        session=SESSION,
        invocation_id="new",
    )
    compacted, _, model, _ = asyncio.run(collect_compaction(context))
    sources = [json.loads(request.messages[1].content)["source_messages"] for request in model.summary_requests]
    assert sources and all(len(batch) == 2 for batch in sources)
    assert compacted.history_summary.source_count == 2 * len(sources)


class TruncatesSummaryCall(ScriptedModel):
    """Answers summary call ``failing`` with a truncated summary, as a too-small output cap does."""

    def __init__(self, failing, **options):
        super().__init__(**options)
        self.failing = failing

    async def generate(self, request):
        turn = await super().generate(request)
        if self.summary_requests and request is self.summary_requests[-1]:
            if len(self.summary_requests) == self.failing:
                return LLMTurn(text="Requirements: cut", finish_reason=FinishReason.MAX_TOKENS)
        return turn


def test_a_failed_call_toward_the_target_keeps_the_committed_summary_that_fits_the_budget(caplog):
    # Calls 1 and 2 leave 6030 then 3784 estimated tokens against a 4600 budget and a 1840 target:
    # call 3 only works toward the target, so its failure must not fail the invocation.
    context = ContextInput(
        definition=definition(policy=batched_policy(3000)),
        task={"text": "Continue"},
        history=history(7),
        session=SESSION,
        invocation_id="new",
    )
    model, instance = TruncatesSummaryCall(3), builder()
    budget = instance.input_budget(context.definition)
    with caplog.at_level(logging.WARNING, logger="khai.harness.context.compaction"):
        compacted, snapshots, _, _ = asyncio.run(collect_compaction(context, model, instance))
    assert len(model.summary_requests) == 3
    assert compacted.history_summary == snapshots[-1].history_summary is not None
    assert compacted.history == context.history
    assert instance.count(instance.unpacked(compacted)) <= budget
    stopped = [record for record in caplog.records if record.getMessage() == "context.compaction_stopped"]
    assert len(stopped) == 1


def test_a_failed_call_still_fails_while_the_request_exceeds_the_budget():
    context = ContextInput(
        definition=definition(policy=batched_policy(3000)),
        task={"text": "Continue"},
        history=history(7),
        session=SESSION,
        invocation_id="new",
    )
    model = TruncatesSummaryCall(2)  # After call 1 the request is still above the budget.
    with pytest.raises(ProviderError) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "invalid_context_summary"
    assert len(model.summary_requests) == 2


def test_single_source_exchange_that_cannot_fit_is_not_split_or_sent_oversized():
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(3, chars=25000),
        session=SESSION,
        invocation_id="new-chat",
    )
    model = ScriptedModel()
    with pytest.raises(BudgetExceeded) as caught:
        asyncio.run(collect_compaction(context, model))
    assert caught.value.code == "summary_source_too_large" and model.requests == []


def test_compaction_telemetry_has_counts_but_no_summary_or_original_content(caplog):
    caplog.set_level(logging.INFO)
    context = ContextInput(
        definition=definition(),
        task={"text": "Continue"},
        history=history(),
        session=SESSION,
        invocation_id="new-chat",
    )
    asyncio.run(collect_compaction(context))
    records = [record for record in caplog.records if record.message == "context.compacted"]
    assert records
    for record in records:
        CorrelationFilter().filter(record)
        assert record.khai_fields["input_tokens_before"] > record.khai_fields["input_tokens_after"]
        serialized = json.dumps(record.khai_fields)
        assert SUMMARY not in serialized and "latency=12ms artifact:a@v1" not in serialized


def test_failed_summary_attempt_is_counted_and_checkpointed_before_provider_call():
    async def scenario():
        checkpoints = []
        model = ScriptedModel(finish=FinishReason.REFUSAL)
        own = ToolContext(owner="owner", session=SESSION, invocation_id="new")

        async def persist(snapshot):
            checkpoints.append(snapshot)

        own.checkpoint = persist
        context = ContextInput(
            definition=definition(), task={"text": "Continue"}, history=history(), session=SESSION
        )
        with pytest.raises(ProviderError):
            await run_tool_loop(model, builder(), context, own)
        assert len(model.summary_requests) == 1
        assert checkpoints[-1].summary_calls == 1
        assert checkpoints[-1].history_summary is None
        assert checkpoints[-1].exchange == ()
        assert own.last_checkpoint == checkpoints[-1]

    asyncio.run(scenario())
