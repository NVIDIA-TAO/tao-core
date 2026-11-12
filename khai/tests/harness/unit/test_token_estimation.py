# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Approximate context sizing without tokenizer resources or known model metadata."""

import asyncio
from dataclasses import replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    ImageContent,
    LLMRequest,
    Message,
    ModelCapabilities,
    ModelRef,
    ProviderContinuation,
    Role,
)
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.contracts.tools import (
    ToolCall,
    ToolDefinition,
    ToolFailure,
    ToolFailureKind,
    ToolResult,
)
from khai.core.errors import BudgetExceeded, CapabilityError, ProviderError, ValidationError
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.context import CompactionPolicy, ContextBuilder, ContextEvidence, ContextInput
from khai.harness.context.compaction import ContextCompactor
from khai.harness.context.estimation import EstimatedTokenCounter
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import ToolRegistry

MODEL = ModelRef(provider="unregistered-provider", name="unknown-model-without-tokenizer")
AGENT = AgentRef(name="intake", version="1")
SESSION = SessionKey(scope=AccessScope(user_id="u", workspace_id="w"), session_id="s")
CAPABILITIES = ModelCapabilities(
    max_context_tokens=6000,
    max_output_tokens=1024,
    supports_tools=True,
    supports_images=True,
    supports_structured_output=True,
)


def _definition(*, compaction=True):
    return AgentDefinition(
        ref=AGENT,
        instructions="Preserve the user's requirements and evidence references.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(model=MODEL, max_output_tokens=256),
        limits=ExecutionLimits(
            max_model_turns=4,
            max_tool_calls=4,
            max_handoffs=1,
            max_context_tokens=6000,
            context_reserve_tokens=100,
            model_timeout_seconds=2,
            tool_timeout_seconds=2,
            invocation_timeout_seconds=10,
        ),
        gateway=True,
        history_messages=2,
        compaction=CompactionPolicy(max_output_tokens=256, keep_recent_exchanges=1)
        if compaction
        else None,
    )


def _builder(counter=None):
    return ContextBuilder(ToolDispatcher(ToolRegistry()), CAPABILITIES, token_counter=counter)


def _history(*pairs):
    messages = []
    for index, (question, answer) in enumerate(pairs):
        for role, text in ((Role.USER, question), (Role.ASSISTANT, answer)):
            provenance = (
                {}
                if role is Role.USER
                else {
                    "source_agent": AGENT,
                    "source_invocation": InvocationKey(session=SESSION, invocation_id=f"old-{index}"),
                }
            )
            messages.append(
                ConversationMessage(
                    message_id=f"{role.value}-{index}",
                    request_id=f"request-{index}",
                    task_id=f"task-{index}",
                    role=role,
                    content=text,
                    **provenance,
                )
            )
    return tuple(messages)


def _context(**changes):
    return ContextInput(
        definition=changes.pop("definition", _definition()),
        task=changes.pop("task", {"text": "Continue with the 12 ms limit."}),
        session=SESSION,
        **changes,
    )


def _request():
    return LLMRequest(
        request_id="request",
        model=_definition().model,
        messages=(Message(role=Role.USER, content="Summarize the evidence."),),
    )


def test_invalid_unicode_is_a_typed_error_without_echoing_input():
    request = replace(_request(), messages=(Message(role=Role.USER, content="private-\ud800"),))
    with pytest.raises(ValidationError) as caught:
        EstimatedTokenCounter().count(request)
    assert caught.value.code == "invalid_model_request"
    assert "private" not in str(caught.value)


def test_default_estimate_accepts_unknown_model_and_preserves_unsummarized_history():
    history = _history(("First requirement", "Recorded"), ("Second requirement", "Also recorded"))
    context = _context(history=history, window=0)
    builder = _builder()
    builder.validate_agent(context.definition)
    prepared = asyncio.run(builder.prepare_with_report(context))

    assert prepared.request.model.model == MODEL
    assert [message.content for message in prepared.request.messages[1:-1]] == [
        message.content for message in history
    ]
    assert prepared.report["preparation"]["token_count_mode"] == "estimated"
    assert prepared.input_tokens == builder.count(prepared.request)
    assert 0 < prepared.input_tokens <= builder.input_budget(context.definition)
    assert prepared.evidence_token_delta == 0
    assert prepared.report["history"] == {"available": 2, "packed": 2, "omitted": 0}
    assert builder.token_count_mode == "estimated"


def test_legacy_without_compaction_keeps_its_window_and_unmeasured_report():
    history = _history(("Old question", "Old answer"), ("New question", "answer " * 4000))
    context = _context(definition=_definition(compaction=False), history=history)
    builder = _builder()
    prepared = asyncio.run(builder.prepare_with_report(context))

    assert [message.content for message in prepared.request.messages[1:-1]] == [
        message.content for message in history[-2:]
    ]
    assert builder.count(prepared.request) > builder.input_budget(context.definition)
    assert prepared.report["preparation"]["token_count_mode"] is None
    assert prepared.input_tokens is None
    assert prepared.evidence_token_delta is None
    assert prepared.report["preparation"]["input_tokens"] is None
    assert prepared.report["preparation"]["evidence_token_delta"] is None


def test_injected_counter_controls_build_count_and_preparation_instead_of_estimate():
    class Counter:
        def count(self, request):
            return 7

    context = _context(task={"text": "Required text " * 4000})
    builder = _builder(Counter())
    prepared = asyncio.run(builder.prepare_with_report(context))

    assert EstimatedTokenCounter().count(prepared.request) > builder.input_budget(context.definition)
    assert prepared.request.messages[-1].content == context.task["text"]
    assert prepared.report["preparation"]["token_count_mode"] == "custom"
    assert builder.count(prepared.request) == prepared.input_tokens == 7
    assert builder.token_count_mode == "custom"


def test_injected_counter_failure_is_propagated_without_estimate_fallback():
    failure = ProviderError("qualified_counter_failed", "The configured encoding is unavailable")

    class Counter:
        def count(self, request):
            raise failure

    builder = _builder(Counter())
    with pytest.raises(ProviderError) as caught:
        asyncio.run(builder.prepare_with_report(_context()))
    assert caught.value is failure
    with pytest.raises(ProviderError) as caught:
        builder.count(_request())
    assert caught.value is failure


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_injected_count_is_rejected_without_estimate_fallback(count):
    class Counter:
        def count(self, request):
            return count

    with pytest.raises(ValidationError) as caught:
        _builder(Counter()).build(_context())
    assert caught.value.code == "invalid_token_count"


def test_estimate_includes_model_facing_tools_and_response_schema():
    counter = EstimatedTokenCounter()
    request = _request()
    baseline = counter.count(request)
    tool = ToolDefinition(
        name="lookup",
        version="1",
        description="Find supporting evidence",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
    )
    variants = (
        replace(request, tools=(tool,)),
        replace(
            request,
            response_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
            },
        ),
        replace(
            request,
            messages=(
                Message(role=Role.SYSTEM, content="Follow the configured instructions."),
                *request.messages,
            ),
        ),
    )
    assert all(counter.count(candidate) > baseline for candidate in variants)


def test_tool_arguments_and_structured_results_increase_estimate():
    counter = EstimatedTokenCounter()
    request = _request()

    def with_exchange(arguments, output):
        return replace(
            request,
            messages=(
                *request.messages,
                Message(
                    role=Role.ASSISTANT,
                    tool_calls=(ToolCall(call_id="lookup-1", name="lookup", arguments=arguments),),
                ),
                Message.from_tool_result(ToolResult(call_id="lookup-1", output=output)),
            ),
        )

    small = with_exchange({"query": "x"}, {"answer": "y"})
    assert counter.count(small) > counter.count(request)
    assert counter.count(with_exchange({"query": "x" * 1000}, {"answer": "y"})) > counter.count(small)
    assert counter.count(with_exchange({"query": "x"}, {"answer": "y" * 1000})) > counter.count(small)


def test_utf8_text_grows_by_encoded_size_and_request_is_unchanged():
    counter = EstimatedTokenCounter()
    request = _request()
    variants = [
        replace(request, messages=(Message(role=Role.USER, content=char * 100),))
        for char in ("x", "界", "😀")
    ]
    counts = [counter.count(candidate) for candidate in variants]
    assert counts[0] < counts[1] < counts[2]
    before = variants[-1].to_dict()
    assert variants[-1].to_dict() == before


@pytest.mark.parametrize("kind", ["image", "continuation"])
def test_unsupported_content_fails_safely_before_summary_generation(kind):
    secret = "private-source-content"
    if kind == "image":
        message = Message(
            role=Role.USER,
            images=(
                ImageContent(
                    artifact=ArtifactRef(
                        artifact_id="image",
                        storage_binding="test",
                        uri=f"memory://{secret}",
                        sha256="0" * 64,
                        size_bytes=1,
                        kind="image",
                        producer="test",
                    ),
                    media_type="image/png",
                ),
            ),
        )
    else:
        message = Message(
            role=Role.ASSISTANT,
            continuation=ProviderContinuation(
                model=MODEL,
                payload={"signed": secret},
            ),
        )
    context = _context(exchange=(message,))
    builder = _builder()

    class Model:
        async def generate(self, request):
            pytest.fail("Unsupported estimates must fail before a model request")

    async def save(updated):
        pytest.fail("Unsupported estimates must fail before summary persistence")

    with pytest.raises(CapabilityError) as caught:
        asyncio.run(ContextCompactor(builder, Model()).compact(context, save))
    assert caught.value.code == "unsupported_token_estimation"
    assert secret not in str(caught.value)
    with pytest.raises(CapabilityError) as caught:
        builder.build(context)
    assert caught.value.code == "unsupported_token_estimation"


def test_default_packing_skips_oversized_evidence_whole_and_preserves_mandatory_history():
    builder = _builder()
    context = _context(history=_history(("Keep 12 ms", "Recorded")))
    small = ContextEvidence(
        authorized_session=SESSION,
        evidence_id="fits",
        source_ref="knowledge://item",
        source_version="v1",
        content="Full evidence with identifier artifact:a@v1.",
    )
    large = replace(small, evidence_id="oversized", content="large evidence " * 2000)
    budget = builder.count(builder.unpacked(context, (small,)))
    definition = replace(
        context.definition,
        limits=replace(
            context.definition.limits,
            max_context_tokens=budget
            + context.definition.model.max_output_tokens
            + context.definition.limits.context_reserve_tokens,
        ),
    )
    context = replace(context, definition=definition, evidence=(large, small))
    request = builder.build(context)

    assert small.as_message() in request.messages
    assert large.as_message() not in request.messages
    assert [message.content for message in request.messages[2:-1]] == [
        message.content for message in context.history
    ]
    assert request.messages[-1].content == context.task["text"]
    assert builder.count(request) == builder.input_budget(definition) == budget


def test_default_packing_rejects_mandatory_overflow_without_dropping_history():
    context = _context(history=_history(("Requirement " * 2000, "Answer " * 2000)))
    original = tuple(message.to_dict() for message in context.history)
    with pytest.raises(BudgetExceeded) as caught:
        _builder().build(context)
    assert caught.value.code == "context_budget_exceeded"
    assert tuple(message.to_dict() for message in context.history) == original


def test_request_control_metadata_does_not_count_as_model_input():
    counter = EstimatedTokenCounter()
    request = _request()
    changed = replace(
        request,
        request_id="unseen-request-id" * 200,
        model=replace(
            request.model,
            model=ModelRef(provider="another", name="name" * 100),
            max_output_tokens=1024,
            reasoning_effort="high",
        ),
    )
    assert counter.count(changed) == counter.count(request)
    message = Message(
        role=Role.ASSISTANT, content="The answer is 42.", finish_reason=FinishReason.END_TURN
    )
    request = replace(request, messages=(message,))
    assert counter.count(
        replace(
            request,
            messages=(
                replace(
                    message,
                    provider_finish_reason="provider-internal-label" * 200,
                ),
            ),
        )
    ) == counter.count(request)


def test_tool_validation_metadata_does_not_count_as_prompt_schema():
    counter = EstimatedTokenCounter()
    tool = ToolDefinition(
        name="lookup", version="1", description="Find evidence", input_schema={"type": "object"}
    )
    request = replace(_request(), tools=(tool,))
    changed = replace(
        tool,
        version="long-version" * 100,
        output_schema={"type": "string", "description": "not in prompt" * 1000},
    )
    assert counter.count(replace(request, tools=(changed,))) == counter.count(request)
    visible = replace(tool, input_schema={"type": "object", "description": "in prompt" * 1000})
    assert counter.count(replace(request, tools=(visible,))) > counter.count(request)


def test_raw_malformed_arguments_and_failure_details_are_not_omitted():
    counter = EstimatedTokenCounter()

    def request(raw, detail):
        call = ToolCall.from_raw_arguments("call", "lookup", raw)
        result = ToolResult.failed(
            "call",
            ToolFailure(
                kind=ToolFailureKind.INVALID_ARGUMENTS,
                message="Invalid arguments",
                details=detail,
            ),
        )
        return replace(
            _request(),
            messages=(
                *_request().messages,
                Message(role=Role.ASSISTANT, tool_calls=(call,)),
                Message.from_tool_result(result),
            ),
        )

    short = request("{", {})
    assert counter.count(request("{" + "x" * 1000, {})) > counter.count(short)
    assert counter.count(request("{", {"reason": "detail" * 1000})) > counter.count(short)


def test_structured_unicode_counts_serialized_tool_text_and_preserves_input():
    counter = EstimatedTokenCounter()
    content = "Tiếng Việt: dữ liệu xác nhận. 中文内容。" * 100
    call = ToolCall(call_id="lookup-1", name="lookup", arguments={"query": content})
    result = ToolResult.succeeded("lookup-1", {"answer": content})
    request = replace(
        _request(),
        messages=(
            *_request().messages,
            Message(role=Role.ASSISTANT, tool_calls=(call,)),
            Message.from_tool_result(result),
        ),
    )
    original = request.to_dict()
    raw_text = replace(_request(), messages=(Message(role=Role.USER, content=content * 2),))
    assert counter.count(request) > counter.count(raw_text)
    assert request.to_dict() == original


def test_dense_numbers_cost_more_than_equal_length_ordinary_prose():
    counter = EstimatedTokenCounter()
    prose = "The model uses the measured evidence and keeps the original input. " * 50
    digits = ("0123456789" * len(prose))[: len(prose)]
    ordinary = replace(_request(), messages=(Message(role=Role.USER, content=prose),))
    dense = replace(_request(), messages=(Message(role=Role.USER, content=digits),))
    assert counter.count(dense) > counter.count(ordinary) * 2


def test_unicode_normalization_is_not_applied_to_model_text():
    import unicodedata

    text = "Dữ liệu tiếng Việt cần được kiểm tra. " * 30
    decomposed = unicodedata.normalize("NFD", text)
    request = replace(_request(), messages=(Message(role=Role.USER, content=decomposed),))
    before = request.to_dict()
    assert EstimatedTokenCounter().count(request) > 0
    assert request.to_dict() == before


@pytest.mark.parametrize("source", ["raw_arguments", "schema", "result"])
def test_invalid_unicode_in_model_facing_payloads_returns_safe_typed_error(source):
    secret = "sensitive-\ud800"
    request = _request()
    if source == "schema":
        request = replace(request, response_schema={"type": "string", "description": secret})
    else:
        call = (
            ToolCall.from_raw_arguments("call", "lookup", secret)
            if source == "raw_arguments"
            else ToolCall(call_id="call", name="lookup", arguments={})
        )
        result = ToolResult.succeeded("call", {"text": secret if source == "result" else "ok"})
        request = replace(
            request,
            messages=(
                *request.messages,
                Message(role=Role.ASSISTANT, tool_calls=(call,)),
                Message.from_tool_result(result),
            ),
        )
    with pytest.raises(ValidationError) as caught:
        EstimatedTokenCounter().count(request)
    assert caught.value.code == "invalid_model_request"
    assert "sensitive" not in str(caught.value)
