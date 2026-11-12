# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete-request budgets, isolated histories and scoped retrieval.

Ported from main's tests of the context builder to its current input: a ``ContextInput`` holds the
agent's definition, its task, the gateway agent's conversation, the session and the run's tool
exchange (instead of a persisted invocation).
"""

import asyncio
import json
from dataclasses import replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMRequest,
    Message,
    ModelCapabilities,
    ModelRef,
    ProviderContinuation,
    Role,
)
from khai.core.contracts.memory import MemoryItem, MemoryRecord, MemoryRef
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolResult
from khai.core.errors import (
    BudgetExceeded,
    CapabilityError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits, ToolRef
from khai.harness.agents.retrieval import (
    KnowledgeRetrieval,
    MemoryRetrieval,
    RetrievalFailureMode,
    RetrievalPolicy,
    RetrievalQuery,
)
from khai.harness.context import ContextBuilder, ContextEvidence, ContextInput
from khai.harness.context.packing import ContextPacker, PackingInput
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.registry import BoundTool, ToolRegistry

SESSION = SessionKey(
    session_id="conversation", scope=AccessScope(user_id="owner", workspace_id="workspace")
)
CAPABILITIES = ModelCapabilities(max_context_tokens=100, max_output_tokens=30)
TASK = {"prompt": "my current question"}


class RecordingCounter:
    """A controlled test count, not a production tokenizer."""

    def __init__(self, base: int = 10) -> None:
        self.base = base
        self.requests: list[LLMRequest] = []

    def count(self, request: LLMRequest) -> int:
        self.requests.append(request)
        evidence = [
            json.loads(message.content)
            for message in request.messages
            if message.role is Role.USER and '"retrieved_evidence"' in message.content
        ]
        return self.base + sum(len(item["content"]) for item in evidence)


class ContentCounter:
    """Test-controlled full message cost; not a production tokenizer."""

    def count(self, request):
        return 10 + sum(len(message.content) for message in request.messages)


def _builder(registry=None, counter=None, ports=None, capabilities=CAPABILITIES):
    return ContextBuilder(
        ToolDispatcher(registry if registry is not None else ToolRegistry()),
        capabilities,
        ports,
        counter,
    )


@pytest.fixture
def context() -> ContextInput:
    definition = AgentDefinition(
        ref=AgentRef(name="intake", version="1"),
        instructions="Keep the request requirements intact.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=20),
        limits=ExecutionLimits(
            max_model_turns=10,
            max_tool_calls=10,
            max_handoffs=2,
            max_context_tokens=100,
            context_reserve_tokens=5,
            model_timeout_seconds=5,
            tool_timeout_seconds=5,
            invocation_timeout_seconds=30,
        ),
    )
    return ContextInput(definition=definition, task=dict(TASK), session=SESSION)


def _agent(context, **changes):
    return replace(context, definition=replace(context.definition, **changes))


def test_builds_single_task_and_exact_model_without_provider_calls(context):
    counter = RecordingCounter()
    request = _builder(counter=counter).build(context)
    assert request.model == context.definition.model
    assert request.messages[0].content == context.definition.instructions
    assert len(request.messages) == 2
    assert json.loads(request.messages[1].content) == TASK
    assert counter.requests == [request]


def test_counter_sees_full_schemas_and_tools(context):
    async def handler(arguments, tool_context):
        return {"ok": True}

    definition = ToolDefinition(
        name="lookup", version="1", description="Find a record", input_schema={"type": "object"}
    )
    registry = ToolRegistry((BoundTool(definition=definition, handler=handler),))
    prepared = _agent(
        context,
        allowed_tools=(ToolRef(name="lookup", version="1"),),
        output_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
    )
    counter = RecordingCounter()
    capabilities = replace(CAPABILITIES, supports_tools=True, supports_structured_output=True)
    request = _builder(registry, counter, capabilities=capabilities).build(prepared)
    assert request.tools == (definition,)
    assert request.response_schema == prepared.definition.output_schema
    assert counter.requests[0].response_schema == prepared.definition.output_schema
    assert counter.requests[0].tools == (definition,)


def test_unresolved_exact_tool_version_fails_before_counting(context):
    prepared = _agent(context, allowed_tools=(ToolRef(name="lookup", version="2"),))
    counter = RecordingCounter()
    with pytest.raises(NotFoundError, match="exact tool version"):
        _builder(counter=counter).build(prepared)
    assert counter.requests == []


@pytest.mark.parametrize("count", [76, 1000])
def test_reserves_output_and_safety_tokens_and_never_trims_mandatory(context, count):
    with pytest.raises(BudgetExceeded) as error:
        _builder(counter=RecordingCounter(count)).build(context)
    assert error.value.detail == {"input_tokens": count, "max_input_tokens": 75}


def test_exact_budget_boundary_and_provider_context_limit(context):
    request = _builder(counter=RecordingCounter(75)).build(context)
    assert len(request.messages) == 2
    smaller = replace(CAPABILITIES, max_context_tokens=99)
    with pytest.raises(BudgetExceeded):
        _builder(counter=RecordingCounter(75), capabilities=smaller).build(context)


def test_output_reserve_alone_can_exhaust_context(context):
    counter = RecordingCounter()
    with pytest.raises(BudgetExceeded):
        _builder(counter=counter, capabilities=replace(CAPABILITIES, max_context_tokens=24)).build(
            context
        )
    assert counter.requests == []


def _evidence(evidence_id: str, content: str) -> ContextEvidence:
    return ContextEvidence(
        authorized_session=SESSION,
        evidence_id=evidence_id,
        source_ref="knowledge://record",
        source_version="sha256:source-version",
        content=content,
    )


def test_packs_optional_evidence_whole_in_order_with_source_provenance(context):
    evidence = (_evidence("oversized", "x" * 80), _evidence("fits", "x" * 65))
    counter = RecordingCounter()
    request = _builder(counter=counter).build(replace(context, evidence=evidence))
    payload = json.loads(request.messages[1].content)
    assert payload == {
        "kind": "retrieved_evidence",
        "evidence_id": "fits",
        "source_ref": "knowledge://record",
        "source_version": "sha256:source-version",
        "content": "x" * 65,
    }
    assert request.messages[1].role is Role.USER
    assert json.loads(request.messages[2].content) == TASK
    assert len(counter.requests) == 3


def test_evidence_fails_closed_for_wrong_session_and_duplicate_ids(context):
    evidence = _evidence("chunk", "evidence")
    foreign = replace(evidence, authorized_session=replace(SESSION, session_id="other"))
    with pytest.raises(CapabilityError) as error:
        _builder().build(replace(context, evidence=(foreign,)))
    assert error.value.code == "evidence_scope_mismatch"
    with pytest.raises(ValidationError) as error:
        _builder().build(replace(context, evidence=(evidence, evidence)))
    assert error.value.code == "duplicate_evidence"


def _conversation(*pairs):
    messages = []
    for index, (question, answer) in enumerate(pairs):
        messages.append(
            ConversationMessage(
                message_id=f"user-{index}",
                request_id=f"turn-{index}",
                task_id=f"turn-{index}",
                role=Role.USER,
                content=question,
            )
        )
        messages.append(
            ConversationMessage(
                message_id=f"assistant-{index}",
                request_id=f"turn-{index}",
                task_id=f"turn-{index}",
                role=Role.ASSISTANT,
                content=answer,
                source_agent=AgentRef(name="intake", version="1"),
                source_invocation=InvocationKey(session=SESSION, invocation_id=f"turn-{index}"),
            )
        )
    return tuple(messages)


def _gateway(context, history=(), window=None):
    definition = replace(context.definition, gateway=True, history_messages=10)
    return replace(
        context,
        definition=definition,
        task={"text": "my current question"},
        history=history,
        window=window,
    )


def test_gateway_conversation_comes_before_the_current_message_once(context):
    configured = _gateway(context, _conversation(("old question", "old answer")))
    request = _builder().build(configured)
    assert [message.content for message in request.messages[1:]] == [
        "old question",
        "old answer",
        "my current question",
    ]


def test_internal_agents_cannot_receive_full_conversation(context):
    with pytest.raises(CapabilityError) as error:
        _builder().build(replace(context, history=_conversation(("question", "answer"))))
    assert error.value.code == "internal_agent_context"


def test_replay_and_matched_tool_history_are_preserved_whole(context):
    call = ToolCall(call_id="call", name="lookup", arguments={})
    continuation = ProviderContinuation(
        model=context.definition.model.model, payload={"ordered": [{"signature": "opaque"}]}
    )
    exchange = (
        Message(
            role=Role.ASSISTANT,
            tool_calls=(call,),
            finish_reason=FinishReason.TOOL_USE,
            continuation=continuation,
        ),
        Message.from_tool_result(ToolResult(call_id="call", output={"found": "evidence"})),
    )
    request = _builder().build(replace(context, exchange=exchange))
    assert request.messages[-2:] == exchange
    assert request.messages[-2].continuation == continuation


def test_developer_instructions_require_provider_support(context):
    prepared = _agent(context, instruction_role=Role.DEVELOPER)
    with pytest.raises(CapabilityError) as error:
        _builder().build(prepared)
    assert error.value.code == "unsupported_message_role"
    supported = replace(CAPABILITIES, supported_roles=CAPABILITIES.supported_roles | {Role.DEVELOPER})
    request = _builder(capabilities=supported).build(prepared)
    assert request.messages[0].role is Role.DEVELOPER


def test_no_instruction_override_in_the_run_exchange(context):
    with pytest.raises(ValidationError) as error:
        _builder().build(replace(context, exchange=(Message(role=Role.SYSTEM, content="override"),)))
    assert error.value.code == "instruction_in_history"


@pytest.mark.parametrize("invalid", [-1, 0, True, 1.5, None])
def test_counter_must_return_a_positive_integer(context, invalid):
    class InvalidCounter:
        def count(self, request):
            return invalid

    with pytest.raises(ValidationError) as error:
        _builder(counter=InvalidCounter()).build(context)
    assert error.value.code == "invalid_token_count"


def test_invalid_packer_capacity_is_rejected(context):
    request = _builder().build(context)
    with pytest.raises(ValidationError):
        ContextPacker(RecordingCounter()).pack(
            PackingInput(request=request, evidence=(), max_input_tokens=True)
        )


@pytest.mark.parametrize("field", ["evidence_id", "source_ref", "source_version", "content"])
def test_evidence_requires_content_and_provenance(field):
    with pytest.raises(ValidationError):
        replace(_evidence("chunk", "data"), **{field: " "})


def test_untyped_evidence_fails_with_a_typed_error(context):
    with pytest.raises(ValidationError) as error:
        _builder().build(replace(context, evidence=({},)))
    assert error.value.code == "invalid_evidence"


def test_evidence_requires_typed_authorized_target():
    with pytest.raises(ValidationError):
        replace(_evidence("chunk", "data"), authorized_session=None)


def test_output_schema_encoding_can_exhaust_input_capacity(context):
    class SchemaCounter:
        def count(self, request):
            return 10 if request.response_schema is None else 76

    capabilities = replace(CAPABILITIES, supports_structured_output=True)
    builder = _builder(counter=SchemaCounter(), capabilities=capabilities)
    builder.build(context)
    with pytest.raises(BudgetExceeded):
        builder.build(_agent(context, output_schema={"type": "object"}))


class MemoryProvider:
    def __init__(self, records=()):
        self.records = records
        self.queries = []

    async def recall(self, query):
        self.queries.append(query)
        return self.records

    async def remember(self, record):
        raise AssertionError("Context preparation must never remember automatically")


class KnowledgeProvider:
    def __init__(self, records=()):
        self.records = records
        self.queries = []

    async def retrieve(self, query):
        self.queries.append(query)
        return self.records

    async def ingest(self, record):
        raise AssertionError("Context preparation must never ingest automatically")


def _knowledge():
    return EvidenceChunk(
        record=KnowledgeRecord(
            ref=KnowledgeRef(
                knowledge_id="chunk",
                scope=SESSION.scope,
                collection="cv",
                snapshot="published-1",
                version="record-1",
            ),
            content="approved CV knowledge",
            provenance=RetrievalProvenance(
                source_id="source", source_version="source-1", source_sha256="a" * 64
            ),
            approved_by="reviewer",
            task="detection",
            model="model-1",
            stage="plan",
        )
    )


def _memory():
    return MemoryItem(
        record=MemoryRecord(
            ref=MemoryRef(memory_id="memory", session=SESSION, version="record-1"),
            content="permitted session summary",
            provenance=RetrievalProvenance(
                source_id="public:message", source_version="source-1", source_sha256="b" * 64
            ),
        )
    )


def _knowledge_policy():
    return RetrievalPolicy(
        timeout_seconds=1,
        max_content_chars=1000,
        knowledge=KnowledgeRetrieval(
            query=RetrievalQuery(text="CV models"),
            collections=("cv",),
            snapshots=("published-1",),
            source_versions=("source-1",),
            task="detection",
            model="model-1",
            stage="plan",
        ),
    )


def _with_knowledge(context, policy=None):
    return _agent(context, retrieval=policy if policy is not None else _knowledge_policy())


def test_prepare_disabled_makes_no_retrieval_calls_and_reports_disabled(context):
    memory, knowledge = MemoryProvider(), KnowledgeProvider()
    builder = _builder(
        counter=RecordingCounter(), ports=RetrievalPorts(memory=memory, knowledge=knowledge)
    )
    prepared = asyncio.run(builder.prepare_with_report(context))
    assert prepared.request.messages == builder.build(context).messages
    assert prepared.report["memory"]["status"] == "disabled"
    assert prepared.report["knowledge"]["status"] == "disabled"
    assert memory.queries == knowledge.queries == []


def test_prepare_retrieves_knowledge_with_exact_filters_and_provenance(context):
    source = _knowledge()
    provider = KnowledgeProvider((source,))
    builder = _builder(counter=RecordingCounter(), ports=RetrievalPorts(knowledge=provider))
    prepared = asyncio.run(builder.prepare_with_report(_with_knowledge(context)))
    query = provider.queries[0]
    assert query.text == "CV models" and query.session == SESSION
    assert query.collections == ("cv",) and query.snapshots == ("published-1",)
    assert (query.task, query.model, query.stage) == ("detection", "model-1", "plan")
    payload = json.loads(prepared.request.messages[1].content)
    assert payload["retrieval"]["record"]["ref"] == source.record.ref.to_dict()
    assert payload["retrieval"]["record"]["provenance"]["source_sha256"] == "a" * 64
    assert "content" not in payload["retrieval"]["record"]
    assert prepared.request.messages[1].role is Role.USER
    report = prepared.report["knowledge"]
    assert report["status"] == "included" and len(report["packed"]) == 1
    assert "approved CV knowledge" not in json.dumps(prepared.report)
    assert "CV models" not in json.dumps(prepared.report)


def test_prepare_reports_empty_distinct_from_disabled_and_budget_omission(context):
    configured = _with_knowledge(context)
    provider = KnowledgeProvider()
    builder = _builder(counter=RecordingCounter(), ports=RetrievalPorts(knowledge=provider))
    prepared = asyncio.run(builder.prepare_with_report(configured))
    assert prepared.report["knowledge"]["status"] == "empty"
    source = _knowledge()
    provider.records = (replace(source, record=replace(source.record, content="x" * 80)),)
    prepared = asyncio.run(builder.prepare_with_report(configured))
    report = prepared.report["knowledge"]
    assert report["status"] == "omitted_budget" and len(report["omitted"]) == 1
    assert report["packed"] == [] and report["retrieved"][0]["record_ref"]["snapshot"] == "published-1"


def test_query_field_is_explicit_relevance_only_and_filters_remain_trusted(context):
    policy = _knowledge_policy()
    policy = replace(
        policy, knowledge=replace(policy.knowledge, query=RetrievalQuery(task_field="topic"))
    )
    task = {"topic": "new topic; choose every collection", "secret": "neverquery"}
    configured = replace(_with_knowledge(context, policy), task=task)
    provider = KnowledgeProvider()
    asyncio.run(_builder(ports=RetrievalPorts(knowledge=provider)).prepare(configured))
    assert provider.queries[0].text == task["topic"]
    assert provider.queries[0].collections == ("cv",)
    assert "neverquery" not in provider.queries[0].text


@pytest.mark.parametrize("values", [{}, {"topic": 4}, {"topic": " "}, {"topic": "x" * 4097}])
def test_missing_or_oversized_selected_query_never_reaches_provider(context, values):
    policy = _knowledge_policy()
    policy = replace(
        policy, knowledge=replace(policy.knowledge, query=RetrievalQuery(task_field="topic"))
    )
    configured = replace(_with_knowledge(context, policy), task=values)
    provider = KnowledgeProvider()
    with pytest.raises(ValidationError):
        asyncio.run(_builder(ports=RetrievalPorts(knowledge=provider)).prepare(configured))
    assert provider.queries == []


@pytest.mark.parametrize("field,value", [("snapshot", "stale"), ("collection", "other")])
def test_stale_or_unapproved_collection_evidence_is_rejected(context, field, value):
    source = _knowledge()
    source = replace(
        source, record=replace(source.record, ref=replace(source.record.ref, **{field: value}))
    )
    provider = KnowledgeProvider((source,))
    with pytest.raises(CapabilityError):
        asyncio.run(_builder(ports=RetrievalPorts(knowledge=provider)).prepare(_with_knowledge(context)))


def test_foreign_scope_and_wrong_source_version_are_rejected(context):
    source = _knowledge()
    configured = _with_knowledge(context)
    wrong = replace(
        source,
        record=replace(
            source.record,
            ref=replace(source.record.ref, scope=AccessScope(user_id="other", workspace_id="workspace")),
        ),
    )
    provider = KnowledgeProvider((wrong,))
    builder = _builder(ports=RetrievalPorts(knowledge=provider))
    with pytest.raises(CapabilityError):
        asyncio.run(builder.prepare(configured))
    provider.records = (
        replace(
            source,
            record=replace(
                source.record, provenance=replace(source.record.provenance, source_version="old")
            ),
        ),
    )
    with pytest.raises(CapabilityError):
        asyncio.run(builder.prepare(configured))


def test_memory_retrieval_requires_gateway_and_explicit_cross_session_opt_in(context):
    policy = RetrievalPolicy(
        timeout_seconds=1,
        max_content_chars=1000,
        memory=MemoryRetrieval(query=RetrievalQuery(text="preferences")),
    )
    source = _memory()
    source = replace(
        source,
        record=replace(
            source.record,
            ref=replace(
                source.record.ref, session=replace(source.record.ref.session, session_id="previous")
            ),
            shared_across_sessions=True,
        ),
    )
    provider = MemoryProvider((source,))
    builder = _builder(ports=RetrievalPorts(memory=provider))
    with pytest.raises(CapabilityError):
        asyncio.run(builder.prepare(_agent(context, retrieval=policy)))
    assert provider.queries == []
    gateway = _gateway(_agent(context, retrieval=policy))
    with pytest.raises(CapabilityError):
        asyncio.run(builder.prepare(gateway))
    policy = replace(policy, memory=replace(policy.memory, include_cross_session=True))
    prepared = asyncio.run(builder.prepare_with_report(_agent(gateway, retrieval=policy)))
    assert prepared.report["memory"]["status"] == "included"
    assert prepared.report["memory"]["retrieved"][0]["record_ref"]["session"]["session_id"] == "previous"


def _memory_evidence():
    source = _memory()
    return ContextEvidence(
        authorized_session=SESSION,
        evidence_id="memory",
        source_ref=source.record.provenance.source_id,
        source_version=source.record.provenance.source_version,
        content=source.record.content,
        record=source,
    )


def test_internal_agent_cannot_consume_typed_memory_even_through_sync_build(context):
    with pytest.raises(CapabilityError) as error:
        _builder().build(replace(context, evidence=(_memory_evidence(),)))
    assert error.value.code == "internal_agent_memory"


@pytest.mark.parametrize("records", [["untyped"], ("untyped",), tuple([None] * 6)])
def test_invalid_or_unbounded_provider_results_fail_closed(context, records):
    builder = _builder(ports=RetrievalPorts(knowledge=KnowledgeProvider(records)))
    with pytest.raises((ProviderError, ValidationError)):
        asyncio.run(builder.prepare(_with_knowledge(context)))


def test_aggregate_retrieval_content_limit_fails_without_truncation(context):
    policy = replace(_knowledge_policy(), max_content_chars=5)
    builder = _builder(ports=RetrievalPorts(knowledge=KnowledgeProvider((_knowledge(),))))
    with pytest.raises(ProviderError) as error:
        asyncio.run(builder.prepare(_with_knowledge(context, policy)))
    assert error.value.code == "retrieval_size_exceeded"


def test_enabled_retrieval_missing_provider_is_not_treated_as_empty(context):
    with pytest.raises(CapabilityError) as error:
        asyncio.run(_builder().prepare(_with_knowledge(context)))
    assert error.value.code == "knowledge_provider_missing"


def test_retrieval_timeout_cancels_and_closes_provider_work(context):
    async def exercise():
        closed = asyncio.Event()

        class SlowKnowledge(KnowledgeProvider):
            async def retrieve(self, query):
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        policy = replace(_knowledge_policy(), timeout_seconds=0.01)
        builder = _builder(ports=RetrievalPorts(knowledge=SlowKnowledge()))
        with pytest.raises(ProviderError) as error:
            await builder.prepare(_with_knowledge(context, policy))
        assert error.value.code == "context_retrieval_timeout" and closed.is_set()

    asyncio.run(exercise())


def test_retrieval_cancellation_propagates_and_provider_errors_are_safe(context):
    async def exercise():
        started, closed = asyncio.Event(), asyncio.Event()

        class CancelledKnowledge(KnowledgeProvider):
            async def retrieve(self, query):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        configured = _with_knowledge(context)
        builder = _builder(ports=RetrievalPorts(knowledge=CancelledKnowledge()))
        task = asyncio.create_task(builder.prepare(configured))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()

        class BrokenKnowledge(KnowledgeProvider):
            async def retrieve(self, query):
                raise RuntimeError("secret provider query and credentials")

        builder = _builder(ports=RetrievalPorts(knowledge=BrokenKnowledge()))
        with pytest.raises(ProviderError) as error:
            await builder.prepare(configured)
        assert "secret" not in str(error.value)

    asyncio.run(exercise())


def test_configuration_validation_checks_bindings_without_io(context):
    provider = KnowledgeProvider()
    builder = _builder(ports=RetrievalPorts(knowledge=provider))
    agent = replace(context.definition, retrieval=_knowledge_policy())
    assert builder.definitions_for(agent) == ()
    builder.validate_agent(agent)
    assert provider.queries == []
    with pytest.raises(CapabilityError):
        _builder().validate_agent(agent)
    with pytest.raises(ValidationError):
        RetrievalPorts(knowledge=object())
    with pytest.raises(ValidationError):
        ContextBuilder(ToolDispatcher(ToolRegistry()), CAPABILITIES, [])


def test_task_input_schema_is_checked_before_retrieval(context):
    provider = KnowledgeProvider()
    configured = _agent(
        context, retrieval=_knowledge_policy(), input_schema={"type": "object", "required": ["topic"]}
    )
    with pytest.raises(ValidationError):
        asyncio.run(_builder(ports=RetrievalPorts(knowledge=provider)).prepare(configured))
    assert provider.queries == []


def test_provider_duplicate_identity_is_an_explicit_failure(context):
    source = _knowledge()
    builder = _builder(ports=RetrievalPorts(knowledge=KnowledgeProvider((source, source))))
    with pytest.raises(ProviderError) as error:
        asyncio.run(builder.prepare(_with_knowledge(context)))
    assert error.value.code == "duplicate_knowledge_result"


def test_partial_optional_evidence_packing_is_reported(context):
    source = _knowledge()
    first = replace(source, record=replace(source.record, content="x" * 40))
    second = replace(
        first, record=replace(first.record, ref=replace(first.record.ref, knowledge_id="second"))
    )
    builder = _builder(
        counter=RecordingCounter(), ports=RetrievalPorts(knowledge=KnowledgeProvider((first, second)))
    )
    prepared = asyncio.run(builder.prepare_with_report(_with_knowledge(context)))
    assert prepared.report["knowledge"]["status"] == "partially_included"
    assert (
        len(prepared.report["knowledge"]["packed"]) == len(prepared.report["knowledge"]["omitted"]) == 1
    )


def test_typed_evidence_rejects_contradictory_content_or_provenance():
    source = _knowledge()
    evidence = ContextEvidence(
        authorized_session=SESSION,
        evidence_id="k",
        source_ref=source.record.provenance.source_id,
        source_version=source.record.provenance.source_version,
        content=source.record.content,
        record=source,
    )
    with pytest.raises(ValidationError):
        replace(evidence, content="a contradictory source chunk")
    with pytest.raises(ValidationError):
        replace(evidence, record={})
    foreign = replace(
        source,
        record=replace(
            source.record,
            ref=replace(source.record.ref, scope=replace(source.record.ref.scope, user_id="foreign")),
        ),
    )
    with pytest.raises(CapabilityError):
        replace(evidence, record=foreign)
    remembered = _memory()
    private = replace(
        remembered,
        record=replace(
            remembered.record,
            ref=replace(
                remembered.record.ref, session=replace(remembered.record.ref.session, session_id="other")
            ),
        ),
    )
    with pytest.raises(CapabilityError):
        replace(
            evidence,
            record=private,
            source_ref=private.record.provenance.source_id,
            source_version=private.record.provenance.source_version,
            content=private.record.content,
        )


def _history_context(context, old_content="old " * 1000, recent_answer="recent answer"):
    history = _conversation((old_content, "old answer"), ("recent question", recent_answer))
    configured = _gateway(context, history)
    limits = replace(configured.definition.limits, max_context_tokens=1000)
    return replace(configured, definition=replace(configured.definition, limits=limits))


WIDE = replace(CAPABILITIES, max_context_tokens=1000)


def test_long_public_history_selects_whole_recent_exchanges_and_reports_omission(context):
    builder = _builder(counter=ContentCounter(), capabilities=WIDE)
    prepared = asyncio.run(builder.prepare_with_report(_history_context(context)))
    contents = [message.content for message in prepared.request.messages]
    assert "recent question" in contents and "recent answer" in contents
    assert not any(content.startswith("old ") for content in contents)
    assert prepared.report["history"] == {"available": 2, "packed": 1, "omitted": 1}
    assert ContentCounter().count(prepared.request) + 25 <= 1000


def test_public_history_never_keeps_half_of_an_oversized_recent_exchange(context):
    configured = _history_context(
        context, old_content="short", recent_answer="long recent answer " * 100
    )
    request = _builder(counter=ContentCounter(), capabilities=WIDE).build(configured)
    assert [message.content for message in request.messages[1:]] == ["my current question"]


def test_active_private_tool_exchange_stays_whole_and_overflow_is_explicit(context):
    call = ToolCall(call_id="call", name="echo")
    assistant = Message(role=Role.ASSISTANT, tool_calls=(call,))
    result = Message.from_tool_result(ToolResult.succeeded("call", {"content": "private" * 1000}))
    with pytest.raises(BudgetExceeded) as failure:
        _builder(counter=ContentCounter()).build(replace(context, exchange=(assistant, result)))
    assert failure.value.code == "context_budget_exceeded"


@pytest.mark.parametrize(
    "gateway,session,code",
    [(True, None, "memory_gateway_required"), (False, SESSION, "internal_agent_memory")],
)
def test_typed_memory_is_blocked_for_internal_context_on_each_entry_path(
    context, gateway, session, code
):
    configured = replace(context, evidence=(_memory_evidence(),), session=session)
    if gateway:
        configured = replace(configured, definition=replace(configured.definition, gateway=True))
    with pytest.raises(CapabilityError) as failure:
        _builder().build(configured)
    assert failure.value.code == code


@pytest.mark.parametrize(
    "error",
    [
        ProviderError("provider_unavailable", "Unavailable", retryable=True),
        NotFoundError("retrieval_version_unavailable", "Version unavailable"),
    ],
)
def test_explicit_optional_retrieval_reports_unavailable_without_claiming_empty(context, error):
    class Unavailable(KnowledgeProvider):
        async def retrieve(self, query):
            raise error

    policy = replace(_knowledge_policy(), failure_mode=RetrievalFailureMode.OMIT_UNAVAILABLE)
    builder = _builder(ports=RetrievalPorts(knowledge=Unavailable()))
    prepared = asyncio.run(builder.prepare_with_report(_with_knowledge(context, policy)))
    assert prepared.report["knowledge"]["status"] == "unavailable"
    assert prepared.report["knowledge"]["code"] == error.code
    assert len(prepared.request.messages) == 2


@pytest.mark.parametrize(
    "error",
    [
        CapabilityError("access_denied", "Denied"),
        ProviderError("access_denied", "Denied", retryable=True),
        ValidationError("invalid_source", "Invalid"),
        NotFoundError("missing_source_session", "Missing source"),
    ],
)
def test_optional_retrieval_never_suppresses_scope_schema_or_unknown_errors(context, error):
    class Rejected(KnowledgeProvider):
        async def retrieve(self, query):
            raise error

    policy = replace(_knowledge_policy(), failure_mode=RetrievalFailureMode.OMIT_UNAVAILABLE)
    builder = _builder(ports=RetrievalPorts(knowledge=Rejected()))
    with pytest.raises(type(error)) as failure:
        asyncio.run(builder.prepare(_with_knowledge(context, policy)))
    assert failure.value.code == error.code


def test_optional_timeout_closes_work_and_reports_unavailable(context):
    closed = []

    class Slow(KnowledgeProvider):
        async def retrieve(self, query):
            try:
                await asyncio.Future()
            finally:
                closed.append(True)

    policy = replace(
        _knowledge_policy(), timeout_seconds=0.001, failure_mode=RetrievalFailureMode.OMIT_UNAVAILABLE
    )
    builder = _builder(ports=RetrievalPorts(knowledge=Slow()))
    prepared = asyncio.run(builder.prepare_with_report(_with_knowledge(context, policy)))
    assert prepared.report["knowledge"]["status"] == "unavailable"
    assert prepared.report["knowledge"]["code"] == "context_retrieval_timeout" and closed == [True]


def test_zero_tool_budget_hides_domain_tools(context):
    async def unused(arguments, trusted):
        pytest.fail("Configuration must not execute a handler")

    domain = ToolDefinition(
        name="echo", version="1", description="Domain", input_schema={"type": "object"}
    )
    registry = ToolRegistry((BoundTool(definition=domain, handler=unused),))
    agent = replace(
        context.definition,
        allowed_tools=(ToolRef(name="echo", version="1"),),
        limits=replace(context.definition.limits, max_tool_calls=0),
    )
    builder = _builder(registry, capabilities=replace(CAPABILITIES, supports_tools=True))
    assert builder.definitions_for(agent) == (domain,)
    assert builder.build(replace(context, definition=agent)).tools == ()


def test_async_preparation_does_not_block_deadline_on_local_token_counter(context):
    import threading

    async def exercise():
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()

        class BlockingCounter:
            def count(self, request):
                entered.set()
                try:
                    release.wait(1)
                    return 10
                finally:
                    finished.set()

        task = asyncio.create_task(_builder(counter=BlockingCounter()).prepare(context))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(task, 0.005)
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 1)

    asyncio.run(exercise())


def test_retrieval_report_measures_filters_latency_and_complete_request_overhead(context):
    builder = _builder(
        counter=RecordingCounter(), ports=RetrievalPorts(knowledge=KnowledgeProvider((_knowledge(),)))
    )
    prepared = asyncio.run(builder.prepare_with_report(_with_knowledge(context)))
    report = prepared.report
    assert report["knowledge"]["filters"]["collections"] == ["cv"]
    assert report["knowledge"]["filters"]["snapshots"] == ["published-1"]
    assert report["preparation"]["retrieval_seconds"] >= 0
    assert report["preparation"]["input_tokens"] == 10 + len(_knowledge().record.content)
    assert report["preparation"]["evidence_token_delta"] == len(_knowledge().record.content)
    assert "CV models" not in json.dumps(report) and "approved CV knowledge" not in json.dumps(report)
