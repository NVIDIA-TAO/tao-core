# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CV catalog as knowledge: ingestion, the policy, and catalog evidence in an agent's request."""

import asyncio

from harness_support import site

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.knowledge import EvidenceChunk
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    ModelCapabilities,
    ModelRef,
    Role,
)
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.harness.agents.definitions import AgentDefinition, ExecutionLimits
from khai.harness.context.builder import ContextBuilder, ContextInput
from khai.harness.context.retrieval import RetrievalPorts
from khai.harness.cv.knowledge import (
    CATALOG_COLLECTION,
    catalog_policy,
    catalog_records,
    ingest_catalog,
)
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.tools.dispatcher import ToolDispatcher
from khai.harness.tools.loop import run_tool_loop
from khai.harness.tools.registry import ToolContext, ToolRegistry

SCOPE = AccessScope(user_id="u", workspace_id="w")
SESSION = SessionKey(scope=SCOPE, session_id="s")


class MemoryKnowledge:
    """A structured store in memory: exact refs, substring match on the query text."""

    def __init__(self):
        self.records = {}

    async def ingest(self, record):
        self.records.setdefault(record.ref, record)
        return record.ref

    async def retrieve(self, query):
        chunks = [
            EvidenceChunk(record=record)
            for record in self.records.values()
            if record.ref.collection in query.collections
            and (not query.snapshots or record.ref.snapshot in query.snapshots)
            and query.text.casefold() in record.content.casefold()
        ]
        return tuple(chunks[: query.limit])


def test_each_catalog_model_is_one_record_in_the_current_snapshot(tmp_path):
    catalog = CvModelCatalog(site())
    records = catalog_records(catalog, SCOPE)

    assert sorted(record.model for record in records) == sorted(
        summary["id"] for summary in catalog.summaries()
    )
    assert {record.ref.collection for record in records} == {CATALOG_COLLECTION}
    assert len({record.ref.snapshot for record in records}) == 1
    assert all('"metrics"' in record.content for record in records)


def test_ingesting_the_same_catalog_twice_stores_each_record_once(tmp_path):
    catalog, knowledge = CvModelCatalog(site()), MemoryKnowledge()
    first = asyncio.run(ingest_catalog(knowledge, catalog, SCOPE))
    second = asyncio.run(ingest_catalog(knowledge, catalog, SCOPE))
    assert first == second and len(knowledge.records) == len(catalog.summaries())


class _Answers:
    def __init__(self):
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        return LLMTurn(text="done", finish_reason=FinishReason.END_TURN)


def test_an_agent_with_the_catalog_policy_gets_the_catalog_as_evidence(tmp_path):
    catalog, knowledge = CvModelCatalog(site()), MemoryKnowledge()
    snapshot = asyncio.run(ingest_catalog(knowledge, catalog, SCOPE))
    dispatcher = ToolDispatcher(ToolRegistry(()))
    builder = ContextBuilder(
        dispatcher,
        ModelCapabilities(max_context_tokens=10_000, max_output_tokens=1_000),
        RetrievalPorts(knowledge=knowledge),
    )
    definition = AgentDefinition(
        ref=AgentRef(name="cv", version="1"),
        task_name="cv_loop",
        instructions="Create the plan.",
        instruction_role=Role.SYSTEM,
        model=AgentModelConfig(model=ModelRef(provider="t", name="m"), max_output_tokens=100),
        limits=ExecutionLimits(
            max_model_turns=2,
            max_tool_calls=2,
            max_handoffs=0,
            model_timeout_seconds=5,
            tool_timeout_seconds=1,
            invocation_timeout_seconds=5,
            max_context_tokens=10_000,
            context_reserve_tokens=100,
        ),
        allowed_tools=(),
        retrieval=catalog_policy(snapshot),
    )
    model = _Answers()
    result = asyncio.run(
        run_tool_loop(
            model,
            builder,
            ContextInput(definition=definition, task={"intent": "segment"}, session=SESSION),
            ToolContext(owner="s", session=SESSION),
        )
    )

    evidence = model.requests[0].messages[1].content
    assert '"kind": "retrieved_evidence"' in evidence and "task profile" in evidence
    assert result.context_report["knowledge"]["status"] == "included"
    assert len(result.context_report["knowledge"]["retrieved"]) == len(catalog.summaries())
