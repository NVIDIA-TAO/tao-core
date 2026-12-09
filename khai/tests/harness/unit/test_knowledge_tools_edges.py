# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: knowledge_search and model_facts."""

import asyncio
import json

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.retrieval import CitationLocation, RetrievalProvenance
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.tools import ToolFailure
from khai.core.cv.knowledge import load_registry
from khai.core.errors import ProviderError
from khai.harness.agents.knowledge_tools import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    MAX_OUTPUT_BYTES,
    SEARCH_SCHEMA,
    knowledge_search_binding,
    model_facts_binding,
)
from khai.harness.tools.registry import ToolContext

SCOPE = AccessScope(user_id="u", workspace_id="w")


def chunk(index=0, text="Nearest pool neighbours; top_k 25."):
    return EvidenceChunk(
        record=KnowledgeRecord(
            ref=KnowledgeRef(
                knowledge_id=f"{index:064x}",
                scope=SCOPE,
                collection="khai-methods",
                snapshot="g1",
                version="v" * 64,
            ),
            content=text,
            provenance=RetrievalProvenance(
                source_id=f"khai:x/{index}",
                source_version="1",
                source_sha256="a" * 64,
                source_url="khai/core/cv/x.py",
                source_revision="0.1.0",
            ),
            approved_by="generator",
            citation=CitationLocation(heading_path=("Method", "Parameters")),
        )
    )


class Knowledge:
    def __init__(self, result=()):
        self.queries, self.result = [], result

    async def retrieve(self, query):
        self.queries.append(query)
        return self.result


def call(binding, arguments, context=None):
    return asyncio.run(binding.handler(arguments, context or ToolContext(owner="u")))


def test_search_without_a_session_uses_the_configured_scope_and_the_default_limit():
    knowledge = Knowledge((chunk(),))
    binding = knowledge_search_binding(
        knowledge, SCOPE, ("khai-methods",), floors={"khai-methods": None}, record_request=None
    )
    result = call(binding, {"query": "knn"}, ToolContext(owner="u", session=None))
    assert result["found"] is True
    query = knowledge.queries[0]
    assert query.session.scope == SCOPE and query.limit == DEFAULT_LIMIT and query.min_similarity is None


def test_search_awaits_an_async_record_request_with_the_filters():
    recorded = []

    async def record(**values):
        await asyncio.sleep(0)
        recorded.append(values)

    binding = knowledge_search_binding(
        Knowledge(), SCOPE, ("khai-methods",), floors={"khai-methods": 0.5}, record_request=record
    )
    result = call(
        binding, {"query": "q" * 2000, "model": "siglip2-pas", "limit": MAX_LIMIT}, ToolContext(owner="u")
    )
    assert result["found"] is False
    assert recorded == [
        {
            "question": "q" * 200,
            "collections": ("khai-methods",),
            "model": "siglip2-pas",
            "task": None,
            "stage": None,
        }
    ]


def test_a_failing_update_request_does_not_turn_not_found_into_a_crash():
    def record(**values):
        raise ProviderError("knowledge_store_unavailable", "database is locked")

    binding = knowledge_search_binding(
        Knowledge(), SCOPE, ("khai-methods",), floors={"khai-methods": 0.5}, record_request=record
    )
    try:
        result = call(binding, {"query": "anything"})
    except Exception as error:  # the not-found answer should survive a failed bookkeeping write
        raise AssertionError(f"knowledge_search raised {type(error).__name__}") from error
    assert isinstance(result, ToolFailure) or result["found"] is False


def test_limit_schema_bounds():
    assert SEARCH_SCHEMA["properties"]["limit"] == {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT}


def test_a_full_page_of_default_sized_passages_fits_the_output_limit():
    evidence = tuple(chunk(index, "x" * 680) for index in range(MAX_LIMIT))
    binding = knowledge_search_binding(
        Knowledge(evidence), SCOPE, ("khai-methods",), floors={"khai-methods": None}, record_request=None
    )
    result = call(binding, {"query": "q", "limit": MAX_LIMIT})
    assert len(json.dumps(result, ensure_ascii=False).encode()) < MAX_OUTPUT_BYTES


def test_model_facts_with_a_precision_but_no_model():
    binding = model_facts_binding(lambda: (load_registry(), {"siglip2-pas": ["pas"]}))
    result = call(binding, {"precision": "int8"})
    assert result["facts"] and all(fact["precision"] == "int8" for fact in result["facts"])
    assert result["on_site"] == {"siglip2-pas": ["pas"]}


def test_model_facts_without_arguments_fits_the_output_limit():
    binding = model_facts_binding(lambda: (load_registry(), {}))
    result = call(binding, {})
    assert len(json.dumps(result, ensure_ascii=False).encode()) < MAX_OUTPUT_BYTES


def test_model_facts_reports_a_broken_registry_as_a_tool_failure():
    def broken():
        raise ValueError("The knowledge registry file x.yaml must be a mapping")

    result = call(model_facts_binding(broken), {"model": "siglip2-pas"})
    assert isinstance(result, ToolFailure) and "x.yaml" in result.message
