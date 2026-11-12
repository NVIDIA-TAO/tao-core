# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scorecards measure actual ranked chunks without exposing source content."""

import asyncio
from dataclasses import replace

import pytest

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ValidationError
from khai.integrations.knowledge.evaluation import RetrievalCase, evaluate_retrieval

SCOPE = AccessScope(user_id="u", workspace_id="w")
QUERY = KnowledgeQuery(
    session=SessionKey(scope=SCOPE, session_id="s"),
    text="private question",
    collections=("docs",),
    snapshots=("snap",),
    limit=3,
)


def evidence(source, chunk):
    return EvidenceChunk(
        record=KnowledgeRecord(
            ref=KnowledgeRef(
                knowledge_id=chunk, scope=SCOPE, collection="docs", snapshot="snap", version="v"
            ),
            content="private chunk",
            approved_by="fixture",
            provenance=RetrievalProvenance(source_id=source, source_version="v", source_sha256="a" * 64),
        )
    )


def test_mrr_counts_duplicate_source_chunks_in_the_returned_rank():
    class Provider:
        async def retrieve(self, query):
            return (evidence("irrelevant", "1"), evidence("irrelevant", "2"), evidence("target", "3"))

    case = RetrievalCase(case_id="rank-test", query=QUERY, relevant_sources=frozenset({"target"}))
    result = asyncio.run(evaluate_retrieval(Provider(), (case,)))
    assert result["mean_recall_at_k"] == 1.0
    assert result["mrr_at_k"] == pytest.approx(1 / 3)
    assert "private" not in str(result)


@pytest.mark.parametrize("case_id", [None, 1, ""])
def test_invalid_case_ids_are_typed_errors(case_id):
    with pytest.raises(ValidationError):
        RetrievalCase(case_id=case_id, query=QUERY, relevant_sources=frozenset())


def test_provider_count_is_checked():
    class Provider:
        async def retrieve(self, query):
            return (evidence("source", "1"), evidence("source", "2"))

    case = RetrievalCase(case_id="limit", query=replace(QUERY, limit=1), relevant_sources=frozenset())
    with pytest.raises(ValidationError):
        asyncio.run(evaluate_retrieval(Provider(), (case,)))
