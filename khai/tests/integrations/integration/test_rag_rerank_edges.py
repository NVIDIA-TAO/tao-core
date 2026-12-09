# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: the reranker client and the provider's rerank path."""

import asyncio

import httpx
import pytest

from khai.core.contracts.embeddings import EmbeddingResult, EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeQuery
from khai.core.contracts.knowledge_collections import CollectionKey, SnapshotKey
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ProviderError
from khai.integrations.knowledge.rerank import EndpointReranker, EndpointRerankerConfig
from khai.integrations.knowledge.sources import SourceInput
from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore
from khai.integrations.knowledge.workflow import build_snapshot, prepare_snapshot

SPACE = EmbeddingSpace(provider="qa", model="axis", revision="1", dimensions=3, configuration_sha256="b" * 64)
SCOPE = AccessScope(user_id="qa-user", workspace_id="qa-ws")


class Embedder:
    space = SPACE

    async def embed(self, request):
        vectors = []
        for text in request.texts:
            lowered = text.lower()
            if "budget" in lowered:
                vectors.append((1.0, 0.0, 0.0))
            elif "cancel" in lowered:
                vectors.append((0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0))
        return EmbeddingResult(space=SPACE, vectors=tuple(vectors))


DOCS = {
    "budget-a": "# Budget A\nThe budget counts Job time.",
    "budget-b": "# Budget B\nA budget stops the plan when spent.",
    "cancel": "# Cancel\nCancel stops the container.",
    "other": "# Other\nUnrelated sourdough notes.",
}


def snapshot(name="s1", docs=DOCS):
    return prepare_snapshot(
        [
            SourceInput(source_id=key, source_version="v1", name=f"{key}.md", data=text.encode())
            for key, text in docs.items()
        ],
        scope=SCOPE,
        collection="docs",
        snapshot=name,
        approved_by="qa",
        embedding_space=SPACE,
    )


def query(text="budget", limit=2, **changes):
    return KnowledgeQuery(
        session=SessionKey(scope=SCOPE, session_id="qa"),
        text=text,
        collections=("docs",),
        limit=limit,
        **changes,
    )


class Scripted:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def rerank(self, text, passages):
        self.calls.append(list(passages))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer(passages) if callable(self.answer) else self.answer


def retrieve(tmp_path, reranker, q=None, docs=DOCS, staged=False):
    async def scenario():
        config = SQLiteRAGConfig(
            path=tmp_path / "rag.sqlite", scope=SCOPE, embedding_space=SPACE, rerank_candidates=10
        )
        store = await SQLiteRAGStore.open(config, Embedder(), reranker=reranker)
        try:
            await build_snapshot(store, snapshot(docs=docs), operation_id="p1", expected_generation=0)
            if staged:
                key = SnapshotKey(collection=CollectionKey(scope=SCOPE, collection="docs"), snapshot="s1")
                return await store.knowledge.retrieve_snapshot(q or query(), key)
            return await store.knowledge.retrieve(q or query())
        finally:
            await store.close()

    return asyncio.run(scenario())


def test_a_partial_ranking_does_not_drop_unranked_candidates_below_the_limit(tmp_path):
    """A reranker that ranks only its top passage (a top_n-style answer) should not shrink the result
    below the limit: unranked candidates follow in fused order."""
    reranker = Scripted(lambda passages: (len(passages) - 1,))
    found = retrieve(tmp_path, reranker, query(limit=3))
    assert len(reranker.calls[0]) > 1
    assert len(found) == min(3, len(reranker.calls[0])), [item.record.provenance.source_id for item in found]


def test_a_retryable_reranker_failure_is_a_retryable_retrieval_error(tmp_path):
    reranker = Scripted(ProviderError("retrieval_unavailable", "down", retryable=True))
    with pytest.raises(ProviderError) as error:
        retrieve(tmp_path, reranker)
    assert error.value.info.retryable and error.value.info.code == "retrieval_unavailable"


def test_an_invalid_reranker_response_propagates_as_a_provider_error(tmp_path):
    reranker = Scripted(ProviderError("invalid_rerank_response", "bad"))
    with pytest.raises(ProviderError) as error:
        retrieve(tmp_path, reranker)
    assert error.value.info.code == "invalid_rerank_response"


def test_an_unexpected_reranker_exception_is_not_swallowed(tmp_path):
    """A reranker is injected code: a bug in it (RuntimeError) surfaces as itself. The endpoint reranker
    turns its own transport and response failures into ProviderError (test_rag_rerank)."""
    reranker = Scripted(RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        retrieve(tmp_path, reranker)


def test_one_candidate_skips_the_reranker(tmp_path):
    reranker = Scripted(ProviderError("x", "never called"))
    found = retrieve(
        tmp_path,
        reranker,
        query("cancel", limit=1, min_similarity=0.9),
        docs={"cancel": DOCS["cancel"], "other": DOCS["other"]},
    )
    assert len(found) == 1 and reranker.calls == []


def test_the_limit_holds_after_reranking(tmp_path):
    reranker = Scripted(lambda passages: tuple(reversed(range(len(passages)))))
    found = retrieve(tmp_path, reranker, query(limit=1))
    assert len(found) == 1 and len(reranker.calls[0]) > 1


def test_min_similarity_filters_before_the_reranker(tmp_path):
    reranker = Scripted(lambda passages: tuple(reversed(range(len(passages)))))
    found = retrieve(tmp_path, reranker, query("budget", limit=4, min_similarity=0.9))
    assert all("budget" in passage.lower() for passage in reranker.calls[0])
    assert {item.record.provenance.source_id for item in found} == {"budget-a", "budget-b"}


def test_retrieve_snapshot_also_reranks(tmp_path):
    reranker = Scripted(lambda passages: tuple(reversed(range(len(passages)))))
    retrieve(tmp_path, reranker, query(limit=2), staged=True)
    assert reranker.calls


def rerank_http(response):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response)) as client:
            reranker = EndpointReranker(
                EndpointRerankerConfig(url="https://r.example/v1/ranking", model="m"), client
            )
            return await reranker.rerank("q", ["a", "b", "c"])

    return asyncio.run(run())


def test_the_endpoint_may_return_a_partial_ranking():
    assert rerank_http(httpx.Response(200, json={"rankings": [{"index": 1, "logit": 0.3}]})) == (1,)


@pytest.mark.parametrize(("status", "retryable"), [(400, False), (408, True), (429, True), (503, True)])
def test_http_failures_are_retryable_only_when_transient(status, retryable):
    with pytest.raises(ProviderError) as error:
        rerank_http(httpx.Response(status))
    assert error.value.info.retryable is retryable


@pytest.mark.parametrize("logit", ["nan", None, "x"])
def test_bad_logits_are_invalid_responses(logit):
    with pytest.raises(ProviderError) as error:
        rerank_http(httpx.Response(200, json={"rankings": [{"index": 0, "logit": logit}]}))
    assert error.value.info.code == "invalid_rerank_response"


def test_a_missing_credential_is_refused_before_the_call(monkeypatch):
    monkeypatch.delenv("QA_RERANK_KEY", raising=False)
    calls = []

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(200))
        ) as c:
            config = EndpointRerankerConfig(
                url="https://r.example/x", model="m", api_key_env_var="QA_RERANK_KEY"
            )
            return await EndpointReranker(config, c).rerank("q", ["a"])

    with pytest.raises(ProviderError):
        asyncio.run(run())
    assert calls == []
