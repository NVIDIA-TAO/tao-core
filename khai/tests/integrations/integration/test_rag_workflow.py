# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Document build/publication/retrieval with real SQLite and sqlite-vec, controlled embeddings."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from khai.core.contracts.embeddings import EmbeddingResult, EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeQuery
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ConflictError, ProviderError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.knowledge.evaluation import RetrievalCase, evaluate_retrieval
from khai.integrations.knowledge.sources import SourceInput
from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore
from khai.integrations.knowledge.workflow import build_snapshot, prepare_snapshot, stage_snapshot

SPACE = EmbeddingSpace(
    provider="controlled",
    model="three-topics",
    revision="v1",
    dimensions=3,
    configuration_sha256="a" * 64,
)
SCOPE = AccessScope(user_id="fixture-user", workspace_id="fixture-workspace")


class Embedder:
    space = SPACE
    fail = False

    async def embed(self, request):
        if self.fail:
            raise ProviderError("retrieval_unavailable", "Controlled failure", retryable=True)
        vectors = []
        for text in request.texts:
            lowered = text.lower()
            if any(word in lowered for word in ("budget", "time", "quota")):
                vectors.append((1.0, 0.0, 0.0))
            elif any(word in lowered for word in ("cancel", "stop")):
                vectors.append((0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0))
        return EmbeddingResult(space=SPACE, vectors=tuple(vectors))


def prepared(snapshot="s1"):
    return prepare_snapshot(
        [
            SourceInput(
                source_id="budget-guide",
                source_version="v1",
                name="budget.md",
                data=b"# Project budgets\nBudget measures Job execution time; idle gaps do not count.",
            ),
            SourceInput(
                source_id="cancel-guide",
                source_version="v1",
                name="cancel.md",
                data=b"# Cancellation\nCancel the Project to stop its persistent container.",
            ),
        ],
        scope=SCOPE,
        collection="docs",
        snapshot=snapshot,
        approved_by="fixture-curator",
        embedding_space=SPACE,
    )


def query(text, snapshots=()):
    return KnowledgeQuery(
        session=SessionKey(scope=SCOPE, session_id="test-session"),
        text=text,
        collections=("docs",),
        snapshots=snapshots,
        limit=2,
    )


def test_build_reopen_evaluate_and_idempotent_publication(tmp_path):
    async def scenario():
        config = SQLiteRAGConfig(
            path=tmp_path / "rag.sqlite", scope=SCOPE, embedding_space=SPACE, min_cosine_similarity=0.5
        )
        store = await SQLiteRAGStore.open(config, Embedder())
        first = prepared()
        report = await stage_snapshot(store, first)
        assert report.receipt is None
        assert await store.knowledge.retrieve(query("quota")) == ()
        published = await build_snapshot(store, first, operation_id="publish1", expected_generation=0)
        assert published.receipt.head.current_snapshot == "s1"
        assert "content" not in report.to_dict()
        await store.close()
        store = await SQLiteRAGStore.open(config, Embedder())
        result = await store.knowledge.retrieve(query("quota", ("s1",)))
        assert result[0].record.provenance.source_id == "budget-guide"
        assert result[0].record.citation.heading_path == ("Project budgets",)
        await store.rebuild_fts(first.spec.key)
        assert await store.knowledge.retrieve(query("quota", ("s1",))) == result
        second = prepared("s2")
        await build_snapshot(store, second, operation_id="publish2", expected_generation=1)
        replay = await build_snapshot(store, first, operation_id="publish1", expected_generation=0)
        assert replay.receipt == published.receipt
        assert (await store.collections.get_head(first.spec.key.collection)).current_snapshot == "s2"
        score = await evaluate_retrieval(
            store.knowledge,
            (
                RetrievalCase(
                    case_id="paraphrase",
                    query=query("quota", ("s1",)),
                    relevant_sources=frozenset({"budget-guide"}),
                ),
                RetrievalCase(
                    case_id="no-answer", query=query("astronomy", ("s1",)), relevant_sources=frozenset()
                ),
            ),
        )
        assert score["mean_recall_at_k"] == score["mrr_at_k"] == score["no_answer_accuracy"] == 1.0
        assert "quota" not in str(score) and "Budget measures" not in str(score)
        await store.close()

    asyncio.run(scenario())


def test_failed_embedding_or_wrong_manifest_never_replaces_current(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await SQLiteRAGStore.open(
            SQLiteRAGConfig(path=tmp_path / "rag.sqlite", scope=SCOPE, embedding_space=SPACE), embedder
        )
        first = prepared()
        await build_snapshot(store, first, operation_id="one", expected_generation=0)
        embedder.fail = True
        with pytest.raises(ProviderError):
            await build_snapshot(store, prepared("bad"), operation_id="bad", expected_generation=1)
        embedder.fail = False
        assert (await store.collections.get_head(first.spec.key.collection)).current_snapshot == "s1"
        await build_snapshot(store, prepared("good"), operation_id="good", expected_generation=1)
        with pytest.raises(ConflictError):
            await build_snapshot(store, prepared("stale"), operation_id="stale", expected_generation=1)
        assert (await store.collections.get_head(first.spec.key.collection)).current_snapshot == "good"
        await store.close()

    asyncio.run(scenario())


def test_live_cpu_model_through_sqlite_vec(tmp_path, monkeypatch):
    """Opt-in qualification: no download and no real documents or remote endpoint."""
    import os

    directory = os.environ.get("KHAI_TEST_EMBEDDING_DIR")
    if not directory:
        pytest.skip("Set KHAI_TEST_EMBEDDING_DIR to an explicitly provisioned local CPU model")
    from khai.integrations.knowledge.embeddings import LocalCPUEmbeddingConfig, LocalCPUEmbeddingProvider

    async def scenario():
        embedder = await LocalCPUEmbeddingProvider.open(
            LocalCPUEmbeddingConfig(model_directory=Path(directory))
        )
        docs = [
            SourceInput(
                source_id="gpu",
                source_version="v1",
                name="gpu.md",
                data=b"The controller stops projects when their GPU time budget expires.",
            ),
            SourceInput(
                source_id="cat",
                source_version="v1",
                name="cat.md",
                data=b"Cats sleep on warm windowsills and enjoy afternoon naps.",
            ),
        ]
        build = prepare_snapshot(
            docs,
            scope=SCOPE,
            collection="docs",
            snapshot="cpu",
            approved_by="test",
            embedding_space=embedder.space,
            fits_document=embedder.fits_document,
        )
        store = await SQLiteRAGStore.open(
            SQLiteRAGConfig(path=tmp_path / "cpu.sqlite", scope=SCOPE, embedding_space=embedder.space),
            embedder,
        )
        await build_snapshot(store, build, operation_id="publish", expected_generation=0)
        found = await store.knowledge.retrieve(query("What happens when compute time runs out?"))
        assert found[0].record.provenance.source_id == "gpu"
        assert found[0].record.citation is not None
        await store.close()

    asyncio.run(scenario())


def test_workflow_telemetry_preserves_content_privacy_and_published_evidence(tmp_path):
    events = []
    recorder = TelemetryRecorder(SimpleNamespace(emit=events.append), SCOPE)
    secret = b"PRIVATE_KNOWLEDGE budget quota"

    async def scenario():
        store = await SQLiteRAGStore.open(
            SQLiteRAGConfig(path=tmp_path / "rag.sqlite", scope=SCOPE, embedding_space=SPACE),
            Embedder(),
            telemetry=recorder,
        )
        snapshot = prepare_snapshot(
            [SourceInput(source_id="source-one", source_version="v1", name="doc.txt", data=secret)],
            scope=SCOPE,
            collection="docs",
            snapshot="one",
            approved_by="reviewer",
            embedding_space=SPACE,
            telemetry=recorder,
        )
        await build_snapshot(store, snapshot, operation_id="publish", expected_generation=0)
        found = await store.knowledge.retrieve(query("budget"))
        assert found and found[0].record.content == secret.decode()
        await evaluate_retrieval(
            store.knowledge,
            (
                RetrievalCase(
                    case_id="held-out-1", query=query("budget"), relevant_sources=frozenset({"source-one"})
                ),
            ),
            telemetry=recorder,
        )
        await store.close()

    asyncio.run(scenario())
    assert recorder.failed_events == 0
    names = {event.event_name for event in events}
    assert {
        "knowledge.parse",
        "knowledge.chunk",
        "knowledge.prepare",
        "knowledge.ingest",
        "knowledge.publish",
        "knowledge.index_search",
        "knowledge.retrieve",
        "knowledge.benchmark_case",
    } <= names
    retrieved = next(event for event in events if event.event_name == "knowledge.retrieve")
    assert retrieved.measurements["result_count"] == 1
    assert "PRIVATE_KNOWLEDGE" not in str([event.to_dict() for event in events])
