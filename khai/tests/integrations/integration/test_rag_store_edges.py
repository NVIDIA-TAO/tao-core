# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: restore, the similarity floor, staged retrieval, update requests, stored-record
compatibility."""

import asyncio
import json
from dataclasses import replace

import pytest

from khai.core.contracts.embeddings import EmbeddingResult, EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeQuery
from khai.core.contracts.knowledge_collections import CollectionKey, SnapshotKey, SnapshotStatus
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import ConflictError, KhaiError, NotFoundError, ValidationError
from khai.integrations.knowledge.embeddings import fingerprint
from khai.integrations.knowledge.sources import SourceInput
from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore, canonical
from khai.integrations.knowledge.workflow import build_snapshot, prepare_snapshot, stage_snapshot

SPACE = EmbeddingSpace(
    provider="c", model="three", revision="v1", dimensions=3, configuration_sha256="a" * 64
)
SCOPE = AccessScope(user_id="qa-user", workspace_id="qa-ws")
OTHER = AccessScope(user_id="qa-other", workspace_id="qa-ws")


class Embedder:
    space = SPACE

    async def embed(self, request):
        vectors = []
        for text in request.texts:
            lowered = text.lower()
            if any(word in lowered for word in ("budget", "quota")):
                vectors.append((1.0, 0.0, 0.0))
            elif any(word in lowered for word in ("cancel", "stop")):
                vectors.append((0.0, 1.0, 0.0))
            else:
                vectors.append((0.0, 0.0, 1.0))
        return EmbeddingResult(space=SPACE, vectors=tuple(vectors))


BUDGET = b"---\nstage: planning\nmodel: m1\n---\n# Project budgets\nBudget measures Job execution time.\n"
CANCEL = b"---\nstage: running\nmodel: m2\n---\n# Cancellation\nCancel the Project to stop its container.\n"


def prepared(snapshot="s1", scope=SCOPE, budget_version="v1"):
    return prepare_snapshot(
        [
            SourceInput(source_id="budget", source_version=budget_version, name="budget.md", data=BUDGET),
            SourceInput(source_id="cancel", source_version="v1", name="cancel.md", data=CANCEL),
        ],
        scope=scope,
        collection="docs",
        snapshot=snapshot,
        approved_by="qa",
        embedding_space=SPACE,
    )


def query(text, scope=SCOPE, **changes):
    values = {"collections": ("docs",), "limit": 5, **changes}
    return KnowledgeQuery(session=SessionKey(scope=scope, session_id="qa"), text=text, **values)


async def opened(tmp_path, scope=SCOPE, **config):
    settings = SQLiteRAGConfig(path=tmp_path / "rag.sqlite", scope=scope, embedding_space=SPACE, **config)
    return await SQLiteRAGStore.open(settings, Embedder())


def run(coroutine):
    return asyncio.run(coroutine)


# --- restore
# ---------------------------------------------------------------------------------------------------


def test_restore_after_the_current_snapshot_was_retired(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first, second = prepared("s1"), prepared("s2")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        await build_snapshot(store, second, operation_id="p2", expected_generation=1)
        retired = await store.collections.retire(second.spec.key, operation_id="t2", expected_generation=2)
        assert retired.head.current_snapshot is None and retired.head.generation == 3
        assert await store.knowledge.retrieve(query("quota")) == ()
        receipt = await store.collections.restore(first.spec.key, operation_id="r1", expected_generation=3)
        assert receipt.head.current_snapshot == "s1" and receipt.head.generation == 4
        assert (await store.knowledge.retrieve(query("quota")))[0].record.ref.snapshot == "s1"
        await store.close()

    run(scenario())


def test_an_operation_id_used_by_publish_cannot_be_reused_for_restore_or_retire(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first, second = prepared("s1"), prepared("s2")
        await build_snapshot(store, first, operation_id="op", expected_generation=0)
        await build_snapshot(store, second, operation_id="p2", expected_generation=1)
        for operation in (store.collections.restore, store.collections.retire):
            with pytest.raises(ConflictError) as error:
                await operation(first.spec.key, operation_id="op", expected_generation=2)
            assert error.value.info.code == "knowledge_operation_changed"
        await store.close()

    run(scenario())


def test_a_restore_replayed_after_the_head_moved_returns_its_first_receipt(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first, second, third = prepared("s1"), prepared("s2"), prepared("s3", budget_version="v2")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        await build_snapshot(store, second, operation_id="p2", expected_generation=1)
        receipt = await store.collections.restore(first.spec.key, operation_id="r1", expected_generation=2)
        await build_snapshot(store, third, operation_id="p3", expected_generation=3)
        assert (
            await store.collections.restore(first.spec.key, operation_id="r1", expected_generation=2)
            == receipt
        )
        assert (await store.collections.get_head(first.spec.key.collection)).current_snapshot == "s3"
        await store.close()

    run(scenario())


def test_restore_of_a_failed_snapshot_is_refused(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first, second = prepared("s1"), prepared("s2")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        await stage_snapshot(store, second)
        state = await store.collections.get_snapshot(second.spec.key)
        await store._call(
            lambda connection: store.collections._save_snapshot(
                connection, replace(state, status=SnapshotStatus.FAILED)
            )
        )
        with pytest.raises(ConflictError):
            await store.collections.restore(second.spec.key, operation_id="r", expected_generation=1)
        with pytest.raises(NotFoundError):
            await store.knowledge.retrieve_snapshot(query("quota"), second.spec.key)
        await store.close()

    run(scenario())


# --- similarity floor
# ------------------------------------------------------------------------------------------


def test_the_configured_minimum_cosine_still_applies_when_the_query_floor_is_lower(tmp_path):
    async def scenario():
        store = await opened(tmp_path, min_cosine_similarity=0.5)
        await build_snapshot(store, prepared(), operation_id="p1", expected_generation=0)
        assert await store.knowledge.retrieve(query("project", min_similarity=-1.0)) == ()
        await store.close()

    run(scenario())


def test_a_floor_with_filters_and_limit(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        await build_snapshot(store, prepared(), operation_id="p1", expected_generation=0)
        assert await store.knowledge.retrieve(query("quota", min_similarity=0.9, stage="running")) == ()
        found = await store.knowledge.retrieve(
            query("quota", min_similarity=0.9, stage="planning", model="m1")
        )
        assert [item.record.provenance.source_id for item in found] == ["budget"]
        assert len(await store.knowledge.retrieve(query("project quota", min_similarity=0.0, limit=1))) == 1
        await store.close()

    run(scenario())


def test_with_a_floor_a_keyword_only_match_is_not_returned_beside_a_close_passage(tmp_path):
    # KnowledgeQuery.min_similarity: "keyword-only matches are then not evidence". "project" matches both
    # passages by keyword; only the budget passage is close (cosine 1); the cancellation one has cosine 0.
    async def scenario():
        store = await opened(tmp_path)
        await build_snapshot(store, prepared(), operation_id="p1", expected_generation=0)
        found = await store.knowledge.retrieve(query("project quota", min_similarity=0.9))
        await store.close()
        return [item.record.provenance.source_id for item in found]

    assert run(scenario()) == ["budget"]


def test_floor_boundaries_are_accepted():
    for value in (-1, 1, 0, -1.0, 1.0):
        assert query("q", min_similarity=value).min_similarity == value
    with pytest.raises(ValidationError):
        query("q", min_similarity=True)


# --- retrieve_snapshot
# ---------------------------------------------------------------------------------------


def test_retrieve_snapshot_reads_a_published_snapshot_that_is_not_current(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first, second = prepared("s1"), prepared("s2", budget_version="v2")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        await build_snapshot(store, second, operation_id="p2", expected_generation=1)
        found = await store.knowledge.retrieve_snapshot(query("quota"), first.spec.key)
        assert {item.record.ref.snapshot for item in found} == {"s1"}
        pinned = await store.knowledge.retrieve_snapshot(query("quota", snapshots=("s1",)), first.spec.key)
        assert pinned == found
        with pytest.raises(ValidationError):
            await store.knowledge.retrieve_snapshot(query("quota", snapshots=("s2",)), first.spec.key)
        await store.close()

    run(scenario())


def test_retrieve_snapshot_refuses_a_retired_snapshot(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        first = prepared("s1")
        await build_snapshot(store, first, operation_id="p1", expected_generation=0)
        await store.collections.retire(first.spec.key, operation_id="t1", expected_generation=1)
        with pytest.raises(NotFoundError):
            await store.knowledge.retrieve_snapshot(query("quota"), first.spec.key)
        await store.close()

    run(scenario())


def test_retrieve_snapshot_honours_source_versions(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        staged = prepared("s1")
        await stage_snapshot(store, staged)
        found = await store.knowledge.retrieve_snapshot(
            query("quota project", source_versions=("v1",)), staged.spec.key
        )
        assert found
        with pytest.raises(NotFoundError):
            await store.knowledge.retrieve_snapshot(query("quota", source_versions=("v9",)), staged.spec.key)
        await store.close()

    run(scenario())


def test_retrieve_snapshot_refuses_another_scopes_query_or_key(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        staged = prepared("s1")
        await stage_snapshot(store, staged)
        with pytest.raises(KhaiError):
            await store.knowledge.retrieve_snapshot(query("quota", scope=OTHER), staged.spec.key)
        foreign = SnapshotKey(collection=CollectionKey(scope=OTHER, collection="docs"), snapshot="s1")
        with pytest.raises(KhaiError):
            await store.knowledge.retrieve_snapshot(query("quota"), foreign)
        with pytest.raises(ValidationError):
            await store.knowledge.retrieve_snapshot("quota", staged.spec.key)
        await store.close()

    run(scenario())


# --- update requests
# -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [0, 1001, True, 1.0])
def test_requests_limit_bounds(tmp_path, limit):
    async def scenario():
        store = await opened(tmp_path)
        try:
            with pytest.raises(ValidationError):
                await store.requests(limit=limit)
        finally:
            await store.close()

    run(scenario())


def test_requests_accepts_the_bounds_and_refuses_an_empty_question(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        for question in ("", "   "):
            with pytest.raises(ValidationError):
                await store.record_request(
                    question=question, collections=(), model=None, task=None, stage=None
                )
        await store.record_request(
            question="Ünïcode ✓", collections=("docs",), model=None, task="t", stage=None
        )
        assert (await store.requests(limit=1))[0]["question"] == "Ünïcode ✓"
        assert len(await store.requests(limit=1000)) == 1
        await store.close()

    run(scenario())


def test_requests_of_another_scope_are_not_listed(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        await store.record_request(question="mine", collections=("docs",), model=None, task=None, stage=None)
        await store.close()
        other = await opened(tmp_path, scope=OTHER)
        listed = await other.requests(limit=10)
        await other.close()
        return listed

    assert run(scenario()) == []


# --- backward compatibility
# --------------------------------------------------------------------------------------


def test_reingesting_a_record_stored_before_the_provenance_fields_is_not_a_conflict(tmp_path):
    async def scenario():
        store = await opened(tmp_path)
        staged = prepared("s1")
        await store.collections.begin(staged.spec)
        record = staged.records[0]
        await store.knowledge.ingest(record)
        old = record.to_dict()
        for name in ("source_url", "source_revision", "fetched_at"):
            old["provenance"].pop(name, None)
        await store._call(
            lambda connection: connection.execute(
                "UPDATE rag_records SET payload=? WHERE ref=?",
                (json.dumps(old, sort_keys=True), canonical(record.ref)),
            )
        )
        assert await store.knowledge.ingest(record) == record.ref
        await store.close()

    run(scenario())


def test_knowledge_ids_of_a_source_without_front_matter_did_not_change_with_the_new_provenance_fields():
    # The record identity is a fingerprint of provenance.to_dict(); to_dict now also carries
    # source_url/source_revision/fetched_at (None), so every rebuilt record gets a new knowledge_id unless the
    # empty new fields are left out of the identity.
    built = prepare_snapshot(
        [SourceInput(source_id="plain", source_version="v1", name="plain.md", data=b"# H\nBudget text.\n")],
        scope=SCOPE,
        collection="docs",
        snapshot="s1",
        approved_by="qa",
        embedding_space=SPACE,
    )
    record = built.records[0]
    before = {
        key: value
        for key, value in record.provenance.to_dict().items()
        if key not in ("source_url", "source_revision", "fetched_at")
    }
    identity = fingerprint(
        {"source": before, "pipeline": built.spec.pipeline_fingerprint, "citation": record.citation.to_dict()}
    )
    assert record.ref.knowledge_id == identity
