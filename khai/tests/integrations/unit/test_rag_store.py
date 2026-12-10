# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publication, retrieval, isolation and transaction recovery for embedded RAG."""

import asyncio
import hashlib
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import replace

import pytest

from khai.core.contracts.embeddings import EmbeddingResult, EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.knowledge_collections import (
    CollectionKey,
    SnapshotKey,
    SnapshotSpec,
    SnapshotStatus,
    knowledge_manifest_sha256,
)
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.integrations.knowledge.router import CollectionKnowledgeRouter
from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore, canonical

SCOPE = AccessScope(user_id="alice", workspace_id="team")
SPACE = EmbeddingSpace(
    provider="fixture",
    model="fixture",
    revision="one",
    dimensions=2,
    configuration_sha256="a" * 64,
)


@contextmanager
def raises_code(error_type, code):
    with pytest.raises(error_type) as caught:
        yield caught
    assert caught.value.info.code == code


class Embedder:
    def __init__(self, vectors=None):
        self.calls = []
        self.vectors = vectors or {}
        self.failure = None
        self.entered = None
        self.release = None

    async def embed(self, request):
        self.calls.append(request)
        if self.entered is not None:
            self.entered.set()
            await self.release.wait()
        if self.failure:
            raise self.failure
        return EmbeddingResult(
            space=request.space,
            vectors=tuple(self.vectors.get(text, (1.0, 0.0)) for text in request.texts),
        )


def key(snapshot="one", collection="docs", scope=SCOPE):
    return SnapshotKey(collection=CollectionKey(scope=scope, collection=collection), snapshot=snapshot)


def record(
    identifier="a", content="alpha evidence", snapshot="one", collection="docs", scope=SCOPE, **fields
):
    return KnowledgeRecord(
        ref=KnowledgeRef(
            knowledge_id=identifier, scope=scope, collection=collection, snapshot=snapshot, version="1"
        ),
        content=content,
        approved_by="curator",
        provenance=RetrievalProvenance(
            source_id=identifier,
            source_version="1",
            source_sha256=hashlib.sha256(content.encode()).hexdigest(),
        ),
        **fields,
    )


def spec(records, snapshot=None):
    first = records[0].ref if records else None
    identity = snapshot or key(first.snapshot, first.collection, first.scope)
    return SnapshotSpec(
        key=identity,
        embedding_space=SPACE,
        pipeline_fingerprint="b" * 64,
        expected_record_count=len(records),
        expected_manifest_sha256=knowledge_manifest_sha256(records),
    )


def query(text="alpha", scope=SCOPE, **filters):
    return KnowledgeQuery(
        session=SessionKey(session_id="conversation", scope=scope),
        text=text,
        collections=("docs",),
        **filters,
    )


async def open_store(tmp_path, embedder=None, **kwargs):
    return await SQLiteRAGStore.open(
        SQLiteRAGConfig(
            path=tmp_path / "rag.db",
            scope=kwargs.pop("scope", SCOPE),
            embedding_space=kwargs.pop("embedding_space", SPACE),
            **kwargs,
        ),
        embedder or Embedder(),
    )


async def stage(store, records, snapshot=None):
    specification = spec(records, snapshot)
    await store.collections.begin(specification)
    for item in records:
        await store.knowledge.ingest(item)
    return specification.key


async def publish(store, records, generation=0, operation="publish", snapshot=None):
    identity = await stage(store, records, snapshot)
    return await store.collections.publish(
        identity, operation_id=operation, expected_generation=generation
    )


def test_snapshot_lifecycle_and_exact_retry(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await open_store(tmp_path, embedder)
        first = record()
        await stage(store, (first,))
        assert await store.knowledge.retrieve(query()) == ()
        receipt = await store.collections.publish(key(), operation_id="p1", expected_generation=0)
        assert receipt.head.generation == 1
        assert (await store.knowledge.retrieve(query()))[0].record == first
        calls = len(embedder.calls)
        assert await store.knowledge.ingest(first) == first.ref
        assert len(embedder.calls) == calls
        second = record(snapshot="two", content="alpha revised")
        await publish(store, (second,), generation=1, operation="p2")
        assert (await store.knowledge.retrieve(query()))[0].record == second
        assert (await store.knowledge.retrieve(query(snapshots=("one",))))[0].record == first
        assert (
            await store.collections.publish(key(), operation_id="p1", expected_generation=0) == receipt
        )
        with raises_code(ConflictError, "knowledge_operation_changed"):
            await store.collections.publish(key(), operation_id="p1", expected_generation=2)
        with raises_code(ConflictError, "knowledge_snapshot_sealed"):
            await store.collections.publish(key(), operation_id="new", expected_generation=2)
        retired = await store.collections.retire(key(), operation_id="r1", expected_generation=2)
        assert retired.head.current_snapshot == "two"
        with raises_code(NotFoundError, "retrieval_version_unavailable"):
            await store.knowledge.retrieve(query(snapshots=("one",)))
        assert await store.records(key()) == (first,)
        retired_current = await store.collections.retire(
            key("two"), operation_id="r2", expected_generation=3
        )
        assert retired_current.head.current_snapshot is None
        assert await store.knowledge.retrieve(query()) == ()
        assert (
            await store.collections.retire(key("two"), operation_id="r2", expected_generation=3)
            == retired_current
        )
        await store.close()

    asyncio.run(scenario())


def test_partial_failed_build_cannot_change_head_and_resumes(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await open_store(tmp_path, embedder)
        original = record()
        await publish(store, (original,))
        records = (record("b", snapshot="next"), record("c", snapshot="next"))
        build = spec(records)
        await store.collections.begin(build)
        await store.knowledge.ingest(records[0])
        embedder.failure = ProviderError("embedding_unavailable", "Unavailable", retryable=True)
        with pytest.raises(ProviderError):
            await store.knowledge.ingest(records[1])
        with pytest.raises(ValidationError):
            await store.collections.publish(key("next"), operation_id="next", expected_generation=1)
        assert (await store.collections.get_head(key().collection)).current_snapshot == "one"
        embedder.failure = None
        assert (await store.collections.begin(build)).record_count == 1
        await store.knowledge.ingest(records[1])
        result = await store.collections.publish(key("next"), operation_id="next", expected_generation=1)
        assert result.snapshot.record_count == 2
        await store.close()

    asyncio.run(scenario())


def test_manifest_index_and_immutable_identity_checks(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        original = record()
        await stage(store, (original,))
        with raises_code(ConflictError, "immutable_retrieval_changed"):
            await store.knowledge.ingest(replace(original, content="changed"))
        await store._call(lambda db: db.execute(f"DELETE FROM {store.index.table(key())}"))
        with raises_code(ValidationError, "knowledge_index_incomplete"):
            await store.collections.publish(key(), operation_id="p", expected_generation=0)
        await store.rebuild_fts(key())
        await store.collections.publish(key(), operation_id="p", expected_generation=0)
        wrong = record("bad", snapshot="bad")
        await store.collections.begin(replace(spec((wrong,)), expected_manifest_sha256="c" * 64))
        await store.knowledge.ingest(wrong)
        with pytest.raises(ValidationError):
            await store.collections.publish(key("bad"), operation_id="bad", expected_generation=1)
        assert (await store.collections.get_head(key().collection)).current_snapshot == "one"
        with raises_code(ConflictError, "knowledge_build_changed"):
            await store.collections.begin(replace(spec((original,)), pipeline_fingerprint="d" * 64))
        await store.close()

    asyncio.run(scenario())


def test_publication_cas_is_atomic_across_store_instances(tmp_path):
    async def scenario():
        one = await open_store(tmp_path)
        two = await open_store(tmp_path)
        await stage(one, (record(snapshot="one"),))
        await stage(two, (record(snapshot="two"),))
        results = await asyncio.gather(
            one.collections.publish(key(), operation_id="p1", expected_generation=0),
            two.collections.publish(key("two"), operation_id="p2", expected_generation=0),
            return_exceptions=True,
        )
        assert sum(isinstance(result, ConflictError) for result in results) == 1
        head = await one.collections.get_head(key().collection)
        assert head.generation == 1
        states = [await one.collections.get_snapshot(key(name)) for name in ("one", "two")]
        assert {state.status for state in states} == {SnapshotStatus.PUBLISHED, SnapshotStatus.BUILDING}
        await one.close()
        await two.close()

    asyncio.run(scenario())


def test_scope_and_metadata_filters_before_candidate_truncation(tmp_path):
    async def scenario():
        alice = await open_store(tmp_path, candidate_limit=1)
        bob_scope = AccessScope(user_id="bob", workspace_id="team")
        bob = await open_store(tmp_path, scope=bob_scope)
        alice_records = (record("a", task="ignored"), record("z", task="selected"))
        await publish(alice, alice_records)
        await publish(bob, (record("secret", scope=bob_scope),))
        answer = await alice.knowledge.retrieve(query(task="selected", limit=1))
        assert [item.record.ref.knowledge_id for item in answer] == ["z"]
        assert alice.index.table(key()) != bob.index.table(key(scope=bob_scope))
        for operation in (
            alice.knowledge.retrieve(query(scope=bob_scope)),
            alice.knowledge.ingest(record(scope=bob_scope)),
            alice.collections.get_head(key(scope=bob_scope).collection),
            alice.records(key(scope=bob_scope)),
        ):
            with raises_code(CapabilityError, "storage_scope_mismatch"):
                await operation
        assert await alice.knowledge.retrieve(query(task="absent")) == ()
        with raises_code(NotFoundError, "retrieval_version_unavailable"):
            await alice.knowledge.retrieve(query(source_versions=("absent",)))
        assert await alice.knowledge.retrieve(query(source_versions=("1",), task="absent")) == ()
        await alice.close()
        await bob.close()

    asyncio.run(scenario())


def test_hybrid_relevance_literal_queries_and_determinism(tmp_path):
    async def scenario():
        vectors = {
            "alpha exact": (0.0, 1.0),
            "semantic": (1.0, 0.0),
            "unrelated": (-1.0, 0.0),
            "zzz": (0.0, -1.0),
        }
        store = await open_store(tmp_path, Embedder(vectors), min_cosine_similarity=0.1)
        await publish(
            store, (record("a", "alpha exact"), record("b", "semantic"), record("c", "unrelated"))
        )
        result = await store.knowledge.retrieve(query())
        assert {item.record.ref.knowledge_id for item in result} == {"a", "b"}
        assert await store.knowledge.retrieve(query()) == result
        assert await store.knowledge.retrieve(query("zzz")) == ()
        # FTS operators and malformed syntax are ordinary literal terms.
        assert await store.knowledge.retrieve(query('alpha OR " * NOT :'))
        await store.close()

    asyncio.run(scenario())


def test_reopen_export_rebuild_and_empty_publication(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        original = record()
        await publish(store, (original,))
        await store.close()
        reopened = await open_store(tmp_path)
        assert await reopened.records(key()) == (original,)
        await reopened._call(lambda db: db.execute(f"DELETE FROM {reopened.index.table(key())}"))
        await reopened._call(
            lambda db: db.execute(
                f"INSERT INTO {reopened.index.table(key())}(rowid,content) VALUES(900,'orphan')"
            )
        )
        await reopened.rebuild_fts(key())
        assert (
            await reopened._call(
                lambda db: db.execute(f"SELECT count(*) FROM {reopened.index.table(key())}").fetchone()[
                    0
                ],
                write=False,
            )
            == 1
        )
        assert (await reopened.knowledge.retrieve(query()))[0].record == original
        empty = await publish(reopened, (), 1, "empty", key("empty"))
        assert empty.snapshot.record_count == 0
        assert await reopened.knowledge.retrieve(query()) == ()
        await reopened.close()

    asyncio.run(scenario())


def test_query_retirement_during_embedding_does_not_switch_snapshot(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await open_store(tmp_path, embedder)
        await publish(store, (record(),))
        embedder.entered, embedder.release = asyncio.Event(), asyncio.Event()
        pending = asyncio.create_task(store.knowledge.retrieve(query()))
        await embedder.entered.wait()
        await store.collections.retire(key(), operation_id="retire", expected_generation=1)
        embedder.release.set()
        with raises_code(NotFoundError, "retrieval_version_unavailable"):
            await pending
        await store.close()

    asyncio.run(scenario())


def test_close_during_embedding_prevents_late_write_and_cancellation_settles_db(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await open_store(tmp_path, embedder)
        await store.collections.begin(spec((record(),)))
        embedder.entered, embedder.release = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(store.knowledge.ingest(record()))
        await embedder.entered.wait()
        await store.close()
        embedder.release.set()
        with raises_code(ConflictError, "rag_store_closed"):
            await task
        reopened = await open_store(tmp_path)
        assert (await reopened.collections.get_snapshot(key())).record_count == 0
        entered, release = threading.Event(), threading.Event()

        def blocking_write(db):
            entered.set()
            release.wait(5)
            db.execute("UPDATE rag_collections SET payload=payload")

        work = asyncio.create_task(reopened._call(blocking_write))
        await asyncio.to_thread(entered.wait, 5)
        work.cancel()
        await asyncio.sleep(0)
        assert not work.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert not reopened._pending
        await reopened.close()

    asyncio.run(scenario())


def test_bounded_search_space_compatibility_and_safe_failure(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await open_store(tmp_path, embedder, max_records_per_query=1)
        await publish(store, (record("a"), record("b")))
        with raises_code(CapabilityError, "knowledge_search_limit"):
            await store.knowledge.retrieve(query())
        embedder.failure = ProviderError("private_provider", "private details", retryable=True)
        with raises_code(ProviderError, "retrieval_unavailable") as unavailable:
            await store.knowledge.retrieve(query())
        assert "private" not in str(unavailable.value)
        await store.close()
        another_space = replace(SPACE, revision="two")
        reopened = await open_store(tmp_path, embedding_space=another_space)
        with raises_code(CapabilityError, "embedding_space_mismatch"):
            await reopened.knowledge.retrieve(query())
        await reopened.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("generation", [True, -1, 0.0, "0"])
def test_generation_arguments_are_strict(tmp_path, generation):
    async def scenario():
        store = await open_store(tmp_path)
        with pytest.raises(ValidationError):
            await store.collections.publish(key(), operation_id="p", expected_generation=generation)
        await store.close()

    asyncio.run(scenario())


def test_foreign_database_is_rejected_without_changing_it(tmp_path):
    path = tmp_path / "rag.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE user_data(id INTEGER)")
    with raises_code(SchemaVersionError, "unsupported_rag_schema"):
        asyncio.run(open_store(tmp_path))
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("user_data",)
        ]


def test_router_never_falls_back_or_mixes_provider_rankings(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        await publish(store, (record(),))
        other = await open_store(tmp_path)
        router = CollectionKnowledgeRouter({"docs": store.knowledge, "catalog": other.knowledge})
        assert await router.ingest(record()) == record().ref
        assert await router.retrieve(query()) == await store.knowledge.retrieve(query())
        with raises_code(CapabilityError, "knowledge_collection_unconfigured"):
            await router.retrieve(replace(query(), collections=("unknown",)))
        with raises_code(CapabilityError, "knowledge_query_provider_mismatch"):
            await router.retrieve(replace(query(), collections=("docs", "catalog")))
        await store.close()
        await other.close()

    asyncio.run(scenario())


def test_pins_require_every_named_version_to_be_available(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        await publish(store, (record(),))
        for filters in (
            {"snapshots": ("one", "missing")},
            {"source_versions": ("1", "missing")},
        ):
            with raises_code(NotFoundError, "retrieval_version_unavailable"):
                await store.knowledge.retrieve(query(**filters))
        await store.collections.retire(key(), operation_id="retire", expected_generation=1)
        with raises_code(NotFoundError, "retrieval_version_unavailable"):
            await store.knowledge.retrieve(query(source_versions=("1",)))
        await store.close()

    asyncio.run(scenario())


def test_staging_and_other_snapshots_cannot_change_pinned_bm25_statistics(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        await publish(store, (record("a", "alpha alpha beta"), record("b", "alpha beta beta beta")))
        pinned = query("alpha beta", snapshots=("one",))
        before = await store.knowledge.retrieve(pinned)

        def scores(db):
            table = store.index.table(key())
            return db.execute(
                f"SELECT rowid,bm25({table}) FROM {table} "
                f"WHERE {table} MATCH 'alpha OR beta' ORDER BY rowid"
            ).fetchall()

        before_scores = [tuple(row) for row in await store._call(scores, write=False)]
        await stage(store, tuple(record(str(i), "beta " * 50, snapshot="new") for i in range(20)))
        assert [tuple(row) for row in await store._call(scores, write=False)] == before_scores
        assert await store.knowledge.retrieve(pinned) == before
        await store.collections.publish(key("new"), operation_id="new", expected_generation=1)
        assert await store.knowledge.retrieve(pinned) == before
        assert store.index.table(key()) != store.index.table(key("new"))
        await store.close()

    asyncio.run(scenario())


def test_record_and_publication_failures_roll_back_all_related_rows(tmp_path, monkeypatch):
    async def scenario():
        store = await open_store(tmp_path)
        await store.collections.begin(spec((record(),)))
        original_put = store.index.put

        def failed_index(*args):
            original_put(*args)
            raise RuntimeError("injected index failure")

        monkeypatch.setattr(store.index, "put", failed_index)
        with pytest.raises(RuntimeError):
            await store.knowledge.ingest(record())
        assert await store.records(key()) == ()
        assert (await store.collections.get_snapshot(key())).record_count == 0
        monkeypatch.setattr(store.index, "put", original_put)
        await store.knowledge.ingest(record())

        # Abort the receipt insert after snapshot/head updates have executed.
        await store._call(
            lambda db: db.execute(
                "CREATE TRIGGER fail_receipt BEFORE INSERT ON rag_receipts "
                "BEGIN SELECT RAISE(ABORT,'fixture'); END"
            )
        )
        with pytest.raises(ConflictError):
            await store.collections.publish(key(), operation_id="publish", expected_generation=0)
        assert (await store.collections.get_snapshot(key())).status is SnapshotStatus.BUILDING
        assert (await store.collections.get_head(key().collection)).generation == 0
        await store._call(lambda db: db.execute("DROP TRIGGER fail_receipt"))
        assert (
            await store.collections.publish(key(), operation_id="publish", expected_generation=0)
        ).head.generation == 1
        await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("vector", [b"short", b"\x00" * 8])
def test_invalid_vector_prevents_publication(tmp_path, vector):
    async def scenario():
        store = await open_store(tmp_path)
        await stage(store, (record(),))
        await store._call(lambda db: db.execute("UPDATE rag_records SET vector=?", (vector,)))
        with pytest.raises(ValidationError):
            await store.collections.publish(key(), operation_id="publish", expected_generation=0)
        assert (await store.collections.get_head(key().collection)).current_snapshot is None
        await store.close()

    asyncio.run(scenario())


def test_real_sqlite_vec_float32_extension_and_disabled_dynamic_loading(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        await publish(store, (record(),))

        def inspect(db):
            assert db.execute("SELECT vec_version()").fetchone()[0].startswith("v0.")
            row = db.execute(
                "SELECT vector,space FROM rag_records WHERE ref=?", (canonical(record().ref),)
            ).fetchone()
            assert isinstance(row["vector"], bytes) and len(row["vector"]) == 8
            assert row["space"] == SPACE.fingerprint
            assert db.execute(
                "SELECT vec_distance_cosine(?,?)", (row["vector"], row["vector"])
            ).fetchone()[0] == pytest.approx(0.0)
            with pytest.raises(sqlite3.OperationalError, match="not authorized"):
                db.execute("SELECT load_extension('untrusted')")

        await store._call(inspect, write=False)
        if os.name == "posix":
            assert store.config.path.stat().st_mode & 0o777 == 0o600
        await store.close()

    asyncio.run(scenario())


def test_missing_vector_extension_has_no_silent_fallback(tmp_path, monkeypatch):
    from khai.integrations.knowledge import index

    original_import = index.importlib.import_module

    def unavailable(name):
        if name == "sqlite_vec":
            raise ImportError("fixture")
        return original_import(name)

    monkeypatch.setattr(index.importlib, "import_module", unavailable)
    with raises_code(CapabilityError, "knowledge_vector_index_unavailable"):
        asyncio.run(open_store(tmp_path))


def test_cancelled_embedding_never_partially_stages_record(tmp_path):
    async def scenario():
        embedder = Embedder()
        store = await open_store(tmp_path, embedder)
        await store.collections.begin(spec((record(),)))
        embedder.entered, embedder.release = asyncio.Event(), asyncio.Event()
        pending = asyncio.create_task(store.knowledge.ingest(record()))
        await embedder.entered.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await store.records(key()) == ()
        assert (await store.collections.get_snapshot(key())).record_count == 0
        await store.close()

    asyncio.run(scenario())


def test_query_reads_no_stored_vector_and_still_refuses_a_wrong_sized_one(tmp_path):
    async def scenario():
        store = await open_store(tmp_path)
        await publish(store, (record("a"), record("b")))
        assert await store.knowledge.retrieve(query())
        await store.close()
        connection = sqlite3.connect(tmp_path / "rag.db")
        connection.execute(
            "UPDATE rag_records SET vector=zeroblob(4) WHERE id=(SELECT min(id) FROM rag_records)"
        )
        connection.commit()
        connection.close()
        reopened = await open_store(tmp_path)
        with raises_code(ValidationError, "embedding_dimension_mismatch"):
            await reopened.knowledge.retrieve(query())
        await reopened.close()

    asyncio.run(scenario())
