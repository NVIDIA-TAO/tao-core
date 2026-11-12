# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real SQLite scoped memory and prepared knowledge, without an external database."""

import asyncio
import json
import sqlite3
from dataclasses import replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.memory import MemoryItem, MemoryQuery, MemoryRecord, MemoryRef
from khai.core.contracts.retrieval import CitationLocation, RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.errors import CapabilityError, ConflictError, NotFoundError, ValidationError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.interfaces.memory import MemoryPort
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig, _json


async def setup(path, *, cross_session=False):
    config = SQLiteStoreConfig(
        path=path,
        scope=AccessScope(user_id="user", workspace_id="workspace"),
        gateway=AgentRef(name="intake", version="1"),
        busy_timeout_seconds=2,
        allow_cross_session_memory=cross_session,
    )
    store = await SQLiteAgentStore.open(config)
    key = SessionKey(session_id="session", scope=config.scope)
    await store.sessions.save(SessionState(key=key, gateway_agent=config.gateway), 0)
    return store, key, config


def memory(key, **values):
    return MemoryRecord(
        **{
            "ref": MemoryRef(memory_id="memory", session=key, version="1"),
            "content": "A reviewed dataset preference",
            "provenance": RetrievalProvenance(
                source_id="reviewed-source", source_version="v1", source_sha256="a" * 64
            ),
            "kind": "preference",
            **values,
        }
    )


def knowledge(key, **values):
    return KnowledgeRecord(
        **{
            "ref": KnowledgeRef(
                knowledge_id="knowledge",
                scope=key.scope,
                collection="cv",
                snapshot="snapshot-v1",
                version="1",
            ),
            "content": "Reviewed model capabilities",
            "provenance": RetrievalProvenance(
                source_id="source-manifest", source_version="source-v1", source_sha256="b" * 64
            ),
            "approved_by": "offline-reviewed-publication",
            "task": "detection",
            "model": "model-a",
            "stage": "planning",
            **values,
        }
    )


def test_memory_and_knowledge_ports_persist_independently_and_reopen(tmp_path):
    async def exercise():
        store, key, config = await setup(tmp_path / "state.db")
        assert isinstance(store.memory, MemoryPort) and isinstance(store.knowledge, KnowledgePort)
        remembered, prepared = memory(key), knowledge(key)
        assert await store.memory.remember(remembered) == remembered.ref
        assert await store.knowledge.ingest(prepared) == prepared.ref
        reopened = await SQLiteAgentStore.open(config)
        found_memory = await reopened.memory.recall(MemoryQuery(session=key, text="dataset"))
        found_knowledge = await reopened.knowledge.retrieve(
            KnowledgeQuery(session=key, text="model", collections=("cv",), snapshots=("snapshot-v1",))
        )
        assert found_memory == (MemoryItem(record=remembered),)
        assert found_knowledge == (EvidenceChunk(record=prepared),)
        with sqlite3.connect(config.path) as connection:
            assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
            assert connection.execute("SELECT COUNT(*) FROM memory_records").fetchone()[0] == 1
            assert connection.execute("SELECT COUNT(*) FROM knowledge_records").fetchone()[0] == 1
            assert connection.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 1

    asyncio.run(exercise())


def test_immutable_refs_retry_identically_and_changed_payloads_conflict(tmp_path):
    async def exercise():
        store, key, _ = await setup(tmp_path / "state.db")
        remembered, prepared = memory(key), knowledge(key)
        assert await store.memory.remember(remembered) == remembered.ref
        assert await store.memory.remember(remembered) == remembered.ref
        assert await store.knowledge.ingest(prepared) == prepared.ref
        assert await store.knowledge.ingest(prepared) == prepared.ref
        with pytest.raises(ConflictError):
            await store.memory.remember(replace(remembered, content="changed"))
        with pytest.raises(ConflictError):
            await store.knowledge.ingest(replace(prepared, approved_by="changed"))
        next_memory = replace(
            remembered, ref=replace(remembered.ref, version="2"), content="new dataset"
        )
        next_knowledge = replace(prepared, ref=replace(prepared.ref, version="2"), content="new model")
        assert await store.memory.remember(next_memory) == next_memory.ref
        assert await store.knowledge.ingest(next_knowledge) == next_knowledge.ref

    asyncio.run(exercise())


def test_stored_knowledge_without_optional_citation_retries_as_same_record(tmp_path):
    async def exercise():
        store, key, config = await setup(tmp_path / "state.db")
        prepared = knowledge(key)
        old_record = prepared.to_dict()
        del old_record["citation"]
        payload = json.dumps(old_record)
        with sqlite3.connect(config.path) as connection:
            connection.execute(
                "INSERT INTO knowledge_records("
                "ref_key,scope_key,collection,snapshot,source_version,"
                "task,model,stage,content_fold,payload) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    _json(prepared.ref),
                    _json(key.scope),
                    prepared.ref.collection,
                    prepared.ref.snapshot,
                    prepared.provenance.source_version,
                    prepared.task,
                    prepared.model,
                    prepared.stage,
                    prepared.content.casefold(),
                    payload,
                ),
            )
        assert await store.knowledge.ingest(prepared) == prepared.ref
        assert await store.knowledge.retrieve(
            KnowledgeQuery(session=key, text="model", collections=("cv",))
        ) == (EvidenceChunk(record=prepared),)
        changed = replace(prepared, citation=CitationLocation(char_start=0, char_end=5))
        with pytest.raises(ConflictError) as error:
            await store.knowledge.ingest(changed)
        assert error.value.code == "immutable_retrieval_changed"
        with sqlite3.connect(config.path) as connection:
            assert connection.execute("SELECT payload FROM knowledge_records").fetchall() == [(payload,)]

    asyncio.run(exercise())


def test_cross_session_memory_requires_provider_query_and_record_opt_ins(tmp_path):
    async def exercise():
        store, source, config = await setup(tmp_path / "state.db")
        target = replace(source, session_id="next-session")
        await store.sessions.save(SessionState(key=target, gateway_agent=config.gateway), 0)
        shared = memory(source, shared_across_sessions=True)
        private = memory(source, ref=replace(shared.ref, memory_id="private"))
        await store.memory.remember(shared)
        await store.memory.remember(private)
        query = MemoryQuery(session=target, text="dataset")
        assert await store.memory.recall(query) == ()
        with pytest.raises(CapabilityError):
            await store.memory.recall(replace(query, include_cross_session=True))
        enabled = await SQLiteAgentStore.open(replace(config, allow_cross_session_memory=True))
        assert await enabled.memory.recall(query) == ()
        assert await enabled.memory.recall(replace(query, include_cross_session=True)) == (
            MemoryItem(record=shared),
        )
        assert set(
            item.record.ref
            for item in await enabled.memory.recall(MemoryQuery(session=source, text="dataset"))
        ) == {shared.ref, private.ref}

    asyncio.run(exercise())


@pytest.mark.parametrize("change", [{"user_id": "other-user"}, {"workspace_id": "other-workspace"}])
def test_retrieval_scope_isolation_and_foreign_writes_are_rejected(tmp_path, change):
    async def exercise():
        store, key, config = await setup(tmp_path / "state.db", cross_session=True)
        await store.memory.remember(memory(key, shared_across_sessions=True))
        await store.knowledge.ingest(knowledge(key))
        foreign_config = replace(config, scope=replace(config.scope, **change))
        foreign = await SQLiteAgentStore.open(foreign_config)
        foreign_key = replace(key, scope=foreign_config.scope)
        await foreign.sessions.save(SessionState(key=foreign_key, gateway_agent=config.gateway), 0)
        assert (
            await foreign.memory.recall(
                MemoryQuery(session=foreign_key, text="dataset", include_cross_session=True)
            )
            == ()
        )
        assert (
            await foreign.knowledge.retrieve(
                KnowledgeQuery(session=foreign_key, text="model", collections=("cv",))
            )
            == ()
        )
        with pytest.raises(CapabilityError):
            await foreign.memory.remember(memory(key))
        with pytest.raises(CapabilityError):
            await foreign.knowledge.ingest(knowledge(key))
        with pytest.raises(CapabilityError):
            await store.memory.recall(MemoryQuery(session=foreign_key, text="dataset"))
        with pytest.raises(CapabilityError):
            await store.knowledge.retrieve(
                KnowledgeQuery(session=foreign_key, text="model", collections=("cv",))
            )

    asyncio.run(exercise())


def test_memory_requires_existing_source_and_target_sessions(tmp_path):
    async def exercise():
        store, key, config = await setup(tmp_path / "state.db", cross_session=True)
        absent = replace(key, session_id="absent")
        with pytest.raises(NotFoundError):
            await store.memory.remember(memory(absent))
        with pytest.raises(NotFoundError):
            await store.memory.recall(MemoryQuery(session=absent, text="dataset"))
        with pytest.raises(NotFoundError):
            await store.knowledge.retrieve(
                KnowledgeQuery(session=absent, text="model", collections=("cv",))
            )
        target = replace(key, session_id="other")
        await store.sessions.save(SessionState(key=target, gateway_agent=config.gateway), 0)
        await store.memory.remember(memory(key, shared_across_sessions=True))
        original = await store.sessions.load(key)
        with pytest.raises(CapabilityError) as failure:
            await store.sessions.delete(key, original.version)
        assert failure.value.code == "retained_session_memory"
        assert await store.sessions.load(key) == original
        with pytest.raises(ConflictError):
            await store.sessions.save(SessionState(key=key, gateway_agent=config.gateway), 0)
        items = await store.memory.recall(
            MemoryQuery(session=target, text="dataset", include_cross_session=True)
        )
        assert len(items) == 1 and items[0].record.ref.session == key

    asyncio.run(exercise())


def test_metadata_filters_apply_before_limit_and_order_is_deterministic(tmp_path):
    async def exercise():
        store, key, _ = await setup(tmp_path / "state.db")
        template = knowledge(key)
        for identifier in ("a-wrong", "z-good", "y-good"):
            record = replace(
                template,
                ref=replace(template.ref, knowledge_id=identifier),
                stage="training" if identifier == "a-wrong" else "planning",
            )
            await store.knowledge.ingest(record)
        query = KnowledgeQuery(session=key, text="model", collections=("cv",), stage="planning", limit=1)
        found = await store.knowledge.retrieve(query)
        assert len(found) == 1 and found[0].record.ref.knowledge_id == "y-good"
        query.require_matches(found[0])
        assert await store.knowledge.retrieve(query) == found
        remembered = memory(key)
        for identifier in ("a-wrong", "z-good", "y-good"):
            await store.memory.remember(
                replace(
                    remembered,
                    ref=replace(remembered.ref, memory_id=identifier),
                    kind="summary" if identifier == "a-wrong" else "preference",
                )
            )
        mem_query = MemoryQuery(session=key, text="dataset", kinds=("preference",), limit=1)
        items = await store.memory.recall(mem_query)
        assert len(items) == 1 and items[0].record.ref.memory_id == "y-good"
        mem_query.require_matches(items[0])

    asyncio.run(exercise())


def test_pinned_versions_never_fallback_but_alternative_values_can_match(tmp_path):
    async def exercise():
        store, key, _ = await setup(tmp_path / "state.db")
        await store.knowledge.ingest(knowledge(key))
        query = KnowledgeQuery(session=key, text="model", collections=("cv",), snapshots=("old",))
        with pytest.raises(NotFoundError):
            await store.knowledge.retrieve(query)
        query = replace(query, snapshots=("old", "snapshot-v1"))
        assert len(await store.knowledge.retrieve(query)) == 1
        with pytest.raises(NotFoundError):
            await store.knowledge.retrieve(replace(query, source_versions=("old-source",)))
        assert (
            len(
                await store.knowledge.retrieve(
                    replace(query, source_versions=("old-source", "source-v1"))
                )
            )
            == 1
        )
        assert await store.knowledge.retrieve(replace(query, text="no exact match")) == ()
        assert await store.knowledge.retrieve(replace(query, task="classification")) == ()
        await store.memory.remember(memory(key))
        with pytest.raises(NotFoundError):
            await store.memory.recall(MemoryQuery(session=key, text="dataset", source_versions=("old",)))
        assert (
            len(
                await store.memory.recall(
                    MemoryQuery(session=key, text="dataset", source_versions=("old", "v1"))
                )
            )
            == 1
        )

    asyncio.run(exercise())


def test_snapshot_collection_source_and_task_metadata_are_exact_filters(tmp_path):
    async def exercise():
        store, key, _ = await setup(tmp_path / "state.db")
        record = knowledge(key)
        await store.knowledge.ingest(record)
        variations = (
            replace(record, ref=replace(record.ref, collection="errors")),
            replace(record, ref=replace(record.ref, snapshot="snapshot-v2")),
            replace(record, ref=replace(record.ref, knowledge_id="other-model"), model="model-b"),
        )
        for variant in variations:
            await store.knowledge.ingest(variant)
        query = KnowledgeQuery(
            session=key,
            text="model",
            collections=("cv",),
            snapshots=("snapshot-v1",),
            source_versions=("source-v1",),
            model="model-a",
            task="detection",
            stage="planning",
        )
        assert await store.knowledge.retrieve(query) == (EvidenceChunk(record=record),)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "literal", ["50%_ready", "x' OR 1=1 --", "Straße", "DỮ LIỆU", "multi word phrase"]
)
def test_search_is_literal_casefolded_unicode_not_sql_or_wildcards(tmp_path, literal):
    async def exercise():
        store, key, _ = await setup(tmp_path / "state.db")
        remembered = memory(key, content=f"Source says {literal} exactly")
        prepared = knowledge(key, content=f"Reviewed {literal} capabilities")
        await store.memory.remember(remembered)
        await store.knowledge.ingest(prepared)
        await store.memory.remember(
            memory(key, ref=replace(remembered.ref, memory_id="other"), content="unrelated content")
        )
        await store.knowledge.ingest(
            knowledge(key, ref=replace(prepared.ref, knowledge_id="other"), content="unrelated content")
        )
        for index, decoy in enumerate(("50x_ready", "50%Xready", "multi unrelated word phrase")):
            await store.memory.remember(
                memory(
                    key,
                    ref=replace(remembered.ref, memory_id=f"decoy-{index}"),
                    content=decoy,
                )
            )
            await store.knowledge.ingest(
                knowledge(
                    key,
                    ref=replace(prepared.ref, knowledge_id=f"decoy-{index}"),
                    content=decoy,
                )
            )
        assert await store.memory.recall(MemoryQuery(session=key, text=literal.swapcase())) == (
            MemoryItem(record=remembered),
        )
        assert await store.knowledge.retrieve(
            KnowledgeQuery(session=key, text=literal.swapcase(), collections=("cv",))
        ) == (EvidenceChunk(record=prepared),)

    asyncio.run(exercise())


def test_no_automatic_session_ingestion_or_global_session_placeholder(tmp_path):
    async def exercise():
        store, key, config = await setup(tmp_path / "state.db")
        await store.knowledge.ingest(knowledge(key))
        assert await store.memory.recall(MemoryQuery(session=key, text="anything")) == ()
        with sqlite3.connect(config.path) as connection:
            rows = connection.execute("SELECT kind,session_key FROM records").fetchall()
            assert len(rows) == 1 and rows[0][0] == "session"
        assert store.memory is not store.knowledge

    asyncio.run(exercise())


def test_ports_reject_untyped_payloads_and_policy_boolean(tmp_path):
    async def exercise():
        store, _, config = await setup(tmp_path / "state.db")
        for operation in (
            store.memory.remember,
            store.memory.recall,
            store.knowledge.ingest,
            store.knowledge.retrieve,
        ):
            with pytest.raises(ValidationError):
                await operation({"text": "untyped"})
        with pytest.raises(ValidationError):
            replace(config, allow_cross_session_memory=1)

    asyncio.run(exercise())


def test_cross_session_memory_survives_an_older_gateway_source_binding(tmp_path):
    async def exercise():
        original, source, config = await setup(tmp_path / "state.db", cross_session=True)
        prepared = memory(source, shared_across_sessions=True)
        await original.memory.remember(prepared)
        current = await SQLiteAgentStore.open(
            replace(config, gateway=replace(config.gateway, version="2"))
        )
        target = replace(source, session_id="next-session")
        await current.sessions.save(SessionState(key=target, gateway_agent=current._config.gateway), 0)
        assert await current.memory.recall(
            MemoryQuery(session=target, text="dataset", include_cross_session=True)
        ) == (MemoryItem(record=prepared),)

    asyncio.run(exercise())
