# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped memory and curated evidence retain strict versioned source provenance."""

from dataclasses import FrozenInstanceError, replace
from inspect import iscoroutinefunction

import pytest

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.memory import MemoryItem, MemoryQuery, MemoryRecord, MemoryRef
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import CapabilityError, SchemaVersionError, ValidationError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.interfaces.memory import MemoryPort


@pytest.fixture
def session_key():
    return SessionKey(session_id="conversation", scope=AccessScope(user_id="user", workspace_id="workspace"))


@pytest.fixture
def source():
    return RetrievalProvenance(source_id="source", source_version="source-v1", source_sha256="a" * 64)


@pytest.fixture
def memory(session_key, source):
    return MemoryRecord(
        ref=MemoryRef(memory_id="preference", session=session_key, version="1"),
        content="Use the reviewed dataset",
        provenance=source,
        kind="preference",
    )


@pytest.fixture
def knowledge(session_key, source):
    return KnowledgeRecord(
        ref=KnowledgeRef(
            knowledge_id="chunk", scope=session_key.scope, collection="cv", snapshot="2026-10", version="1"
        ),
        content="Supported model capabilities",
        provenance=source,
        approved_by="reviewed-publication",
        task="detection",
        model="model-A",
        stage="planning",
    )


def test_all_retrieval_records_round_trip_schema_one(session_key, source, memory, knowledge):
    records = (
        source,
        memory.ref,
        memory,
        MemoryItem(record=memory),
        MemoryQuery(session=session_key, text="dataset"),
        knowledge.ref,
        knowledge,
        EvidenceChunk(record=knowledge),
        KnowledgeQuery(session=session_key, text="capabilities", collections=("cv",)),
    )
    for record in records:
        payload = record.to_dict()
        assert payload["schema_version"] == 1
        assert type(record).from_dict(payload) == record
        with pytest.raises(SchemaVersionError):
            type(record).from_dict({**payload, "schema_version": 2})
        with pytest.raises(ValidationError):
            type(record).from_dict({**payload, "private_history": []})


def test_defaults_are_strict_and_memory_content_is_not_in_repr(session_key, memory):
    payload = memory.to_dict()
    del payload["shared_across_sessions"]
    del payload["kind"]
    restored = MemoryRecord.from_dict(payload)
    assert restored.kind == "summary" and not restored.shared_across_sessions
    assert memory.content not in repr(memory)
    assert memory.content not in repr(MemoryItem(record=memory))
    query = MemoryQuery(session=session_key, text="sensitive search phrase")
    assert query.text not in repr(query)
    with pytest.raises(FrozenInstanceError):
        memory.content = "changed"


@pytest.mark.parametrize("limit", [0, -1, 101, True, "5", 2.0])
def test_retrieval_limits_are_positive_bounded_strict_integers(session_key, limit):
    with pytest.raises(ValidationError):
        MemoryQuery(session=session_key, text="dataset", limit=limit)
    with pytest.raises(ValidationError):
        KnowledgeQuery(session=session_key, text="model", collections=("cv",), limit=limit)


@pytest.mark.parametrize("limit", [1, 5, 100])
def test_retrieval_limit_boundaries_are_supported(session_key, limit):
    assert MemoryQuery(session=session_key, text="dataset", limit=limit).limit == limit
    assert KnowledgeQuery(session=session_key, text="model", collections=("cv",), limit=limit).limit == limit


def test_memory_requires_both_opt_ins_for_cross_session(memory, session_key):
    other = replace(session_key, session_id="other")
    query = MemoryQuery(session=other, text="dataset")
    item = MemoryItem(record=memory)
    assert not query.accepts(item)
    with pytest.raises(CapabilityError):
        query.require_matches(item)
    allowed = replace(query, include_cross_session=True)
    assert not allowed.accepts(item)
    shared = MemoryItem(record=replace(memory, shared_across_sessions=True))
    assert not query.accepts(shared)
    allowed.require_matches(shared)
    assert MemoryQuery(session=session_key, text="dataset").accepts(item)


@pytest.mark.parametrize("changed", [{"user_id": "other-user"}, {"workspace_id": "other-workspace"}])
def test_memory_cross_session_never_crosses_ownership_scope(memory, session_key, changed):
    target = replace(session_key, scope=replace(session_key.scope, **changed))
    query = MemoryQuery(session=target, text="dataset", include_cross_session=True)
    shared = MemoryItem(record=replace(memory, shared_across_sessions=True))
    assert not query.accepts(shared)
    with pytest.raises(CapabilityError):
        query.require_matches(shared)


def test_memory_filters_preserve_exact_kind_and_source_version(memory, session_key):
    item = MemoryItem(record=memory)
    query = MemoryQuery(
        session=session_key, text="dataset", kinds=("preference",), source_versions=("source-v1",)
    )
    query.require_matches(item)
    assert not replace(query, kinds=("summary",)).accepts(item)
    assert not replace(query, source_versions=("source-v2",)).accepts(item)
    assert query.accepts(item)


def test_knowledge_filters_match_owned_collection_snapshot_and_metadata(knowledge, session_key):
    item = EvidenceChunk(record=knowledge)
    query = KnowledgeQuery(
        session=session_key,
        text="capabilities",
        collections=("cv",),
        snapshots=("2026-10",),
        source_versions=("source-v1",),
        task="detection",
        model="model-A",
        stage="planning",
    )
    query.require_matches(item)
    changes = (
        {"collections": ("errors",)},
        {"snapshots": ("2026-09",)},
        {"source_versions": ("source-v2",)},
        {"task": "segmentation"},
        {"model": "model-B"},
        {"stage": "training"},
        {"session": replace(session_key, scope=replace(session_key.scope, user_id="someone-else"))},
    )
    for change in changes:
        denied = replace(query, **change)
        assert not denied.accepts(item)
        with pytest.raises(CapabilityError):
            denied.require_matches(item)
    assert query.accepts(item)


def test_knowledge_is_scoped_by_owner_not_originating_conversation(knowledge, session_key):
    target = replace(session_key, session_id="next-conversation")
    query = KnowledgeQuery(session=target, text="capabilities", collections=("cv",))
    query.require_matches(EvidenceChunk(record=knowledge))


@pytest.mark.parametrize(
    "change",
    [
        {"collections": ()},
        {"collections": ("",)},
        {"collections": ("cv", "cv")},
        {"snapshots": ("",)},
        {"source_versions": ("v1", "v1")},
        {"task": ""},
        {"model": " "},
        {"stage": ""},
        {"text": " "},
    ],
)
def test_knowledge_rejects_ambiguous_or_blank_filters(session_key, change):
    with pytest.raises(ValidationError):
        KnowledgeQuery(**{"session": session_key, "text": "model", "collections": ("cv",), **change})


@pytest.mark.parametrize(
    "change",
    [
        {"kinds": ("",)},
        {"kinds": ("preference", "preference")},
        {"source_versions": ("",)},
        {"text": " "},
        {"include_cross_session": 1},
    ],
)
def test_memory_rejects_ambiguous_or_blank_filters(session_key, change):
    with pytest.raises(ValidationError):
        MemoryQuery(**{"session": session_key, "text": "dataset", **change})


@pytest.mark.parametrize("checksum", ["", "a" * 63, "A" * 64, "z" * 64])
def test_source_checksum_is_a_real_lowercase_sha256(source, checksum):
    with pytest.raises(ValidationError):
        replace(source, source_sha256=checksum)


def test_source_artifact_checksum_cannot_conflict_but_chunk_content_can_differ(source, knowledge):
    artifact = ArtifactRef(
        artifact_id="source-object",
        storage_binding="configured",
        uri="s3://bucket/source",
        sha256=source.source_sha256,
        size_bytes=100,
        kind="document",
        producer="reviewed-ingestion",
    )
    sourced = replace(source, artifact=artifact)
    record = replace(knowledge, provenance=sourced)
    assert record.provenance.artifact == artifact
    assert record.content == knowledge.content
    with pytest.raises(ValidationError):
        replace(sourced, source_sha256="b" * 64)


def test_query_guards_require_exact_typed_results(session_key):
    with pytest.raises(ValidationError):
        MemoryQuery(session=session_key, text="dataset").accepts({"content": "pretend"})
    with pytest.raises(ValidationError):
        KnowledgeQuery(session=session_key, text="model", collections=("cv",)).accepts("pretend")


def test_record_identity_content_and_attribution_cannot_be_blank(memory, knowledge, source):
    for record, field in (
        (source, "source_id"),
        (source, "source_version"),
        (memory.ref, "memory_id"),
        (memory.ref, "version"),
        (memory, "content"),
        (memory, "kind"),
        (knowledge.ref, "knowledge_id"),
        (knowledge.ref, "collection"),
        (knowledge.ref, "snapshot"),
        (knowledge.ref, "version"),
        (knowledge, "content"),
        (knowledge, "approved_by"),
        (knowledge, "task"),
        (knowledge, "model"),
        (knowledge, "stage"),
    ):
        with pytest.raises(ValidationError):
            replace(record, **{field: " "})


def test_ports_remain_async_passive_structural_protocols():
    class Provider:
        async def remember(self, record):
            raise NotImplementedError

        async def recall(self, query):
            raise NotImplementedError

        async def ingest(self, record):
            raise NotImplementedError

        async def retrieve(self, query):
            raise NotImplementedError

    assert isinstance(Provider(), MemoryPort)
    assert isinstance(Provider(), KnowledgePort)
    assert iscoroutinefunction(MemoryPort.remember)
    assert iscoroutinefunction(MemoryPort.recall)
    assert iscoroutinefunction(KnowledgePort.ingest)
    assert iscoroutinefunction(KnowledgePort.retrieve)
