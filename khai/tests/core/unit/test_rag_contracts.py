# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedding identity, source citations and complete immutable publication contracts."""

import hashlib
from dataclasses import FrozenInstanceError, replace
from inspect import iscoroutinefunction

import pytest

from khai.core.contracts.embeddings import (
    EmbeddingPurpose,
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingSpace,
)
from khai.core.contracts.knowledge import KnowledgeRecord, KnowledgeRef
from khai.core.contracts.knowledge_collections import (
    CollectionHead,
    CollectionKey,
    CollectionReceipt,
    SnapshotKey,
    SnapshotSpec,
    SnapshotState,
    SnapshotStatus,
    knowledge_manifest_sha256,
)
from khai.core.contracts.retrieval import CitationLocation, RetrievalProvenance
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, SchemaVersionError, ValidationError
from khai.core.interfaces.embeddings import EmbeddingPort
from khai.core.interfaces.knowledge_collections import KnowledgeCollectionPort


@pytest.fixture
def space():
    return EmbeddingSpace(
        provider="local-cpu",
        model="configured-model",
        revision="immutable-weights-v1",
        dimensions=2,
        configuration_sha256="a" * 64,
    )


@pytest.fixture
def key():
    return SnapshotKey(
        collection=CollectionKey(scope=AccessScope(user_id="u", workspace_id="w"), collection="manuals"),
        snapshot="snapshot-1",
    )


@pytest.fixture
def record(key):
    return KnowledgeRecord(
        ref=KnowledgeRef(
            knowledge_id="chunk-1",
            scope=key.collection.scope,
            collection=key.collection.collection,
            snapshot=key.snapshot,
            version="1",
        ),
        content="A reviewed source paragraph.",
        provenance=RetrievalProvenance(source_id="guide", source_version="1", source_sha256="b" * 64),
        approved_by="configured-reviewer",
        citation=CitationLocation(page_number=1, heading_path=("Training",), char_start=0, char_end=28),
    )


@pytest.fixture
def spec(key, space, record):
    return SnapshotSpec(
        key=key,
        embedding_space=space,
        pipeline_fingerprint="c" * 64,
        expected_record_count=1,
        expected_manifest_sha256=knowledge_manifest_sha256((record,)),
    )


def published(spec):
    return SnapshotState(
        spec=spec,
        status=SnapshotStatus.PUBLISHED,
        record_count=spec.expected_record_count,
        manifest_sha256=spec.expected_manifest_sha256,
    )


def test_rag_records_are_frozen_schema_one_strict_roundtrips(space, key, record, spec):
    head = CollectionHead(key=key.collection, generation=1, current_snapshot=key.snapshot)
    records = (
        space,
        EmbeddingRequest(space=space, purpose=EmbeddingPurpose.DOCUMENT, texts=("source",)),
        EmbeddingResult(space=space, vectors=((1, 2),)),
        record.citation,
        record,
        key.collection,
        key,
        spec,
        head,
        SnapshotState(spec=spec, status=SnapshotStatus.BUILDING),
        published(spec),
        CollectionReceipt(operation_id="publish", head=head, snapshot=published(spec)),
    )
    for item in records:
        payload = item.to_dict()
        assert payload["schema_version"] == 1
        assert type(item).from_dict(payload) == item
        with pytest.raises(SchemaVersionError):
            type(item).from_dict({**payload, "schema_version": 2})
        with pytest.raises(ValidationError):
            type(item).from_dict({**payload, "unexpected": True})
        with pytest.raises(FrozenInstanceError):
            item.unexpected = True


def test_existing_knowledge_payloads_default_to_no_citation(record):
    payload = record.to_dict()
    del payload["citation"]
    assert KnowledgeRecord.from_dict(payload).citation is None
    assert CitationLocation.from_dict({"schema_version": 1}) == CitationLocation()


@pytest.mark.parametrize(
    "change",
    [
        {"page_number": 0},
        {"page_number": True},
        {"page_number": 1.0},
        {"char_start": 0},
        {"char_end": 2},
        {"char_start": -1, "char_end": 2},
        {"char_start": 2, "char_end": 2},
        {"char_start": 3, "char_end": 2},
        {"char_start": False, "char_end": 2},
        {"heading_path": ("",)},
        {"heading_path": ("heading",) * 7},
        {"heading_path": ("h" * 513,)},
    ],
)
def test_citations_reject_ambiguous_locations(change):
    with pytest.raises(ValidationError):
        CitationLocation(**change)


def test_citation_heading_bounds_apply_to_wire_payloads():
    citation = CitationLocation(heading_path=("h" * 512,) * 6)
    assert CitationLocation.from_dict(citation.to_dict()) == citation
    for headings in (["h"] * 7, ["h" * 513]):
        payload = citation.to_dict()
        payload["heading_path"] = headings
        with pytest.raises(ValidationError):
            CitationLocation.from_dict(payload)


def test_location_offsets_do_not_replace_original_byte_provenance(record):
    changed = replace(record, citation=replace(record.citation, page_number=2, char_start=10, char_end=20))
    assert changed.provenance == record.provenance
    assert knowledge_manifest_sha256((changed,)) != knowledge_manifest_sha256((record,))


@pytest.mark.parametrize(
    "change",
    [
        {"provider": " "},
        {"model": ""},
        {"revision": ""},
        {"dimensions": 0},
        {"dimensions": -1},
        {"dimensions": True},
        {"dimensions": 2.0},
        {"configuration_sha256": "invalid"},
        {"configuration_sha256": "A" * 64},
    ],
)
def test_embedding_space_requires_strict_explicit_identity(space, change):
    with pytest.raises(ValidationError):
        replace(space, **change)


def test_embedding_space_fingerprint_binds_each_configuration_dimension(space):
    assert space.fingerprint == EmbeddingSpace.from_dict(space.to_dict()).fingerprint
    for change in (
        {"provider": "endpoint"},
        {"model": "different"},
        {"revision": "next-revision"},
        {"dimensions": 3},
        {"configuration_sha256": "d" * 64},
    ):
        assert replace(space, **change).fingerprint != space.fingerprint


@pytest.mark.parametrize("texts", [(), ("",), (" ",), (3,), "not-a-batch"])
def test_embedding_requests_require_nonempty_ordered_text(space, texts):
    with pytest.raises(ValidationError):
        EmbeddingRequest(space=space, purpose=EmbeddingPurpose.DOCUMENT, texts=texts)


def test_embedding_purpose_and_text_repr(space):
    request = EmbeddingRequest(space=space, purpose=EmbeddingPurpose.QUERY, texts=("private query",))
    assert "private query" not in repr(request)
    assert request.to_dict()["texts"] == ["private query"]
    with pytest.raises(ValidationError):
        replace(request, purpose="query")
    assert EmbeddingRequest.from_dict(request.to_dict()).purpose is EmbeddingPurpose.QUERY


@pytest.mark.parametrize(
    "vectors",
    [(), ((),), ((1,),), ((1, 2, 3),), ((0, 0),), ((True, 1),), ((float("nan"), 1),), ((float("inf"), 1),)],
)
def test_embedding_results_reject_invalid_numeric_evidence(space, vectors):
    with pytest.raises(ValidationError):
        EmbeddingResult(space=space, vectors=vectors)


def test_embedding_results_defensively_copy_and_match_request(space):
    vectors = [[1, 2], [2, 1]]
    result = EmbeddingResult(space=space, vectors=vectors)
    vectors[0][0] = 3
    assert result.vectors == ((1.0, 2.0), (2.0, 1.0))
    assert "vectors=" not in repr(result)
    request = EmbeddingRequest(space=space, purpose=EmbeddingPurpose.DOCUMENT, texts=("first", "second"))
    result.require_matches(request)
    with pytest.raises(ValidationError, match="count"):
        result.require_matches(replace(request, texts=("first",)))
    with pytest.raises(CapabilityError):
        result.require_matches(replace(request, space=replace(space, revision="other")))
    with pytest.raises(ValidationError):
        result.require_matches({})


def test_manifest_is_order_independent_and_binds_entire_records(record):
    second = replace(record, ref=replace(record.ref, knowledge_id="chunk-2"), content="Another paragraph")
    assert knowledge_manifest_sha256((record, second)) == knowledge_manifest_sha256((second, record))
    for change in (
        {"content": "different"},
        {"approved_by": "different-reviewer"},
        {"provenance": replace(record.provenance, source_sha256="d" * 64)},
        {"citation": None},
        {"stage": "evaluation"},
    ):
        assert knowledge_manifest_sha256((replace(record, **change),)) != knowledge_manifest_sha256((record,))


def test_manifest_rejects_duplicates_and_cross_snapshot_records(record):
    with pytest.raises(ValidationError):
        knowledge_manifest_sha256((record, record))
    with pytest.raises(ValidationError):
        knowledge_manifest_sha256((record, replace(record, ref=replace(record.ref, version="2"))))
    for changes in (
        {"collection": "other"},
        {"snapshot": "other"},
        {"scope": replace(record.ref.scope, user_id="other")},
    ):
        with pytest.raises(CapabilityError):
            knowledge_manifest_sha256((record, replace(record, ref=replace(record.ref, **changes))))
    with pytest.raises(ValidationError):
        knowledge_manifest_sha256(({},))


def test_empty_snapshot_manifest_is_explicit_and_publishable(spec):
    checksum = hashlib.sha256(b"[]").hexdigest()
    assert knowledge_manifest_sha256(()) == checksum
    empty = replace(spec, expected_record_count=0, expected_manifest_sha256=checksum)
    empty.require_records(())
    assert published(empty).record_count == 0
    with pytest.raises(ValidationError):
        replace(empty, expected_manifest_sha256="a" * 64)


def test_snapshot_rejects_partial_or_changed_records(spec, record):
    spec.require_records((record,))
    with pytest.raises(ValidationError):
        spec.require_records(())
    with pytest.raises(ValidationError):
        spec.require_records((replace(record, content="different"),))
    with pytest.raises(CapabilityError):
        spec.require_records((replace(record, ref=replace(record.ref, snapshot="other")),))


@pytest.mark.parametrize(
    "change",
    [
        {"pipeline_fingerprint": "invalid"},
        {"expected_record_count": -1},
        {"expected_record_count": True},
        {"expected_record_count": 1.0},
        {"expected_manifest_sha256": "not-a-digest"},
    ],
)
def test_snapshot_spec_rejects_invalid_build_identity(spec, change):
    with pytest.raises(ValidationError):
        replace(spec, **change)


def test_snapshot_key_requires_exact_scope_and_identity(key, record):
    key.require_matches(record)
    with pytest.raises(ValidationError):
        key.require_matches("pretend")
    for key_part, changes in ((key, {"snapshot": ""}), (key.collection, {"collection": " "})):
        with pytest.raises(ValidationError):
            replace(key_part, **changes)


@pytest.mark.parametrize(
    "change",
    [
        {"generation": -1},
        {"generation": True},
        {"generation": 1.0},
        {"current_snapshot": ""},
        {"current_snapshot": "snapshot"},
    ],
)
def test_collection_head_validates_generation_and_pointer(key, change):
    with pytest.raises(ValidationError):
        CollectionHead(**{"key": key.collection, **change})
    assert CollectionHead(key=key.collection, generation=2, current_snapshot=None).generation == 2


def test_published_and_retired_states_require_complete_matching_manifest(spec):
    for status in (SnapshotStatus.PUBLISHED, SnapshotStatus.RETIRED):
        with pytest.raises(ValidationError):
            SnapshotState(spec=spec, status=status)
        assert replace(published(spec), status=status).manifest_sha256 == spec.expected_manifest_sha256
    for changes in (
        {"record_count": -1},
        {"record_count": 2},
        {"record_count": True},
        {"manifest_sha256": "a" * 64},
        {"manifest_sha256": "invalid"},
        {"record_count": 0},
        {"manifest_sha256": None},
    ):
        with pytest.raises(ValidationError):
            replace(published(spec), **changes)


def test_receipt_cannot_claim_inconsistent_publication_or_retirement(spec, key):
    head = CollectionHead(key=key.collection, generation=1, current_snapshot=key.snapshot)
    receipt = CollectionReceipt(operation_id="publish", head=head, snapshot=published(spec))
    for changes in (
        {"operation_id": ""},
        {"head": replace(head, current_snapshot="other")},
        {"head": CollectionHead(key=key.collection)},
        {"head": replace(head, key=replace(key.collection, collection="other"))},
        {"snapshot": SnapshotState(spec=spec, status=SnapshotStatus.BUILDING)},
        {"snapshot": replace(published(spec), status=SnapshotStatus.RETIRED)},
    ):
        with pytest.raises(ValidationError):
            replace(receipt, **changes)
    retired = replace(published(spec), status=SnapshotStatus.RETIRED)
    assert (
        CollectionReceipt(
            operation_id="retire",
            head=replace(head, generation=2, current_snapshot=None),
            snapshot=retired,
        ).head.current_snapshot
        is None
    )


def test_new_ports_are_passive_async_structural_protocols():
    class Provider:
        async def embed(self, request): ...

        async def begin(self, spec): ...

        async def get_snapshot(self, key): ...

        async def get_head(self, key): ...

        async def publish(self, key, *, operation_id, expected_generation): ...

        async def retire(self, key, *, operation_id, expected_generation): ...

        async def restore(self, key, *, operation_id, expected_generation): ...

    assert isinstance(Provider(), EmbeddingPort)
    assert isinstance(Provider(), KnowledgeCollectionPort)
    assert iscoroutinefunction(EmbeddingPort.embed)
    for name in ("begin", "get_snapshot", "get_head", "publish", "retire", "restore"):
        assert iscoroutinefunction(getattr(KnowledgeCollectionPort, name))
