# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KnowledgePort over complete published SQLite snapshots and an injected embedder."""

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

from khai.core.contracts.embeddings import EmbeddingPurpose, EmbeddingRequest, EmbeddingResult
from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.knowledge_collections import (
    CollectionKey,
    SnapshotKey,
    SnapshotState,
    SnapshotStatus,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.core.telemetry import observe
from khai.integrations.knowledge.chunking import embedding_text
from khai.integrations.knowledge.index import vector_blob
from khai.integrations.knowledge.store import canonical

if TYPE_CHECKING:
    from khai.integrations.knowledge.store import SQLiteRAGStore


def _record_key(record: KnowledgeRecord) -> SnapshotKey:
    ref = record.ref
    return SnapshotKey(
        collection=CollectionKey(scope=ref.scope, collection=ref.collection), snapshot=ref.snapshot
    )


def _matching(column: str, values: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """Column identifiers are implementation constants; every value is a SQL parameter."""
    return f"{column} IN ({','.join('?' for _ in values)})", values


class KnowledgeProvider:
    """Scoped immutable ingestion and published-only hybrid retrieval.

    Ingestion requires an explicit BUILDING snapshot. This provider does not grant
    authenticated approval from approved_by text; application composition must bind
    source/approval policy before it supplies prepared records. User memory, session
    existence, source downloading and tool authorization remain separate boundaries.
    """

    def __init__(self, store: "SQLiteRAGStore") -> None:
        self._store = store

    async def ingest(self, record: KnowledgeRecord) -> KnowledgeRef:
        """Stage one knowledge record and report outcome without recording its text."""
        with observe(
            self._store.telemetry, "knowledge.ingest", component="knowledge_provider", category="rag"
        ) as observation:
            result = await self._ingest(record)
            observation.attributes.update(
                collection_id=result.collection,
                snapshot_id=result.snapshot,
                source_version=record.provenance.source_version,
                source_id=record.provenance.source_id,
            )
            observation.measurements["record_count"] = 1
            return result

    async def _ingest(self, record: KnowledgeRecord) -> KnowledgeRef:
        """Embed and atomically stage one immutable record and its derived index entry."""
        if not isinstance(record, KnowledgeRecord):
            raise ValidationError("invalid_knowledge_record", "Expected a prepared knowledge record")
        self._store.require_scope(record.ref.scope)
        if len(record.content) > self._store.config.max_record_characters:
            raise CapabilityError(
                "knowledge_record_limit", "Prepared knowledge exceeds configured input limit"
            )
        key = _record_key(record)

        def check(connection: sqlite3.Connection) -> bool:
            if self._existing(connection, record):
                return True
            self._require_building(connection, key)
            return False

        if await self._store._call(check, write=False):
            return record.ref
        request = EmbeddingRequest(
            space=self._store.config.embedding_space,
            purpose=EmbeddingPurpose.DOCUMENT,
            texts=(embedding_text(record.citation.heading_path if record.citation else (), record.content),),
        )
        result = await self._store.embedding_port.embed(request)
        if not isinstance(result, EmbeddingResult):
            raise ValidationError("invalid_embedding_result", "Expected a typed embedding result")
        result.require_matches(request)

        def save(connection: sqlite3.Connection) -> KnowledgeRef:
            if self._existing(connection, record):
                return record.ref
            state = self._require_building(connection, key)
            cursor = connection.execute(
                "INSERT INTO rag_records(ref,snapshot_key,scope,knowledge_id,source_version,"
                "task,model,stage,content,payload,vector,space) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    canonical(record.ref),
                    canonical(key),
                    canonical(record.ref.scope),
                    record.ref.knowledge_id,
                    record.provenance.source_version,
                    record.task,
                    record.model,
                    record.stage,
                    record.content,
                    canonical(record),
                    vector_blob(result.vectors[0]),
                    result.space.fingerprint,
                ),
            )
            self._store.index.put(connection, key, cursor.lastrowid, record.content)
            self._store.collections._save_snapshot(
                connection, replace(state, record_count=state.record_count + 1)
            )
            return record.ref

        return await self._store._call(save)

    def _existing(self, connection: sqlite3.Connection, record: KnowledgeRecord) -> bool:
        row = connection.execute(
            "SELECT payload FROM rag_records WHERE ref=? AND scope=?",
            (canonical(record.ref), canonical(self._store.config.scope)),
        ).fetchone()
        if row is None:
            return False
        # Compare after applying additive field defaults: a record stored before an optional field
        # existed is the same immutable record.
        if canonical(KnowledgeRecord.from_dict(json.loads(row[0]))) != canonical(record):
            raise ConflictError("immutable_retrieval_changed", "An immutable retrieval record changed")
        return True

    def _require_building(self, connection: sqlite3.Connection, key: SnapshotKey) -> SnapshotState:
        state = self._store.collections._require_snapshot(connection, key)
        if state.status is not SnapshotStatus.BUILDING:
            raise ConflictError("knowledge_snapshot_sealed", "Prepared knowledge snapshot is sealed")
        if state.spec.embedding_space != self._store.config.embedding_space:
            raise CapabilityError("embedding_space_mismatch", "Snapshot uses another embedding space")
        if state.record_count >= state.spec.expected_record_count:
            raise ConflictError(
                "knowledge_snapshot_full", "Build already contains its declared record count"
            )
        return state

    async def retrieve(self, query: KnowledgeQuery) -> tuple[EvidenceChunk, ...]:
        """Retrieve published evidence and report count and latency, never query or chunks."""
        with observe(
            self._store.telemetry, "knowledge.retrieve", component="knowledge_provider", category="rag"
        ) as observation:
            result = await self._retrieve_observed(query)
            observation.measurements.update(
                result_count=len(result),
                requested_count=query.limit,
                citation_count=sum(item.record.citation is not None for item in result),
            )
            observation.attributes["status"] = "empty" if not result else "found"
            if result:  # which published snapshots answered: collection:snapshot, never text
                observation.attributes["snapshot_id"] = ",".join(
                    sorted({f"{item.record.ref.collection}:{item.record.ref.snapshot}" for item in result})
                )
            return result

    async def _retrieve_observed(self, query: KnowledgeQuery) -> tuple[EvidenceChunk, ...]:
        """Return scoped ranked evidence, preserving pinned-version and failure semantics."""
        if not isinstance(query, KnowledgeQuery):
            raise ValidationError("invalid_knowledge_query", "Expected a scoped knowledge query")
        self._store.require_scope(query.session.scope)
        self._require_query_limits(query)
        failure = None
        try:
            return await self._retrieve(query)
        except ProviderError as error:
            if not error.info.retryable:
                raise
            failure = ProviderError(
                "retrieval_unavailable", "Knowledge retrieval is temporarily unavailable", retryable=True
            )
        raise failure

    def _require_query_limits(self, query: KnowledgeQuery) -> None:
        config = self._store.config
        if (
            len(query.text) > config.max_query_characters
            or len(query.collections) > config.max_collections_per_query
            or len(query.snapshots) + len(query.source_versions) > 128
        ):
            raise CapabilityError("knowledge_query_limit", "Query exceeds configured search limits")

    async def retrieve_snapshot(self, query: KnowledgeQuery, key: SnapshotKey) -> tuple[EvidenceChunk, ...]:
        """Retrieve from one exact snapshot, published or still building once every declared record is
        staged: how a new build is evaluated before it is published. Not part of KnowledgePort; agents never
        get it."""
        if not isinstance(query, KnowledgeQuery) or not isinstance(key, SnapshotKey):
            raise ValidationError("invalid_knowledge_query", "Expected a scoped knowledge query and snapshot")
        self._store.require_scope(query.session.scope)
        self._store.require_key(key)
        self._require_query_limits(query)
        if query.collections != (key.collection.collection,) or query.snapshots not in ((), (key.snapshot,)):
            raise ValidationError("knowledge_query_mismatch", "Query the snapshot's own collection only")
        return await self._retrieve(query, staged=key)

    async def _retrieve(
        self, query: KnowledgeQuery, staged: SnapshotKey | None = None
    ) -> tuple[EvidenceChunk, ...]:
        if staged is not None:
            keys = await self._store._call(
                lambda connection: self._require_complete(connection, staged), write=False
            )
        else:
            keys = await self._store._call(lambda connection: self._resolve(connection, query), write=False)
        if not keys:
            return ()
        request = EmbeddingRequest(
            space=self._store.config.embedding_space, purpose=EmbeddingPurpose.QUERY, texts=(query.text,)
        )
        result = await self._store.embedding_port.embed(request)
        if not isinstance(result, EmbeddingResult):
            raise ValidationError("invalid_embedding_result", "Expected a typed embedding result")
        result.require_matches(request)

        def retrieve(connection: sqlite3.Connection) -> tuple[EvidenceChunk, ...]:
            for key in keys:
                if staged is not None:
                    self._require_complete(connection, key)
                else:
                    self._require_published(connection, key)
            where, parameters = self._selection(connection, keys, query)
            config = self._store.config
            rows = connection.execute(
                "SELECT r.id,r.ref,length(r.vector) AS vector_bytes,r.space FROM rag_records r "
                f"WHERE {where} ORDER BY r.ref LIMIT ?",
                (*parameters, config.max_records_per_query + 1),
            ).fetchall()
            if len(rows) > config.max_records_per_query:
                raise CapabilityError(
                    "knowledge_search_limit", "Eligible corpus exceeds exact-search limit"
                )
            for row in rows:
                if row["space"] != request.space.fingerprint:
                    raise CapabilityError(
                        "embedding_space_mismatch", "Stored index uses another embedding space"
                    )
            candidates = max(query.limit, config.candidate_limit)
            identifiers = self._store.index.rank(
                connection,
                rows=rows,
                snapshots=keys,
                where=where,
                parameters=parameters,
                text=query.text,
                vector=result.vectors[0],
                candidate_limit=candidates,
                minimum_cosine=config.min_cosine_similarity
                if query.min_similarity is None
                else max(config.min_cosine_similarity, query.min_similarity),
                # With a cap per source, every fused candidate is read and the cap applied in rank order.
                limit=candidates if config.max_passages_per_source else query.limit,
                require_dense=query.min_similarity is not None,
                lexical_weight=config.lexical_weight,
            )
            if not identifiers:
                return ()
            selected, values = _matching("id", identifiers)
            by_id = {
                row["id"]: row
                for row in connection.execute(
                    f"SELECT id,payload FROM rag_records WHERE scope=? AND {selected}",
                    (canonical(query.session.scope), *values),
                ).fetchall()
            }
            evidence = _per_source(
                (
                    EvidenceChunk(record=KnowledgeRecord.from_dict(json.loads(by_id[identifier]["payload"])))
                    for identifier in identifiers
                ),
                config.max_passages_per_source,
                query.limit,
            )
            for item in evidence:
                query.require_matches(item)
            return evidence

        return await self._store._call(retrieve, write=False)

    def _resolve(self, connection: sqlite3.Connection, query: KnowledgeQuery) -> tuple[SnapshotKey, ...]:
        keys = []
        for name in query.collections:
            collection = CollectionKey(scope=query.session.scope, collection=name)
            if query.snapshots:
                for snapshot in query.snapshots:
                    key = SnapshotKey(collection=collection, snapshot=snapshot)
                    state = self._store.collections._get_snapshot(connection, key)
                    if state is not None and state.status is SnapshotStatus.PUBLISHED:
                        keys.append(key)
            else:
                head = self._store.collections._get_head(connection, collection)
                if head.current_snapshot is not None:
                    keys.append(SnapshotKey(collection=collection, snapshot=head.current_snapshot))
        if query.snapshots and set(query.snapshots) - {key.snapshot for key in keys}:
            raise NotFoundError(
                "retrieval_version_unavailable", "Pinned knowledge snapshot is unavailable"
            )
        if query.source_versions and not keys:
            raise NotFoundError("retrieval_version_unavailable", "Pinned source version is unavailable")
        for key in keys:
            self._require_published(connection, key)
        return tuple(keys)

    def _require_complete(self, connection: sqlite3.Connection, key: SnapshotKey) -> tuple[SnapshotKey, ...]:
        state = self._store.collections._get_snapshot(connection, key)
        if state is None or state.status not in (SnapshotStatus.BUILDING, SnapshotStatus.PUBLISHED):
            raise NotFoundError("retrieval_version_unavailable", "The knowledge snapshot is unavailable")
        if state.status is SnapshotStatus.BUILDING and state.record_count != state.spec.expected_record_count:
            raise ConflictError("knowledge_snapshot_incomplete", "The snapshot's build is not complete")
        if state.spec.embedding_space != self._store.config.embedding_space:
            raise CapabilityError("embedding_space_mismatch", "The snapshot needs another embedding space")
        return (key,)

    def _require_published(self, connection: sqlite3.Connection, key: SnapshotKey) -> None:
        state = self._store.collections._get_snapshot(connection, key)
        if state is None or state.status is not SnapshotStatus.PUBLISHED:
            raise NotFoundError(
                "retrieval_version_unavailable", "Selected knowledge snapshot is unavailable"
            )
        if state.spec.embedding_space != self._store.config.embedding_space:
            raise CapabilityError(
                "embedding_space_mismatch", "Selected snapshot needs another embedding space"
            )

    def _selection(
        self, connection: sqlite3.Connection, keys: tuple[SnapshotKey, ...], query: KnowledgeQuery
    ) -> tuple[str, tuple]:
        selection, values = _matching("r.snapshot_key", tuple(canonical(key) for key in keys))
        predicates = ["r.scope=?", selection]
        parameters: tuple = (canonical(query.session.scope), *values)
        if query.source_versions:
            selection, values = _matching("r.source_version", query.source_versions)
            predicates.append(selection)
            parameters += values
            available = connection.execute(
                f"SELECT DISTINCT r.source_version FROM rag_records r WHERE {' AND '.join(predicates)}",
                parameters,
            ).fetchall()
            if set(query.source_versions) - {row[0] for row in available}:
                raise NotFoundError(
                    "retrieval_version_unavailable", "Pinned source version is unavailable"
                )
        for name in ("task", "model", "stage"):
            value = getattr(query, name)
            if value is not None:
                predicates.append(f"r.{name}=?")
                parameters += (value,)
        return " AND ".join(predicates), parameters


def _per_source(ranked: Iterable[EvidenceChunk], cap: int, limit: int) -> tuple[EvidenceChunk, ...]:
    """The first ``limit`` passages in rank order, keeping at most ``cap`` per source (0: no cap)."""
    kept: list[EvidenceChunk] = []
    per_source: dict[str, int] = {}
    for item in ranked:
        source = item.record.provenance.source_id
        if cap and per_source.get(source, 0) >= cap:
            continue
        per_source[source] = per_source.get(source, 0) + 1
        kept.append(item)
        if len(kept) == limit:
            break
    return tuple(kept)
