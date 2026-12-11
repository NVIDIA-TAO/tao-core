# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped collection generations and atomic complete-snapshot publication."""

import json
import sqlite3
from dataclasses import replace
from typing import TYPE_CHECKING

from khai.core.contracts.embeddings import EmbeddingResult
from khai.core.contracts.knowledge_collections import (
    CollectionHead,
    CollectionKey,
    CollectionReceipt,
    SnapshotKey,
    SnapshotSpec,
    SnapshotState,
    SnapshotStatus,
)
from khai.core.errors import CapabilityError, ConflictError, NotFoundError, ValidationError
from khai.core.telemetry import observe
from khai.core.validation import require_non_empty
from khai.integrations.knowledge.index import decode_vector
from khai.integrations.knowledge.store import canonical

if TYPE_CHECKING:
    from khai.integrations.knowledge.store import SQLiteRAGStore


class CollectionManager:
    """KnowledgeCollectionPort implementation sharing the RAG store transaction boundary."""

    def __init__(self, store: "SQLiteRAGStore") -> None:
        self._store = store

    async def begin(self, spec: SnapshotSpec) -> SnapshotState:
        """Start an invisible build or recover its identical existing state."""
        with observe(
            self._store.telemetry, "knowledge.begin", component="collection_manager", category="rag"
        ):
            if not isinstance(spec, SnapshotSpec):
                raise ValidationError("invalid_snapshot_spec", "Expected a typed snapshot specification")
            self._store.require_key(spec.key)
            if spec.embedding_space != self._store.config.embedding_space:
                raise CapabilityError(
                    "embedding_space_mismatch", "Build uses another configured embedding space"
                )
            if spec.expected_record_count > self._store.config.max_records_per_snapshot:
                raise CapabilityError("knowledge_build_limit", "Build exceeds configured record limit")

            def begin(connection: sqlite3.Connection) -> SnapshotState:
                existing = self._get_snapshot(connection, spec.key)
                if existing is not None:
                    if existing.spec != spec:
                        raise ConflictError(
                            "knowledge_build_changed", "Snapshot identity has another specification"
                        )
                    return existing
                head = self._get_head(connection, spec.key.collection)
                connection.execute(
                    "INSERT OR IGNORE INTO rag_collections(key,scope,payload) VALUES(?,?,?)",
                    (canonical(head.key), canonical(head.key.scope), canonical(head)),
                )
                state = SnapshotState(spec=spec, status=SnapshotStatus.BUILDING)
                connection.execute(
                    "INSERT INTO rag_snapshots(key,collection_key,scope,payload) VALUES(?,?,?,?)",
                    (canonical(spec.key), canonical(head.key), canonical(head.key.scope), canonical(state)),
                )
                self._store.index.create_snapshot(connection, spec.key)
                return state

            return await self._store._call(begin)

    async def get_snapshot(self, key: SnapshotKey) -> SnapshotState | None:
        """Read the exact build, including retired state."""
        self._store.require_key(key)
        return await self._store._call(
            lambda connection: self._get_snapshot(connection, key), write=False
        )

    async def get_head(self, key: CollectionKey) -> CollectionHead:
        """Read the current generation; an unknown collection starts at zero."""
        self._store.require_key(key)
        return await self._store._call(lambda connection: self._get_head(connection, key), write=False)

    async def publish(
        self, key: SnapshotKey, *, operation_id: str, expected_generation: int
    ) -> CollectionReceipt:
        """Atomically publish exactly the complete declared records and derived index."""
        with observe(
            self._store.telemetry, "knowledge.publish", component="collection_manager", category="rag"
        ):
            return await self._transition(key, operation_id, expected_generation, "publish")

    async def retire(
        self, key: SnapshotKey, *, operation_id: str, expected_generation: int
    ) -> CollectionReceipt:
        """Remove a published snapshot from retrieval, clearing its current pointer if needed."""
        with observe(
            self._store.telemetry, "knowledge.retire", component="collection_manager", category="rag"
        ):
            return await self._transition(key, operation_id, expected_generation, "retire")

    async def restore(
        self, key: SnapshotKey, *, operation_id: str, expected_generation: int
    ) -> CollectionReceipt:
        """Point the head back at an earlier, still published snapshot (a rollback); its records are kept."""
        with observe(
            self._store.telemetry, "knowledge.restore", component="collection_manager", category="rag"
        ):
            return await self._transition(key, operation_id, expected_generation, "restore")

    async def _transition(
        self, key: SnapshotKey, operation_id: str, expected_generation: int, action: str
    ) -> CollectionReceipt:
        self._store.require_key(key)
        require_non_empty("operation_id", operation_id)
        if type(expected_generation) is not int or expected_generation < 0:
            raise ValidationError("invalid_collection_generation", "Expected a nonnegative generation")
        command = canonical(
            {"action": action, "key": key.to_dict(), "expected_generation": expected_generation}
        )

        def transition(connection: sqlite3.Connection) -> CollectionReceipt:
            existing = connection.execute(
                "SELECT command,payload FROM rag_receipts WHERE scope=? AND operation_id=?",
                (canonical(key.collection.scope), operation_id),
            ).fetchone()
            if existing is not None:
                if existing[0] != command:
                    raise ConflictError(
                        "knowledge_operation_changed", "Publication operation identity changed"
                    )
                return CollectionReceipt.from_dict(json.loads(existing[1]))
            state = self._require_snapshot(connection, key)
            head = self._get_head(connection, key.collection)
            if head.generation != expected_generation:
                raise ConflictError(
                    "collection_generation_conflict", "Collection publication generation changed"
                )
            if action == "publish":
                state = self._published(connection, state)
                current = key.snapshot
            elif action == "restore":
                if state.status is not SnapshotStatus.PUBLISHED:
                    raise ConflictError(
                        "knowledge_snapshot_not_published", "Only a published snapshot can be restored"
                    )
                if head.current_snapshot == key.snapshot:
                    raise ConflictError(
                        "knowledge_snapshot_current", "The snapshot is already the current one"
                    )
                if state.spec.embedding_space != self._store.config.embedding_space:
                    raise CapabilityError(
                        "embedding_space_mismatch", "The snapshot uses another embedding space"
                    )
                current = key.snapshot
            else:
                if state.status is not SnapshotStatus.PUBLISHED:
                    raise ConflictError(
                        "knowledge_snapshot_not_published", "Only published snapshots can retire"
                    )
                state = replace(state, status=SnapshotStatus.RETIRED)
                current = None if head.current_snapshot == key.snapshot else head.current_snapshot
            head = replace(head, generation=head.generation + 1, current_snapshot=current)
            receipt = CollectionReceipt(operation_id=operation_id, head=head, snapshot=state)
            self._save_snapshot(connection, state)
            connection.execute(
                "UPDATE rag_collections SET payload=? WHERE key=? AND scope=?",
                (canonical(head), canonical(head.key), canonical(head.key.scope)),
            )
            connection.execute(
                "INSERT INTO rag_receipts(scope,operation_id,command,payload) VALUES(?,?,?,?)",
                (canonical(head.key.scope), operation_id, command, canonical(receipt)),
            )
            return receipt

        return await self._store._call(transition)

    def _published(self, connection: sqlite3.Connection, state: SnapshotState) -> SnapshotState:
        if state.status is not SnapshotStatus.BUILDING:
            raise ConflictError("knowledge_snapshot_sealed", "Only building snapshots can be published")
        records = self._store._records(connection, state.spec.key)
        state.spec.require_records(records)
        if state.spec.embedding_space != self._store.config.embedding_space:
            raise CapabilityError(
                "embedding_space_mismatch", "Build uses an unavailable embedding space"
            )
        rows = connection.execute(
            "SELECT id,content,space,vector FROM rag_records WHERE snapshot_key=? AND scope=?",
            (canonical(state.spec.key), canonical(self._store.config.scope)),
        ).fetchall()
        for row in rows:
            if row["space"] != state.spec.embedding_space.fingerprint:
                raise CapabilityError(
                    "embedding_space_mismatch", "Stored index uses another embedding space"
                )
            EmbeddingResult(
                space=state.spec.embedding_space,
                vectors=(decode_vector(row["vector"], state.spec.embedding_space.dimensions),),
            )
            self._store.index.require_record(connection, state.spec.key, row["id"], row["content"])
        return replace(
            state,
            status=SnapshotStatus.PUBLISHED,
            record_count=len(records),
            manifest_sha256=state.spec.expected_manifest_sha256,
        )

    def _get_head(self, connection: sqlite3.Connection, key: CollectionKey) -> CollectionHead:
        row = connection.execute(
            "SELECT payload FROM rag_collections WHERE key=? AND scope=?",
            (canonical(key), canonical(self._store.config.scope)),
        ).fetchone()
        return CollectionHead.from_dict(json.loads(row[0])) if row else CollectionHead(key=key)

    def _get_snapshot(self, connection: sqlite3.Connection, key: SnapshotKey) -> SnapshotState | None:
        row = connection.execute(
            "SELECT payload FROM rag_snapshots WHERE key=? AND scope=?",
            (canonical(key), canonical(self._store.config.scope)),
        ).fetchone()
        return SnapshotState.from_dict(json.loads(row[0])) if row else None

    def _require_snapshot(self, connection: sqlite3.Connection, key: SnapshotKey) -> SnapshotState:
        state = self._get_snapshot(connection, key)
        if state is None:
            raise NotFoundError(
                "knowledge_snapshot_unavailable", "The knowledge snapshot is unavailable"
            )
        return state

    def _save_snapshot(self, connection: sqlite3.Connection, state: SnapshotState) -> None:
        connection.execute(
            "UPDATE rag_snapshots SET payload=? WHERE key=? AND scope=?",
            (canonical(state), canonical(state.spec.key), canonical(self._store.config.scope)),
        )
