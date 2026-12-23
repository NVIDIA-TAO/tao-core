# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped immutable SQLite memory/knowledge with literal Unicode keyword retrieval."""

import json
import sqlite3
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.memory import MemoryItem, MemoryQuery, MemoryRecord, MemoryRef
from khai.core.errors import CapabilityError, ConflictError, NotFoundError, ValidationError
from khai.core.telemetry import observe
from khai.integrations.storage.sqlite_records import _json

if TYPE_CHECKING:
    from khai.integrations.storage.sqlite import SQLiteAgentStore

RETRIEVAL_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS memory_records("
    "ref_key TEXT PRIMARY KEY,scope_key TEXT NOT NULL,session_key TEXT NOT NULL,"
    "kind TEXT NOT NULL,shared INTEGER NOT NULL,source_version TEXT NOT NULL,"
    "content_fold TEXT NOT NULL,payload TEXT NOT NULL);"
    "CREATE INDEX IF NOT EXISTS memory_scope ON memory_records(scope_key,session_key);"
    "CREATE TABLE IF NOT EXISTS knowledge_records("
    "ref_key TEXT PRIMARY KEY,scope_key TEXT NOT NULL,collection TEXT NOT NULL,"
    "snapshot TEXT NOT NULL,source_version TEXT NOT NULL,task TEXT,model TEXT,stage TEXT,"
    "content_fold TEXT NOT NULL,payload TEXT NOT NULL);"
    "CREATE INDEX IF NOT EXISTS knowledge_scope ON knowledge_records(scope_key,collection,snapshot);"
)


@dataclass(frozen=True)
class _Selection:
    predicates: tuple[str, ...] = ()
    values: tuple[Any, ...] = ()

    @property
    def where(self) -> str:
        return " AND ".join(self.predicates)

    def add(self, predicate: str, values: tuple[Any, ...]) -> "_Selection":
        return replace(self, predicates=(*self.predicates, predicate), values=(*self.values, *values))

    def matching(self, column: str, values: tuple[str, ...]) -> "_Selection":
        """Column names are implementation constants; query values always bind parameters."""
        if not values:
            return self
        placeholders = ",".join("?" for _ in values)
        return self.add(f"{column} IN ({placeholders})", values)


def _require_available(connection: sqlite3.Connection, table: str, selection: _Selection) -> None:
    row = connection.execute(
        f"SELECT 1 FROM {table} WHERE {selection.where} LIMIT 1", selection.values
    ).fetchone()
    if row is None:
        raise NotFoundError(
            "retrieval_version_unavailable", "The pinned retrieval version selection is unavailable"
        )


def _require_immutable(stored: tuple[str] | None, payload: str) -> bool:
    """Return whether to insert; identical reference retries need no new record."""
    if stored is None:
        return True
    if stored[0] != payload:
        raise ConflictError("immutable_retrieval_changed", "An immutable retrieval record changed")
    return False


class SQLiteMemory:
    """MemoryPort view; cross-session reads require provider, query and record opt-ins."""

    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def remember(self, record: MemoryRecord) -> MemoryRef:
        with observe(
            self._store.telemetry,
            "memory.remember",
            component="memory_store",
            category="memory",
            attributes={"backend": "sqlite"},
        ):
            if not isinstance(record, MemoryRecord):
                raise ValidationError("invalid_memory_record", "Expected a prepared memory record")
            self._store._scope(record.ref.session)

            def save(connection: sqlite3.Connection) -> MemoryRef:
                self._store._stored_session(connection, record.ref.session)
                key, payload = _json(record.ref), _json(record)
                stored = connection.execute(
                    "SELECT payload FROM memory_records WHERE ref_key=?", (key,)
                ).fetchone()
                if _require_immutable(stored, payload):
                    connection.execute(
                        "INSERT INTO memory_records("
                        "ref_key,scope_key,session_key,kind,shared,source_version,content_fold,payload) "
                        "VALUES(?,?,?,?,?,?,?,?)",
                        (
                            key,
                            _json(record.ref.session.scope),
                            _json(record.ref.session),
                            record.kind,
                            int(record.shared_across_sessions),
                            record.provenance.source_version,
                            record.content.casefold(),
                            payload,
                        ),
                    )
                return record.ref

            return await self._store._call(save)

    async def recall(self, query: MemoryQuery) -> tuple[MemoryItem, ...]:
        with observe(
            self._store.telemetry,
            "memory.recall",
            component="memory_store",
            category="memory",
            attributes={"backend": "sqlite"},
        ) as observation:
            if not isinstance(query, MemoryQuery):
                raise ValidationError("invalid_memory_query", "Expected a scoped memory query")
            self._store._scope(query.session)
            if query.include_cross_session and not self._store._config.allow_cross_session_memory:
                raise CapabilityError(
                    "cross_session_memory_disabled", "Cross-session recall is disabled by storage policy"
                )

            def load(connection: sqlite3.Connection) -> tuple[MemoryItem, ...]:
                self._store._session(connection, query.session)
                selection = _Selection().add("scope_key=?", (_json(query.session.scope),))
                selection = selection.add(
                    "EXISTS (SELECT 1 FROM records AS sessions WHERE sessions.kind='session' "
                    "AND sessions.session_key=memory_records.session_key)",
                    (),
                )
                if query.include_cross_session:
                    selection = selection.add("(session_key=? OR shared=1)", (_json(query.session),))
                else:
                    selection = selection.add("session_key=?", (_json(query.session),))
                selection = selection.matching("source_version", query.source_versions)
                if query.source_versions:
                    _require_available(connection, "memory_records", selection)
                selection = selection.matching("kind", query.kinds)
                selection = selection.add("instr(content_fold,?)>0", (query.text.casefold(),))
                rows = connection.execute(
                    f"SELECT payload FROM memory_records WHERE {selection.where} ORDER BY ref_key LIMIT ?",
                    (*selection.values, query.limit),
                ).fetchall()
                items = tuple(MemoryItem(record=MemoryRecord.from_dict(json.loads(row[0]))) for row in rows)
                for item in items:
                    self._store._stored_session(connection, item.record.ref.session)
                    query.require_matches(item)
                return items

            result = await self._store._read_call(load)
            observation.measurements.update(result_count=len(result), requested_count=query.limit)
            return result


class SQLiteKnowledge:
    """KnowledgePort view for offline-prepared snapshot records, not publication workflows."""

    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def ingest(self, record: KnowledgeRecord) -> KnowledgeRef:
        with observe(
            self._store.telemetry,
            "rag.ingest",
            component="rag_store",
            category="rag",
            attributes={"backend": "sqlite"},
        ):
            if not isinstance(record, KnowledgeRecord):
                raise ValidationError("invalid_knowledge_record", "Expected a prepared knowledge record")
            if record.ref.scope != self._store._config.scope:
                raise CapabilityError("storage_scope_mismatch", "Knowledge is outside configured scope")

            def save(connection: sqlite3.Connection) -> KnowledgeRef:
                key, payload = _json(record.ref), _json(record)
                stored = connection.execute(
                    "SELECT payload FROM knowledge_records WHERE ref_key=?", (key,)
                ).fetchone()
                if stored is not None:
                    # Compare validated records after applying additive field defaults.
                    # A stored record predating optional citation=None remains the same
                    # immutable record; a supplied citation or changed content does not.
                    stored = (_json(KnowledgeRecord.from_dict(json.loads(stored[0]))),)
                if _require_immutable(stored, payload):
                    connection.execute(
                        "INSERT INTO knowledge_records("
                        "ref_key,scope_key,collection,snapshot,source_version,task,model,stage,"
                        "content_fold,payload) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (
                            key,
                            _json(record.ref.scope),
                            record.ref.collection,
                            record.ref.snapshot,
                            record.provenance.source_version,
                            record.task,
                            record.model,
                            record.stage,
                            record.content.casefold(),
                            payload,
                        ),
                    )
                return record.ref

            return await self._store._call(save)

    async def retrieve(self, query: KnowledgeQuery) -> tuple[EvidenceChunk, ...]:
        with observe(
            self._store.telemetry,
            "rag.retrieve",
            component="rag_store",
            category="rag",
            attributes={"backend": "sqlite"},
        ) as observation:
            if not isinstance(query, KnowledgeQuery):
                raise ValidationError("invalid_knowledge_query", "Expected a scoped knowledge query")
            self._store._scope(query.session)

            def load(connection: sqlite3.Connection) -> tuple[EvidenceChunk, ...]:
                self._store._session(connection, query.session)
                selection = _Selection().add("scope_key=?", (_json(query.session.scope),))
                selection = selection.matching("collection", query.collections)
                selection = selection.matching("snapshot", query.snapshots)
                selection = selection.matching("source_version", query.source_versions)
                if query.snapshots or query.source_versions:
                    _require_available(connection, "knowledge_records", selection)
                for name in ("task", "model", "stage"):
                    value = getattr(query, name)
                    if value is not None:
                        selection = selection.add(f"{name}=?", (value,))
                selection = selection.add("instr(content_fold,?)>0", (query.text.casefold(),))
                rows = connection.execute(
                    f"SELECT payload FROM knowledge_records WHERE {selection.where} ORDER BY ref_key LIMIT ?",
                    (*selection.values, query.limit),
                ).fetchall()
                items = tuple(
                    EvidenceChunk(record=KnowledgeRecord.from_dict(json.loads(row[0]))) for row in rows
                )
                for item in items:
                    query.require_matches(item)
                return items

            result = await self._store._read_call(load)
            observation.measurements.update(result_count=len(result), requested_count=query.limit)
            return result
