# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local durable RAG storage, separate from conversation and execution databases."""

import asyncio
import json
import math
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from khai.core.contracts.embeddings import EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeRecord
from khai.core.contracts.knowledge_collections import CollectionKey, SnapshotKey
from khai.core.contracts.scope import AccessScope
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.core.interfaces.embeddings import EmbeddingPort
from khai.core.telemetry import TelemetryRecorder

_Result = TypeVar("_Result")
_APPLICATION_ID = 1263026503
_SCHEMA_VERSION = 1
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS rag_collections("
    "key TEXT PRIMARY KEY,scope TEXT NOT NULL,payload TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS rag_snapshots("
    "key TEXT PRIMARY KEY,collection_key TEXT NOT NULL,scope TEXT NOT NULL,payload TEXT NOT NULL,"
    "FOREIGN KEY(collection_key) REFERENCES rag_collections(key))",
    "CREATE TABLE IF NOT EXISTS rag_records("
    "id INTEGER PRIMARY KEY,ref TEXT NOT NULL UNIQUE,snapshot_key TEXT NOT NULL,scope TEXT NOT NULL,"
    "knowledge_id TEXT NOT NULL,source_version TEXT NOT NULL,task TEXT,model TEXT,stage TEXT,"
    "content TEXT NOT NULL,payload TEXT NOT NULL,vector BLOB NOT NULL,space TEXT NOT NULL,"
    "UNIQUE(snapshot_key,knowledge_id),FOREIGN KEY(snapshot_key) REFERENCES rag_snapshots(key))",
    "CREATE INDEX IF NOT EXISTS rag_records_selection ON rag_records(scope,snapshot_key)",
    "CREATE TABLE IF NOT EXISTS rag_receipts("
    "scope TEXT NOT NULL,operation_id TEXT NOT NULL,command TEXT NOT NULL,payload TEXT NOT NULL,"
    "PRIMARY KEY(scope,operation_id))",
    # Questions the knowledge tools could not answer, for an administrator (an additive table: schema 1
    # still).
    "CREATE TABLE IF NOT EXISTS rag_requests("
    "id INTEGER PRIMARY KEY,scope TEXT NOT NULL,created_at TEXT NOT NULL,question TEXT NOT NULL,"
    "collections TEXT NOT NULL,model TEXT,task TEXT,stage TEXT)",
)
MAX_REQUEST_CHARS = 200
MAX_REQUESTS_LISTED = 1000


def canonical(record: object) -> str:
    """Serialize an owned wire record or finite JSON value deterministically."""
    value = record.to_dict() if hasattr(record, "to_dict") else record
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, kw_only=True)
class SQLiteRAGConfig:
    """Explicit local partition, embedding space and bounded search/build settings.

    Scope is a trusted application binding, not authentication. A separate FTS
    index per snapshot excludes other users and unfinished builds from statistics.
    """

    path: Path
    scope: AccessScope
    embedding_space: EmbeddingSpace
    busy_timeout_seconds: float = 5.0
    max_records_per_snapshot: int = 10000
    max_records_per_query: int = 10000
    max_collections_per_query: int = 16
    max_record_characters: int = 100000
    max_query_characters: int = 8192
    candidate_limit: int = 100
    min_cosine_similarity: float = 0.0
    # The keyword ranking's weight in the fusion: 0 ranks by vector similarity alone, 1 is equal-weight RRF.
    lexical_weight: float = 1.0
    # Passages one source may hold in a result (0: no cap), so one long card cannot fill it and push out
    # the other sources a question needs.
    max_passages_per_source: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise ValidationError("invalid_rag_path", "RAG requires an absolute local database path")
        if not isinstance(self.scope, AccessScope) or not isinstance(
            self.embedding_space, EmbeddingSpace
        ):
            raise ValidationError("invalid_rag_binding", "Expected scope and embedding-space contracts")
        for name in (
            "max_records_per_snapshot",
            "max_records_per_query",
            "max_collections_per_query",
            "max_record_characters",
            "max_query_characters",
            "candidate_limit",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValidationError("invalid_rag_limit", "RAG limits must be positive integers")
        timeout = self.busy_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValidationError("invalid_rag_timeout", "Expected a finite positive SQLite timeout")
        floor = self.min_cosine_similarity
        if type(floor) not in (int, float) or not math.isfinite(floor) or not -1 <= floor <= 1:
            raise ValidationError("invalid_rag_similarity", "Cosine threshold must be between -1 and 1")
        weight = self.lexical_weight
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValidationError("invalid_rag_lexical_weight", "Keyword weight must be between 0 and 1")
        cap = self.max_passages_per_source
        if type(cap) is not int or cap < 0:
            raise ValidationError("invalid_rag_limit", "Passages per source must be a non-negative integer")


class SQLiteRAGStore:
    """Managed snapshot and KnowledgePort views over a local SQLite WAL database.

    Connections are operation-local and blocking work runs off the event loop.
    Cancellation waits for an in-flight database transaction to settle; a commit
    can still have succeeded, so retries use immutable identities or receipts.
    Closing waits for admitted database work and never closes the injected embedder.
    """

    def __init__(
        self,
        config: SQLiteRAGConfig,
        embedding_port: EmbeddingPort,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        from khai.integrations.knowledge.collections import CollectionManager
        from khai.integrations.knowledge.index import SQLiteHybridIndex
        from khai.integrations.knowledge.provider import KnowledgeProvider

        self.telemetry = telemetry
        self.config = config
        self.embedding_port = embedding_port
        self.index = SQLiteHybridIndex(config.scope, telemetry=telemetry)
        self.collections = CollectionManager(self)
        self.knowledge = KnowledgeProvider(self)
        self._closed = False
        self._pending: set[asyncio.Task] = set()

    @classmethod
    async def open(
        cls,
        config: SQLiteRAGConfig,
        embedding_port: EmbeddingPort,
        telemetry: TelemetryRecorder | None = None,
    ) -> "SQLiteRAGStore":
        """Create or validate the dedicated schema and its FTS5 capability."""
        if not isinstance(config, SQLiteRAGConfig) or not isinstance(embedding_port, EmbeddingPort):
            raise ValidationError("invalid_rag_config", "Expected RAG configuration and embedding port")
        store = cls(config, embedding_port, telemetry=telemetry)
        await store._work(store._initialize)
        return store

    async def close(self) -> None:
        """Refuse new work and wait for admitted SQLite operations to finish."""
        self._closed = True
        interrupted = False
        while self._pending:
            waiter = asyncio.gather(*tuple(self._pending), return_exceptions=True)
            while not waiter.done():
                try:
                    await asyncio.shield(waiter)
                except asyncio.CancelledError:
                    interrupted = True
        if interrupted:
            raise asyncio.CancelledError

    def require_open(self) -> None:
        """Reject calls after close, including late embedding completions."""
        if self._closed:
            raise ConflictError("rag_store_closed", "The RAG store is closed")

    def require_scope(self, scope: AccessScope) -> None:
        """Enforce the explicit provider partition before touching database data."""
        if scope != self.config.scope:
            raise CapabilityError("storage_scope_mismatch", "Knowledge is outside configured scope")

    def require_key(self, key: SnapshotKey | CollectionKey) -> None:
        """Validate typed collection/snapshot identities and their scope."""
        collection = key.collection if isinstance(key, SnapshotKey) else key
        if not isinstance(collection, CollectionKey):
            raise ValidationError("invalid_collection_key", "Expected a typed collection identity")
        self.require_scope(collection.scope)

    async def records(self, key: SnapshotKey) -> tuple[KnowledgeRecord, ...]:
        """Export canonical records for a scoped snapshot rebuild or new embedding space."""
        self.require_key(key)

        def read(connection: sqlite3.Connection) -> tuple[KnowledgeRecord, ...]:
            self.collections._require_snapshot(connection, key)
            return self._records(connection, key)

        return await self._call(read, write=False)

    async def record_request(
        self,
        *,
        question: str,
        collections: tuple[str, ...],
        model: str | None,
        task: str | None,
        stage: str | None,
    ) -> None:
        """Keep a question the knowledge base could not answer (its first 200 characters) for an
        administrator.
        It changes no knowledge; nothing is fetched."""
        from datetime import datetime, timezone

        if not isinstance(question, str) or not question.strip():
            raise ValidationError("invalid_knowledge_request", "A request needs its question")
        row = (
            canonical(self.config.scope),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            question[:MAX_REQUEST_CHARS],
            json.dumps(list(collections)),
            model,
            task,
            stage,
        )
        await self._call(
            lambda connection: connection.execute(
                "INSERT INTO rag_requests(scope,created_at,question,collections,model,task,stage) "
                "VALUES(?,?,?,?,?,?,?)",
                row,
            )
        )

    async def requests(self, *, limit: int = 100) -> list[dict]:
        """The recorded update requests of this scope, newest first."""
        if type(limit) is not int or not 1 <= limit <= MAX_REQUESTS_LISTED:
            raise ValidationError(
                "invalid_request_limit", f"List between 1 and {MAX_REQUESTS_LISTED} requests"
            )

        def listed(connection: sqlite3.Connection) -> list[dict]:
            rows = connection.execute(
                "SELECT created_at,question,collections,model,task,stage FROM rag_requests WHERE scope=? "
                "ORDER BY id DESC LIMIT ?",
                (canonical(self.config.scope), limit),
            ).fetchall()
            return [
                {
                    "created_at": row[0],
                    "question": row[1],
                    "collections": json.loads(row[2]),
                    "model": row[3],
                    "task": row[4],
                    "stage": row[5],
                }
                for row in rows
            ]

        return await self._call(listed, write=False)

    async def rebuild_fts(self, key: SnapshotKey) -> None:
        """Atomically rebuild derived keyword data from the same immutable records."""
        self.require_key(key)

        def rebuild(connection: sqlite3.Connection) -> None:
            self.collections._require_snapshot(connection, key)
            self.index.create_snapshot(connection, key)
            connection.execute(f"DELETE FROM {self.index.table(key)}")
            rows = connection.execute(
                "SELECT id,content FROM rag_records WHERE snapshot_key=? AND scope=? ORDER BY id",
                (canonical(key), canonical(self.config.scope)),
            ).fetchall()
            for row in rows:
                self.index.put(connection, key, row[0], row[1])

        await self._call(rebuild)

    def _records(self, connection: sqlite3.Connection, key: SnapshotKey) -> tuple[KnowledgeRecord, ...]:
        rows = connection.execute(
            "SELECT payload FROM rag_records WHERE snapshot_key=? AND scope=? ORDER BY knowledge_id",
            (canonical(key), canonical(self.config.scope)),
        ).fetchmany(self.config.max_records_per_snapshot + 1)
        if len(rows) > self.config.max_records_per_snapshot:
            raise CapabilityError("knowledge_build_limit", "Snapshot exceeds configured record limit")
        return tuple(KnowledgeRecord.from_dict(json.loads(row[0])) for row in rows)

    async def _call(
        self, operation: Callable[[sqlite3.Connection], _Result], *, write: bool = True
    ) -> _Result:
        return await self._work(lambda: self._transaction(operation, write))

    async def _work(self, work: Callable[[], _Result]) -> _Result:
        self.require_open()
        task = asyncio.create_task(asyncio.to_thread(work))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if task.done() and not task.cancelled():
                task.exception()
            raise

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.config.path, timeout=self.config.busy_timeout_seconds)
        connection.row_factory = sqlite3.Row
        try:
            self.index.load_extension(connection)
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
        except BaseException:
            connection.close()
            raise
        return connection

    @staticmethod
    def _check_schema(connection: sqlite3.Connection) -> None:
        identity = connection.execute("PRAGMA application_id").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if identity == _APPLICATION_ID and version == _SCHEMA_VERSION:
            return
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if identity or version or tables:
            raise SchemaVersionError(
                "unsupported_rag_schema", "The database is not a supported RAG store"
            )

    def _initialize(self) -> None:
        failure = None
        try:
            self.config.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                descriptor = os.open(self.config.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                if self.config.path.is_symlink():
                    raise ValidationError(
                        "invalid_rag_path", "RAG database must not be a symlink"
                    ) from None
            else:
                os.close(descriptor)
            with closing(self._connect()) as connection:
                self._check_schema(connection)
                self.config.path.chmod(0o600)
                if connection.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() != "wal":
                    raise CapabilityError("rag_wal_unavailable", "RAG storage requires SQLite WAL")
                connection.execute("BEGIN IMMEDIATE")
                try:
                    self._check_schema(connection)
                    for statement in _SCHEMA:
                        connection.execute(statement)
                    self.index.initialize(connection)
                    connection.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                    connection.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise
        except (sqlite3.Error, OSError):
            failure = ProviderError("rag_open_failed", "Unable to initialize local RAG storage")
        if failure is not None:
            raise failure

    def _transaction(self, operation: Callable[[sqlite3.Connection], _Result], write: bool) -> _Result:
        failure = None
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                try:
                    result = operation(connection)
                    connection.commit()
                    return result
                except BaseException:
                    connection.rollback()
                    raise
        except sqlite3.IntegrityError:
            failure = ConflictError("rag_identity_conflict", "Knowledge identity already exists")
        except sqlite3.Error as error:
            code = getattr(error, "sqlite_errorcode", None)
            retryable = isinstance(code, int) and code & 0xFF in (5, 6)
            failure = ProviderError(
                "rag_storage_failed", "Local RAG operation failed", retryable=retryable
            )
        if failure is not None:
            raise failure
