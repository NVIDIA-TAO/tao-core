# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continuously committed SQLite diagnostics, retained until explicit deletion.

This database is independent of conversation and execution-control state. A
single writer owns its SQLite connection. Producers only enqueue bounded events;
queries, flush barriers and incoming worker batches complete after commit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Any
from uuid import uuid4

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import (
    CORRELATION_FIELDS,
    TelemetryEvent,
    TelemetryPage,
    TelemetryRecord,
    normalize_timestamp,
    utc_now,
)
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.telemetry import resources

_LOG = logging.getLogger(__name__)
_APPLICATION_ID = 0x4B48544D
_SCHEMA_VERSION = 1
_MAX_CURSOR = (1 << 63) - 1
_FILTERS = frozenset({"component", "category", "event_name", "outcome", "source_id", *CORRELATION_FIELDS})
_COLUMNS = tuple(sorted(CORRELATION_FIELDS))


@dataclass
class _Command:
    function: Callable[[sqlite3.Connection], Any]
    future: Future[Any]


class SQLiteTelemetryStore:
    """Bounded asynchronous collector and partitioned diagnostic query store."""

    def __init__(self, path: Path, queue_capacity: int) -> None:
        self.path = path
        self.source_id = ""
        self._capacity = queue_capacity
        self._queue: Queue[TelemetryEvent | _Command] = Queue()
        self._stop = Event()
        self._lock = Lock()
        self._closed = False
        self._closing = False
        self._health_dirty = Event()
        self._pending = 0
        self._rejected = 0
        self._write_failures = 0
        self._committed = 0
        self._last_error: str | None = None
        self._ready: Future[None] = Future()
        self._thread = Thread(target=self._writer, name="khai-telemetry-writer", daemon=True)

    @classmethod
    async def open(cls, path: str | Path, *, queue_capacity: int = 10000) -> SQLiteTelemetryStore:
        """Open a private local telemetry database and start its bounded writer."""
        if type(queue_capacity) is not int or not 1 <= queue_capacity <= 1_000_000:
            raise ValueError("queue_capacity must be between 1 and 1000000")
        store = cls(Path(path).expanduser().absolute(), queue_capacity)
        store._thread.start()
        try:
            await asyncio.wrap_future(store._ready)
        except BaseException:
            store._stop.set()
            await asyncio.to_thread(store._thread.join, 5)
            raise
        return store

    def record_rejection(self, reason: str) -> None:
        """Expose rejected diagnostic events without retaining their contents."""
        with self._lock:
            self._rejected += 1
            self._last_error = "event_rejected"
            self._health_dirty.set()

    def health(self) -> dict[str, Any]:
        """Return collector health; a failed collector never reports complete data."""
        with self._lock:
            return {
                "pending_events": self._pending,
                "rejected_events": self._rejected,
                "write_failures": self._write_failures,
                "committed_events": self._committed,
                "last_error": self._last_error,
                "closed": self._closed,
                "complete": self._rejected == 0 and self._write_failures == 0,
            }

    def emit(self, event: TelemetryEvent) -> None:
        """Enqueue one event without SQLite I/O on the producer's event loop."""
        if not isinstance(event, TelemetryEvent):
            raise TypeError("Expected TelemetryEvent")
        with self._lock:
            if self._closed or self._closing:
                raise ProviderError("telemetry_closed", "Telemetry collector is closed")
            if self._pending >= self._capacity:
                # The recorder exposes/counts the rejected event; never pretend it
                # was persisted, and never block an execution loop on disk pressure.
                raise ProviderError("telemetry_queue_full", "Telemetry collection queue is full")
            self._pending += 1
        self._queue.put_nowait(event)

    async def _call(self, function: Callable[[sqlite3.Connection], Any], *, timeout: float = 30) -> Any:
        with self._lock:
            if self._closed:
                raise ProviderError("telemetry_closed", "Telemetry collector is closed")
        future: Future[Any] = Future()
        self._queue.put_nowait(_Command(function, future))
        try:
            return await asyncio.wait_for(asyncio.wrap_future(future), timeout)
        except TimeoutError as error:
            # Why the write did not finish, and the disk's state then (at most every 30 s).
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(
                        resources.log_snapshot,
                        f"Telemetry store write blocked for over {timeout:.0f}s",
                        self.path,
                    ),
                    30,
                )
            except Exception as error:  # best-effort: the block's cause is raised; the snapshot is extra
                _LOG.debug("Telemetry blocked-write snapshot failed: %r", error)
            raise ProviderError("telemetry_unavailable", "Telemetry persistence did not complete") from error

    async def flush(self, *, timeout_seconds: float = 10) -> None:
        """Wait until all previously accepted events are durably committed."""
        await self._call(lambda connection: None, timeout=timeout_seconds)

    async def append(self, events: Sequence[TelemetryEvent]) -> None:
        """Atomically persist a bounded worker batch before acknowledging it."""
        batch = tuple(events)
        if len(batch) > 1000 or any(not isinstance(event, TelemetryEvent) for event in batch):
            raise ValidationError("invalid_telemetry_batch", "Expected at most 1000 telemetry events")
        await self._call(lambda connection: self._insert(connection, batch, strict=True))

    def model_usage(self, scope: AccessScope, plan_id: str, *, timeout: float = 10) -> dict[str, Any]:
        """``calls``, ``input_tokens``, ``output_tokens``, ``cached_tokens`` and ``reasoning_tokens``
        of the ``llm.call`` events tagged with ``plan_id``, plus the same totals ``by_agent``
        (the ``agent_name`` the recording invocation bound; calls without one under ``unknown``)
        (``ModelUsageReader``). Blocking, on the collector's own thread: call it off the event loop."""
        self._require_scope(scope)
        with self._lock:
            if self._closed:
                raise ProviderError("telemetry_closed", "Telemetry collector is closed")
        future: Future[Any] = Future()
        query = (
            "SELECT COUNT(*), COALESCE(SUM(json_extract(payload, '$.measurements.input_tokens')), 0),"
            " COALESCE(SUM(json_extract(payload, '$.measurements.output_tokens')), 0),"
            " COALESCE(SUM(json_extract(payload, '$.measurements.cached_input_tokens')), 0),"
            " COALESCE(SUM(json_extract(payload, '$.measurements.reasoning_output_tokens')), 0),"
            " COALESCE(json_extract(payload, '$.attributes.agent_name'), 'unknown') FROM events"
            " WHERE user_id=? AND workspace_id=? AND event_name='llm.call' AND plan_id=?"
            " GROUP BY json_extract(payload, '$.attributes.agent_name')"
        )
        values = (scope.user_id, scope.workspace_id, plan_id)
        self._queue.put_nowait(_Command(lambda c: c.execute(query, values).fetchall(), future))
        try:
            rows = future.result(timeout)
        except TimeoutError as error:
            raise ProviderError("telemetry_unavailable", "Telemetry persistence did not complete") from error
        by_agent = {
            str(agent): {
                "calls": int(calls),
                "input_tokens": int(inputs),
                "output_tokens": int(outputs),
                "cached_tokens": int(cached),
                "reasoning_tokens": int(reasoning),
            }
            for calls, inputs, outputs, cached, reasoning, agent in rows
        }
        return {
            "calls": sum(row["calls"] for row in by_agent.values()),
            "input_tokens": sum(row["input_tokens"] for row in by_agent.values()),
            "output_tokens": sum(row["output_tokens"] for row in by_agent.values()),
            "cached_tokens": sum(row["cached_tokens"] for row in by_agent.values()),
            "reasoning_tokens": sum(row["reasoning_tokens"] for row in by_agent.values()),
            "by_agent": by_agent,
        }

    async def snapshot(self, scope: AccessScope) -> int:
        """Capture a scoped upper insertion cursor for stable exports/deletion."""
        self._require_scope(scope)
        return await self._call(
            lambda c: int(
                c.execute(
                    "SELECT COALESCE(MAX(sequence),0) FROM events WHERE user_id=? AND workspace_id=?",
                    (scope.user_id, scope.workspace_id),
                ).fetchone()[0]
            )
        )

    async def query(
        self,
        scope: AccessScope,
        *,
        start: str | None = None,
        end: str | None = None,
        filters: Mapping[str, str] | None = None,
        limit: int = 100,
        after: int = 0,
        highwater: int | None = None,
    ) -> TelemetryPage:
        """Read [start,end) by occurrence time, ordered by stable insertion cursor."""
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValidationError("invalid_telemetry_limit", "Telemetry page limit must be 1..1000")
        if (
            type(after) is not int
            or not 0 <= after <= _MAX_CURSOR
            or (highwater is not None and (type(highwater) is not int or not 0 <= highwater <= _MAX_CURSOR))
        ):
            raise ValidationError(
                "invalid_telemetry_cursor", "Telemetry cursors must be nonnegative integers"
            )
        clauses, values = self._where(scope, start, end, filters)

        def read(c: sqlite3.Connection) -> TelemetryPage:
            upper = highwater
            if upper is None:
                upper = int(
                    c.execute(
                        "SELECT COALESCE(MAX(sequence),0) FROM events WHERE user_id=? AND workspace_id=?",
                        (scope.user_id, scope.workspace_id),
                    ).fetchone()[0]
                )
            rows = c.execute(
                "SELECT sequence,recorded_at,payload FROM events WHERE "
                + " AND ".join(clauses)
                + " AND sequence>? AND sequence<=? ORDER BY sequence LIMIT ?",
                (*values, after, upper, limit + 1),
            ).fetchall()
            page = tuple(
                TelemetryRecord(
                    sequence=row[0], recorded_at=row[1], event=TelemetryEvent.from_dict(json.loads(row[2]))
                )
                for row in rows[:limit]
            )
            return TelemetryPage(
                records=page, highwater=upper, next_cursor=page[-1].sequence if len(rows) > limit else None
            )

        return await self._call(read)

    async def delete(
        self,
        scope: AccessScope,
        *,
        highwater: int,
        start: str | None = None,
        end: str | None = None,
        filters: Mapping[str, str] | None = None,
    ) -> int:
        """Explicitly delete matching diagnostics only, bounded to a reviewed snapshot.

        Minimal scoped identity tombstones prevent an unacknowledged worker replay
        from resurrecting deleted content. No event payload is retained there.
        """
        if type(highwater) is not int or not 0 <= highwater <= _MAX_CURSOR:
            raise ValidationError(
                "invalid_telemetry_cursor", "Deletion requires a nonnegative snapshot cursor"
            )
        clauses, values = self._where(scope, start, end, filters)
        predicate = " AND ".join(clauses) + " AND sequence<=?"
        arguments = (*values, highwater)

        def remove(c: sqlite3.Connection) -> int:
            with c:
                c.execute(
                    "INSERT OR IGNORE INTO deleted_events(user_id,workspace_id,source_id,event_id) "
                    "SELECT user_id,workspace_id,source_id,event_id FROM events WHERE " + predicate,
                    arguments,
                )
                count = c.execute("DELETE FROM events WHERE " + predicate, arguments).rowcount
            return count

        return await self._call(remove)

    async def status(self, scope: AccessScope) -> dict[str, Any]:
        """Return scoped counts/time range plus content-free collector health."""
        self._require_scope(scope)

        def read(c: sqlite3.Connection) -> dict[str, Any]:
            row = c.execute(
                "SELECT COUNT(*),MIN(occurred_at),MAX(occurred_at),COALESCE(MAX(sequence),0) "
                "FROM events WHERE user_id=? AND workspace_id=?",
                (scope.user_id, scope.workspace_id),
            ).fetchone()
            categories = dict(
                c.execute(
                    "SELECT category,COUNT(*) FROM events WHERE user_id=? "
                    "AND workspace_id=? GROUP BY category",
                    (scope.user_id, scope.workspace_id),
                ).fetchall()
            )
            return {
                "event_count": row[0],
                "first_occurred_at": row[1],
                "last_occurred_at": row[2],
                "highwater": row[3],
                "categories": categories,
                "retention": "until_explicit_deletion",
                "database_bytes": self.path.stat().st_size,
                "wal_bytes": Path(str(self.path) + "-wal").stat().st_size
                if Path(str(self.path) + "-wal").exists()
                else 0,
                "health": self.health(),
            }

        return await self._call(read)

    async def get_cursor(self, consumer: str, scope: AccessScope) -> int:
        """Read a durable delivery cursor without removing acknowledged events."""
        self._require_scope(scope)
        if not consumer or len(consumer) > 256:
            raise ValueError("Invalid telemetry consumer")

        def read(c: sqlite3.Connection) -> int:
            row = c.execute(
                "SELECT sequence FROM delivery_cursors WHERE user_id=? AND workspace_id=? AND consumer=?",
                (scope.user_id, scope.workspace_id, consumer),
            ).fetchone()
            return 0 if row is None else int(row[0])

        return await self._call(read)

    async def set_cursor(self, consumer: str, scope: AccessScope, sequence: int) -> None:
        """Advance an acknowledged delivery cursor monotonically and durably."""
        self._require_scope(scope)
        if (
            not consumer
            or len(consumer) > 256
            or type(sequence) is not int
            or not 0 <= sequence <= _MAX_CURSOR
        ):
            raise ValueError("Invalid telemetry delivery cursor")

        def write(c: sqlite3.Connection) -> None:
            with c:
                c.execute(
                    "INSERT INTO delivery_cursors(user_id,workspace_id,consumer,sequence) VALUES(?,?,?,?) "
                    "ON CONFLICT(user_id,workspace_id,consumer) DO UPDATE "
                    "SET sequence=MAX(sequence,excluded.sequence)",
                    (scope.user_id, scope.workspace_id, consumer, sequence),
                )

        await self._call(write)

    async def close(self) -> None:
        """Flush and release the collector; surface any uncommitted diagnostics."""
        with self._lock:
            if self._closed or self._closing:
                return
            # Fence admission before the barrier; every accepted event precedes it.
            self._closing = True
        try:
            await self.flush()
        finally:
            with self._lock:
                self._closed = True
            self._stop.set()
            await asyncio.to_thread(self._thread.join, 5)
            if self._thread.is_alive():
                _LOG.error("Telemetry collector did not stop within deadline")

    @staticmethod
    def _require_scope(scope: AccessScope) -> None:
        if not isinstance(scope, AccessScope):
            raise ValidationError("invalid_telemetry_scope", "Explicit access scope is required")

    @classmethod
    def _where(
        cls, scope: AccessScope, start: str | None, end: str | None, filters: Mapping[str, str] | None
    ) -> tuple[list[str], list[Any]]:
        cls._require_scope(scope)
        clauses = ["user_id=?", "workspace_id=?"]
        values: list[Any] = [scope.user_id, scope.workspace_id]
        lower = normalize_timestamp(start) if start is not None else None
        upper = normalize_timestamp(end) if end is not None else None
        if lower is not None and upper is not None and lower >= upper:
            raise ValidationError("invalid_telemetry_range", "Start must precede end")
        for value, operator in ((lower, ">="), (upper, "<")):
            if value is not None:
                clauses.append("occurred_at" + operator + "?")
                values.append(value)
        for key, value in (filters or {}).items():
            if key not in _FILTERS or type(value) is not str or not value or len(value) > 512:
                raise ValidationError("invalid_telemetry_filter", "Unsupported diagnostic filter")
            clauses.append(key + "=?")
            values.append(value)
        return clauses, values

    def _open_connection(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(self.path, timeout=5)
        try:
            return self._configure_connection(c)
        except BaseException:
            c.close()
            raise

    def _configure_connection(self, c: sqlite3.Connection) -> sqlite3.Connection:
        c.execute("PRAGMA busy_timeout=5000")
        app_id = c.execute("PRAGMA application_id").fetchone()[0]
        tables = {row[0] for row in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if app_id not in (0, _APPLICATION_ID) or (app_id == 0 and tables):
            c.close()
            raise ProviderError("wrong_telemetry_database", "Path is not an empty or KHAI telemetry database")
        version = c.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, _SCHEMA_VERSION):
            c.close()
            raise ProviderError("unsupported_telemetry_schema", "Unsupported telemetry database schema")
        # Set owner-only permissions before SQLite creates WAL/shared-memory files.
        self.path.chmod(0o600)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=FULL")
        c.execute("PRAGMA secure_delete=ON")
        correlation_sql = ",".join(name + " TEXT" for name in _COLUMNS)
        c.execute(
            "CREATE TABLE IF NOT EXISTS events("
            "sequence INTEGER PRIMARY KEY AUTOINCREMENT,event_id TEXT NOT NULL,"
            "user_id TEXT NOT NULL,workspace_id TEXT NOT NULL,source_id TEXT NOT NULL,"
            "occurred_at TEXT NOT NULL,recorded_at TEXT NOT NULL,component TEXT NOT NULL,"
            "category TEXT NOT NULL,event_name TEXT NOT NULL,outcome TEXT," + correlation_sql + ","
            "payload TEXT NOT NULL,UNIQUE(user_id,workspace_id,source_id,event_id))"
        )
        c.execute(
            "CREATE INDEX IF NOT EXISTS events_scope_time ON "
            "events(user_id,workspace_id,occurred_at,sequence)"
        )
        c.execute(
            "CREATE INDEX IF NOT EXISTS events_scope_category ON "
            "events(user_id,workspace_id,category,sequence)"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS deleted_events(user_id TEXT NOT NULL,workspace_id TEXT NOT NULL,"
            "source_id TEXT NOT NULL,event_id TEXT NOT NULL,PRIMARY "
            "KEY(user_id,workspace_id,source_id,event_id))"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS delivery_cursors(user_id TEXT NOT NULL,workspace_id TEXT NOT NULL,"
            "consumer TEXT NOT NULL,sequence INTEGER NOT NULL,PRIMARY KEY(user_id,workspace_id,consumer))"
        )
        c.execute(
            "CREATE TABLE IF NOT EXISTS collector_health(id INTEGER PRIMARY KEY CHECK(id=1),"
            "rejected_events INTEGER NOT NULL,write_failures INTEGER NOT "
            "NULL,committed_events INTEGER NOT NULL,last_error TEXT)"
        )
        previous = c.execute(
            "SELECT rejected_events,write_failures,committed_events,"
            "last_error FROM collector_health WHERE id=1"
        ).fetchone()
        if previous is not None:
            self._rejected, self._write_failures, self._committed, self._last_error = previous
        c.execute(
            "CREATE TABLE IF NOT EXISTS collector_identity("
            "id INTEGER PRIMARY KEY CHECK(id=1),source_id TEXT NOT NULL)"
        )
        c.execute("INSERT OR IGNORE INTO collector_identity(id,source_id) VALUES(1,?)", (str(uuid4()),))
        self.source_id = c.execute("SELECT source_id FROM collector_identity WHERE id=1").fetchone()[0]
        c.execute(f"PRAGMA application_id={_APPLICATION_ID}")
        c.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
        c.commit()
        self.path.chmod(0o600)
        return c

    def _insert(self, c: sqlite3.Connection, events: Sequence[TelemetryEvent], *, strict: bool) -> None:
        added = 0
        rejected = 0
        with c:
            for event in events:
                identity = (event.scope.user_id, event.scope.workspace_id, event.source_id, event.event_id)
                if c.execute(
                    "SELECT 1 FROM deleted_events WHERE user_id=? AND "
                    "workspace_id=? AND source_id=? AND event_id=?",
                    identity,
                ).fetchone():
                    continue
                payload = json.dumps(event.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
                existing = c.execute(
                    "SELECT payload FROM events WHERE user_id=? AND "
                    "workspace_id=? AND source_id=? AND event_id=?",
                    identity,
                ).fetchone()
                if existing is not None:
                    if existing[0] != payload:
                        if strict:
                            raise ValidationError(
                                "telemetry_event_conflict", "Event identity already has different content"
                            )
                        rejected += 1
                    continue
                names = (
                    "event_id",
                    "user_id",
                    "workspace_id",
                    "source_id",
                    "occurred_at",
                    "recorded_at",
                    "component",
                    "category",
                    "event_name",
                    "outcome",
                    *_COLUMNS,
                    "payload",
                )
                values = (
                    event.event_id,
                    event.scope.user_id,
                    event.scope.workspace_id,
                    event.source_id,
                    event.occurred_at,
                    utc_now(),
                    event.component,
                    event.category,
                    event.event_name,
                    event.outcome,
                    *(getattr(event, name) for name in _COLUMNS),
                    payload,
                )
                c.execute(
                    "INSERT INTO events("
                    + ",".join(names)
                    + ") VALUES("
                    + ",".join("?" for _ in names)
                    + ")",
                    values,
                )
                added += 1
        with self._lock:
            self._committed += added
            self._rejected += rejected
            self._last_error = "event_conflict" if rejected else None
            self._health_dirty.set()
        if rejected:
            _LOG.error("Telemetry rejected conflicting event identities; count=%d", rejected)

    def _persist_health(self, connection: sqlite3.Connection) -> None:
        if not self._health_dirty.is_set():
            return
        # Snapshot and clear under one lock so concurrent rejections set it again.
        with self._lock:
            values = (self._rejected, self._write_failures, self._committed, self._last_error)
            self._health_dirty.clear()
        try:
            with connection:
                connection.execute(
                    "INSERT INTO "
                    "collector_health(id,rejected_events,write_failures,"
                    "committed_events,last_error) VALUES(1,?,?,?,?) "
                    "ON CONFLICT(id) DO UPDATE SET "
                    "rejected_events=excluded.rejected_events,write_failures=excluded.write_failures,"
                    "committed_events=excluded.committed_events,last_error=excluded.last_error",
                    values,
                )
        except sqlite3.Error:
            self._health_dirty.set()
            raise

    def _writer(self) -> None:
        connection: sqlite3.Connection | None = None
        try:
            connection = self._open_connection()
            self._ready.set_result(None)
            pending: TelemetryEvent | _Command | None = None
            while not self._stop.is_set():
                if pending is None:
                    try:
                        pending = self._queue.get(timeout=0.1)
                    except Empty:
                        try:
                            self._persist_health(connection)
                        except sqlite3.Error:
                            pass  # Retained health is retried with the next event/tick.
                        continue
                if isinstance(pending, _Command):
                    if not pending.future.set_running_or_notify_cancel():
                        pending = None
                        continue
                    try:
                        self._persist_health(connection)
                        result = pending.function(connection)
                        self._persist_health(connection)
                    except sqlite3.Error:
                        with self._lock:
                            self._write_failures += 1
                            self._last_error = "storage_unavailable"
                            self._health_dirty.set()
                        if not pending.future.done():
                            pending.future.set_exception(
                                ProviderError("telemetry_unavailable", "Telemetry persistence is unavailable")
                            )
                    except Exception as error:
                        if not pending.future.done():
                            pending.future.set_exception(error)
                    else:
                        if not pending.future.done():
                            pending.future.set_result(result)
                    pending = None
                    continue
                try:
                    self._insert(connection, (pending,), strict=False)
                    self._persist_health(connection)
                except sqlite3.Error:
                    with self._lock:
                        self._write_failures += 1
                        self._last_error = "storage_unavailable"
                        self._health_dirty.set()
                        failures = self._write_failures
                    if failures == 1 or failures % 100 == 0:
                        _LOG.error("Telemetry persistence unavailable; accepted events remain queued")
                    # Keep this event and the bounded queue intact. Flush reports
                    # failure on its deadline; recovering storage resumes commit.
                    self._stop.wait(min(2.0, 0.1 * failures))
                    continue
                with self._lock:
                    self._pending -= 1
                pending = None
        except BaseException as error:
            if not self._ready.done():
                safe_error = (
                    ProviderError("telemetry_unavailable", "Telemetry persistence could not be opened")
                    if isinstance(error, (sqlite3.Error, OSError))
                    else error
                )
                self._ready.set_exception(safe_error)
            else:
                with self._lock:
                    self._last_error = "collector_failed"
                    self._closed = True
                _LOG.error("Telemetry writer stopped unexpectedly; error_type=%s", type(error).__name__)
        finally:
            if connection is not None:
                connection.close()
            while True:
                try:
                    item = self._queue.get_nowait()
                except Empty:
                    break
                if isinstance(item, _Command) and not item.future.done():
                    item.future.set_exception(
                        ProviderError("telemetry_closed", "Telemetry collector stopped")
                    )
