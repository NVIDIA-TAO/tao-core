# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQLite collector boundaries: durability, isolation, replay and explicit deletion."""

import asyncio
import sqlite3
from functools import wraps

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import TelemetryEvent
from khai.core.errors import ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.telemetry.store import SQLiteTelemetryStore


def run_async(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))

    return wrapped


SCOPE = AccessScope(user_id="alice", workspace_id="work")


def event(identity="one", **changes):
    values = dict(
        event_id=identity,
        occurred_at="2020-01-01T00:00:00Z",
        scope=SCOPE,
        source_id="worker",
        component="worker_service",
        category="compute",
        event_name="job.finished",
        outcome="succeeded",
        job_id=identity,
        measurements={"duration_ms": 500},
    )
    return TelemetryEvent(**(values | changes))


@run_async
async def test_continuous_commit_retains_old_events_and_survives_reopen(tmp_path):
    path = tmp_path / "telemetry.sqlite"
    store = await SQLiteTelemetryStore.open(path)
    store.emit(event())
    await store.flush()
    # Visible to another connection while the collector is still running.
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
    await store.close()
    reopened = await SQLiteTelemetryStore.open(path)
    try:
        page = await reopened.query(SCOPE)
        assert page.records[0].event.event_id == "one"
        assert page.records[0].recorded_at.endswith("Z")
        assert (await reopened.status(SCOPE))["retention"] == "until_explicit_deletion"
    finally:
        await reopened.close()


@run_async
async def test_scope_half_open_date_ranges_and_snapshot_pagination(tmp_path):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    other = AccessScope(user_id="bob", workspace_id="work")
    try:
        await store.append(
            [
                event("a"),
                event("b", occurred_at="2020-01-01T12:00:00Z"),
                event("end", occurred_at="2020-01-02T00:00:00Z"),
                event("other", scope=other),
            ]
        )
        page = await store.query(SCOPE, start="2020-01-01T00:00:00Z", end="2020-01-02T00:00:00Z", limit=1)
        assert [r.event.event_id for r in page.records] == ["a"]
        await store.append([event("late", occurred_at="2020-01-01T01:00:00Z")])
        next_page = await store.query(
            SCOPE,
            start="2020-01-01T00:00:00Z",
            end="2020-01-02T00:00:00Z",
            after=page.next_cursor,
            highwater=page.highwater,
            limit=1,
        )
        assert [r.event.event_id for r in next_page.records] == ["b"]
        assert next_page.next_cursor is None
        assert len((await store.query(other)).records) == 1
    finally:
        await store.close()


@run_async
async def test_replay_is_idempotent_conflicts_atomic_and_delete_cannot_resurrect(tmp_path):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    try:
        await store.append([event()])
        await store.append([event()])
        with pytest.raises(ValidationError):
            await store.append([event("two"), event(measurements={"duration_ms": 999})])
        assert len((await store.query(SCOPE)).records) == 1
        upper = await store.snapshot(SCOPE)
        await store.append([event("new")])
        assert await store.delete(SCOPE, highwater=upper) == 1
        await store.append([event()])  # Lost ACK followed by a worker reconnect.
        assert [r.event.event_id for r in (await store.query(SCOPE)).records] == ["new"]
    finally:
        await store.close()


@run_async
async def test_delivery_cursors_are_scoped_monotonic_and_do_not_prune(tmp_path):
    path = tmp_path / "telemetry.sqlite"
    store = await SQLiteTelemetryStore.open(path)
    await store.append([event()])
    await store.set_cursor("host", SCOPE, 10)
    await store.set_cursor("host", SCOPE, 3)
    await store.close()
    store = await SQLiteTelemetryStore.open(path)
    try:
        assert await store.get_cursor("host", SCOPE) == 10
        assert await store.get_cursor("host", AccessScope(user_id="bob", workspace_id="work")) == 0
        assert len((await store.query(SCOPE)).records) == 1
    finally:
        await store.close()


@run_async
async def test_diagnostic_path_rejects_a_control_database(tmp_path):
    path = tmp_path / "state.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sessions(id TEXT)")
    with pytest.raises(ProviderError):
        await SQLiteTelemetryStore.open(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("sessions",)
        ]


@run_async
async def test_queue_pressure_is_visible_retained_and_recoverable(tmp_path, monkeypatch):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite", queue_capacity=1)
    original = store._insert

    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("disk unavailable")

    monkeypatch.setattr(store, "_insert", unavailable)
    recorder = TelemetryRecorder(store, SCOPE)
    try:
        store.emit(event())
        recorder.record("rejected", component="test", category="test")
        with pytest.raises(ProviderError):
            await store.flush(timeout_seconds=0.05)
        assert store.health()["pending_events"] == 1
        assert store.health()["rejected_events"] == 1
        monkeypatch.setattr(store, "_insert", original)
        await store.flush()
        assert len((await store.query(SCOPE)).records) == 1
        assert not store.health()["complete"]
    finally:
        await store.close()
    reopened = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    try:
        assert reopened.health()["rejected_events"] == 1
        assert reopened.health()["write_failures"] >= 1
    finally:
        await reopened.close()


@run_async
async def test_close_drains_accepted_events_then_rejects_new_events(tmp_path):
    path = tmp_path / "telemetry.sqlite"
    store = await SQLiteTelemetryStore.open(path)
    for index in range(100):
        store.emit(event(str(index)))
    await store.close()
    with pytest.raises(ProviderError):
        store.emit(event("after-close"))
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 100


@run_async
async def test_invalid_filter_and_naive_dates_are_rejected(tmp_path):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    try:
        with pytest.raises(ValidationError):
            await store.query(SCOPE, filters={"payload": "secret"})
        with pytest.raises(ValidationError):
            await store.query(SCOPE, start="2020-01-01")
    finally:
        await store.close()


@run_async
async def test_cursors_cannot_overflow_sqlite_integer(tmp_path):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    try:
        with pytest.raises(ValidationError):
            await store.query(SCOPE, after=1 << 64)
        with pytest.raises(ValidationError):
            await store.query(SCOPE, highwater=1 << 64)
        with pytest.raises(ValidationError):
            await store.delete(SCOPE, highwater=1 << 64)
        with pytest.raises(ValueError):
            await store.set_cursor("host", SCOPE, 1 << 64)
    finally:
        await store.close()


@run_async
async def test_failed_queries_do_not_expose_sqlite_messages(tmp_path, monkeypatch):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    try:

        def broken(connection):
            raise sqlite3.OperationalError("private-path-and-credentials")

        with pytest.raises(ProviderError) as raised:
            await store._call(broken)
        assert "private-path" not in str(raised.value)
        assert store.health()["write_failures"] == 1
    finally:
        await store.close()


@run_async
async def test_collector_source_identity_persists_and_event_replay_deduplicates(tmp_path):
    path = tmp_path / "telemetry.sqlite"
    store = await SQLiteTelemetryStore.open(path)
    identity = store.source_id
    assert identity
    await store.append([event(source_id="gateway:" + identity)])
    await store.close()
    reopened = await SQLiteTelemetryStore.open(path)
    try:
        assert reopened.source_id == identity
        await reopened.append([event(source_id="gateway:" + reopened.source_id)])
        assert len((await reopened.query(SCOPE)).records) == 1
        assert path.stat().st_mode & 0o077 == 0
        for suffix in ("-wal", "-shm"):
            auxiliary = path.with_name(path.name + suffix)
            if auxiliary.exists():
                assert auxiliary.stat().st_mode & 0o077 == 0
    finally:
        await reopened.close()


@run_async
async def test_corrupt_database_open_is_typed_and_closes_partial_connection(tmp_path, monkeypatch):
    path = tmp_path / "telemetry.sqlite"
    path.write_bytes(b"not a SQLite database")
    original = sqlite3.connect
    opened = []

    class TrackedConnection(sqlite3.Connection):
        was_closed = False

        def close(self):
            self.was_closed = True
            return super().close()

    def connect(*args, **kwargs):
        connection = original(*args, **kwargs, factory=TrackedConnection)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", connect)
    with pytest.raises(ProviderError) as failure:
        await SQLiteTelemetryStore.open(path)
    assert failure.value.code == "telemetry_unavailable"
    assert opened and all(connection.was_closed for connection in opened)
    assert path.read_bytes() == b"not a SQLite database"


@run_async
async def test_model_usage_totals_the_llm_calls_tagged_with_one_plan(tmp_path):
    store = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
    try:
        call = dict(event_name="llm.call", category="llm", component="model_provider", job_id=None)
        store.emit(
            event(
                "a",
                plan_id="plan-1",
                measurements={
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "cached_input_tokens": 80,
                    "reasoning_output_tokens": 4,
                },
                attributes={"agent_name": "intake"},
                **call,
            )
        )
        store.emit(
            event(
                "b",
                plan_id="plan-1",
                measurements={"input_tokens": 50, "output_tokens": 5, "cached_input_tokens": 20},
                attributes={"agent_name": "cv_agent"},
                **call,
            )
        )
        store.emit(
            event(
                "c",
                plan_id="plan-2",
                measurements={"input_tokens": 999, "output_tokens": 9},
                attributes={"agent_name": "cv_agent"},
                **call,
            )
        )
        store.emit(event("d", plan_id="plan-1"))  # not a model call
        store.emit(
            event(
                "e",
                plan_id="plan-1",
                measurements={"input_tokens": 10, "output_tokens": 1},
                **call,
            )
        )  # a model call outside an agent run: no agent_name
        await store.flush()

        totals = await asyncio.to_thread(store.model_usage, SCOPE, "plan-1")
        other = await asyncio.to_thread(
            store.model_usage, AccessScope(user_id="bob", workspace_id="work"), "plan-1"
        )
    finally:
        await store.close()

    assert totals == {
        "calls": 3,
        "input_tokens": 160,
        "output_tokens": 16,
        "cached_tokens": 100,
        "reasoning_tokens": 4,
        "by_agent": {
            "intake": {
                "calls": 1,
                "input_tokens": 100,
                "output_tokens": 10,
                "cached_tokens": 80,
                "reasoning_tokens": 4,
            },
            "cv_agent": {
                "calls": 1,
                "input_tokens": 50,
                "output_tokens": 5,
                "cached_tokens": 20,
                "reasoning_tokens": 0,
            },
            "unknown": {
                "calls": 1,
                "input_tokens": 10,
                "output_tokens": 1,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
            },
        },
    }
    assert other == {
        "calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "by_agent": {},
    }  # another user's partition
