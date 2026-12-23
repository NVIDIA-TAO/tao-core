# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SQLite agent store's port views: sessions, requests, invocations, exchanges and the
runtime coordinator, each a thin object over its ``SQLiteAgentStore``'s locked calls."""

import base64
import binascii
import hashlib
import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from khai.core.contracts.events import EventAudience, HarnessEvent
from khai.core.contracts.exchanges import AgentExchange
from khai.core.contracts.invocations import InvocationState, UserTurnContext
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import (
    Publication,
    PublicationQuery,
    RuntimeCommit,
    RuntimeReceipt,
)
from khai.core.contracts.scope import ExchangeKey, InvocationKey, SessionKey
from khai.core.contracts.sessions import (
    SessionPage,
    SessionQuery,
    SessionState,
    SessionSummary,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    ValidationError,
)
from khai.core.validation import require_non_empty, require_utc
from khai.integrations.storage.sqlite_records import (
    _immutable,
    _json,
    _read,
    _RecordKey,
    _stamp,
    _TranscriptCheck,
    _version,
    _write,
)

if TYPE_CHECKING:
    from khai.integrations.storage.sqlite import SQLiteAgentStore

class _Sessions:
    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def load(self, key: SessionKey) -> SessionState | None:
        self._store._scope(key)

        def load(connection: sqlite3.Connection) -> SessionState | None:
            if _read(connection, _RecordKey(kind="session", session=key)) is None:
                return None
            return self._store._stored_session(connection, key)

        return await self._store._read_call(load)

    async def save(self, state: SessionState, expected_version: int) -> SessionState:
        self._store._scope(state.key)
        if type(expected_version) is not int or state.version != expected_version:
            raise ConflictError("snapshot_version_conflict", "Snapshot must carry its expected version")

        def save(connection: sqlite3.Connection) -> SessionState:
            payload = _read(connection, _RecordKey(kind="session", session=state.key))
            stored = SessionState.from_dict(payload) if payload else None
            self._store._require_session(state, stored)
            expected_sequence = stored.next_event_sequence if stored else 1
            if state.next_event_sequence != expected_sequence:
                raise ConflictError(
                    "uncoordinated_sequence",
                    "Delivery counters change only in a runtime commit",
                )
            committed = _stamp(state, stored)
            _write(connection, _RecordKey(kind="session", session=state.key), committed)
            self._store._require_transcript(
                connection, _TranscriptCheck(state=committed, previous=stored)
            )
            return committed

        return await self._store._call(save)

    async def list(self, query: SessionQuery) -> SessionPage:
        if query.scope != self._store._config.scope:
            raise CapabilityError("storage_scope_mismatch", "Session list is outside configured scope")
        cursor = None
        if query.cursor is not None:
            try:
                cursor = json.loads(
                    base64.b64decode(query.cursor.encode("ascii"), altchars=b"-_", validate=True)
                )
                if (
                    type(cursor) is not dict
                    or set(cursor) != {"scope", "updated_at", "after"}
                    or cursor["scope"] != query.scope.to_dict()
                    or type(cursor["after"]) is not str
                    or not cursor["after"]
                ):
                    raise ValueError
                require_utc("cursor.updated_at", cursor["updated_at"])
            except (ValueError, KeyError, TypeError, UnicodeError, binascii.Error, ValidationError):
                raise ValidationError(
                    "invalid_session_cursor", "Session cursor does not match this scope"
                ) from None

        def time_key(value: str | None) -> datetime:
            return (
                datetime.fromisoformat(value.replace("Z", "+00:00"))
                if value is not None
                else datetime.min.replace(tzinfo=timezone.utc)
            )

        def load(connection: sqlite3.Connection) -> SessionPage:
            rows = connection.execute(
                "SELECT payload FROM records WHERE kind='session' AND scope_key=?",
                (_json(query.scope),),
            ).fetchall()
            states = [SessionState.from_dict(json.loads(row[0])) for row in rows]
            states.sort(key=lambda state: state.key.session_id)
            states.sort(key=lambda state: time_key(state.updated_at), reverse=True)
            # Live keyset traversal: writes do not invalidate unrelated pages.
            # Updated records may move before the cursor and appear on refresh.
            if cursor is not None:
                anchor_time = time_key(cursor["updated_at"])
                states = [
                    state
                    for state in states
                    if (
                        time_key(state.updated_at) < anchor_time
                        or (
                            time_key(state.updated_at) == anchor_time
                            and state.key.session_id > cursor["after"]
                        )
                    )
                ]
            selected = states[: query.limit]
            next_cursor = None
            if selected and len(selected) < len(states):
                next_cursor = base64.urlsafe_b64encode(
                    _json(
                        {
                            "scope": query.scope.to_dict(),
                            "updated_at": selected[-1].updated_at,
                            "after": selected[-1].key.session_id,
                        }
                    ).encode()
                ).decode()
            return SessionPage(
                items=tuple(
                    SessionSummary(
                        key=state.key,
                        version=state.version,
                        created_at=state.created_at,
                        updated_at=state.updated_at,
                    )
                    for state in selected
                ),
                next_cursor=next_cursor,
            )

        return await self._store._read_call(load)

    async def rebind_gateway(self, key: SessionKey, expected_version: int) -> SessionState:
        self._store._scope(key)
        if type(expected_version) is not int or expected_version <= 0:
            raise ValidationError("invalid_session_version", "Rebinding requires a persisted version")

        def rebind(connection: sqlite3.Connection) -> SessionState:
            stored = self._store._stored_session(connection, key)
            if stored.version != expected_version:
                raise ConflictError("snapshot_version_conflict", "Conversation version changed")
            if stored.gateway_agent == self._store._config.gateway:
                return stored
            for invocation_key in stored.invocations:
                invocation = self._store._invocation(connection, invocation_key)
                if not invocation.is_terminal:
                    raise ConflictError(
                        "session_has_active_invocations",
                        "Finish or reconcile active invocations before rebinding",
                    )
                self._store._require_invocation(connection, invocation)
            history = tuple(
                dict.fromkeys(
                    (
                        *(
                            agent
                            for agent in stored.historical_gateway_agents
                            if agent != self._store._config.gateway
                        ),
                        stored.gateway_agent,
                    )
                )
            )
            candidate = replace(
                stored, gateway_agent=self._store._config.gateway, historical_gateway_agents=history
            )
            committed = _stamp(candidate, stored)
            _write(connection, _RecordKey(kind="session", session=key), committed)
            return committed

        return await self._store._call(rebind)

    async def delete(self, key: SessionKey, expected_version: int) -> None:
        self._store._scope(key)

        def delete(connection: sqlite3.Connection) -> None:
            stored = self._store._session(connection, key)
            if stored.version != expected_version:
                raise ConflictError("snapshot_version_conflict", "Stored snapshot version changed")
            if stored.invocations or stored.plan_ids or stored.project_ids:
                raise CapabilityError(
                    "retained_session_references",
                    "Deletion of referenced work requires a retention policy",
                )
            if connection.execute(
                "SELECT 1 FROM publications WHERE session_key=?", (_json(key),)
            ).fetchone():
                raise CapabilityError(
                    "retained_publications",
                    "Durable publications require a retention policy",
                )
            if connection.execute(
                "SELECT 1 FROM memory_records WHERE session_key=? LIMIT 1", (_json(key),)
            ).fetchone():
                raise CapabilityError(
                    "retained_session_memory",
                    "Deleting a memory source session requires an explicit retention policy",
                )
            connection.execute("DELETE FROM records WHERE session_key=?", (_json(key),))
            connection.execute("DELETE FROM commits WHERE session_key=?", (_json(key),))

        await self._store._call(delete)


class _Requests:
    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def get(self, session: SessionKey, request_id: str) -> UserRequest | None:
        self._store._scope(session)
        require_non_empty("request_id", request_id)

        def get(connection: sqlite3.Connection) -> UserRequest | None:
            value = _read(
                connection,
                _RecordKey(kind="request", session=session, identifier=request_id),
            )
            return UserRequest.from_dict(value) if value else None

        return await self._store._read_call(get)

    async def put(self, request: UserRequest) -> str:
        self._store._scope(request.session)

        def put(connection: sqlite3.Connection) -> str:
            key = _RecordKey(kind="request", session=request.session, identifier=request.request_id)
            stored = _read(connection, key)
            if stored is not None:
                if stored != request.to_dict():
                    raise ConflictError(
                        "immutable_record_changed",
                        "User submission retry changed its payload",
                    )
                return request.request_id
            self._store._require_request(connection, request)
            _immutable(
                connection,
                _RecordKey(
                    kind="request",
                    session=request.session,
                    identifier=request.request_id,
                ),
                request,
            )
            return request.request_id

        return await self._store._call(put)


class _Invocations:
    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def load(self, key: InvocationKey) -> InvocationState | None:
        self._store._scope(key.session)

        def load(connection: sqlite3.Connection) -> InvocationState | None:
            value = _read(
                connection,
                _RecordKey(kind="invocation", session=key.session, identifier=key.invocation_id),
            )
            if value is None:
                return None
            state = InvocationState.from_dict(value)
            self._store._require_invocation(connection, state)
            return state

        return await self._store._read_call(load)

    async def save(self, state: InvocationState, expected_version: int) -> InvocationState:
        self._store._scope(state.key.session)
        if type(expected_version) is not int or state.version != expected_version:
            raise ConflictError("snapshot_version_conflict", "Snapshot must carry its expected version")

        def save(connection: sqlite3.Connection) -> InvocationState:
            self._store._session(connection, state.key.session)
            key = _RecordKey(
                kind="invocation",
                session=state.key.session,
                identifier=state.key.invocation_id,
            )
            value = _read(connection, key)
            stored = InvocationState.from_dict(value) if value else None
            _version(state, stored)
            if stored is not None:
                state.require_transition_from(stored)
            if state.is_terminal or state.previous is not None:
                raise CapabilityError(
                    "atomic_commit_required",
                    "Terminal and linked invocations need the runtime coordinator",
                )
            committed = _stamp(state, stored)
            _write(connection, key, committed)
            self._store._require_invocation(connection, committed)
            return committed

        return await self._store._call(save)


class _Exchanges:
    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def get(self, key: ExchangeKey) -> AgentExchange | None:
        self._store._scope(key.session)

        def get(connection: sqlite3.Connection) -> AgentExchange | None:
            value = _read(
                connection,
                _RecordKey(kind="exchange", session=key.session, identifier=key.exchange_id),
            )
            return AgentExchange.from_dict(value) if value else None

        return await self._store._read_call(get)

    async def put(self, exchange: AgentExchange) -> ExchangeKey:
        self._store._scope(exchange.key.session)

        def put(connection: sqlite3.Connection) -> ExchangeKey:
            key = _RecordKey(
                kind="exchange",
                session=exchange.key.session,
                identifier=exchange.key.exchange_id,
            )
            stored = _read(connection, key)
            if stored is not None:
                if stored != exchange.to_dict():
                    raise ConflictError("immutable_record_changed", "Exchange retry changed its payload")
                return exchange.key
            _immutable(
                connection,
                _RecordKey(
                    kind="exchange",
                    session=exchange.key.session,
                    identifier=exchange.key.exchange_id,
                ),
                exchange,
            )
            self._store._require_exchange(connection, exchange)
            return exchange.key

        return await self._store._call(put)


class _Coordinator:
    def __init__(self, store: "SQLiteAgentStore") -> None:
        self._store = store

    async def commit(self, batch: RuntimeCommit) -> RuntimeReceipt:
        self._store._scope(batch.session.key)
        return await self._store._call(lambda connection: self._commit(connection, batch))

    def _commit(self, connection: sqlite3.Connection, batch: RuntimeCommit) -> RuntimeReceipt:
        session_key = batch.session.key
        digest = hashlib.sha256(_json(batch).encode()).hexdigest()
        row = connection.execute(
            "SELECT digest,receipt FROM commits WHERE session_key=? AND commit_id=?",
            (_json(session_key), batch.commit_id),
        ).fetchone()
        if row is not None:
            if row[0] != digest:
                raise ConflictError("commit_changed", "Commit retry changed its payload")
            return RuntimeReceipt.from_dict(json.loads(row[1]))
        value = _read(connection, _RecordKey(kind="session", session=session_key))
        stored_session = SessionState.from_dict(value) if value else None
        self._store._require_session(batch.session, stored_session)
        first_sequence = stored_session.next_event_sequence if stored_session else 1
        expected = tuple(range(first_sequence, first_sequence + len(batch.publications)))
        if tuple(
            item.record.sequence for item in batch.publications
        ) != expected or batch.session.next_event_sequence != first_sequence + len(batch.publications):
            raise ConflictError(
                "publication_sequence_conflict",
                "Publication counter changed or has a gap",
            )
        session = _stamp(batch.session, stored_session)
        _write(connection, _RecordKey(kind="session", session=session_key), session)
        new_requests: set[str] = set()
        for request in batch.requests:
            request_key = _RecordKey(kind="request", session=session_key, identifier=request.request_id)
            if _read(connection, request_key) is None:
                new_requests.add(request.request_id)
            _immutable(
                connection,
                _RecordKey(kind="request", session=session_key, identifier=request.request_id),
                request,
            )
        invocations = []
        for state in batch.invocations:
            key = _RecordKey(
                kind="invocation",
                session=session_key,
                identifier=state.key.invocation_id,
            )
            value = _read(connection, key)
            stored = InvocationState.from_dict(value) if value else None
            _version(state, stored)
            if stored is not None:
                state.require_transition_from(stored)
            if stored is None and state.previous is not None:
                predecessor = next(
                    (item for item in batch.invocations if item.key == state.previous),
                    None,
                )
                if predecessor is None:
                    predecessor = self._store._invocation(connection, state.previous)
                state.require_reinvocation_of(predecessor)
            committed = _stamp(state, stored)
            _write(connection, key, committed)
            invocations.append(committed)
        for exchange in batch.exchanges:
            _immutable(
                connection,
                _RecordKey(
                    kind="exchange",
                    session=session_key,
                    identifier=exchange.key.exchange_id,
                ),
                exchange,
            )
        for publication in batch.publications:
            record = publication.record
            connection.execute(
                "INSERT INTO publications(session_key,event_id,sequence,payload) VALUES(?,?,?,?)",
                (
                    _json(session_key),
                    record.event_id,
                    record.sequence,
                    _json(publication),
                ),
            )
        for request in batch.requests:
            if request.request_id in new_requests:
                self._store._require_request(connection, request)
        for state in invocations:
            self._store._require_invocation(connection, state)
        for exchange in batch.exchanges:
            self._store._require_exchange(connection, exchange)
        self._store._require_transcript(
            connection, _TranscriptCheck(state=session, previous=stored_session)
        )
        for publication in batch.publications:
            record = publication.record
            if isinstance(record, HarnessEvent):
                if record.invocation is None:
                    raise ValidationError("missing_event_source", "Harness events require an invocation")
                source = self._store._invocation(connection, record.invocation)
                if source.agent.name != record.agent or source.task_id != record.task_id:
                    raise ValidationError("event_source_mismatch", "Harness event source does not match")
                trigger = self._store._request(connection, session_key, record.request_id)
                if trigger.task_id != record.task_id:
                    raise ValidationError(
                        "event_request_mismatch",
                        "Harness event request belongs to another task",
                    )
                if record.audience is EventAudience.USER:
                    request = self._store._request(connection, session_key, record.request_id)
                    session.require_user_event(
                        record, UserTurnContext(invocation=source, request=request)
                    )
                    if f"event:{record.event_id}" not in {
                        message.message_id for message in session.transcript
                    }:
                        raise ValidationError(
                            "missing_public_dialogue",
                            "Public event needs its atomic transcript entry",
                        )
            else:
                session.require_status_callback(record)
        receipt = RuntimeReceipt(
            commit_id=batch.commit_id,
            session=session,
            invocations=tuple(invocations),
            exchanges=batch.exchanges,
            publications=batch.publications,
        )
        connection.execute(
            "INSERT INTO commits(session_key,commit_id,digest,receipt) VALUES(?,?,?,?)",
            (_json(session_key), batch.commit_id, digest, _json(receipt)),
        )
        return receipt

    async def get_commit(self, session: SessionKey, commit_id: str) -> RuntimeReceipt | None:
        self._store._scope(session)

        def get(connection: sqlite3.Connection) -> RuntimeReceipt | None:
            row = connection.execute(
                "SELECT receipt FROM commits WHERE session_key=? AND commit_id=?",
                (_json(session), commit_id),
            ).fetchone()
            return RuntimeReceipt.from_dict(json.loads(row[0])) if row else None

        return await self._store._read_call(get)

    async def events(self, session: SessionKey, query: PublicationQuery) -> tuple[Publication, ...]:
        self._store._scope(session)

        def get(connection: sqlite3.Connection) -> tuple[Publication, ...]:
            self._store._session(connection, session)
            rows = connection.execute(
                "SELECT payload FROM publications WHERE session_key=? AND sequence>? "
                "ORDER BY sequence LIMIT ?",
                (_json(session), query.after_sequence, query.limit),
            ).fetchall()
            return tuple(Publication.from_dict(json.loads(row[0])) for row in rows)

        return await self._store._read_call(get)

    async def get_event(self, session: SessionKey, event_id: str) -> Publication | None:
        self._store._scope(session)

        def get(connection: sqlite3.Connection) -> Publication | None:
            row = connection.execute(
                "SELECT payload FROM publications WHERE session_key=? AND event_id=?",
                (_json(session), event_id),
            ).fetchone()
            return Publication.from_dict(json.loads(row[0])) if row else None

        return await self._store._read_call(get)

    async def acknowledge(self, session: SessionKey, event_id: str) -> None:
        self._store._scope(session)

        def acknowledge(connection: sqlite3.Connection) -> None:
            self._store._publication(connection, session, event_id)
            connection.execute(
                "UPDATE publications SET acknowledged=1 WHERE session_key=? AND event_id=?",
                (_json(session), event_id),
            )

        await self._store._call(acknowledge)
