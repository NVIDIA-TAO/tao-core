# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped SQLite conversation/invocation stores and atomic publication coordinator."""

import asyncio
import base64
import binascii
import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

from khai.core._json import freeze_json, thaw_json
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import EventAudience, HarnessEvent
from khai.core.contracts.exchanges import AgentExchange, ExchangeKind
from khai.core.contracts.invocations import (
    AgentPhase,
    ExchangeParticipants,
    InvocationState,
    UserTurnContext,
)
from khai.core.contracts.llm import Role
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import (
    Publication,
    PublicationQuery,
    RuntimeCommit,
    RuntimeReceipt,
)
from khai.core.contracts.scope import (
    AccessScope,
    ExchangeKey,
    InvocationKey,
    SessionKey,
)
from khai.core.contracts.script_provenance import ScriptRecord, patch_sha256, valid_record_id
from khai.core.contracts.sessions import (
    ConversationMessage,
    SessionPage,
    SessionQuery,
    SessionState,
    SessionSummary,
)
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.core.validation import require_non_empty, require_utc

_SCHEMA_VERSION = 1
_Record = TypeVar("_Record")


def _json(record: Any) -> str:
    value = record.to_dict() if hasattr(record, "to_dict") else record
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


@dataclass(frozen=True, kw_only=True)
class SQLiteStoreConfig:
    """Explicit trusted local ownership binding and database file location."""

    path: Path
    scope: AccessScope
    gateway: AgentRef
    busy_timeout_seconds: float
    allow_cross_session_memory: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path) or str(self.path) == ":memory:":
            raise ValidationError(
                "invalid_sqlite_path", "SQLite requires an explicit local database path"
            )
        if not isinstance(self.scope, AccessScope) or not isinstance(self.gateway, AgentRef):
            raise ValidationError(
                "invalid_sqlite_binding",
                "SQLite requires typed scope and gateway bindings",
            )
        timeout = self.busy_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValidationError("invalid_sqlite_timeout", "SQLite timeout must be finite and positive")
        if type(self.allow_cross_session_memory) is not bool:
            raise ValidationError(
                "invalid_memory_policy", "Cross-session memory policy must be a boolean"
            )


@dataclass(frozen=True, kw_only=True)
class _RecordKey:
    kind: str
    session: SessionKey
    identifier: str = ""


@dataclass(frozen=True, kw_only=True)
class _TranscriptCheck:
    state: SessionState
    previous: SessionState | None


def _read(connection: sqlite3.Connection, key: _RecordKey) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT payload FROM records WHERE kind=? AND session_key=? AND identifier=?",
        (key.kind, _json(key.session), key.identifier),
    ).fetchone()
    return json.loads(row[0]) if row else None


def _write(connection: sqlite3.Connection, key: _RecordKey, record: Any) -> None:
    connection.execute(
        "INSERT INTO records(kind,scope_key,session_key,identifier,payload) VALUES(?,?,?,?,?) "
        "ON CONFLICT(kind,session_key,identifier) DO UPDATE SET payload=excluded.payload",
        (
            key.kind,
            _json(key.session.scope),
            _json(key.session),
            key.identifier,
            _json(record),
        ),
    )


def _immutable(connection: sqlite3.Connection, key: _RecordKey, record: Any) -> None:
    stored = _read(connection, key)
    if stored is not None and stored != record.to_dict():
        raise ConflictError("immutable_record_changed", "An immutable record retry changed its payload")
    if stored is None:
        _write(connection, key, record)


def _stamp(state: _Record, stored: _Record | None) -> _Record:
    now = datetime.now(timezone.utc)
    if stored is not None and stored.updated_at is not None:
        now = max(now, datetime.fromisoformat(stored.updated_at.replace("Z", "+00:00")))
    timestamp = now.isoformat(timespec="microseconds").replace("+00:00", "Z")
    return replace(
        state,
        version=state.version + 1,
        created_at=stored.created_at if stored is not None else timestamp,
        updated_at=timestamp,
    )


def _version(state: Any, stored: Any | None) -> None:
    expected = stored.version if stored is not None else 0
    if state.version != expected:
        raise ConflictError("snapshot_version_conflict", "Stored snapshot version changed")


def _sqlite_error(error: sqlite3.Error) -> ProviderError:
    code = getattr(error, "sqlite_errorcode", None)
    # Python 3.10 has neither sqlite_errorcode nor the exported result constants.
    retryable = isinstance(code, int) and code & 0xFF in (5, 6)  # SQLITE_BUSY / SQLITE_LOCKED
    if code is None and isinstance(error, sqlite3.OperationalError):
        message = str(error)
        retryable = any(
            message == marker or message.startswith(marker + ":")
            for marker in ("database is locked", "database table is locked", "database schema is locked")
        )
    return ProviderError(
        "sqlite_operation_failed", "SQLite operation failed; reconcile before retry", retryable=retryable
    )


class SQLiteAgentStore:
    """One file with separate port views and a shared atomic transaction boundary.

    Connections belong to one worker thread/operation and always close. No SQL
    server or background process is required. The configured scope is a trusted
    local partition binding; this provider does not implement user login/RBAC.
    """

    def __init__(self, config: SQLiteStoreConfig, telemetry: TelemetryRecorder | None = None) -> None:
        from khai.integrations.storage.sqlite_retrieval import SQLiteKnowledge, SQLiteMemory

        self.telemetry = telemetry
        self._config = config
        self.sessions = _Sessions(self)
        self.requests = _Requests(self)
        self.invocations = _Invocations(self)
        self.provenance = _ScriptProvenance(self)
        self.exchanges = _Exchanges(self)
        self.coordinator = _Coordinator(self)
        self.memory = SQLiteMemory(self)
        self.knowledge = SQLiteKnowledge(self)

    @classmethod
    async def open(
        cls, config: SQLiteStoreConfig, telemetry: TelemetryRecorder | None = None
    ) -> "SQLiteAgentStore":
        """Create/validate schema one explicitly, then return injected port views."""
        if not isinstance(config, SQLiteStoreConfig):
            raise ValidationError("invalid_sqlite_config", "Expected SQLiteStoreConfig")
        store = cls(config, telemetry=telemetry)
        failure = None
        try:
            await asyncio.to_thread(store._initialize)
        except sqlite3.Error as error:
            failure = _sqlite_error(error)
        except OSError:
            failure = ProviderError("sqlite_open_failed", "SQLite storage could not be opened")
        if failure is not None:
            raise failure
        return store

    @property
    def runtime(self) -> "_Coordinator":
        """RuntimeStore view, identical to coordinator."""
        return self.coordinator

    def _initialize(self) -> None:
        from khai.integrations.storage.sqlite_retrieval import RETRIEVAL_SCHEMA

        self._config.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            # Avoid changing persistent settings on an already incompatible file.
            # Repeat under the write lock: this precheck is not the schema authority.
            self._require_schema(connection)
            journal = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if journal.lower() != "wal":
                raise ProviderError("sqlite_wal_unavailable", "SQLite WAL mode is required")
            connection.execute("BEGIN IMMEDIATE")
            try:
                self._require_schema(connection)
                schema = (
                    "CREATE TABLE IF NOT EXISTS records("
                    "kind TEXT NOT NULL,scope_key TEXT NOT NULL,session_key TEXT NOT NULL,"
                    "identifier TEXT NOT NULL,payload TEXT NOT NULL,"
                    "PRIMARY KEY(kind,session_key,identifier));"
                    "CREATE TABLE IF NOT EXISTS publications("
                    "session_key TEXT NOT NULL,event_id TEXT NOT NULL,sequence INTEGER NOT NULL,"
                    "payload TEXT NOT NULL,acknowledged INTEGER NOT NULL DEFAULT 0,"
                    "PRIMARY KEY(session_key,event_id),UNIQUE(session_key,sequence));"
                    "CREATE TABLE IF NOT EXISTS commits("
                    "session_key TEXT NOT NULL,commit_id TEXT NOT NULL,"
                    "digest TEXT NOT NULL,receipt TEXT NOT NULL,"
                    "PRIMARY KEY(session_key,commit_id));" + RETRIEVAL_SCHEMA
                )
                for statement in schema.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                connection.execute("PRAGMA user_version=1")
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    @staticmethod
    def _require_schema(connection: sqlite3.Connection) -> None:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, _SCHEMA_VERSION):
            raise SchemaVersionError(
                "unsupported_storage_schema", "SQLite schema version is unsupported"
            )
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if version == 0 and tables:
            raise SchemaVersionError(
                "unrecognized_storage_schema",
                "Existing SQLite file does not declare the expected schema",
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._config.path, timeout=self._config.busy_timeout_seconds)
        try:
            connection.execute("PRAGMA synchronous=FULL")
        except BaseException:
            connection.close()
            raise
        return connection

    async def _call(self, operation: Callable[[sqlite3.Connection], _Record]) -> _Record:
        """Cancellation may leave an uncertain commit; recover by commit_id, not effects replay."""
        return await asyncio.to_thread(self._transaction, operation)

    async def _read_call(self, operation: Callable[[sqlite3.Connection], _Record]) -> _Record:
        """Read one committed snapshot without taking a reserved writer lock."""
        return await asyncio.to_thread(self._transaction, operation, "BEGIN")

    def _transaction(
        self, operation: Callable[[sqlite3.Connection], _Record], begin: str = "BEGIN IMMEDIATE"
    ) -> _Record:
        failure = None
        try:
            connection = self._connect()
            try:
                connection.execute(begin)
                result = operation(connection)
                connection.commit()
                return result
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.close()
        except sqlite3.IntegrityError:
            failure = ConflictError(
                "storage_identity_conflict",
                "Stored record identity or delivery sequence already exists",
            )
        except sqlite3.Error as error:
            failure = _sqlite_error(error)
        if failure is not None:
            raise failure

    def _scope(self, key: SessionKey) -> None:
        if not isinstance(key, SessionKey) or key.scope != self._config.scope:
            raise CapabilityError(
                "storage_scope_mismatch",
                "Record is outside the configured storage scope",
            )

    def _session(self, connection: sqlite3.Connection, key: SessionKey) -> SessionState:
        state = self._stored_session(connection, key)
        if state.gateway_agent != self._config.gateway:
            raise CapabilityError("gateway_binding_changed", "Stored conversation uses another gateway")
        return state

    def _stored_session(self, connection: sqlite3.Connection, key: SessionKey) -> SessionState:
        """Read owned history without granting its gateway new execution authority."""
        self._scope(key)
        payload = _read(connection, _RecordKey(kind="session", session=key))
        if payload is None:
            raise NotFoundError("session_not_found", "Conversation was not found")
        state = SessionState.from_dict(payload)
        if state.key != key:
            raise ProviderError(
                "invalid_session_identity", "Stored conversation identity is inconsistent"
            )
        return state

    def _invocation(self, connection: sqlite3.Connection, key: InvocationKey) -> InvocationState:
        self._scope(key.session)
        payload = _read(
            connection,
            _RecordKey(kind="invocation", session=key.session, identifier=key.invocation_id),
        )
        if payload is None:
            raise NotFoundError("invocation_not_found", "Invocation was not found")
        return InvocationState.from_dict(payload)

    def _exchange(self, connection: sqlite3.Connection, key: ExchangeKey) -> AgentExchange:
        self._scope(key.session)
        payload = _read(
            connection,
            _RecordKey(kind="exchange", session=key.session, identifier=key.exchange_id),
        )
        if payload is None:
            raise NotFoundError("exchange_not_found", "Exchange was not found")
        return AgentExchange.from_dict(payload)

    def _request(self, connection: sqlite3.Connection, key: SessionKey, identifier: str) -> UserRequest:
        self._scope(key)
        payload = _read(connection, _RecordKey(kind="request", session=key, identifier=identifier))
        if payload is None:
            raise NotFoundError("request_not_found", "User submission was not found")
        return UserRequest.from_dict(payload)

    def _publication(
        self, connection: sqlite3.Connection, key: SessionKey, identifier: str
    ) -> Publication:
        self._scope(key)
        row = connection.execute(
            "SELECT payload FROM publications WHERE session_key=? AND event_id=?",
            (_json(key), identifier),
        ).fetchone()
        if row is None:
            raise NotFoundError("publication_not_found", "Publication was not found")
        return Publication.from_dict(json.loads(row[0]))

    def _require_session(self, state: SessionState, stored: SessionState | None) -> None:
        self._scope(state.key)
        _version(state, stored)
        if state.gateway_agent != self._config.gateway:
            raise CapabilityError("gateway_binding_changed", "Conversation gateway does not match")
        if stored is None:
            if state.historical_gateway_agents:
                raise CapabilityError(
                    "unverified_gateway_history", "New sessions cannot claim historical gateways"
                )
            return
        if (
            state.gateway_agent != stored.gateway_agent
            or state.historical_gateway_agents != stored.historical_gateway_agents
            or state.created_at != stored.created_at
        ):
            raise CapabilityError("session_binding_changed", "Conversation binding cannot change")
        if state.transcript[: len(stored.transcript)] != stored.transcript:
            raise ConflictError("transcript_changed", "Committed conversation history is immutable")
        for name in ("invocations", "plan_ids", "project_ids"):
            if not set(getattr(stored, name)).issubset(getattr(state, name)):
                raise ConflictError(
                    "reference_removed",
                    "Committed session references cannot be removed",
                )

    def _require_request(self, connection: sqlite3.Connection, request: UserRequest) -> None:
        session = self._session(connection, request.session)
        if request.target is not None and request.target != session.gateway_agent.name:
            raise CapabilityError(
                "invalid_user_target", "User submissions must enter through the gateway"
            )
        if request.reply_to is None:
            return
        question = self._exchange(connection, request.reply_to)
        if (
            question.kind is not ExchangeKind.CLARIFICATION_REQUEST
            or question.task_id != request.task_id
        ):
            raise ValidationError(
                "invalid_clarification_answer",
                "Answer must name its exact task clarification",
            )
        if request.request_id == question.request_id:
            raise ValidationError(
                "invalid_clarification_answer",
                "Clarification answer needs a new request ID",
            )
        participants = ExchangeParticipants(
            sender=self._invocation(connection, question.sender),
            recipient=self._invocation(connection, question.recipient),
        )
        session.require_exchange(question, participants)
        participants.recipient.require_handled_exchange(question)
        question.require_reply_to(self._exchange(connection, question.reply_to))
        # Successive immutable turns may supply partial answers while the exact
        # gateway question stays active. The causal follow-up is consumed once.

    def _require_exchange(self, connection: sqlite3.Connection, exchange: AgentExchange) -> None:
        session = self._session(connection, exchange.key.session)
        participants = ExchangeParticipants(
            sender=self._invocation(connection, exchange.sender),
            recipient=self._invocation(connection, exchange.recipient),
        )
        session.require_exchange(exchange, participants)
        if exchange.reply_to is not None:
            exchange.require_reply_to(self._exchange(connection, exchange.reply_to))
        if exchange.kind in (
            ExchangeKind.RESULT,
            ExchangeKind.ERROR,
            ExchangeKind.CLARIFICATION_REQUEST,
        ):
            rows = connection.execute(
                "SELECT payload FROM records WHERE kind='exchange' AND session_key=?",
                (_json(session.key),),
            ).fetchall()
            for row in rows:
                previous = AgentExchange.from_dict(json.loads(row[0]))
                if previous.reply_to == exchange.reply_to and previous.key != exchange.key:
                    raise ConflictError(
                        "assignment_already_finished", "An assignment has one immutable outcome"
                    )
        if exchange.caused_by is not None:
            original = self._exchange(connection, exchange.caused_by)
            exchange.require_follow_up_to(original, participants.recipient)
            exchange.require_answer_request(self._request(connection, session.key, exchange.request_id))
            predecessor = self._invocation(connection, participants.recipient.previous)
            participants.recipient.require_reinvocation_of(predecessor)
            rows = connection.execute(
                "SELECT payload FROM records WHERE kind='exchange' AND session_key=?",
                (_json(session.key),),
            ).fetchall()
            for row in rows:
                previous = AgentExchange.from_dict(json.loads(row[0]))
                if previous.caused_by == exchange.caused_by and previous.key != exchange.key:
                    raise ConflictError(
                        "clarification_consumed",
                        "Clarification already created a follow-up",
                    )

    def _require_invocation(self, connection: sqlite3.Connection, state: InvocationState) -> None:
        session = self._stored_session(connection, state.key.session)
        if state.key in session.invocations:
            session.require_invocation(state)
        elif state.checkpoint.phase is not AgentPhase.READY:
            raise CapabilityError(
                "unregistered_invocation", "Unattached invocations must remain dormant and READY"
            )
        request = self._request(connection, state.key.session, state.request_id)
        if request.task_id != state.task_id:
            raise ValidationError(
                "invocation_request_mismatch", "Invocation and request task must match"
            )
        if state.parent is not None:
            seen = {state.key}
            parent_key = state.parent
            while parent_key is not None:
                if parent_key in seen:
                    raise ValidationError(
                        "invocation_parent_cycle", "Invocation parents must be acyclic"
                    )
                seen.add(parent_key)
                parent = self._invocation(connection, parent_key)
                if parent.task_id != state.task_id:
                    raise ValidationError("invocation_parent_mismatch", "Parent belongs to another task")
                parent_key = parent.parent
        if state.previous is not None:
            predecessor = self._invocation(connection, state.previous)
            state.require_reinvocation_of(predecessor)
            rows = connection.execute(
                "SELECT payload FROM records WHERE kind='exchange' AND session_key=?",
                (_json(session.key),),
            ).fetchall()
            causes = [AgentExchange.from_dict(json.loads(row[0])) for row in rows]
            causes = [
                item
                for item in causes
                if item.recipient == state.key and item.caused_by == predecessor.clarification
            ]
            if len(causes) != 1:
                raise ValidationError(
                    "missing_follow_up_exchange",
                    "A linked invocation needs exactly one causal task exchange",
                )
            causes[0].require_follow_up_to(self._exchange(connection, predecessor.clarification), state)
            causes[0].require_answer_request(request)
        if state.handling is not None:
            state.require_handled_exchange(self._exchange(connection, state.handling))
        if state.clarification is not None:
            state.require_clarification_exchange(self._exchange(connection, state.clarification))
        if state.completion is not None:
            if state.completion.exchange is not None:
                outcome = self._exchange(connection, state.completion.exchange)
            else:
                outcome = self._publication(
                    connection, state.key.session, state.completion.event_id
                ).record
                if not isinstance(outcome, HarnessEvent):
                    raise ValidationError(
                        "invalid_completion", "Agent completion needs a harness outcome"
                    )
                turn = self._request(connection, session.key, outcome.request_id)
                if state.agent in session.historical_gateway_agents:
                    matching = [
                        message
                        for message in session.transcript
                        if message.message_id == f"event:{outcome.event_id}"
                    ]
                    if (
                        len(matching) != 1
                        or matching[0].source_agent != state.agent
                        or matching[0].source_invocation != state.key
                        or matching[0].request_id != turn.request_id
                        or matching[0].task_id != turn.task_id
                        or matching[0].content != outcome.payload.get("text")
                    ):
                        raise ValidationError(
                            "invalid_historical_outcome", "Historical gateway outcome is not recorded"
                        )
                else:
                    session.require_user_event(outcome, UserTurnContext(invocation=state, request=turn))
            state.require_completion_outcome(outcome)

    def _require_transcript(self, connection: sqlite3.Connection, check: _TranscriptCheck) -> None:
        state = check.state
        for key in state.invocations:
            state.require_invocation(self._invocation(connection, key))
        prefix_size = len(check.previous.transcript) if check.previous is not None else 0
        for message in state.transcript[prefix_size:]:
            request = self._request(connection, state.key, message.request_id)
            if request.task_id != message.task_id:
                raise ValidationError(
                    "transcript_task_mismatch", "Transcript and request task must match"
                )
            if message.role is Role.USER:
                if (message.content, message.attachments) != (
                    request.text,
                    request.attachments,
                ):
                    raise ValidationError(
                        "transcript_request_mismatch",
                        "Public user text must match its submission",
                    )
                continue
            if not message.message_id.startswith("event:"):
                raise ValidationError(
                    "unverified_dialogue",
                    "Gateway message needs its committed event reference",
                )
            publication = self._publication(connection, state.key, message.message_id[len("event:") :])
            event = publication.record
            if not isinstance(event, HarnessEvent):
                raise ValidationError(
                    "unverified_dialogue",
                    "Gateway dialogue must refer to a harness event",
                )
            source = self._invocation(connection, message.source_invocation)
            state.require_user_event(event, UserTurnContext(invocation=source, request=request))
            expected = ConversationMessage(
                message_id=f"event:{event.event_id}",
                request_id=event.request_id,
                task_id=event.task_id,
                role=Role.ASSISTANT,
                content=event.payload.get("text", ""),
                source_agent=source.agent,
                source_invocation=source.key,
            )
            if expected != message or event.sequence >= state.next_event_sequence:
                raise ValidationError(
                    "transcript_event_mismatch",
                    "Public dialogue must match its committed outcome",
                )


class _Sessions:
    def __init__(self, store: SQLiteAgentStore) -> None:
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
    def __init__(self, store: SQLiteAgentStore) -> None:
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
    def __init__(self, store: SQLiteAgentStore) -> None:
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


def _workflow_key(session: SessionKey, request_id: str) -> _RecordKey:
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", request_id):
        raise ValidationError("invalid_workflow_request", "Expected a workflow request ID")
    return _RecordKey(kind="workflow_checkpoint", session=session, identifier=request_id)


def _check_workflow(state: dict[str, Any], request_id: str) -> None:
    if type(state.get("version")) is not int or state["version"] != 1:
        raise SchemaVersionError("unsupported_workflow_schema", "Unsupported workflow checkpoint version")
    revision = state.get("revision")
    if state.get("request_id") != request_id or type(revision) is not int or revision < 1:
        raise ValidationError("invalid_workflow_checkpoint", "Invalid workflow identity or revision")


class _ScriptProvenance:
    """One private script intent and at most one outcome per session and record ID."""

    def __init__(self, store: SQLiteAgentStore) -> None:
        self._store = store

    async def start(self, session: SessionKey, record: ScriptRecord) -> None:
        """Reserve the ID before execution. A duplicate intent never authorizes another launch."""
        self._store._scope(session)
        if not isinstance(record, ScriptRecord) or record.state != "pending":
            raise ValidationError("invalid_script_intent", "Expected a pending script record")

        def start(connection: sqlite3.Connection) -> None:
            self._store._session(connection, session)
            key = _RecordKey(kind="script_provenance", session=session, identifier=record.record_id)
            if _read(connection, key) is not None:
                raise ConflictError("script_already_started", "Script record already exists")
            _write(connection, key, record)

        await self._store._call(start)

    def _workflow(self, connection: sqlite3.Connection, key: _RecordKey) -> dict[str, Any] | None:
        self._store._session(connection, key.session)
        # A corrupt payload, including JSON null, must never look like an unclaimed request.
        row = connection.execute(
            "SELECT payload FROM records WHERE kind=? AND session_key=? AND identifier=?",
            (key.kind, _json(key.session), key.identifier),
        ).fetchone()
        if row is None:
            return None
        try:
            state = json.loads(row[0])
            if not isinstance(state, dict):
                raise ValueError
            _check_workflow(state, key.identifier)
            if _json(state) != row[0]:  # Reject duplicate keys and malformed persisted JSON.
                raise ValueError
        except SchemaVersionError:
            raise
        except (ValueError, TypeError, RecursionError):
            raise ProviderError("invalid_workflow_checkpoint", "Invalid stored workflow checkpoint") from None
        return state

    async def get_workflow(self, session: SessionKey, request_id: str) -> dict[str, Any] | None:
        """Read one checkpoint by full session identity and request ID."""
        self._store._scope(session)
        key = _workflow_key(session, request_id)
        return await self._store._read_call(lambda connection: self._workflow(connection, key))

    async def save_workflow(
        self, session: SessionKey, request_id: str, expected: int, state: Mapping[str, Any],
    ) -> None:
        """Commit one revision under the SQLite write lock before permitting the next effect."""
        self._store._scope(session)
        key = _workflow_key(session, request_id)
        if type(expected) is not int or expected < 0 or not isinstance(state, Mapping):
            raise ValidationError("invalid_workflow_checkpoint", "Expected a checkpoint and revision")
        try:
            snapshot = thaw_json(freeze_json(state))
            _json(snapshot).encode("utf-8")
        except (ValueError, RecursionError):
            raise ValidationError("invalid_workflow_checkpoint", "Expected finite JSON state") from None
        _check_workflow(snapshot, request_id)
        if snapshot["revision"] != expected + 1:
            raise ValidationError("invalid_workflow_checkpoint", "Expected the next workflow revision")

        def save(connection: sqlite3.Connection) -> None:
            previous = self._workflow(connection, key)
            revision = previous["revision"] if previous is not None else 0
            if expected != revision:
                raise ConflictError("workflow_conflict", "Stored workflow revision changed")
            _write(connection, key, snapshot)

        await self._store._call(save)

    async def reserve_process(
        self, session: SessionKey, request_hash: str, action_hash: str, intent: ScriptRecord | None,
    ) -> ScriptRecord | None:
        """Reserve a scoped mutation before execution, including the script intent for starts."""
        self._store._scope(session)
        if intent is not None and intent.state != "pending":
            raise ValidationError("invalid_script_intent", "Expected a pending script record")

        def reserve(connection: sqlite3.Connection) -> ScriptRecord | None:
            self._store._session(connection, session)
            key = _RecordKey(kind="process_request", session=session, identifier=request_hash)
            prior = _read(connection, key)
            if prior is not None:
                if prior["action"] != action_hash or (intent is None) != (prior["record_id"] is None):
                    raise ConflictError("process_request_conflict", "Request ID already in use")
                if intent is None:
                    return None
                original = _RecordKey(
                    kind="script_provenance", session=session, identifier=prior["record_id"],
                )
                value = _read(connection, original)
                if value is None or value.get("record_id") != original.identifier:
                    raise ProviderError("invalid_script_identity", "Missing or inconsistent process record")
                return ScriptRecord.from_dict(value)
            if intent is not None:
                script = _RecordKey(kind="script_provenance", session=session, identifier=intent.record_id)
                if _read(connection, script) is not None:
                    raise ConflictError("script_already_started", "Script record already exists")
                _write(connection, script, intent)
            record_id = intent.record_id if intent is not None else None
            _write(connection, key, {"action": action_hash, "record_id": record_id})
            return None

        return await self._store._call(reserve)

    def _record(
        self, connection: sqlite3.Connection, session: SessionKey, record_id: str,
    ) -> ScriptRecord | None:
        self._store._stored_session(connection, session)
        if not valid_record_id(record_id):
            raise ValidationError("invalid_record_id", "Expected a script record ID")
        value = _read(connection, _RecordKey(kind="script_provenance", session=session, identifier=record_id))
        if value is None:
            return None
        record = ScriptRecord.from_dict(value)
        if record.record_id != record_id:
            raise ProviderError("invalid_script_identity", "Stored script identity is inconsistent")
        return record

    async def get(self, session: SessionKey, record_id: str) -> ScriptRecord | None:
        return await self._store._read_call(lambda connection: self._record(connection, session, record_id))

    async def load_patch(self, session: SessionKey, record_id: str) -> str | None:
        """Read both rows in a single scoped snapshot. Never return an unverified patch."""
        def load(connection: sqlite3.Connection) -> str | None:
            record = self._record(connection, session, record_id)
            if not record or record.state != "succeeded" or record.request.get("tool") != "workspace_diff":
                return None
            key = _RecordKey(kind="workspace_diff", session=session, identifier=record_id)
            value = _read(connection, key)
            if not isinstance(value, dict):
                raise ProviderError("missing_patch", "Stored patch is missing")
            if type(value.get("version")) is not int or value["version"] != 1:
                raise SchemaVersionError("unsupported_patch_schema", "Unsupported patch format")
            patch = value.get("patch")
            digest = patch_sha256(patch)
            if digest is None or digest != record.result.get("patch_sha256"):
                raise ProviderError("invalid_patch", "Stored patch failed verification")
            return patch

        return await self._store._read_call(load)

    async def finish(self, session: SessionKey, record: ScriptRecord, *, patch: str | None = None) -> None:
        """Atomically finalize an existing intent, accepting identical completion retries."""
        self._store._scope(session)
        if not isinstance(record, ScriptRecord) or record.state == "pending":
            raise ValidationError("invalid_script_result", "Expected a completed script record")
        if record.request.get("tool") == "workspace_diff" and record.state == "succeeded":
            digest = patch_sha256(patch)
            if digest is None or digest != record.result.get("patch_sha256"):
                raise ValidationError("invalid_patch", "Expected a patch matching the recorded digest")
        elif patch is not None:
            raise ValidationError("unexpected_patch", "Only a successful workspace diff can retain a patch")

        def finish(connection: sqlite3.Connection) -> None:
            self._store._session(connection, session)
            key = _RecordKey(kind="script_provenance", session=session, identifier=record.record_id)
            value = _read(connection, key)
            if value is None:
                raise NotFoundError("script_not_found", "Script intent was not found")
            stored = ScriptRecord.from_dict(value)
            pending = stored.state == "pending"
            expected = replace(record, state="pending", result={}) if pending else record
            # Compare canonical JSON so values such as true and 1 remain distinct.
            if _json(stored) != _json(expected):
                raise ConflictError("script_record_conflict", "Script intent or outcome changed")
            if pending:
                if patch is not None:
                    export = _RecordKey(kind="workspace_diff", session=session, identifier=record.record_id)
                    _write(connection, export, {"version": 1, "patch": patch})
                _write(connection, key, record)

        await self._store._call(finish)

    async def list(
        self, session: SessionKey, limit: int, before: str | None
    ) -> tuple[tuple[ScriptRecord, ...], str | None]:
        """Read a newest-first page scoped to the complete session key."""
        self._store._scope(session)
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValidationError("invalid_page_size", "Page size must be between 1 and 200")
        if before is not None and not valid_record_id(before):
            raise ValidationError("invalid_script_cursor", "Expected a script record ID")

        def load(connection: sqlite3.Connection) -> tuple[tuple[ScriptRecord, ...], str | None]:
            self._store._stored_session(connection, session)
            sql = "SELECT identifier,payload FROM records WHERE kind='script_provenance' AND session_key=?"
            params = [_json(session)]
            if before is not None:
                sql += " AND identifier<?"
                params.append(before)
            sql += " ORDER BY identifier DESC LIMIT ?"
            rows = connection.execute(sql, (*params, limit + 1)).fetchall()
            records = []
            for identifier, payload in rows[:limit]:
                record = ScriptRecord.from_dict(json.loads(payload))
                if record.record_id != identifier:
                    raise ProviderError("invalid_script_identity", "Stored script identity is inconsistent")
                records.append(record)
            return tuple(records), records[-1].record_id if len(rows) > limit else None

        return await self._store._read_call(load)


class _Exchanges:
    def __init__(self, store: SQLiteAgentStore) -> None:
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
    def __init__(self, store: SQLiteAgentStore) -> None:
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
