# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped SQLite conversation/invocation stores and atomic publication coordinator:
``SQLiteAgentStore`` opens the one file and injects its port views (``sqlite_views``); the record
helpers the views and the retrieval store share live in ``sqlite_records``."""

import asyncio
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing

from khai.core.contracts.events import HarnessEvent
from khai.core.contracts.exchanges import AgentExchange, ExchangeKind
from khai.core.contracts.invocations import (
    AgentPhase,
    ExchangeParticipants,
    InvocationState,
    UserTurnContext,
)
from khai.core.contracts.llm import Role
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import Publication
from khai.core.contracts.scope import ExchangeKey, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage, SessionState
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.core.telemetry import TelemetryRecorder
from khai.integrations.storage.sqlite_records import (  # noqa: F401  (kept importable here)
    _SCHEMA_VERSION,
    SQLiteStoreConfig,
    _immutable,
    _json,
    _read,
    _Record,
    _RecordKey,
    _sqlite_error,
    _stamp,
    _TranscriptCheck,
    _version,
    _write,
)
from khai.integrations.storage.sqlite_retrieval import (
    RETRIEVAL_SCHEMA,
    SQLiteKnowledge,
    SQLiteMemory,
)
from khai.integrations.storage.sqlite_views import (
    _Coordinator,
    _Exchanges,
    _Invocations,
    _Requests,
    _Sessions,
)


class SQLiteAgentStore:
    """One file with separate port views and a shared atomic transaction boundary.

    Connections belong to one worker thread/operation and always close. No SQL
    server or background process is required. The configured scope is a trusted
    local partition binding; this provider does not implement user login/RBAC.
    """

    def __init__(self, config: SQLiteStoreConfig, telemetry: TelemetryRecorder | None = None) -> None:
        self.telemetry = telemetry
        self._config = config
        self.sessions = _Sessions(self)
        self.requests = _Requests(self)
        self.invocations = _Invocations(self)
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
            if message.kind == "notice":
                continue  # a notice has no UserRequest; the session lifecycle appends it verbatim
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
