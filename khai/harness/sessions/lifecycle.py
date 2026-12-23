# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped public conversations; private agent and DEFT histories stay in their stores."""

from dataclasses import dataclass, replace
from datetime import datetime

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import HarnessEvent
from khai.core.contracts.exchanges import ExchangeKind
from khai.core.contracts.invocations import ExchangeParticipants, InvocationState, UserTurnContext
from khai.core.contracts.llm import Role
from khai.core.contracts.memory import MemoryItem, MemoryQuery, MemoryRecord, MemoryRef
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage, SessionPage, SessionQuery, SessionState
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.core.interfaces.invocations import ExchangeStore, InvocationStore
from khai.core.interfaces.memory import MemoryPort
from khai.core.interfaces.runtime import RuntimeStore
from khai.core.interfaces.session import SessionStore
from khai.core.interfaces.user_requests import UserRequestStore
from khai.core.telemetry import TelemetryRecorder, observe


@dataclass(frozen=True, kw_only=True)
class SessionStores:
    """Providers supplied by the application; no database is created by the harness."""

    sessions: SessionStore
    requests: UserRequestStore
    invocations: InvocationStore
    exchanges: ExchangeStore
    memory: MemoryPort | None = None
    coordinator: RuntimeStore | None = None

    def __post_init__(self) -> None:
        if self.memory is not None and not isinstance(self.memory, MemoryPort):
            raise ValidationError("invalid_memory_provider", "Memory requires an injected MemoryPort")
        if self.coordinator is not None and not isinstance(self.coordinator, RuntimeStore):
            raise ValidationError(
                "invalid_publication_provider", "Publication verification requires a RuntimeStore"
            )


@dataclass(frozen=True, kw_only=True)
class SessionBinding:
    """Explicit trusted ownership labels and the sole conversational gateway."""

    scope: AccessScope
    gateway: AgentRef
    allow_cross_session_memory: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.scope, AccessScope) or not isinstance(self.gateway, AgentRef):
            raise ValidationError("invalid_session_binding", "Session binding requires typed identities")
        if type(self.allow_cross_session_memory) is not bool:
            raise ValidationError("invalid_memory_policy", "Cross-session memory policy must be boolean")


@dataclass(frozen=True, kw_only=True)
class _Acceptance:
    original: SessionState
    prepared: SessionState
    request_persisted: bool


def require_gateway_message(
    session: SessionState, event: HarnessEvent, context: UserTurnContext
) -> ConversationMessage:
    """Validate loaded source/turn provenance and prepare one public transcript entry.

    This pure guard does not establish publication or allocate a delivery sequence.
    An atomic publication coordinator can use it inside its own transaction.
    Public dialogue is explicit payload['text']; private diagnostic payloads are
    never formatted into a user message or copied into conversation storage.
    """
    session.require_user_event(event, context)
    text = event.payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("missing_public_text", "Public dialogue needs explicit text")
    return ConversationMessage(
        message_id=f"event:{event.event_id}",
        request_id=event.request_id,
        task_id=event.task_id,
        role=Role.ASSISTANT,
        content=text,
        source_agent=context.invocation.agent,
        source_invocation=context.invocation.key,
    )


class SessionLifecycle:
    """Manage scoped conversations with optimistic writes and explicit retry identity.

    Providers enforce their configured access policy. These labels and gateway
    checks do not implement login, user permissions or a cross-store transaction.
    Conflicts/cancellation propagate; callers reload rather than replaying effects.
    """

    def __init__(
        self, stores: SessionStores, binding: SessionBinding, telemetry: TelemetryRecorder | None = None
    ) -> None:
        self._telemetry = telemetry
        self._stores = stores
        self._binding = binding

    @property
    def stores(self) -> SessionStores:
        """Expose the exact injected providers for application composition checks."""
        return self._stores

    @property
    def binding(self) -> SessionBinding:
        """Return immutable configured scope, gateway and memory policy."""
        return self._binding

    async def create(self, session_id: str) -> SessionState:
        """Create an empty conversation, or return an existing correctly bound one."""
        with observe(
            self._telemetry,
            "session.create",
            component="session_lifecycle",
            category="session",
            session_id=session_id,
        ):
            key = SessionKey(session_id=session_id, scope=self._binding.scope)
            stored = await self._stores.sessions.load(key)
            if stored is not None:
                return self._require_session(stored, key)
            return await self._save(SessionState(key=key, gateway_agent=self._binding.gateway))

    async def restore(self, session_id: str) -> SessionState:
        """Restore public history by ID inside the configured user/workspace scope.

        Callers do not supply scope; private invocation checkpoints remain separate.
        """
        with observe(
            self._telemetry,
            "session.restore",
            component="session_lifecycle",
            category="session",
            session_id=session_id,
        ):
            return await self._restore_bound(SessionKey(session_id=session_id, scope=self._binding.scope))

    async def _restore_bound(self, key: SessionKey) -> SessionState:
        """Keep full scope validation for internal operations carrying typed references."""
        self._require_scope(key)
        stored = await self._stores.sessions.load(key)
        if stored is None:
            raise NotFoundError("session_not_found", "Conversation was not found")
        return self._require_session(stored, key)

    async def rebind_gateway(self, key: SessionKey, expected_version: int) -> SessionState:
        """Explicitly move a quiescent conversation to the configured gateway.

        Preserve old transcript authors and private snapshots. Historical gateway
        references validate past outcomes only; they cannot publish new dialogue.
        The provider repeats these checks atomically to reject concurrent changes.
        """
        with observe(
            self._telemetry,
            "session.rebind_gateway",
            component="session_lifecycle",
            category="session",
            session_id=key.session_id,
        ):
            original = await self._restore_source(key)
            if type(expected_version) is not int or original.version != expected_version:
                raise ConflictError("session_version_conflict", "Conversation version changed")
            if original.gateway_agent == self._binding.gateway:
                return original
            for invocation_key in original.invocations:
                if not (await self._load_invocation(invocation_key)).is_terminal:
                    raise ConflictError(
                        "active_session_invocation", "Finish or resolve active work before rebinding"
                    )
            history = tuple(
                agent
                for agent in (*original.historical_gateway_agents, original.gateway_agent)
                if agent != self._binding.gateway
            )
            expected = replace(
                original, gateway_agent=self._binding.gateway, historical_gateway_agents=history
            )
            rebound = await self._stores.sessions.rebind_gateway(key, expected_version)
            return self._require_saved(expected, rebound)

    async def accept(self, request: UserRequest) -> SessionState:
        """Persist an immutable user submission, then append its public transcript entry.

        A retry repairs a request committed before an interrupted session save.
        This does not route/consume a clarification or dispatch an agent: those
        effects require the application's routing transaction/recovery boundary.
        """
        with observe(
            self._telemetry,
            "session.accept",
            component="session_lifecycle",
            category="memory" if "accept" in ("remember", "recall") else "session",
        ):
            acceptance = await self._prepare_acceptance(request)
            if not acceptance.request_persisted:
                identifier = await self._stores.requests.put(request)
                loaded = await self._stores.requests.get(request.session, request.request_id)
                if identifier != request.request_id or loaded != request:
                    raise ProviderError(
                        "invalid_request_commit", "Provider did not preserve the user submission"
                    )
            if acceptance.prepared == acceptance.original:
                return acceptance.original
            return await self._save(acceptance.prepared)

    async def append_notice(
        self, session_id: str, text: str, plan_id: str, request_id: str
    ) -> SessionState:
        """Append ``text`` to the session's transcript as a user-role ``notice`` naming
        ``plan_id``, with no user request and no model call (the plan runtime's direct notices).
        ``request_id`` deduplicates a retried delivery: the same notice is not appended twice, a
        different one under it conflicts."""
        with observe(
            self._telemetry,
            "session.append_notice",
            component="session_lifecycle",
            category="session",
            session_id=session_id,
        ):
            session = await self._restore_bound(
                SessionKey(session_id=session_id, scope=self._binding.scope)
            )
            notice = ConversationMessage(
                message_id=f"request:{request_id}",
                request_id=request_id,
                task_id=f"notice:{request_id}",
                role=Role.USER,
                content=text,
                kind="notice",
                plan_id=plan_id,
            )
            if self._existing_message(session, notice):
                return session
            return await self._save(replace(session, transcript=(*session.transcript, notice)))

    async def prepare_accept(self, request: UserRequest) -> SessionState:
        """Validate a submission and prepare its transcript update without writing.

        Runtime commits this snapshot, immutable request and invocation transition
        together. Reading a snapshot does not reserve its version or dispatch work.
        """
        with observe(
            self._telemetry,
            "session.prepare_accept",
            component="session_lifecycle",
            category="memory" if "prepare_accept" in ("remember", "recall") else "session",
        ):
            return (await self._prepare_acceptance(request)).prepared

    async def _prepare_acceptance(self, request: UserRequest) -> _Acceptance:
        if not isinstance(request, UserRequest):
            raise ValidationError("invalid_user_request", "Acceptance requires a typed user submission")
        session = await self._restore_bound(request.session)
        message = self._user_message(request)
        persisted = await self._stores.requests.get(request.session, request.request_id)
        if persisted is not None and persisted != request:
            raise ConflictError("request_changed", "User submission retry does not match")
        present = self._existing_message(session, message)
        if persisted is not None and present:
            return _Acceptance(original=session, prepared=session, request_persisted=True)
        if request.target is not None and request.target != self._binding.gateway.name:
            raise CapabilityError(
                "invalid_user_target", "User submissions must enter through the gateway"
            )
        if request.reply_to is not None:
            await self._require_clarification_answer(session, request)
        prepared = session if present else replace(session, transcript=(*session.transcript, message))
        return _Acceptance(original=session, prepared=prepared, request_persisted=persisted is not None)

    async def remember(self, record: MemoryRecord) -> MemoryRef:
        """Remember an explicitly reviewed user/session record, never private history.

        The caller selects and reviews content/provenance. Loading its source
        session verifies the configured ownership/gateway binding, not semantic
        truth or provenance checksums. The provider preserves immutable versions.
        No messages are automatically ingested and no curated knowledge is written.
        """
        with observe(
            self._telemetry,
            "session.remember",
            component="session_lifecycle",
            category="memory" if "remember" in ("remember", "recall") else "session",
        ):
            if not isinstance(record, MemoryRecord):
                raise ValidationError("invalid_memory_record", "Remember requires a typed memory record")
            provider = self._memory_provider()
            await self._restore_source(record.ref.session)
            reference = await provider.remember(record)
            if not isinstance(reference, MemoryRef) or reference != record.ref:
                raise ProviderError("invalid_memory_commit", "Memory provider changed the record reference")
            return reference

    async def recall(self, query: MemoryQuery) -> tuple[MemoryItem, ...]:
        """Recall explicit scoped memories without adding them to any agent context.

        Cross-session recall requires trusted composition policy, query opt-in
        and records explicitly marked shared. Source sessions must still exist.
        This API exposes no private invocation history and grants no internal
        agent access to public conversations; context admission is a separate gate.
        """
        with observe(
            self._telemetry,
            "session.recall",
            component="session_lifecycle",
            category="memory" if "recall" in ("remember", "recall") else "session",
        ):
            if not isinstance(query, MemoryQuery):
                raise ValidationError("invalid_memory_query", "Recall requires a typed memory query")
            provider = self._memory_provider()
            await self._restore_bound(query.session)
            if query.include_cross_session and not self._binding.allow_cross_session_memory:
                raise CapabilityError("cross_session_memory_disabled", "Cross-session memory is disabled")
            items = await provider.recall(query)
            if type(items) is not tuple or len(items) > query.limit:
                raise ProviderError(
                    "invalid_memory_response", "Memory provider returned an invalid result page"
                )
            references: set[MemoryRef] = set()
            sources = {query.session}
            for item in items:
                if not isinstance(item, MemoryItem):
                    raise ProviderError("invalid_memory_response", "Memory results require typed records")
                query.require_matches(item)
                reference = item.record.ref
                if reference in references:
                    raise ProviderError("duplicate_memory_result", "Memory results cannot repeat a record")
                references.add(reference)
                if reference.session not in sources:
                    await self._restore_source(reference.session)
                    sources.add(reference.session)
            return items

    def _memory_provider(self) -> MemoryPort:
        provider = self._stores.memory
        if provider is None:
            raise CapabilityError("memory_not_configured", "No session-memory provider is configured")
        return provider

    async def list(self, query: SessionQuery) -> SessionPage:
        """Return a scoped bounded page; cursor semantics belong to the store."""
        if query.scope != self._binding.scope:
            raise CapabilityError("session_scope_mismatch", "Session scope is outside this binding")
        page = await self._stores.sessions.list(query)
        if not isinstance(page, SessionPage) or len(page.items) > query.limit:
            raise ProviderError("invalid_session_page", "Provider returned an invalid session page")
        for item in page.items:
            self._require_scope(item.key)
        return page

    async def delete(self, key: SessionKey, expected_version: int) -> None:
        """Delete the conversation at its expected version; do not cascade to execution."""
        with observe(
            self._telemetry,
            "session.delete",
            component="session_lifecycle",
            category="session",
            session_id=key.session_id,
        ):
            session = await self._restore_bound(key)
            if session.version != expected_version:
                raise ConflictError("session_version_conflict", "Conversation version changed")
            await self._stores.sessions.delete(key, expected_version)

    def _require_scope(self, key: SessionKey) -> None:
        if key.scope != self._binding.scope:
            raise CapabilityError("session_scope_mismatch", "Session scope is outside this binding")

    def _require_session(self, session: SessionState, key: SessionKey) -> SessionState:
        self._require_snapshot(session, key)
        if session.gateway_agent != self._binding.gateway:
            raise CapabilityError(
                "gateway_binding_changed", "Conversation gateway binding does not match"
            )
        return session

    def _require_snapshot(self, session: SessionState, key: SessionKey) -> SessionState:
        if not isinstance(session, SessionState) or session.key != key or session.version <= 0:
            raise ProviderError("invalid_session_snapshot", "Provider returned an invalid conversation")
        self._require_scope(session.key)
        return session

    async def _restore_source(self, key: SessionKey) -> SessionState:
        self._require_scope(key)
        source = await self._stores.sessions.load(key)
        if source is None:
            raise NotFoundError("session_not_found", "Source conversation was not found")
        return self._require_snapshot(source, key)

    async def _save(self, state: SessionState) -> SessionState:
        saved = await self._stores.sessions.save(state, state.version)
        return self._require_saved(state, saved)

    def _require_saved(self, state: SessionState, saved: SessionState) -> SessionState:
        self._require_session(saved, state.key)
        expected = replace(
            state, version=state.version + 1, created_at=saved.created_at, updated_at=saved.updated_at
        )
        if saved != expected or (state.created_at is not None and saved.created_at != state.created_at):
            raise ProviderError(
                "invalid_session_commit", "Provider changed committed conversation content"
            )
        if state.updated_at is not None:
            previous = datetime.fromisoformat(state.updated_at.replace("Z", "+00:00"))
            current = (
                datetime.fromisoformat(saved.updated_at.replace("Z", "+00:00"))
                if saved.updated_at is not None
                else None
            )
            if current is None or current < previous:
                raise ProviderError(
                    "invalid_session_commit", "Provider moved the update timestamp backwards"
                )
        return saved

    async def _load_invocation(self, key: InvocationKey) -> InvocationState:
        self._require_scope(key.session)
        invocation = await self._stores.invocations.load(key)
        if invocation is None:
            raise NotFoundError("invocation_not_found", "Persisted invocation was not found")
        if (
            not isinstance(invocation, InvocationState)
            or invocation.key != key
            or invocation.version <= 0
        ):
            raise ProviderError("invalid_invocation_snapshot", "Provider returned an invalid invocation")
        return invocation

    async def _require_clarification_answer(self, session: SessionState, request: UserRequest) -> None:
        question = await self._stores.exchanges.get(request.reply_to)
        if question is None:
            raise NotFoundError("clarification_not_found", "Referenced clarification was not found")
        if question.key != request.reply_to or question.kind is not ExchangeKind.CLARIFICATION_REQUEST:
            raise ValidationError(
                "invalid_clarification_answer", "Answer must name the exact clarification"
            )
        if question.task_id != request.task_id or question.request_id == request.request_id:
            raise ValidationError(
                "invalid_clarification_answer", "Answer needs its task and a new user-turn ID"
            )
        sender = await self._load_invocation(question.sender)
        recipient = await self._load_invocation(question.recipient)
        session.require_exchange(question, ExchangeParticipants(sender=sender, recipient=recipient))
        recipient.require_handled_exchange(question)
        original = await self._stores.exchanges.get(question.reply_to)
        if original is None:
            raise NotFoundError("clarification_task_not_found", "Clarification needs its original task")
        question.require_reply_to(original)
        session.require_exchange(original, ExchangeParticipants(sender=recipient, recipient=sender))

    @staticmethod
    def _user_message(request: UserRequest) -> ConversationMessage:
        return ConversationMessage(
            message_id=f"request:{request.request_id}",
            request_id=request.request_id,
            task_id=request.task_id,
            role=Role.USER,
            content=request.text,
            attachments=request.attachments,
        )

    @staticmethod
    def _existing_message(session: SessionState, candidate: ConversationMessage) -> bool:
        for message in session.transcript:
            if message.message_id == candidate.message_id:
                if message != candidate:
                    raise ConflictError("transcript_message_changed", "Transcript retry does not match")
                return True
        return False
