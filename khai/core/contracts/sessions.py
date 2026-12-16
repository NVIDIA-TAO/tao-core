# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""User-facing transcript and references, separate from private agent invocations."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import StatusCallback
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import AgentExchange, ExchangeKind
from khai.core.contracts.invocations import AgentPhase, ExchangeParticipants, InvocationState, UserTurnContext
from khai.core.contracts.llm import Role
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.errors import CapabilityError, ValidationError
from khai.core.validation import require_non_empty, validate_timestamps

DEFAULT_SESSION_PAGE_SIZE = 50


@dataclass(frozen=True, kw_only=True)
class ConversationMessage(WireRecord):
    """Public user/gateway content; no tool transcript or provider replay fields."""

    message_id: str
    request_id: str
    task_id: str
    role: Role
    content: str = ""
    attachments: tuple[ArtifactRef, ...] = ()
    source_agent: AgentRef | None = None
    source_invocation: InvocationKey | None = None

    def _validate(self) -> None:
        require_non_empty("message_id", self.message_id)
        require_non_empty("request_id", self.request_id)
        require_non_empty("task_id", self.task_id)
        if self.role not in (Role.USER, Role.ASSISTANT):
            raise ValidationError(
                "invalid_transcript", "Only user and gateway messages belong in a transcript"
            )
        if not self.content.strip() and not self.attachments:
            raise ValidationError("empty_transcript_message", "Public messages need content or attachments")
        sourced = self.source_agent is not None and self.source_invocation is not None
        if self.role is Role.ASSISTANT and not sourced:
            raise ValidationError("missing_source", "Gateway messages need agent and invocation provenance")
        if self.role is Role.USER and (self.source_agent is not None or self.source_invocation is not None):
            raise ValidationError("invalid_source", "User messages cannot claim agent provenance")


@dataclass(frozen=True, kw_only=True)
class SessionState(WireRecord):
    """Chat/conversation transcript, metadata and references to separate work.

    Plan/Project IDs are references, not embedded DEFT execution state. Private
    agent model/tool histories belong in InvocationState; RunStore owns execution.
    """

    WIRE_VERSION: ClassVar[int] = 1

    key: SessionKey
    gateway_agent: AgentRef
    historical_gateway_agents: tuple[AgentRef, ...] = ()
    version: int = 0
    transcript: tuple[ConversationMessage, ...] = ()
    invocations: tuple[InvocationKey, ...] = ()
    plan_ids: tuple[str, ...] = ()
    project_ids: tuple[str, ...] = ()
    next_event_sequence: int = 1
    created_at: str | None = None
    updated_at: str | None = None
    # Config fingerprint -> invocation ID. A recorded None means no public summary exists.
    history_summary_refs: Mapping[str, str | None] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        record = super().to_dict()
        if not self.history_summary_refs:
            # Preserve the serialized form of pre-index sessions and commit digests.
            del record["history_summary_refs"]
        return record

    def _validate(self) -> None:
        if self.version < 0 or self.next_event_sequence <= 0:
            raise ValidationError("invalid_session_version", "Invalid session version or event sequence")
        validate_timestamps(self.created_at, self.updated_at)
        if self.gateway_agent in self.historical_gateway_agents or len(self.historical_gateway_agents) != len(
            set(self.historical_gateway_agents)
        ):
            raise ValidationError(
                "invalid_gateway_history", "Historical gateway references must be unique and past"
            )
        invocation_keys = set(self.invocations)
        if len(self.invocations) != len(invocation_keys):
            raise ValidationError("duplicate_invocation", "Invocation references must be unique")
        if any(key.session != self.key for key in self.invocations):
            raise ValidationError("invalid_invocation", "Invocation reference belongs to another session")
        for fingerprint, invocation_id in self.history_summary_refs.items():
            require_non_empty("config_fingerprint", fingerprint)
            if (
                invocation_id is not None
                and InvocationKey(session=self.key, invocation_id=invocation_id) not in invocation_keys
            ):
                raise ValidationError(
                    "invalid_summary_reference", "History summary invocation is not registered"
                )
        ids = [message.message_id for message in self.transcript]
        if len(ids) != len(set(ids)):
            raise ValidationError("duplicate_message", "Transcript message IDs must be unique")
        for message in self.transcript:
            if message.role is Role.ASSISTANT:
                if (
                    message.source_agent not in (self.gateway_agent, *self.historical_gateway_agents)
                    or message.source_invocation not in self.invocations
                ):
                    raise ValidationError(
                        "invalid_gateway", "Only the registered gateway may author public messages"
                    )
        for name in ("plan_ids", "project_ids"):
            values = getattr(self, name)
            for value in values:
                require_non_empty(name, value)
            if len(values) != len(set(values)):
                raise ValidationError(
                    "duplicate_reference", "Session references must be unique", {"field": name}
                )

    def require_user_output(self, source: InvocationState) -> None:
        """Outbound adapters call this with a source loaded under the configured scope policy.

        These are routing checks, not user authentication. Composition supplies
        trusted local ownership labels or an authenticated caller binding.
        Never accept a caller's claimed agent identity instead of loading its
        invocation and checking the application's routing/scope policy.
        """
        self.require_invocation(source)
        if source.agent != self.gateway_agent:
            raise CapabilityError(
                "internal_agent_output", "Only the session gateway may communicate with the user"
            )

    def require_invocation(self, source: InvocationState) -> None:
        """Validate loaded invocation membership and permission to await user input."""
        if source.key not in self.invocations:
            raise CapabilityError("unknown_invocation", "Invocation is not registered with this session")
        if source.checkpoint.phase is AgentPhase.AWAITING_INPUT and source.agent != self.gateway_agent:
            raise CapabilityError(
                "internal_agent_input", "Internal agents request clarification through the gateway"
            )
        if source.handling is not None and source.agent != self.gateway_agent:
            raise CapabilityError(
                "internal_agent_input", "Only the gateway handles user clarification requests"
            )
        if source.completion is not None and source.completion.event_id is not None:
            if source.agent not in (self.gateway_agent, *self.historical_gateway_agents):
                raise CapabilityError(
                    "internal_agent_output", "Only the gateway completes with public dialogue"
                )

    def require_exchange(self, exchange: AgentExchange, participants: ExchangeParticipants) -> None:
        """Validate loaded endpoints; user clarification passes through the configured gateway."""
        self.require_invocation(participants.sender)
        self.require_invocation(participants.recipient)
        if exchange.sender != participants.sender.key or exchange.recipient != participants.recipient.key:
            raise CapabilityError("exchange_source_mismatch", "Loaded participants do not match the exchange")
        if (
            exchange.task_id != participants.sender.task_id
            or exchange.task_id != participants.recipient.task_id
        ):
            raise CapabilityError("exchange_task_mismatch", "Exchange belongs to another task")
        origin = participants.recipient if exchange.kind is ExchangeKind.TASK else participants.sender
        if exchange.request_id != origin.request_id:
            raise CapabilityError("exchange_request_mismatch", "Exchange belongs to another user turn")
        if exchange.kind is ExchangeKind.TASK:
            if (
                participants.recipient.parent != participants.sender.key
                or participants.recipient.task != exchange.task
            ):
                raise CapabilityError(
                    "task_source_mismatch", "Task must match its recipient and calling parent"
                )
        if exchange.kind is ExchangeKind.CLARIFICATION_REQUEST:
            participants.sender.require_clarification_exchange(exchange)
            self.require_user_output(participants.recipient)
        if exchange.kind in (ExchangeKind.RESULT, ExchangeKind.ERROR):
            participants.sender.require_completion_outcome(exchange)
        if exchange.caused_by is not None:
            self.require_user_output(participants.sender)
            if participants.recipient.previous is None:
                raise CapabilityError(
                    "missing_previous", "Follow-up recipient needs its previous invocation reference"
                )

    def require_user_event(self, event: HarnessEvent, context: UserTurnContext) -> None:
        """Gate public dialogue against its loaded invocation and actual user turn."""
        source, request = context.invocation, context.request
        self.require_user_output(source)
        identity = (event.session, event.invocation, event.agent, event.request_id, event.task_id)
        expected = (self.key, source.key, source.agent.name, request.request_id, source.task_id)
        if request.session != self.key or request.task_id != source.task_id:
            raise CapabilityError("invalid_user_turn", "User submission belongs to another session or task")
        if identity != expected or event.audience is not EventAudience.USER:
            raise CapabilityError("invalid_user_event", "Public event source or audience does not match")
        if event.kind not in (
            HarnessEventKind.OUTPUT,
            HarnessEventKind.NEEDS_INPUT,
            HarnessEventKind.ERROR,
            HarnessEventKind.CANCELLED,
        ):
            raise CapabilityError("internal_event_kind", "Internal diagnostics are not user messages")
        if source.completion is not None:
            source.require_completion_outcome(event)

    def require_next_publication(self, event: HarnessEvent | StatusCallback) -> None:
        """Validate a new append to the session delivery stream, not a replay.

        Providers allocate one counter across HarnessEvent and StatusCallback.
        Identical retries reuse their persisted ID/sequence; deduplicate before
        this guard. Sequence allocation, outbox and counter commit are atomic.
        """
        if event.session != self.key or event.sequence != self.next_event_sequence:
            raise ValidationError(
                "invalid_publication_sequence", "Expected the next session delivery sequence"
            )

    def require_status_callback(self, callback: StatusCallback) -> None:
        """Allow scoped deterministic callbacks without routing them through an agent.

        Apps must authenticate the producer and verify Run/Job ownership using
        execution storage. These local checks cover the session's Plan/Project refs.
        """
        if callback.session != self.key or callback.execution.plan_id not in self.plan_ids:
            raise CapabilityError(
                "invalid_callback_scope", "Callback Plan is not registered with this session"
            )
        project_id = callback.execution.project_id
        if project_id is not None and project_id not in self.project_ids:
            raise CapabilityError(
                "invalid_callback_scope", "Callback Project is not registered with this session"
            )


@dataclass(frozen=True, kw_only=True)
class SessionSummary(WireRecord):
    """List metadata that excludes conversation content."""

    key: SessionKey
    version: int
    created_at: str | None = None
    updated_at: str | None = None

    def _validate(self) -> None:
        if self.version <= 0:
            raise ValidationError("invalid_session_version", "Listed sessions need a persisted version")
        validate_timestamps(self.created_at, self.updated_at)


@dataclass(frozen=True, kw_only=True)
class SessionQuery(WireRecord):
    scope: AccessScope
    limit: int = DEFAULT_SESSION_PAGE_SIZE
    cursor: str | None = None

    def _validate(self) -> None:
        if self.limit <= 0:
            raise ValidationError("invalid_page_size", "Session page size must be positive")
        if self.cursor is not None:
            require_non_empty("cursor", self.cursor)


@dataclass(frozen=True, kw_only=True)
class SessionPage(WireRecord):
    items: tuple[SessionSummary, ...]
    next_cursor: str | None = None

    def _validate(self) -> None:
        keys = [item.key for item in self.items]
        if len(keys) != len(set(keys)):
            raise ValidationError("duplicate_session", "A page cannot repeat a session")
        if self.next_cursor is not None:
            require_non_empty("next_cursor", self.next_cursor)
