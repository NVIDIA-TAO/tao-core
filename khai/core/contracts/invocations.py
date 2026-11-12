# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private per-agent model history and resumable invocation position."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import AgentExchange, AgentTask, ExchangeKind
from khai.core.contracts.llm import (
    AgentModelConfig,
    Message,
    pending_tool_calls,
    require_continuation_binding,
)
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import ExchangeKey, InvocationKey
from khai.core.contracts.tools import ToolCall
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty, validate_timestamps


class AgentPhase(str, Enum):
    READY = "ready"
    AWAITING_MODEL = "awaiting_model"
    AWAITING_TOOLS = "awaiting_tools"
    AWAITING_INPUT = "awaiting_input"
    CLARIFICATION_REQUIRED = "clarification_required"
    COMPLETED = "completed"


@dataclass(frozen=True, kw_only=True)
class AgentCheckpoint(WireRecord):
    """Recovery position; a pending call never authorizes repeating a side effect."""

    active_agent: AgentRef
    phase: AgentPhase
    pending_calls: tuple[ToolCall, ...] = ()
    state: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def _validate(self) -> None:
        if self.phase is AgentPhase.AWAITING_TOOLS and not self.pending_calls:
            raise ValidationError("invalid_checkpoint", "Awaiting-tools checkpoints need pending calls")
        waiting = (AgentPhase.AWAITING_TOOLS, AgentPhase.AWAITING_INPUT)
        if self.pending_calls and self.phase not in waiting:
            raise ValidationError("invalid_checkpoint", "Only waiting checkpoints may retain pending calls")
        ids = [call.call_id for call in self.pending_calls]
        if len(ids) != len(set(ids)):
            raise ValidationError("duplicate_tool_call", "Checkpoint call IDs must be unique")


@dataclass(frozen=True, kw_only=True)
class CompletionRef(WireRecord):
    """Persisted outcome reference; it does not assert successful delivery."""

    exchange: ExchangeKey | None = None
    event_id: str | None = None

    def _validate(self) -> None:
        if (self.exchange is None) == (self.event_id is None):
            raise ValidationError("invalid_completion", "Completion needs exactly one outcome reference")
        if self.event_id is not None:
            require_non_empty("event_id", self.event_id)


@dataclass(frozen=True, kw_only=True)
class InvocationState(WireRecord):
    """One agent invocation with private history; never a user-facing transcript.

    Checkpoints are mandatory even for pending tools. They record recovery
    position, not permission to retry uncertain external effects. request_id is
    the initiating user turn; task_id survives later clarification turns.
    """

    key: InvocationKey
    request_id: str
    task_id: str
    task: AgentTask
    model: AgentModelConfig
    checkpoint: AgentCheckpoint
    version: int = 0
    messages: tuple[Message, ...] = ()
    parent: InvocationKey | None = None
    clarification: ExchangeKey | None = None
    previous: InvocationKey | None = None
    handling: ExchangeKey | None = None
    completion: CompletionRef | None = None
    created_at: str | None = None
    updated_at: str | None = None

    @property
    def agent(self) -> AgentRef:
        """Return the exact definition identity to restore for this invocation."""
        return self.checkpoint.active_agent

    def _validate(self) -> None:
        require_non_empty("request_id", self.request_id)
        require_non_empty("task_id", self.task_id)
        if self.version < 0:
            raise ValidationError("invalid_invocation_version", "Invocation version cannot be negative")
        validate_timestamps(self.created_at, self.updated_at)
        if self.checkpoint.pending_calls != pending_tool_calls(self.messages):
            raise ValidationError("invalid_checkpoint", "Checkpoint must match unresolved invocation calls")
        require_continuation_binding(self.messages, self.model.model)
        if self.parent is not None:
            if self.parent.session != self.key.session or self.parent == self.key:
                raise ValidationError("invalid_parent", "Parent must be another invocation in this session")
        needs_clarification = self.checkpoint.phase is AgentPhase.CLARIFICATION_REQUIRED
        if needs_clarification != (self.clarification is not None):
            raise ValidationError(
                "invalid_clarification", "Terminal clarification needs its exchange reference"
            )
        if self.clarification is not None and self.clarification.session != self.key.session:
            raise ValidationError("invalid_clarification", "Clarification belongs to another session")
        if self.previous is not None:
            if (
                self.previous.session != self.key.session
                or self.previous == self.key
                or self.previous == self.parent
            ):
                raise ValidationError(
                    "invalid_previous", "Previous must identify another invocation in this session"
                )
        if self.handling is not None:
            if self.handling.session != self.key.session or self.is_terminal:
                raise ValidationError("invalid_handling", "Active clarification must belong to this session")
        if (self.checkpoint.phase is AgentPhase.COMPLETED) != (self.completion is not None):
            raise ValidationError("invalid_completion", "Completed invocations need their outcome reference")
        if self.completion is not None and self.completion.exchange is not None:
            if self.completion.exchange.session != self.key.session:
                raise ValidationError("invalid_completion", "Completion belongs to another session")

    @property
    def is_terminal(self) -> bool:
        """Finished invocations are inspected or linked, never resumed for user clarification."""
        return self.checkpoint.phase in (AgentPhase.COMPLETED, AgentPhase.CLARIFICATION_REQUIRED)

    def require_clarification_exchange(self, exchange: AgentExchange) -> None:
        """Verify the terminal clarification outcome against its immutable exchange."""
        if self.clarification != exchange.key or exchange.sender != self.key:
            raise ValidationError(
                "invalid_clarification", "Exchange does not match this invocation's outcome"
            )
        if (exchange.request_id, exchange.task_id, exchange.kind) != (
            self.request_id,
            self.task_id,
            ExchangeKind.CLARIFICATION_REQUEST,
        ):
            raise ValidationError(
                "invalid_clarification", "Expected the original correlated clarification request"
            )

    def require_reinvocation_of(self, previous: "InvocationState") -> None:
        """Validate a new linked invocation after the gateway updates a structured task.

        On first creation, private history is empty and phase is READY. The new
        context is built from the updated task, not the previous tool transcript.
        Updated input or a structured confirmation is permitted; loaded exchange
        and answer guards validate causation separately. Domain validation checks
        Intent/answer contents before this task is admitted.
        """
        if self.previous != previous.key or not previous.clarification:
            raise ValidationError("invalid_reinvocation", "Expected a linked terminal clarification outcome")
        if previous.checkpoint.phase is not AgentPhase.CLARIFICATION_REQUIRED:
            raise ValidationError("invalid_reinvocation", "Previous invocation did not request clarification")
        if (self.agent, self.parent, self.task_id) != (
            previous.agent,
            previous.parent,
            previous.task_id,
        ):
            raise ValidationError("invalid_reinvocation", "Agent, parent and task correlation must match")
        if self.task.name != previous.task.name:
            raise ValidationError("invalid_reinvocation", "Follow-up must retain the original task kind")
        if self.task.input == previous.task.input and self.task.clarification_response is None:
            raise ValidationError("stale_task", "Reinvocation needs the updated structured task")
        if self.version == 0 and (self.messages or self.checkpoint.phase is not AgentPhase.READY):
            raise ValidationError(
                "invalid_reinvocation", "Create a fresh READY invocation before building context"
            )

    def require_transition_from(self, stored: "InvocationState") -> None:
        """Validate an optimistic update before a provider assigns its next version.

        A terminal outcome is immutable. Clarification is followed by a new
        linked invocation, never a READY update of the finished invocation.
        """
        if self.key != stored.key or self.version != stored.version:
            raise ValidationError(
                "invalid_invocation_update", "Update must match stored identity and version"
            )
        identity = (
            self.request_id,
            self.task_id,
            self.task,
            self.model,
            self.agent,
            self.parent,
            self.previous,
        )
        expected = (
            stored.request_id,
            stored.task_id,
            stored.task,
            stored.model,
            stored.agent,
            stored.parent,
            stored.previous,
        )
        if identity != expected:
            raise ValidationError("invocation_binding_changed", "Changed bindings require a new invocation")
        if stored.is_terminal and self != stored:
            raise ValidationError(
                "terminal_invocation", "A finished invocation cannot be reopened or rewritten"
            )

    def require_handled_exchange(self, exchange: AgentExchange) -> None:
        """Restore the exact inbound clarification the gateway is handling for the user."""
        if self.handling != exchange.key or exchange.recipient != self.key:
            raise ValidationError(
                "invalid_handling", "Exchange does not match the active inbound clarification"
            )
        if exchange.task_id != self.task_id or exchange.kind is not ExchangeKind.CLARIFICATION_REQUEST:
            raise ValidationError(
                "invalid_handling", "Expected the original correlated clarification request"
            )

    def require_completion_outcome(self, outcome: AgentExchange | HarnessEvent) -> None:
        """Verify a loaded outcome; public events also need the authorized UserTurnContext.

        A matching reference proves correlation, not delivery. Concrete stores
        persist the outcome and delivery intent with the completion transition.
        """
        if self.completion is None:
            raise ValidationError("missing_completion", "Invocation has no completion reference")
        if isinstance(outcome, AgentExchange):
            if (
                self.completion.exchange != outcome.key
                or outcome.sender != self.key
                or outcome.task_id != self.task_id
                or outcome.request_id != self.request_id
                or outcome.kind not in (ExchangeKind.RESULT, ExchangeKind.ERROR)
                or outcome.recipient != self.parent
            ):
                raise ValidationError("invalid_completion", "Internal completion does not match its outcome")
            return
        if (
            self.completion.event_id != outcome.event_id
            or outcome.session != self.key.session
            or outcome.invocation != self.key
            or outcome.task_id != self.task_id
            or outcome.agent != self.agent.name
            or outcome.audience is not EventAudience.USER
            or outcome.kind
            not in (HarnessEventKind.OUTPUT, HarnessEventKind.ERROR, HarnessEventKind.CANCELLED)
        ):
            raise ValidationError(
                "invalid_completion", "Gateway completion does not match its public outcome"
            )


@dataclass(frozen=True, kw_only=True)
class UserTurnContext:
    """Source/user turn loaded under configured scope policy; not a user identity proof."""

    invocation: InvocationState
    request: UserRequest


@dataclass(frozen=True, kw_only=True)
class ExchangeParticipants:
    """Authorized snapshots loaded by a router; not a serialized identity assertion."""

    sender: InvocationState
    recipient: InvocationState
