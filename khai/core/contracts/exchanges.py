# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed internal tasks, results and clarification exchanges; no user output channel."""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.scope import ExchangeKey, InvocationKey
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_non_empty, require_utc

if TYPE_CHECKING:
    from khai.core.contracts.invocations import InvocationState
    from khai.core.contracts.requests import UserRequest


@dataclass(frozen=True, kw_only=True)
class ClarificationResponse(WireRecord):
    values: Mapping[str, Any]

    def _validate(self) -> None:
        if not self.values:
            raise ValidationError("empty_clarification", "A clarification response needs structured values")


@dataclass(frozen=True, kw_only=True)
class AgentTask(WireRecord):
    """Named task with domain-owned structured input, rather than a shared conversation."""

    name: str
    input: Mapping[str, Any] = field(default_factory=dict)
    clarification_response: ClarificationResponse | None = None

    def _validate(self) -> None:
        require_non_empty("name", self.name)


@dataclass(frozen=True, kw_only=True)
class AgentResult(WireRecord):
    output: Mapping[str, Any]
    artifacts: tuple[ArtifactRef, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ClarificationRequest(WireRecord):
    question: str
    requested_fields: tuple[str, ...] = ()

    def _validate(self) -> None:
        require_non_empty("question", self.question)
        for name in self.requested_fields:
            require_non_empty("requested_fields", name)
        if len(self.requested_fields) != len(set(self.requested_fields)):
            raise ValidationError("duplicate_field", "Requested clarification fields must be unique")


class ExchangeKind(str, Enum):
    TASK = "task"
    RESULT = "result"
    CLARIFICATION_REQUEST = "clarification_request"
    ERROR = "error"


@dataclass(frozen=True, kw_only=True)
class AgentExchange(WireRecord):
    """Exactly one typed body, addressed between invocations in one session.

    References alone do not authorize delivery. A router loads and authorizes
    both participants and calls require_reply_to for replies before committing
    the exchange and waking the intended invocation.
    """

    key: ExchangeKey
    request_id: str
    task_id: str
    sender: InvocationKey
    recipient: InvocationKey
    time: str
    task: AgentTask | None = None
    result: AgentResult | None = None
    clarification_request: ClarificationRequest | None = None
    error: ErrorInfo | None = None
    reply_to: ExchangeKey | None = None
    caused_by: ExchangeKey | None = None

    @property
    def kind(self) -> ExchangeKind:
        """Derive the kind from the sole body, avoiding a second conflicting discriminator."""
        for kind in ExchangeKind:
            if getattr(self, kind.value) is not None:
                return kind
        raise ValidationError("missing_exchange_body", "Exchange needs a typed body")

    def _validate(self) -> None:
        require_non_empty("request_id", self.request_id)
        require_non_empty("task_id", self.task_id)
        require_utc("time", self.time)
        if sum(getattr(self, kind.value) is not None for kind in ExchangeKind) != 1:
            raise ValidationError("invalid_exchange_body", "Exchange needs exactly one typed body")
        if self.sender == self.recipient:
            raise ValidationError("invalid_exchange_route", "An exchange needs two distinct invocations")
        references = (self.sender.session, self.recipient.session)
        if any(session != self.key.session for session in references):
            raise ValidationError("invalid_exchange_scope", "All exchange participants must share a session")
        if self.kind is ExchangeKind.TASK:
            if self.reply_to is not None:
                raise ValidationError("invalid_reply", "Task assignments start a new exchange")
        elif self.reply_to is None:
            raise ValidationError("missing_reply", "Internal outcomes and clarification need a correlation")
        if self.caused_by is not None:
            if (
                self.kind is not ExchangeKind.TASK
                or self.caused_by.session != self.key.session
                or self.caused_by == self.key
            ):
                raise ValidationError("invalid_cause", "Only a new task can follow another scoped exchange")
            if self.task.clarification_response is None:
                raise ValidationError(
                    "missing_answer", "Follow-up task needs the structured clarification response"
                )
        if self.reply_to is not None:
            if self.reply_to.session != self.key.session or self.reply_to == self.key:
                raise ValidationError(
                    "invalid_reply", "Reply must reference another exchange in this session"
                )

    def require_reply_to(self, original: "AgentExchange") -> None:
        """Verify correlation, direction and reply kind against the loaded original."""
        if (self.reply_to, self.request_id, self.task_id) != (
            original.key,
            original.request_id,
            original.task_id,
        ):
            raise ValidationError("invalid_reply", "Reply correlation does not match the original exchange")
        if self.sender != original.recipient or self.recipient != original.sender:
            raise ValidationError("invalid_reply_route", "Reply must reverse the original route")
        allowed = {
            (ExchangeKind.TASK, ExchangeKind.RESULT),
            (ExchangeKind.TASK, ExchangeKind.CLARIFICATION_REQUEST),
            (ExchangeKind.TASK, ExchangeKind.ERROR),
        }
        if (original.kind, self.kind) not in allowed:
            raise ValidationError("invalid_reply_kind", "Reply kind is not valid for this exchange")

    def require_follow_up_to(self, original: "AgentExchange", recipient: "InvocationState") -> None:
        """Check Intake's new task caused by an earlier terminal clarification."""
        if self.caused_by != original.key or self.task_id != original.task_id:
            raise ValidationError("invalid_cause", "Task correlation does not match the clarification")
        if original.kind is not ExchangeKind.CLARIFICATION_REQUEST or self.kind is not ExchangeKind.TASK:
            raise ValidationError("invalid_cause", "Expected a task following a clarification outcome")
        if self.sender != original.recipient or self.recipient == original.sender:
            raise ValidationError(
                "invalid_follow_up_route", "Gateway must invoke a new recipient, not resume the old one"
            )
        if (
            recipient.key != self.recipient
            or recipient.previous != original.sender
            or recipient.task != self.task
            or recipient.task_id != self.task_id
            or recipient.request_id != self.request_id
        ):
            raise ValidationError(
                "invalid_follow_up", "New task must match the linked recipient and previous source"
            )
        response = self.task.clarification_response
        if response is None:
            raise ValidationError(
                "missing_answer", "Follow-up task needs the structured clarification response"
            )
        required = set(original.clarification_request.requested_fields)
        if required - set(response.values):
            raise ValidationError("incomplete_clarification", "Task omits requested clarification fields")

    def require_answer_request(self, request: "UserRequest") -> None:
        """Bind a clarification-driven task to the authorized, persisted user answer."""
        if self.caused_by is None or self.kind is not ExchangeKind.TASK:
            raise ValidationError("invalid_answer", "Expected a clarification-driven task")
        if (request.session, request.task_id, request.request_id, request.reply_to) != (
            self.key.session,
            self.task_id,
            self.request_id,
            self.caused_by,
        ):
            raise ValidationError("invalid_answer", "User answer does not match the new task and question")
