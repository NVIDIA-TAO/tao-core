# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harness diagnostics and explicitly gated user events, distinct from Run lifecycle events."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.scope import InvocationKey, SessionKey
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_non_empty, require_utc


class HarnessEventKind(str, Enum):
    TURN_STARTED = "turn_started"
    LLM_TURN = "llm_turn"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    HANDOFF = "handoff"
    NEEDS_INPUT = "needs_input"
    OUTPUT = "output"
    ERROR = "error"
    CANCELLED = "cancelled"


class EventAudience(str, Enum):
    INTERNAL = "internal"
    USER = "user"


@dataclass(frozen=True, kw_only=True)
class HarnessEvent(WireRecord):
    """Event ordered with StatusCallback in one durable session delivery stream.

    request_id names the triggering user turn, task_id the continuing task.
    The host allocates event_id/sequence once; replays preserve both values.
    """

    event_id: str
    request_id: str
    task_id: str
    session: SessionKey
    agent: str
    sequence: int
    time: str
    kind: HarnessEventKind
    payload: Mapping[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None
    invocation: InvocationKey | None = None
    audience: EventAudience = EventAudience.INTERNAL

    def _validate(self) -> None:
        for name in ("event_id", "request_id", "task_id", "agent"):
            require_non_empty(name, getattr(self, name))
        if self.sequence <= 0:
            raise ValidationError("invalid_sequence", "Event sequence starts at one")
        require_utc("time", self.time)
        if (self.kind is HarnessEventKind.ERROR) != (self.error is not None):
            raise ValidationError("invalid_event", "Only error events require ErrorInfo")
        if self.invocation is not None and self.invocation.session != self.session:
            raise ValidationError("invalid_event_scope", "Event invocation belongs to another session")
        if self.audience is EventAudience.USER and self.invocation is None:
            raise ValidationError("missing_event_source", "Public events need an invocation reference")
