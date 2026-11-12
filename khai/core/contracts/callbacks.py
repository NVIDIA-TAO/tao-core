# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic execution callbacks, separate from agent-authored conversation."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.scope import SessionKey
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_non_empty, require_utc


@dataclass(frozen=True, kw_only=True)
class ExecutionRef(WireRecord):
    """Plan → Project → Run → Job correlation; no agent invocation is invented for a controller."""

    plan_id: str
    project_id: str | None = None
    run_id: str | None = None
    job_id: str | None = None

    def _validate(self) -> None:
        for name in ("plan_id", "project_id", "run_id", "job_id"):
            value = getattr(self, name)
            if value is not None:
                require_non_empty(name, value)
        if self.run_id is not None and self.project_id is None:
            raise ValidationError("invalid_execution_ref", "A Run requires its Project reference")
        if self.job_id is not None and self.run_id is None:
            raise ValidationError("invalid_execution_ref", "A Job requires its Run reference")


class CallbackKind(str, Enum):
    STATUS = "status"
    COMMAND_RESULT = "command_result"
    RESULT_AVAILABLE = "result_available"


@dataclass(frozen=True, kw_only=True)
class StatusCallback(WireRecord):
    """Machine-readable progress/command/result availability, delivered directly to the app.

    The producer is an authorized deterministic component, not an LLM response.
    Conversation and result explanations still pass through the user gateway.
    The host allocates sequence from the same per-session counter as HarnessEvent,
    across producers and executions. Retries preserve persisted event_id/sequence;
    worker/Run event counters remain independent upstream identities.
    """

    event_id: str
    request_id: str
    task_id: str
    session: SessionKey
    execution: ExecutionRef
    source_component: str
    sequence: int
    time: str
    kind: CallbackKind
    status: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    artifacts: tuple[ArtifactRef, ...] = ()
    command_id: str | None = None
    error: ErrorInfo | None = None

    def _validate(self) -> None:
        for name in ("event_id", "request_id", "task_id", "source_component", "status"):
            require_non_empty(name, getattr(self, name))
        require_utc("time", self.time)
        if self.sequence <= 0:
            raise ValidationError("invalid_sequence", "Callback sequence starts at one")
        if self.command_id is not None:
            require_non_empty("command_id", self.command_id)
        if self.kind is CallbackKind.COMMAND_RESULT and self.command_id is None:
            raise ValidationError("missing_command", "Command result requires command correlation")
