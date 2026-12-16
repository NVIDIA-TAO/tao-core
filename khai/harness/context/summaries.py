# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local compaction policy and protected, source-bound summary checkpoints.

These are harness checkpoint records, not conversation messages or shared knowledge.
The original public transcript remains authoritative and is never replaced by a summary.
"""

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import Message, ModelRef, Role, pending_tool_calls
from khai.core.contracts.scope import SessionKey
from khai.core.contracts.sessions import ConversationMessage
from khai.core.errors import SchemaVersionError, ValidationError

_SHA256 = re.compile(r"[0-9a-f]{64}")


class SummaryKind(str, Enum):
    """The original source boundary; private exchanges never become public history."""

    HISTORY = "history"
    EXCHANGE = "exchange"


@dataclass(frozen=True, kw_only=True)
class CompactionPolicy:
    """Explicit limits for bounded summarization of older complete exchanges.

    Ratios refer to the model request's available input-token budget, after reserving
    output and safety tokens. Recent exchanges remain verbatim. Summarization calls
    have their own bounded count, output and timeout within the invocation deadline.
    ``max_source_tokens`` bounds one summary request's counted input, so a long history
    is summarized in batches rather than in one request near the model's capacity.
    """

    trigger_ratio: float = 0.8
    target_ratio: float = 0.6
    keep_recent_exchanges: int = 2
    max_output_tokens: int = 4096
    timeout_seconds: float = 120.0
    max_summary_calls: int = 4
    max_source_tokens: int = 65536

    def __post_init__(self) -> None:
        for name in ("trigger_ratio", "target_ratio", "timeout_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValidationError(
                    "invalid_compaction_policy",
                    "Compaction settings must be finite and positive",
                    {"field": name},
                )
            object.__setattr__(self, name, float(value))
        if not 0 < self.target_ratio < self.trigger_ratio <= 1:
            raise ValidationError(
                "invalid_compaction_policy", "Require 0 < target_ratio < trigger_ratio <= 1"
            )
        for name in (
            "keep_recent_exchanges",
            "max_output_tokens",
            "max_summary_calls",
            "max_source_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValidationError(
                    "invalid_compaction_policy",
                    "Compaction limits must be positive integers",
                    {"field": name},
                )


def digest_history(history: Sequence[ConversationMessage]) -> str:
    """Hash a typed transcript prefix, including message identities and source provenance."""
    if not isinstance(history, Sequence) or any(
        not isinstance(message, ConversationMessage) for message in history
    ):
        raise ValidationError("invalid_context_summary", "Summary sources must be transcript messages")
    return digest_messages(history)


def completed_history_boundaries(history: Sequence[ConversationMessage]) -> tuple[int, ...]:
    """Return end offsets before the first unanswered or mismatched public exchange.

    A user turn and all its correlated gateway replies form one exchange. A later
    reply cannot complete an earlier unanswered user turn. Offsets address original
    messages, including attachment-only messages; no filtering changes provenance.
    """
    if not isinstance(history, Sequence) or any(
        not isinstance(message, ConversationMessage) for message in history
    ):
        raise ValidationError("invalid_context_summary", "Summary sources must be transcript messages")
    ends: list[int] = []
    user: ConversationMessage | None = None
    answered = False
    for index, message in enumerate(history):
        if message.role is Role.USER:
            if user is not None:
                if not answered:
                    return tuple(ends)
                ends.append(index)
            user, answered = message, False
        elif user is None or (message.request_id, message.task_id) != (user.request_id, user.task_id):
            return tuple(ends)
        else:
            answered = True
    if user is not None and answered:
        ends.append(len(history))
    return tuple(ends)


def digest_messages(messages: Sequence[Message | ConversationMessage]) -> str:
    """Hash original typed messages including tool results, replay and source provenance."""
    if not isinstance(messages, Sequence) or any(
        not isinstance(message, (Message, ConversationMessage)) for message in messages
    ):
        raise ValidationError("invalid_context_summary", "Summary sources must be typed messages")
    encoded = json.dumps(
        [message.to_dict() for message in messages],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ContextSummary:
    """An untrusted generated synopsis bound to an exact history or exchange prefix.

    ``text`` is protected conversation data. ``to_dict`` is for checkpoint persistence,
    not telemetry/redaction. Source hashes detect accidental history changes; they
    neither authorize access nor establish that generated claims are true. ``skills`` (an
    exchange summary only) names the skills the summarized exchange loaded that the agent still
    needs: their reads follow the summary in each request.
    """

    session: SessionKey | None
    agent: AgentRef
    model: ModelRef
    config_fingerprint: str
    source_count: int
    source_digest: str
    source_message_ids: tuple[str, ...]
    text: str = field(repr=False)
    source_kind: SummaryKind = SummaryKind.HISTORY
    invocation_id: str | None = None
    skills: tuple[str, ...] = ()
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise SchemaVersionError(
                "unsupported_summary_schema", "Unsupported context summary schema version"
            )
        if self.session is not None and not isinstance(self.session, SessionKey):
            raise ValidationError("invalid_context_summary", "Summary session must be typed")
        for name, expected in (("agent", AgentRef), ("model", ModelRef)):
            if not isinstance(getattr(self, name), expected):
                raise ValidationError(
                    "invalid_context_summary",
                    "Summary binding must be a typed identity",
                    {"field": name},
                )
        for name in ("config_fingerprint", "text"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValidationError(
                    "invalid_context_summary", "Summary fields require non-empty text", {"field": name}
                )
        if type(self.source_count) is not int or self.source_count < 1:
            raise ValidationError("invalid_context_summary", "Summary needs a positive source count")
        if type(self.source_digest) is not str or _SHA256.fullmatch(self.source_digest) is None:
            raise ValidationError("invalid_context_summary", "Summary needs a lowercase SHA-256 digest")
        ids = self.source_message_ids
        if (
            type(ids) is not tuple
            or any(type(item) is not str or not item.strip() for item in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValidationError("invalid_context_summary", "Summary needs unique source message IDs")
        if type(self.source_kind) is not SummaryKind:
            raise ValidationError("invalid_context_summary", "Summary source kind must be typed")
        skills = self.skills
        if (
            type(skills) is not tuple
            or any(type(name) is not str or not name.strip() for name in skills)
            or len(set(skills)) != len(skills)
            or (skills and self.source_kind is not SummaryKind.EXCHANGE)
        ):
            raise ValidationError("invalid_context_summary", "Only exchange summaries name unique skills")
        if self.source_kind is SummaryKind.HISTORY:
            if self.session is None or self.invocation_id is not None or len(ids) != self.source_count:
                raise ValidationError(
                    "invalid_context_summary", "Public summaries need a session and source message IDs"
                )
        elif type(self.invocation_id) is not str or not self.invocation_id.strip() or ids:
            raise ValidationError(
                "invalid_context_summary", "Private summaries need an invocation ID and no public IDs"
            )

    def validate_source(
        self,
        history: Sequence[Message | ConversationMessage],
        session: SessionKey | None,
        agent: AgentRef,
        fingerprint: str,
        invocation_id: str | None = None,
        model: ModelRef | None = None,
    ) -> None:
        """Reject summaries from another scope, definition, or original transcript prefix."""
        if (self.session, self.agent, self.config_fingerprint) != (session, agent, fingerprint):
            raise ValidationError("invalid_context_summary", "Summary binding differs from this context")
        if self.invocation_id != invocation_id or (model is not None and self.model != model):
            raise ValidationError("invalid_context_summary", "Summary invocation or model differs")
        if not isinstance(history, Sequence) or len(history) < self.source_count:
            raise ValidationError("invalid_context_summary", "Summary source prefix is unavailable")
        prefix = history[: self.source_count]
        if digest_messages(prefix) != self.source_digest:
            raise ValidationError("invalid_context_summary", "Summary source prefix has changed")
        if self.source_kind is SummaryKind.HISTORY:
            if any(not isinstance(message, ConversationMessage) for message in prefix):
                raise ValidationError(
                    "invalid_context_summary", "Public summary requires public messages"
                )
            if tuple(message.message_id for message in prefix) != self.source_message_ids:
                raise ValidationError("invalid_context_summary", "Summary source IDs have changed")
            if self.source_count not in completed_history_boundaries(history):
                raise ValidationError(
                    "invalid_context_summary", "Summary must cover completed exchanges"
                )
            if any(
                message.source_invocation is not None and message.source_invocation.session != session
                for message in prefix
            ):
                raise ValidationError(
                    "invalid_context_summary", "Summary source belongs to another session"
                )
        else:
            if any(not isinstance(message, Message) for message in prefix):
                raise ValidationError(
                    "invalid_context_summary", "Private summary requires model messages"
                )
            if any(message.role not in (Role.ASSISTANT, Role.TOOL) for message in prefix):
                raise ValidationError(
                    "invalid_context_summary", "Instructions and task input cannot be summarized"
                )
            if any(message.continuation is not None or message.images for message in prefix):
                raise ValidationError(
                    "invalid_context_summary", "Replay or image content cannot be summarized"
                )
            if pending_tool_calls(tuple(prefix)):
                raise ValidationError(
                    "invalid_context_summary", "Pending tool calls cannot be summarized"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return detached JSON for protected checkpoint storage, including summary text."""
        return {
            "schema_version": self.schema_version,
            "session": self.session.to_dict() if self.session is not None else None,
            "agent": self.agent.to_dict(),
            "model": self.model.to_dict(),
            "config_fingerprint": self.config_fingerprint,
            "source_count": self.source_count,
            "source_digest": self.source_digest,
            "source_message_ids": list(self.source_message_ids),
            "text": self.text,
            "source_kind": self.source_kind.value,
            "invocation_id": self.invocation_id,
            **({"skills": list(self.skills)} if self.skills else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextSummary":
        """Restore schema one strictly; unknown fields and malformed identities are rejected."""
        if not isinstance(data, Mapping):
            raise ValidationError("invalid_context_summary", "Summary checkpoint must be an object")
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise SchemaVersionError(
                "unsupported_summary_schema", "Unsupported context summary schema version"
            )
        expected = {
            "schema_version",
            "session",
            "agent",
            "model",
            "config_fingerprint",
            "source_count",
            "source_digest",
            "source_message_ids",
            "text",
            "source_kind",
            "invocation_id",
        }
        if set(data) - {"skills"} != expected:
            raise ValidationError("invalid_context_summary", "Summary checkpoint fields do not match")
        if not isinstance(data["source_message_ids"], (list, tuple)):
            raise ValidationError("invalid_context_summary", "Summary message IDs must be an array")
        if not isinstance(data.get("skills", []), (list, tuple)):
            raise ValidationError("invalid_context_summary", "Summary skills must be an array")
        try:
            kind = SummaryKind(data["source_kind"])
        except (ValueError, TypeError):
            raise ValidationError("invalid_context_summary", "Unknown summary source kind") from None
        return cls(
            schema_version=data["schema_version"],
            session=SessionKey.from_dict(data["session"]) if data["session"] is not None else None,
            agent=AgentRef.from_dict(data["agent"]),
            model=ModelRef.from_dict(data["model"]),
            config_fingerprint=data["config_fingerprint"],
            source_count=data["source_count"],
            source_digest=data["source_digest"],
            source_message_ids=tuple(data["source_message_ids"]),
            text=data["text"],
            source_kind=kind,
            invocation_id=data["invocation_id"],
            skills=tuple(data.get("skills", ())),
        )
