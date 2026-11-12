# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic whole-record evidence packing against a complete request count."""

import json
from dataclasses import dataclass, field, replace

from khai.core.contracts.knowledge import EvidenceChunk
from khai.core.contracts.llm import LLMRequest, Message, Role
from khai.core.contracts.memory import MemoryItem
from khai.core.contracts.scope import SessionKey
from khai.core.errors import BudgetExceeded, CapabilityError, ValidationError
from khai.core.llm.context import TokenCounter as TokenCounter
from khai.core.validation import require_non_empty
from khai.harness.context.estimation import EstimatedTokenCounter


@dataclass(frozen=True, kw_only=True)
class ContextEvidence:
    """Caller-authorized retrieval data with source/version and target binding.

    This local packing record is not an ingestion/index schema or proof of
    authorization. The caller loads evidence under its retrieval access policy.
    It contains no provider continuation or private history from another agent.
    """

    authorized_session: SessionKey
    evidence_id: str
    source_ref: str
    source_version: str
    content: str = field(repr=False)
    record: MemoryItem | EvidenceChunk | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.authorized_session, SessionKey):
            raise ValidationError("invalid_evidence", "Evidence requires its authorized target session")
        for name in ("evidence_id", "source_ref", "source_version", "content"):
            require_non_empty(name, getattr(self, name))
        if self.record is not None:
            if not isinstance(self.record, (MemoryItem, EvidenceChunk)):
                raise ValidationError(
                    "invalid_evidence", "Retrieved evidence needs its typed source record"
                )
            record = self.record.record
            if (self.content, self.source_ref, self.source_version) != (
                record.content,
                record.provenance.source_id,
                record.provenance.source_version,
            ):
                raise ValidationError(
                    "evidence_source_mismatch", "Evidence must preserve its source content and version"
                )
            scope = record.ref.session.scope if isinstance(self.record, MemoryItem) else record.ref.scope
            if scope != self.authorized_session.scope:
                raise CapabilityError(
                    "evidence_scope_mismatch", "Evidence source belongs to another scope"
                )
            if isinstance(self.record, MemoryItem) and record.ref.session != self.authorized_session:
                if not record.shared_across_sessions:
                    raise CapabilityError(
                        "memory_not_shared", "Memory source is not shared across sessions"
                    )

    def as_message(self) -> Message:
        """Keep retrieved text in a data role and retain its citation provenance."""
        payload = {
            "kind": "retrieved_evidence",
            "evidence_id": self.evidence_id,
            "source_ref": self.source_ref,
            "source_version": self.source_version,
            "content": self.content,
        }
        if self.record is not None:
            metadata = self.record.to_dict()
            metadata["record"].pop("content")
            payload["retrieval"] = metadata
        return Message(role=Role.USER, content=json.dumps(payload, sort_keys=True, ensure_ascii=False))


@dataclass(frozen=True, kw_only=True)
class PackingInput:
    request: LLMRequest
    evidence: tuple[ContextEvidence, ...]
    max_input_tokens: int
    history: tuple[tuple[Message, ...], ...] = ()


class ContextPacker:
    """Keep mandatory data intact and admit optional evidence in caller order."""

    def __init__(self, counter: TokenCounter | EstimatedTokenCounter) -> None:
        self._counter = counter

    def count(self, request: LLMRequest) -> int:
        """Validate the injected complete-request count for preparation diagnostics."""
        return self._count(request)

    def pack(self, context: PackingInput) -> LLMRequest:
        """Skip oversized evidence whole, recounting each complete candidate request."""
        if type(context.max_input_tokens) is not int or context.max_input_tokens < 0:
            raise ValidationError(
                "invalid_context_budget", "Input capacity must be a nonnegative integer"
            )
        mandatory_tokens = self._count(context.request)
        if mandatory_tokens > context.max_input_tokens:
            raise BudgetExceeded(
                "context_budget_exceeded",
                "Mandatory context exceeds the configured model input capacity",
                {"input_tokens": mandatory_tokens, "max_input_tokens": context.max_input_tokens},
            )
        request = context.request
        history: list[Message] = []
        # Admit a contiguous recent window; each prior public exchange remains
        # whole and in its original chronological position.
        for exchange in reversed(context.history):
            candidate = replace(
                context.request,
                messages=(
                    context.request.messages[0],
                    *exchange,
                    *history,
                    *context.request.messages[1:],
                ),
            )
            if self._count(candidate) > context.max_input_tokens:
                break
            history[:0] = exchange
            request = candidate
        history_request = request
        packed: list[Message] = []
        for evidence in context.evidence:
            evidence_message = evidence.as_message()
            candidate = replace(
                history_request,
                messages=(
                    history_request.messages[0],
                    *packed,
                    evidence_message,
                    *history_request.messages[1:],
                ),
            )
            if self._count(candidate) <= context.max_input_tokens:
                packed.append(evidence_message)
                request = candidate
        return request

    def _count(self, request: LLMRequest) -> int:
        count = self._counter.count(request)
        if type(count) is not int or count <= 0:
            raise ValidationError(
                "invalid_token_count", "A complete model request needs a positive integer count"
            )
        return count
