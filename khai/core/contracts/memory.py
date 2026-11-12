# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped user/session memory, distinct from public transcripts and curated knowledge."""

from dataclasses import dataclass, field

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.retrieval import (
    DEFAULT_RETRIEVAL_LIMIT,
    RetrievalProvenance,
    require_filter_values,
    require_retrieval_limit,
)
from khai.core.contracts.scope import SessionKey
from khai.core.errors import CapabilityError, ValidationError
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class MemoryRef(WireRecord):
    """Immutable record identity/version bound to its originating conversation."""

    memory_id: str
    session: SessionKey
    version: str

    def _validate(self) -> None:
        require_non_empty("memory_id", self.memory_id)
        require_non_empty("version", self.version)


@dataclass(frozen=True, kw_only=True)
class MemoryRecord(WireRecord):
    """Prepared remembered context; callers govern consent and permitted content.

    No transcript or private invocation history is ingested automatically. Text
    and attribution cannot establish that content is appropriate to remember.
    Cross-session sharing is opt-in and never crosses the owning AccessScope.
    """

    ref: MemoryRef
    content: str = field(repr=False)
    provenance: RetrievalProvenance
    shared_across_sessions: bool = False
    kind: str = "summary"

    def _validate(self) -> None:
        require_non_empty("content", self.content)
        require_non_empty("kind", self.kind)


@dataclass(frozen=True, kw_only=True)
class MemoryItem(WireRecord):
    """Retrieved memory with its complete immutable reference and source evidence."""

    record: MemoryRecord


@dataclass(frozen=True, kw_only=True)
class MemoryQuery(WireRecord):
    """Trusted retrieval policy for a target conversation, not a permission grant.

    Empty kinds/source_versions filters allow any value within the scoped query.
    A provider applies its configured ownership/consent policy before returning
    records. Keyword matching and ordering belong to that provider, not accepts.
    """

    session: SessionKey
    text: str = field(repr=False)
    include_cross_session: bool = False
    limit: int = DEFAULT_RETRIEVAL_LIMIT
    kinds: tuple[str, ...] = ()
    source_versions: tuple[str, ...] = ()

    def _validate(self) -> None:
        require_non_empty("text", self.text)
        require_retrieval_limit(self.limit)
        require_filter_values("kinds", self.kinds)
        require_filter_values("source_versions", self.source_versions)

    def accepts(self, item: MemoryItem) -> bool:
        """Check scope/session sharing and exact filters, not keyword relevance or authorization."""
        if not isinstance(item, MemoryItem):
            raise ValidationError("invalid_memory_item", "Expected a typed memory item")
        record = item.record
        if record.ref.session.scope != self.session.scope:
            return False
        if record.ref.session != self.session:
            if not self.include_cross_session or not record.shared_across_sessions:
                return False
        return (not self.kinds or record.kind in self.kinds) and (
            not self.source_versions or record.provenance.source_version in self.source_versions
        )

    def require_matches(self, item: MemoryItem) -> None:
        """Reject provider evidence outside the exact configured retrieval boundary."""
        if not self.accepts(item):
            raise CapabilityError("memory_query_mismatch", "Memory item does not match the scoped query")
