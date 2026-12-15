# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared curated knowledge and bounded scoped retrieval, separate from session memory."""

import math
from dataclasses import dataclass, field

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.retrieval import (
    DEFAULT_RETRIEVAL_LIMIT,
    CitationLocation,
    RetrievalProvenance,
    require_filter_values,
    require_retrieval_limit,
)
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import CapabilityError, ValidationError
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class KnowledgeRef(WireRecord):
    """Immutable knowledge identity within an owned collection/publication snapshot."""

    knowledge_id: str
    scope: AccessScope
    collection: str
    snapshot: str
    version: str

    def _validate(self) -> None:
        for name in ("knowledge_id", "collection", "snapshot", "version"):
            require_non_empty(name, getattr(self, name))


@dataclass(frozen=True, kw_only=True)
class KnowledgeRecord(WireRecord):
    """Prepared, reviewed source chunk; parsing/publication approval occur outside core.

    approved_by is attribution, not authenticated approval or authorization.
    The ingestion application/provider validates publication policy and excludes
    private histories or provider replay state; these text fields do not inspect
    content or turn arbitrary prose into executable capabilities.
    """

    ref: KnowledgeRef
    content: str = field(repr=False)
    provenance: RetrievalProvenance
    approved_by: str
    task: str | None = None
    model: str | None = None
    stage: str | None = None
    citation: CitationLocation | None = None

    def _validate(self) -> None:
        require_non_empty("content", self.content)
        require_non_empty("approved_by", self.approved_by)
        for name in ("task", "model", "stage"):
            value = getattr(self, name)
            if value is not None:
                require_non_empty(name, value)


@dataclass(frozen=True, kw_only=True)
class EvidenceChunk(WireRecord):
    """Retrieved approved record with exact snapshot/version and original-source provenance."""

    record: KnowledgeRecord


@dataclass(frozen=True, kw_only=True)
class KnowledgeQuery(WireRecord):
    """Explicit scoped retrieval policy; providers enforce publication and access policy.

    Collections must be named explicitly. Empty snapshot/source-version filters
    allow any within that collection; configured callers pin them when required.
    Optional task/model/stage values are exact filters, not model-selected access.
    """

    session: SessionKey
    text: str = field(repr=False)
    collections: tuple[str, ...]
    snapshots: tuple[str, ...] = ()
    source_versions: tuple[str, ...] = ()
    task: str | None = None
    model: str | None = None
    stage: str | None = None
    limit: int = DEFAULT_RETRIEVAL_LIMIT
    # A caller's floor on semantic closeness: with it, the query finds nothing unless at least one
    # passage's cosine similarity reaches it (keyword-only matches are then not evidence).
    min_similarity: float | None = None

    def _validate(self) -> None:
        require_non_empty("text", self.text)
        require_retrieval_limit(self.limit)
        if self.min_similarity is not None and (
            type(self.min_similarity) not in (int, float)
            or not math.isfinite(self.min_similarity)
            or not -1 <= self.min_similarity <= 1
        ):
            raise ValidationError("invalid_similarity_floor", "Similarity floor must be between -1 and 1")
        if not self.collections:
            raise ValidationError("missing_knowledge_collection", "Knowledge queries must name a collection")
        for name in ("collections", "snapshots", "source_versions"):
            require_filter_values(name, getattr(self, name))
        for name in ("task", "model", "stage"):
            value = getattr(self, name)
            if value is not None:
                require_non_empty(name, value)

    def accepts(self, item: EvidenceChunk) -> bool:
        """Check exact metadata/scope filters, not keyword relevance or authenticated approval."""
        if not isinstance(item, EvidenceChunk):
            raise ValidationError("invalid_evidence_chunk", "Expected a typed evidence chunk")
        record = item.record
        if record.ref.scope != self.session.scope or record.ref.collection not in self.collections:
            return False
        if self.snapshots and record.ref.snapshot not in self.snapshots:
            return False
        if self.source_versions and record.provenance.source_version not in self.source_versions:
            return False
        return all(
            getattr(self, name) is None or getattr(record, name) == getattr(self, name)
            for name in ("task", "model", "stage")
        )

    def require_matches(self, item: EvidenceChunk) -> None:
        """Reject evidence outside the caller's exact configured retrieval boundary."""
        if not self.accepts(item):
            raise CapabilityError(
                "knowledge_query_mismatch", "Knowledge chunk does not match the scoped query"
            )
