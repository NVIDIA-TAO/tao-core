# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared curated-knowledge publication and retrieval; no parsing/index implementation."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef


@runtime_checkable
class KnowledgePort(Protocol):
    """Providers validate configured publication/access policy; approval labels are evidence."""

    async def ingest(self, record: KnowledgeRecord) -> KnowledgeRef:
        """Persist a prepared, validated record in its declared collection/snapshot.

        Identical reference/payload retries are idempotent; changed payloads for
        that reference raise ConflictError. Parsing, chunking and approval are
        application workflows. Verify approval/source policy; nonempty approved_by
        is not authenticated approval. Ingestion applications populate prepared
        snapshots before binding them for retrieval; this port does not define
        atomic multi-record publication, a current-snapshot pointer or retirement.
        Exclude private invocation histories, provider continuation and secrets
        under ingestion policy; record text cannot establish this by itself.
        """
        ...

    async def retrieve(self, query: KnowledgeQuery) -> tuple[EvidenceChunk, ...]:
        """Return at most query.limit unique approved records matching require_matches.

        Enforce configured scope and publication policy before retrieval; retain
        exact collection/snapshot/source versions and provenance in each result.
        Declare keyword/metadata relevance and deterministic ordering. Empty
        results are an empty tuple. Pinned snapshot/source-version filters select
        any matching named value; a provider distinguishes an unavailable pinned
        selection from available evidence with no relevance/metadata matches.
        Never silently replace a requested version. Indexes remain rebuildable;
        stored source artifacts and structured catalog/tool schemas stay separate.
        Propagate cancellation and safe typed errors. Retrieval never authorizes
        tool registration, plan compilation or execution.
        """
        ...
