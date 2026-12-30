# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic knowledge publication contract; core owns no database or ingestion workflow."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.knowledge_collections import (
    CollectionHead,
    CollectionKey,
    CollectionReceipt,
    SnapshotKey,
    SnapshotSpec,
    SnapshotState,
)

__all__ = ["KnowledgeCollectionPort"]


@runtime_checkable
class KnowledgeCollectionPort(Protocol):
    """Manage scoped staged builds and atomically publish complete retrieval snapshots.

    Providers enforce configured scope on every operation, use durable CAS generations,
    and never expose partial builds. Source acquisition and publication approval remain
    application policy. Publication cannot change tools, catalog configuration or user
    permissions. Cancellation never means a publication is known not to have committed;
    retry the same operation identity to recover its original receipt.

    A managed KnowledgePort query resolves explicit snapshot and source-version
    selections before relevance/metadata filtering. Every requested value must exist
    in at least one selected collection and eligible published snapshot; values within
    a filter are alternatives, not a collection-by-value Cartesian product. Reject an
    unavailable requested value even when another value matches. Empty snapshot
    filters select each collection's current head. This managed-publication contract
    does not change selection semantics of existing standalone KnowledgePort providers.
    """

    async def begin(self, spec: SnapshotSpec) -> SnapshotState:
        """Create a BUILDING snapshot, or return the identical existing build.

        A changed specification for an existing key conflicts. Stage prepared records
        through KnowledgePort.ingest; identical existing record retries may succeed
        after publication, but no record may change or be added after publication.
        Interrupted building/indexing remains resumable and invisible to retrieval.
        """
        ...

    async def get_snapshot(self, key: SnapshotKey) -> SnapshotState | None:
        """Return the exact scoped build, including retired state; None means absent."""
        ...

    async def get_head(self, key: CollectionKey) -> CollectionHead:
        """Return the collection head; an uncreated collection has generation zero."""
        ...

    async def publish(
        self, key: SnapshotKey, *, operation_id: str, expected_generation: int
    ) -> CollectionReceipt:
        """Publish a complete BUILDING snapshot in one durable transaction.

        Check the declared count and canonical record manifest, index completeness
        and exact embedding space. Compare the collection generation (not only its
        current snapshot), then publish, advance the head/generation and save the
        receipt atomically. Any failed check leaves the prior head intact. Older
        published snapshots remain explicitly retrievable until retired.

        An identical scoped operation_id/action/key/expected_generation retry returns
        the ORIGINAL receipt before CAS checks. Reusing the identity with different
        input conflicts. A new publication operation cannot republish an already
        published/retired snapshot or silently reset its immutable build state.
        """
        ...

    async def retire(
        self, key: SnapshotKey, *, operation_id: str, expected_generation: int
    ) -> CollectionReceipt:
        """Retire a PUBLISHED snapshot atomically, without deleting source/index data.

        Check the expected generation; mark retired and increment it even when this
        is not the current snapshot. Clear the current pointer if it names this
        snapshot. Save the receipt with the transition, with the same idempotency
        rules as publish. New retrieval must reject retired pins explicitly. Reads
        already started against a consistent earlier snapshot may complete.
        """
        ...

    async def restore(
        self, key: SnapshotKey, *, operation_id: str, expected_generation: int
    ) -> CollectionReceipt:
        """Make an earlier PUBLISHED snapshot current again (rollback) in one durable transaction.

        Check the expected generation and increment it. Refuse a BUILDING, RETIRED or
        missing snapshot, the snapshot that is already current, and one whose embedding
        space is not the configured one. Same idempotency rules as publish.
        """
        ...
