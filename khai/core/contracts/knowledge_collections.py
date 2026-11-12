# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable knowledge build identities and atomic publication result contracts."""

import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.embeddings import EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeRecord
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ValidationError
from khai.core.validation import require_non_empty

__all__ = [
    "CollectionHead",
    "CollectionKey",
    "CollectionReceipt",
    "SnapshotKey",
    "SnapshotSpec",
    "SnapshotState",
    "SnapshotStatus",
    "knowledge_manifest_sha256",
]

_SHA256 = re.compile(r"[0-9a-f]{64}")


def _require_sha256(name: str, value: str) -> None:
    if _SHA256.fullmatch(value) is None:
        raise ValidationError("invalid_knowledge_digest", "Expected a lowercase SHA-256", {"field": name})


@dataclass(frozen=True, kw_only=True)
class CollectionKey(WireRecord):
    """Knowledge collection in a configured ownership partition, not an access grant."""

    scope: AccessScope
    collection: str

    def _validate(self) -> None:
        require_non_empty("collection", self.collection)


@dataclass(frozen=True, kw_only=True)
class SnapshotKey(WireRecord):
    """One immutable collection build identity, preserved after publication."""

    collection: CollectionKey
    snapshot: str

    def _validate(self) -> None:
        require_non_empty("snapshot", self.snapshot)

    def require_matches(self, record: KnowledgeRecord) -> None:
        """Reject records whose owner, collection or snapshot differs from this key."""
        if not isinstance(record, KnowledgeRecord):
            raise ValidationError("invalid_knowledge_record", "Expected a typed knowledge record")
        ref = record.ref
        if (
            ref.scope != self.collection.scope
            or ref.collection != self.collection.collection
            or ref.snapshot != self.snapshot
        ):
            raise CapabilityError(
                "knowledge_snapshot_mismatch", "Record belongs to another knowledge snapshot"
            )


def knowledge_manifest_sha256(records: Iterable[KnowledgeRecord]) -> str:
    """Hash the complete intended record set, including citations and provenance.

    Canonical form is a JSON array of ``to_dict`` records ordered by knowledge ID
    (then version), with sorted object keys, compact separators and unescaped UTF-8.
    One knowledge ID is allowed per snapshot. Records from different snapshots or
    ownership scopes cannot be combined. The empty array is a valid manifest.
    This hashes prepared records; it never replaces original-source checksums.
    """
    prepared = tuple(records)
    if any(not isinstance(record, KnowledgeRecord) for record in prepared):
        raise ValidationError("invalid_knowledge_record", "Expected typed knowledge records")
    if prepared:
        first = prepared[0].ref
        key = SnapshotKey(
            collection=CollectionKey(scope=first.scope, collection=first.collection), snapshot=first.snapshot
        )
        for record in prepared:
            key.require_matches(record)
    identities = [record.ref.knowledge_id for record in prepared]
    if len(set(identities)) != len(identities):
        raise ValidationError("duplicate_knowledge_id", "Snapshot knowledge IDs must be unique")
    ordered = sorted(prepared, key=lambda record: (record.ref.knowledge_id, record.ref.version))
    payload = json.dumps(
        [record.to_dict() for record in ordered],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, kw_only=True)
class SnapshotSpec(WireRecord):
    """Expected complete build; no staged prefix may satisfy publication.

    ``pipeline_fingerprint`` binds parser, chunker and index configurations. The
    manifest includes every intended prepared record; embedding completeness is
    checked separately by the provider against the declared embedding space.
    """

    key: SnapshotKey
    embedding_space: EmbeddingSpace
    pipeline_fingerprint: str
    expected_record_count: int
    expected_manifest_sha256: str

    def _validate(self) -> None:
        _require_sha256("pipeline_fingerprint", self.pipeline_fingerprint)
        _require_sha256("expected_manifest_sha256", self.expected_manifest_sha256)
        if self.expected_record_count < 0:
            raise ValidationError("invalid_snapshot_count", "Expected knowledge count cannot be negative")
        if self.expected_record_count == 0 and self.expected_manifest_sha256 != knowledge_manifest_sha256(()):
            raise ValidationError("knowledge_manifest_mismatch", "Empty snapshot must use the empty manifest")

    def require_records(self, records: Iterable[KnowledgeRecord]) -> None:
        """Verify complete intended records; index/embedding readiness is a provider check."""
        prepared = tuple(records)
        for record in prepared:
            self.key.require_matches(record)
        if len(prepared) != self.expected_record_count:
            raise ValidationError(
                "knowledge_count_mismatch", "Snapshot record count differs from its manifest"
            )
        if knowledge_manifest_sha256(prepared) != self.expected_manifest_sha256:
            raise ValidationError(
                "knowledge_manifest_mismatch", "Snapshot records differ from their manifest"
            )


class SnapshotStatus(str, Enum):
    """A staged build is invisible; explicit retirement removes retrieval eligibility."""

    BUILDING = "building"
    PUBLISHED = "published"
    RETIRED = "retired"
    FAILED = "failed"


@dataclass(frozen=True, kw_only=True)
class CollectionHead(WireRecord):
    """Current published snapshot plus a monotonic CAS generation, including clears."""

    key: CollectionKey
    generation: int = 0
    current_snapshot: str | None = None

    def _validate(self) -> None:
        if self.generation < 0:
            raise ValidationError("invalid_collection_generation", "Collection generation cannot be negative")
        if self.current_snapshot is not None:
            require_non_empty("current_snapshot", self.current_snapshot)
            if self.generation == 0:
                raise ValidationError(
                    "invalid_collection_generation", "Published collection needs a generation"
                )


@dataclass(frozen=True, kw_only=True)
class SnapshotState(WireRecord):
    """Provider-observed build state without stored content, vectors or mutable handles."""

    spec: SnapshotSpec
    status: SnapshotStatus
    record_count: int = 0
    manifest_sha256: str | None = None

    def _validate(self) -> None:
        if not 0 <= self.record_count <= self.spec.expected_record_count:
            raise ValidationError(
                "invalid_snapshot_count", "Snapshot record count exceeds its declared build"
            )
        if self.manifest_sha256 is not None:
            _require_sha256("manifest_sha256", self.manifest_sha256)
            if (
                self.manifest_sha256 != self.spec.expected_manifest_sha256
                or self.record_count != self.spec.expected_record_count
            ):
                raise ValidationError(
                    "knowledge_manifest_mismatch", "Completed manifest does not match the build"
                )
        if self.status in (SnapshotStatus.PUBLISHED, SnapshotStatus.RETIRED) and self.manifest_sha256 is None:
            raise ValidationError(
                "incomplete_knowledge_snapshot", "Published snapshots require a complete manifest"
            )


@dataclass(frozen=True, kw_only=True)
class CollectionReceipt(WireRecord):
    """Original durable result of one scoped publish/retire operation."""

    operation_id: str
    head: CollectionHead
    snapshot: SnapshotState

    def _validate(self) -> None:
        require_non_empty("operation_id", self.operation_id)
        if self.head.key != self.snapshot.spec.key.collection or self.head.generation < 1:
            raise ValidationError(
                "invalid_collection_receipt", "Receipt collection or generation is inconsistent"
            )
        if self.snapshot.status is SnapshotStatus.PUBLISHED:
            valid = self.head.current_snapshot == self.snapshot.spec.key.snapshot
        elif self.snapshot.status is SnapshotStatus.RETIRED:
            valid = self.head.current_snapshot != self.snapshot.spec.key.snapshot
        else:
            valid = False
        if not valid:
            raise ValidationError(
                "invalid_collection_receipt", "Receipt does not describe publication or retirement"
            )
