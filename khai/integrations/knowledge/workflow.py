# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic source-to-snapshot workflow; publication is an explicit caller decision."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from khai.core.contracts.embeddings import EmbeddingSpace
from khai.core.contracts.knowledge import KnowledgeRecord, KnowledgeRef
from khai.core.contracts.knowledge_collections import (
    CollectionKey,
    CollectionReceipt,
    SnapshotKey,
    SnapshotSpec,
    knowledge_manifest_sha256,
)
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ValidationError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.integrations.knowledge.chunking import ChunkingConfig, chunk_source
from khai.integrations.knowledge.embeddings import fingerprint
from khai.integrations.knowledge.sources import PROVENANCE_KEYS, RECORD_KEYS, SourceInput, parse_source

if TYPE_CHECKING:
    from khai.integrations.knowledge.store import SQLiteRAGStore

MAX_BUILD_SOURCES = 1000
MAX_BUILD_SOURCE_BYTES = 100 * 1024 * 1024
MAX_BUILD_TEXT_CHARS = 10_000_000
MAX_BUILD_RECORDS = 10000


@dataclass(frozen=True, kw_only=True)
class PreparedSnapshot:
    """Complete intended record set, hashed before any staging can become visible."""

    spec: SnapshotSpec
    records: tuple[KnowledgeRecord, ...] = field(repr=False)
    source_count: int
    source_bytes: int
    prepare_seconds: float


@dataclass(frozen=True, kw_only=True)
class BuildReport:
    """Content-free build accounting; durations are measured wall times, not quality claims."""

    source_count: int
    source_bytes: int
    record_count: int
    prepare_seconds: float
    stage_seconds: float
    publication_seconds: float = 0.0
    receipt: CollectionReceipt | None = None

    def to_dict(self) -> dict:
        result = asdict(self)
        result["receipt"] = self.receipt.to_dict() if self.receipt else None
        return result


def prepare_snapshot(
    sources: Iterable[SourceInput],
    *,
    scope: AccessScope,
    collection: str,
    snapshot: str,
    approved_by: str,
    embedding_space: EmbeddingSpace,
    fits_document: Callable[[str], bool] | None = None,
    chunking: ChunkingConfig = ChunkingConfig(),
    telemetry: TelemetryRecorder | None = None,
) -> PreparedSnapshot:
    """Parse/chunk a complete explicit source list; callers offload this blocking operation.

    Approval is caller attribution, not automatic content review. Keep the
    original source bytes available under their recorded checksum; citations use
    the canonical parser text and offsets, not byte offsets into the source file.
    """
    with observe(
        telemetry,
        "knowledge.prepare",
        component="knowledge_builder",
        category="rag",
        attributes={"collection_id": collection, "snapshot_id": snapshot},
    ) as observation:
        started = time.monotonic()
        inputs = []
        source_bytes = 0
        for source in sources:
            if not isinstance(source, SourceInput):
                raise ValidationError("invalid_knowledge_source", "Build sources must be SourceInput records")
            source_bytes += len(source.data)
            if len(inputs) >= MAX_BUILD_SOURCES or source_bytes > MAX_BUILD_SOURCE_BYTES:
                raise ValidationError("knowledge_build_limit", "Build exceeds configured source limits")
            inputs.append(source)
        identities = [(s.source_id, s.source_version) for s in inputs]
        if len(identities) != len(set(identities)):
            raise ValidationError("duplicate_knowledge_source", "A source version occurs more than once")
        parsed = []
        extracted_chars = 0
        for source in inputs:
            with observe(
                telemetry, "knowledge.parse", component="source_parser", category="rag"
            ) as parsed_observation:
                document = parse_source(source)
                parsed_observation.attributes["parser"] = document.parser
                parsed_observation.measurements.update(
                    source_bytes=len(source.data), pages=len(document.pages)
                )
            extracted_chars += sum(len(page.text) for page in document.pages)
            if extracted_chars > MAX_BUILD_TEXT_CHARS:
                raise ValidationError("knowledge_build_limit", "Build exceeds extracted text limit")
            parsed.append(document)
        pipeline = fingerprint(
            {
                "workflow": "document-rag-v1",
                "chunker": "markdown-sections-model-fit-v2",
                "embedded_text": "heading-breadcrumb-v1",
                "chunking": asdict(chunking),
                "parsers": sorted(set(source.parser for source in parsed)),
                "embedding_space": embedding_space.to_dict(),
            }
        )
        records = []
        for source in parsed:
            provenance = RetrievalProvenance(
                source_id=source.source.source_id,
                source_version=source.source.source_version,
                source_sha256=source.source.sha256,
                **{key: source.metadata[key] for key in PROVENANCE_KEYS if key in source.metadata},
            )
            filters = {key: source.metadata[key] for key in RECORD_KEYS if key in source.metadata}
            with observe(
                telemetry, "knowledge.chunk", component="chunker", category="rag"
            ) as chunked_observation:
                records_before = len(records)
                chunks = chunk_source(source, chunking, fits_document)
                chunked_observation.measurements["source_characters"] = sum(
                    len(page.text) for page in source.pages
                )
                for chunk in chunks:
                    if len(records) >= MAX_BUILD_RECORDS:
                        raise ValidationError("knowledge_build_limit", "Build exceeds record limit")
                    identity = fingerprint(
                        {
                            "source": provenance.to_dict(),
                            "pipeline": pipeline,
                            "citation": chunk.citation.to_dict(),
                        }
                    )
                    records.append(
                        KnowledgeRecord(
                            ref=KnowledgeRef(
                                knowledge_id=identity,
                                scope=scope,
                                collection=collection,
                                snapshot=snapshot,
                                version=fingerprint(chunk.text),
                            ),
                            content=chunk.text,
                            provenance=provenance,
                            approved_by=approved_by,
                            citation=chunk.citation,
                            **filters,
                        )
                    )
                chunked_observation.measurements["chunk_count"] = len(records) - records_before
        prepared = tuple(records)
        observation.measurements.update(
            source_count=len(inputs),
            source_bytes=source_bytes,
            extracted_characters=extracted_chars,
            record_count=len(records),
        )
        spec = SnapshotSpec(
            key=SnapshotKey(collection=CollectionKey(scope=scope, collection=collection), snapshot=snapshot),
            embedding_space=embedding_space,
            pipeline_fingerprint=pipeline,
            expected_record_count=len(prepared),
            expected_manifest_sha256=knowledge_manifest_sha256(prepared),
        )
        return PreparedSnapshot(
            spec=spec,
            records=prepared,
            source_count=len(inputs),
            source_bytes=source_bytes,
            prepare_seconds=time.monotonic() - started,
        )


async def stage_snapshot(store: SQLiteRAGStore, prepared: PreparedSnapshot) -> BuildReport:
    """Resume an identical build; incomplete/error/cancelled stages never replace the current head."""
    with observe(
        store.telemetry,
        "knowledge.stage_snapshot",
        component="knowledge_builder",
        category="rag",
        attributes={
            "collection_id": prepared.spec.key.collection.collection,
            "snapshot_id": prepared.spec.key.snapshot,
        },
    ) as observation:
        observation.measurements.update(
            expected_records=len(prepared.records), source_bytes=prepared.source_bytes
        )
        prepared.spec.require_records(prepared.records)
        started = time.monotonic()
        await store.collections.begin(prepared.spec)
        for record in prepared.records:
            await store.knowledge.ingest(record)
        return BuildReport(
            source_count=prepared.source_count,
            source_bytes=prepared.source_bytes,
            record_count=len(prepared.records),
            prepare_seconds=prepared.prepare_seconds,
            stage_seconds=time.monotonic() - started,
        )


async def build_snapshot(
    store: SQLiteRAGStore, prepared: PreparedSnapshot, *, operation_id: str, expected_generation: int
) -> BuildReport:
    """Stage and explicitly publish with a caller-chosen idempotency key and CAS generation."""
    with observe(
        store.telemetry,
        "knowledge.build_snapshot",
        component="knowledge_builder",
        category="rag",
        attributes={
            "collection_id": prepared.spec.key.collection.collection,
            "snapshot_id": prepared.spec.key.snapshot,
        },
    ):
        report = await stage_snapshot(store, prepared)
        started = time.monotonic()
        receipt = await store.collections.publish(
            prepared.spec.key, operation_id=operation_id, expected_generation=expected_generation
        )
        return BuildReport(
            source_count=report.source_count,
            source_bytes=report.source_bytes,
            record_count=report.record_count,
            prepare_seconds=report.prepare_seconds,
            stage_seconds=report.stage_seconds,
            publication_seconds=time.monotonic() - started,
            receipt=receipt,
        )
