# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded port retrieval and private, content-free preparation reports."""

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery
from khai.core.contracts.llm import LLMRequest, Message
from khai.core.contracts.memory import MemoryItem, MemoryQuery
from khai.core.contracts.scope import SessionKey
from khai.core.errors import CapabilityError, KhaiError, NotFoundError, ProviderError, ValidationError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.interfaces.memory import MemoryPort
from khai.harness.agents.retrieval import KnowledgeRetrieval, RetrievalFailureMode, RetrievalPolicy
from khai.harness.context.packing import ContextEvidence

_AVAILABILITY_CODES = frozenset(
    {"sqlite_operation_failed", "provider_unavailable", "retrieval_unavailable", "retrieval_timeout"}
)


@dataclass(frozen=True, kw_only=True)
class RetrievalPorts:
    memory: MemoryPort | None = None
    knowledge: KnowledgePort | None = None

    def __post_init__(self) -> None:
        for source, port in (("memory", MemoryPort), ("knowledge", KnowledgePort)):
            provider = getattr(self, source)
            if provider is not None and not isinstance(provider, port):
                raise ValidationError(
                    "invalid_retrieval_provider", "Retrieval provider does not implement its core port"
                )


@dataclass(frozen=True, kw_only=True)
class RetrievalQueries:
    session: SessionKey
    policy: RetrievalPolicy
    memory: MemoryQuery | None = None
    knowledge: KnowledgeQuery | None = None
    knowledge_queries: tuple[KnowledgeQuery, ...] = ()

    @property
    def knowledge_sources(self) -> tuple[KnowledgeQuery, ...]:
        """Resolved queries in the same order as the definition's knowledge sources."""
        return (() if self.knowledge is None else (self.knowledge,)) + self.knowledge_queries


@dataclass(frozen=True, kw_only=True)
class KnowledgeSourceResult:
    """One query's validated evidence and content-free availability metadata."""

    index: int
    policy: KnowledgeRetrieval
    records: tuple[ContextEvidence, ...] | None
    unavailable: str | None = None
    seconds: float = 0.0


@dataclass(frozen=True, kw_only=True)
class RetrievedSources:
    """Per-preparation results; no mutable report state is kept on the retriever."""

    memory: tuple[ContextEvidence, ...] | None
    knowledge: tuple[ContextEvidence, ...] | None
    unavailable: tuple[tuple[str, str], ...]
    knowledge_sources: tuple[KnowledgeSourceResult, ...]


@dataclass(frozen=True, kw_only=True)
class PreparedContext:
    request: LLMRequest
    memory: tuple[ContextEvidence, ...] | None = None
    knowledge: tuple[ContextEvidence, ...] | None = None
    history: tuple[tuple[Message, ...], ...] = ()
    unavailable: tuple[tuple[str, str], ...] = ()
    policy: RetrievalPolicy | None = None
    retrieval_seconds: float = 0.0
    token_count_mode: str | None = None
    input_tokens: int | None = None
    evidence_token_delta: int | None = None
    knowledge_sources: tuple[KnowledgeSourceResult, ...] = ()

    @property
    def report(self) -> dict[str, Any]:
        """Return fresh finite JSON metadata; never query text or retrieved content."""
        included = sum(
            all(message in self.request.messages for message in group) for group in self.history
        )
        report = {
            "history": {
                "available": len(self.history),
                "packed": included,
                "omitted": len(self.history) - included,
            }
        }
        for source in ("memory", "knowledge"):
            reason = dict(self.unavailable).get(source)
            if reason is not None:
                report[source] = {
                    "status": "unavailable",
                    "code": reason,
                    "retrieved": [],
                    "packed": [],
                    "omitted": [],
                }
                continue
            records = getattr(self, source)
            if records is None:
                report[source] = {"status": "disabled", "retrieved": [], "packed": [], "omitted": []}
                continue
            packed = [item for item in records if item.as_message() in self.request.messages]
            omitted = [item for item in records if item not in packed]
            status = "empty" if not records else "included"
            if omitted:
                status = "partially_included" if packed else "omitted_budget"
            report[source] = {
                "status": status,
                "retrieved": [_reference(item) for item in records],
                "packed": [item.evidence_id for item in packed],
                "omitted": [item.evidence_id for item in omitted],
            }
        for source in ("memory", "knowledge"):
            configured = getattr(self.policy, source, None)
            if configured is not None:
                report[source]["filters"] = {
                    name: list(value) if isinstance(value, tuple) else getattr(value, "value", value)
                    for name, value in vars(configured).items()
                    if name != "query"
                }
        if self.knowledge_sources:
            report["knowledge"]["queries"] = [
                self._knowledge_report(source) for source in self.knowledge_sources
            ]
            if any(source.unavailable is not None for source in self.knowledge_sources):
                report["knowledge"]["status"] = (
                    "unavailable" if self.knowledge is None else "partially_unavailable"
                )
        for source in ("memory", "knowledge"):
            report[source]["retrieved_count"] = len(report[source]["retrieved"])
            report[source]["packed_count"] = len(report[source]["packed"])
        report["preparation"] = {
            "retrieval_seconds": self.retrieval_seconds,
            "token_count_mode": self.token_count_mode,
            "input_tokens": self.input_tokens,
            "evidence_token_delta": self.evidence_token_delta,
        }
        return report

    def _knowledge_report(self, source: KnowledgeSourceResult) -> dict[str, Any]:
        """Preserve each query's outcome without exposing its query or evidence text."""
        records = source.records or ()
        packed = [item.evidence_id for item in records if item.as_message() in self.request.messages]
        status = "unavailable" if source.unavailable else "included" if records else "empty"
        if records and len(packed) != len(records):
            status = "partially_included" if packed else "omitted_budget"
        return {
            "index": source.index,
            "status": status,
            "code": source.unavailable,
            "filters": {
                key: list(value) if isinstance(value, tuple) else getattr(value, "value", value)
                for key, value in vars(source.policy).items()
                if key != "query"
            },
            "retrieved": [_reference(item) for item in records],
            "retrieved_count": len(records),
            "packed": packed,
            "packed_count": len(packed),
            "retrieval_seconds": source.seconds,
        }


def _reference(evidence: ContextEvidence) -> dict[str, Any]:
    record = evidence.record.record
    reference = {
        "evidence_id": evidence.evidence_id,
        "record_ref": record.ref.to_dict(),
        "provenance": record.provenance.to_dict(),
    }
    citation = getattr(record, "citation", None)
    if citation is not None:
        # Headings are source text. Reports retain numeric locations only;
        # the protected model evidence still carries the complete citation.
        reference["citation"] = {
            name: value for name, value in citation.to_dict().items() if name != "heading_path"
        }
    return reference


def _evidence(item: MemoryItem | EvidenceChunk, session: SessionKey) -> ContextEvidence:
    record = item.record
    kind = "memory" if isinstance(item, MemoryItem) else "knowledge"
    identity = json.dumps(record.ref.to_dict(), sort_keys=True, separators=(",", ":"))
    return ContextEvidence(
        authorized_session=session,
        evidence_id=f"{kind}:{hashlib.sha256(identity.encode()).hexdigest()}",
        source_ref=record.provenance.source_id,
        source_version=record.provenance.source_version,
        content=record.content,
        record=item,
    )


class ContextRetriever:
    """Validate every provider result against an explicitly constructed query."""

    def __init__(self, ports: RetrievalPorts) -> None:
        if not isinstance(ports, RetrievalPorts):
            raise ValidationError(
                "invalid_retrieval_ports", "Expected typed retrieval provider bindings"
            )
        self._ports = ports

    def require_providers(self, policy: RetrievalPolicy | None) -> None:
        """Reject an incomplete configured policy before either provider is called."""
        if policy is None:
            return
        for source, enabled in (
            ("memory", policy.memory is not None),
            ("knowledge", bool(policy.knowledge_sources)),
        ):
            if enabled and getattr(self._ports, source) is None:
                raise CapabilityError(
                    f"{source}_provider_missing", "Configured retrieval has no bound provider"
                )

    async def retrieve(
        self, queries: RetrievalQueries
    ) -> tuple[
        tuple[ContextEvidence, ...] | None,
        tuple[ContextEvidence, ...] | None,
        tuple[tuple[str, str], ...],
    ]:
        """Retrieve merged evidence; use retrieve_with_report for per-query diagnostics."""
        result = await self.retrieve_with_report(queries)
        return result.memory, result.knowledge, result.unavailable

    async def retrieve_with_report(self, queries: RetrievalQueries) -> RetrievedSources:
        """Run independent bounded queries, preserving priority and exact immutable identities."""
        self.require_providers(queries.policy)
        configured = queries.policy.knowledge_sources
        if len(queries.knowledge_sources) != len(configured):
            raise ValidationError(
                "knowledge_query_mismatch", "Resolved knowledge queries differ from policy"
            )
        for policy, query in zip(configured, queries.knowledge_sources):
            if (
                not isinstance(query, KnowledgeQuery)
                or query.session != queries.session
                or any(
                    getattr(query, field) != getattr(policy, field)
                    for field in (
                        "collections",
                        "snapshots",
                        "source_versions",
                        "task",
                        "model",
                        "stage",
                        "limit",
                    )
                )
            ):
                raise CapabilityError(
                    "knowledge_query_mismatch", "Resolved query exceeds configured boundary"
                )
        tasks = [asyncio.create_task(self._source("memory", queries))]
        tasks.extend(
            asyncio.create_task(self._knowledge_source(index, policy, query, queries.policy))
            for index, (policy, query) in enumerate(zip(configured, queries.knowledge_sources))
        )
        try:
            sources = await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            raise
        except KhaiError:
            raise
        except Exception:
            raise ProviderError(
                "context_retrieval_failed", "Context retrieval provider failed"
            ) from None
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        memory, memory_error = sources[0]
        knowledge_sources = tuple(sources[1:])
        knowledge = self._merge_knowledge(knowledge_sources)
        unavailable = (() if memory_error is None else (("memory", memory_error),)) + tuple(
            (
                "knowledge" if len(knowledge_sources) == 1 else f"knowledge:{source.index}",
                source.unavailable,
            )
            for source in knowledge_sources
            if source.unavailable is not None
        )
        results = (memory, knowledge)
        content_size = sum(len(item.content) for group in results if group is not None for item in group)
        if content_size > queries.policy.max_content_chars:
            raise ProviderError(
                "retrieval_size_exceeded", "Retrieved content exceeds the configured aggregate bound"
            )
        return RetrievedSources(
            memory=memory,
            knowledge=knowledge,
            unavailable=unavailable,
            knowledge_sources=knowledge_sources,
        )

    @staticmethod
    def _merge_knowledge(
        sources: tuple[KnowledgeSourceResult, ...],
    ) -> tuple[ContextEvidence, ...] | None:
        if not sources or all(source.records is None for source in sources):
            return None
        unique: dict[str, ContextEvidence] = {}
        for source in sources:
            for item in source.records or ():
                previous = unique.get(item.evidence_id)
                if previous is not None and previous.record != item.record:
                    raise ProviderError(
                        "conflicting_knowledge_result",
                        "The same immutable knowledge reference has different payloads",
                    )
                unique.setdefault(item.evidence_id, item)
        return tuple(unique.values())

    async def _knowledge_source(
        self, index: int, policy: KnowledgeRetrieval, query: KnowledgeQuery, overall: RetrievalPolicy
    ) -> KnowledgeSourceResult:
        started = time.monotonic()
        records, unavailable = await self._bounded(
            self._knowledge(query), overall.timeout_seconds, policy.failure_mode or overall.failure_mode
        )
        return KnowledgeSourceResult(
            index=index,
            policy=policy,
            records=records,
            unavailable=unavailable,
            seconds=time.monotonic() - started,
        )

    async def _source(
        self, source: str, queries: RetrievalQueries
    ) -> tuple[tuple[ContextEvidence, ...] | None, str | None]:
        query = getattr(queries, source)
        if query is None:
            return None, None
        operation = self._memory(query) if source == "memory" else self._knowledge(query)
        return await self._bounded(
            operation, queries.policy.timeout_seconds, queries.policy.failure_mode
        )

    @staticmethod
    async def _bounded(
        operation: Awaitable[tuple[ContextEvidence, ...]],
        timeout_seconds: float,
        failure_mode: RetrievalFailureMode,
    ) -> tuple[tuple[ContextEvidence, ...] | None, str | None]:
        """Omit only explicitly permitted availability failures; never suppress invalid evidence."""
        unavailable = None
        try:
            return await asyncio.wait_for(operation, timeout_seconds), None
        except asyncio.TimeoutError:
            unavailable = ProviderError(
                "context_retrieval_timeout", "Configured context retrieval timed out", retryable=True
            )
        except ProviderError as error:
            if not error.info.retryable or error.code not in _AVAILABILITY_CODES:
                raise
            unavailable = error
        except NotFoundError as error:
            if error.code != "retrieval_version_unavailable":
                raise
            unavailable = error
        if failure_mode is RetrievalFailureMode.OMIT_UNAVAILABLE:
            return None, unavailable.code
        raise unavailable

    async def _memory(self, query: MemoryQuery | None) -> tuple[ContextEvidence, ...] | None:
        if query is None:
            return None
        if self._ports.memory is None:
            raise CapabilityError(
                "memory_provider_missing", "Memory retrieval is enabled without a provider"
            )
        records = await self._ports.memory.recall(query)
        if type(records) is not tuple or len(records) > query.limit:
            raise ProviderError(
                "invalid_memory_result", "Memory provider returned an invalid or oversized page"
            )
        for item in records:
            query.require_matches(item)
        if len({item.record.ref for item in records}) != len(records):
            raise ProviderError(
                "duplicate_memory_result", "Memory provider returned duplicate record identities"
            )
        return tuple(_evidence(item, query.session) for item in records)

    async def _knowledge(self, query: KnowledgeQuery | None) -> tuple[ContextEvidence, ...] | None:
        if query is None:
            return None
        if self._ports.knowledge is None:
            raise CapabilityError(
                "knowledge_provider_missing", "Knowledge retrieval is enabled without a provider"
            )
        records = await self._ports.knowledge.retrieve(query)
        if type(records) is not tuple or len(records) > query.limit:
            raise ProviderError(
                "invalid_knowledge_result", "Knowledge provider returned an invalid or oversized page"
            )
        for item in records:
            query.require_matches(item)
        if len({item.record.ref for item in records}) != len(records):
            raise ProviderError(
                "duplicate_knowledge_result", "Knowledge provider returned duplicate record identities"
            )
        return tuple(_evidence(item, query.session) for item in records)
