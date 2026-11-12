# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit collection-to-provider routing without implicit retrieval fallbacks."""

from collections.abc import Mapping
from types import MappingProxyType

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery, KnowledgeRecord, KnowledgeRef
from khai.core.errors import CapabilityError, ValidationError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.validation import require_non_empty


class CollectionKnowledgeRouter:
    """Route one query to one provider; use separate queries for separate providers.

    This boundary retains catalog retrieval alongside managed document RAG without
    inventing a shared ranking scale or silently searching an unconfigured source.
    Scope checks and publication policy remain enforced by each bound provider.
    """

    def __init__(self, routes: Mapping[str, KnowledgePort]) -> None:
        if not isinstance(routes, Mapping) or not routes:
            raise ValidationError("invalid_knowledge_routes", "Expected configured knowledge routes")
        bindings = dict(routes)
        for name, provider in bindings.items():
            require_non_empty("collection", name)
            if not isinstance(provider, KnowledgePort):
                raise ValidationError(
                    "invalid_knowledge_provider", "Expected a KnowledgePort implementation"
                )
        self._routes = MappingProxyType(bindings)

    def _provider(self, collection: str) -> KnowledgePort:
        provider = self._routes.get(collection)
        if provider is None:
            raise CapabilityError(
                "knowledge_collection_unconfigured", "Knowledge collection is not configured"
            )
        return provider

    async def ingest(self, record: KnowledgeRecord) -> KnowledgeRef:
        """Forward prepared knowledge to its explicitly configured collection provider."""
        if not isinstance(record, KnowledgeRecord):
            raise ValidationError("invalid_knowledge_record", "Expected a prepared knowledge record")
        return await self._provider(record.ref.collection).ingest(record)

    async def retrieve(self, query: KnowledgeQuery) -> tuple[EvidenceChunk, ...]:
        """Require every named collection to use the same provider instance."""
        if not isinstance(query, KnowledgeQuery):
            raise ValidationError("invalid_knowledge_query", "Expected a scoped knowledge query")
        provider = self._provider(query.collections[0])
        if any(self._provider(name) is not provider for name in query.collections[1:]):
            raise CapabilityError(
                "knowledge_query_provider_mismatch",
                "Use separate queries for different knowledge providers",
            )
        return await provider.retrieve(query)
