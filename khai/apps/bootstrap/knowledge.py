# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose optional local RAG providers and role-specific retrieval policies."""

from dataclasses import dataclass, replace
from typing import Any

from khai.core.contracts.scope import AccessScope
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.retrieval import (
    KnowledgeRetrieval,
    RetrievalFailureMode,
    RetrievalPolicy,
    RetrievalQuery,
)

from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore

from khai.apps.bootstrap.providers import provider_module
from khai.apps.config.knowledge import KnowledgeSettings


@dataclass(frozen=True)
class KnowledgeResources:
    """Application-owned database and embedding instance; no shared-provider ownership."""

    store: "SQLiteRAGStore"
    embedder: Any

    async def close(self) -> None:
        """Wait for admitted database operations; embedding adapters own per-call HTTP handles."""
        await self.store.close()


async def open_knowledge(
    settings: KnowledgeSettings, scope: AccessScope, *, telemetry: TelemetryRecorder | None = None
) -> KnowledgeResources:
    """Initialize the configured provider only when the application explicitly enables RAG."""
    embeddings = provider_module("embedding", settings.backend)
    if settings.backend == "local":
        embedder = await embeddings.LocalCPUEmbeddingProvider.open(
            embeddings.LocalCPUEmbeddingConfig(
                model_directory=settings.model_directory,
                model=settings.model,
                document_prefix=settings.document_prefix,
                query_prefix=settings.query_prefix,
                max_input_tokens=settings.max_input_tokens,
            ),
            telemetry=telemetry,
        )
    else:
        embedder = embeddings.EndpointEmbeddingProvider(
            embeddings.EndpointEmbeddingConfig(
                base_url=settings.base_url,
                model=settings.model,
                revision=settings.revision,
                dimensions=settings.dimensions,
                api_key_env_var=settings.api_key_env_var,
                allow_http=settings.allow_http,
                document_prefix=settings.document_prefix,
                query_prefix=settings.query_prefix,
                max_input_chars=settings.max_input_chars,
            ),
            telemetry=telemetry,
        )
    store = await SQLiteRAGStore.open(
        SQLiteRAGConfig(
            path=settings.path,
            scope=scope,
            embedding_space=embedder.space,
            min_cosine_similarity=settings.min_cosine_similarity,
        ),
        embedder,
        telemetry=telemetry,    )
    return KnowledgeResources(store=store, embedder=embedder)


def agent_knowledge_policy(
    settings: KnowledgeSettings | None,
    catalog: RetrievalPolicy | None,
    task_field: str,
) -> RetrievalPolicy | None:
    """Keep static catalog selection independent of question/intent document relevance."""
    if settings is None:
        return catalog
    documents = KnowledgeRetrieval(
        query=RetrievalQuery(task_field=task_field),
        collections=settings.collections,
        snapshots=settings.snapshots,
        limit=settings.limit,
        failure_mode=RetrievalFailureMode(settings.failure_mode),
    )
    if catalog is None:
        return RetrievalPolicy(
            knowledge_queries=(documents,),
            timeout_seconds=settings.timeout_seconds,
            max_content_chars=settings.max_content_chars,
        )
    sources = tuple(
        replace(source, failure_mode=source.failure_mode or catalog.failure_mode)
        for source in catalog.knowledge_sources
    )
    return RetrievalPolicy(
        memory=catalog.memory,
        knowledge=sources[0] if sources else None,
        knowledge_queries=(*sources[1:], documents),
        timeout_seconds=max(catalog.timeout_seconds, settings.timeout_seconds),
        max_content_chars=catalog.max_content_chars + settings.max_content_chars,
        failure_mode=RetrievalFailureMode.REQUIRED,
    )
