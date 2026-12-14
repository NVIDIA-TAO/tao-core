# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose optional local RAG providers and role-specific retrieval policies."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from khai.core.contracts.scope import AccessScope
from khai.core.cv.knowledge import PLAN_BASE_STAGE, PLAN_COLLECTIONS, PLAN_STAGE
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.retrieval import (
    KnowledgeRetrieval,
    RetrievalFailureMode,
    RetrievalPolicy,
    RetrievalQuery,
)

from khai.apps.config.knowledge import KnowledgeSettings

if TYPE_CHECKING:
    from khai.integrations.knowledge.store import SQLiteRAGStore

# The passages each of the CV agent's plan queries adds to its context: the model's pack and the closest
# workflow rank in the first three (measured on the replayed intents), and every passage is on every call.
PLAN_QUERY_LIMIT = 3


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
    from khai.integrations.knowledge.embeddings import (
        EndpointEmbeddingConfig,
        EndpointEmbeddingProvider,
        LocalCPUEmbeddingConfig,
        LocalCPUEmbeddingProvider,
    )
    from khai.integrations.knowledge.store import SQLiteRAGConfig, SQLiteRAGStore

    if settings.backend == "local":
        embedder = await LocalCPUEmbeddingProvider.open(
            LocalCPUEmbeddingConfig(
                model_directory=settings.model_directory,
                model=settings.model,
                document_prefix=settings.document_prefix,
                query_prefix=settings.query_prefix,
                max_input_tokens=settings.max_input_tokens,
            ),
            telemetry=telemetry,
        )
    else:
        embedder = EndpointEmbeddingProvider(
            EndpointEmbeddingConfig(
                base_url=settings.base_url,
                model=settings.model,
                revision=settings.revision,
                dimensions=settings.dimensions,
                api_key_env_var=settings.api_key_env_var,
                allow_http=settings.allow_http,
                document_prefix=settings.document_prefix,
                query_prefix=settings.query_prefix,
                max_input_chars=settings.max_input_chars,
                timeout_seconds=settings.timeout_seconds,
                document_input_type=settings.document_input_type,
                query_input_type=settings.query_input_type,
                truncate=settings.truncate,
            ),
            telemetry=telemetry,
        )
    store = await SQLiteRAGStore.open(
        SQLiteRAGConfig(
            path=settings.path,
            scope=scope,
            embedding_space=embedder.space,
            min_cosine_similarity=settings.min_cosine_similarity,
            lexical_weight=settings.fusion_lexical_weight,
            max_passages_per_source=settings.max_passages_per_source,
        ),
        embedder,
        telemetry=telemetry,
    )
    return KnowledgeResources(store=store, embedder=embedder)


def agent_knowledge_policy(
    settings: KnowledgeSettings | None,
    catalog: RetrievalPolicy | None,
    task_field: str,
    collections: tuple[str, ...] | None = None,
) -> RetrievalPolicy | None:
    """Keep static catalog selection independent of question/intent document relevance. ``collections``:
    the document collections this agent pre-retrieves from (default: all configured; empty: none)."""
    if settings is None:
        return catalog
    selected = settings.collections if collections is None else collections
    if not selected:
        return catalog
    return _with_catalog(settings, catalog, (_documents(settings, task_field, selected),))


def plan_knowledge_policy(
    settings: KnowledgeSettings | None, catalog: RetrievalPolicy | None, task_field: str
) -> RetrievalPolicy | None:
    """The CV agent's: every ``plan-base`` card and the ``plan`` cards closest to the request, one query per
    configured collection that holds them (``PLAN_COLLECTIONS``), so a model's cards never crowd out the
    workflow's, each giving at most ``PLAN_QUERY_LIMIT`` passages; every other card the agent finds with
    knowledge_search."""
    if settings is None:
        return catalog
    selected = [name for name in PLAN_COLLECTIONS if name in settings.collections]
    if not selected:
        return catalog
    return _with_catalog(
        settings,
        catalog,
        (
            _documents(settings, task_field, tuple(selected), stage=PLAN_BASE_STAGE),
            *(
                _documents(settings, task_field, (name,), stage=PLAN_STAGE, limit=PLAN_QUERY_LIMIT)
                for name in selected
            ),
        ),
    )


def _documents(
    settings: KnowledgeSettings,
    task_field: str,
    collections: tuple[str, ...],
    stage: str | None = None,
    limit: int | None = None,
) -> KnowledgeRetrieval:
    return KnowledgeRetrieval(
        query=RetrievalQuery(task_field=task_field),
        collections=collections,
        snapshots=settings.snapshots,
        stage=stage,
        limit=min(settings.limit, limit) if limit else settings.limit,
        failure_mode=RetrievalFailureMode(settings.failure_mode),
    )


def _with_catalog(
    settings: KnowledgeSettings, catalog: RetrievalPolicy | None, documents: tuple[KnowledgeRetrieval, ...]
) -> RetrievalPolicy:
    if catalog is None:
        return RetrievalPolicy(
            knowledge_queries=documents,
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
        knowledge_queries=(*sources[1:], *documents),
        timeout_seconds=max(catalog.timeout_seconds, settings.timeout_seconds),
        max_content_chars=catalog.max_content_chars + settings.max_content_chars,
        failure_mode=RetrievalFailureMode.REQUIRED,
    )
